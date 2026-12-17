"""Amendment 13 (family O): Optuna search over edge-weighted GraphSAGE, then one confirmation on new fake edges.

Four arms, each tuned with the same number of trials, per dataset and split:
  plain  weight 1 (tuned plain SAGE is the baseline)
  cos    text cosine, clipped at 0 (text reference)
  cosB   anchored Bayesian weight from the text cosine (text reference): P(real | cosine) with the fake component
         fixed from random unconnected pairs, then post-processed so it can only rise with the cosine
  wide   the wider path score of path_scores.py (structure only)
Every arm tunes hidden size, learning rate, weight decay and dropout. Weighted arms also tune
  w = floor + (1 - floor) * b^power, with b the score on [0, 1], and the normalisation (by degree, or by node total).
floor = 1 is plain SAGE, so a weighted arm can always fall back to no weighting.
The search sees validation accuracy only: test labels are blanked out in the tuning data.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/tune_weights.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/tune_weights.py --study 0     # 0..35 = dataset x split x arm
  python STEM-GNN/scripts/vgae_weighting/tune_weights.py --confirm 0   # 0..149 = dataset x graph x level
  python STEM-GNN/scripts/vgae_weighting/tune_weights.py --analyze
"""
import argparse
import functools
import hashlib
import importlib.util
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("wide_sage", os.path.join(HERE, "wide_sage.py"))
ws = importlib.util.module_from_spec(_spec)
sys.modules["wide_sage"] = ws
_spec.loader.exec_module(ws)
ps, be, fu, vw, an = ws.ps, ws.be, ws.fu, ws.vw, ws.an
fx = be.fx

OUT = os.path.join(fu.OUT, "tune_weights")
ARMS = ("plain", "cos", "cosB", "wide")
SPLITS = range(3)
STUDIES = list(itertools.product(be.DATASETS, SPLITS, ARMS))
TUNE_GRAPHS = range(20, 26)  # graph index mod 3 = split, so each split has two tuning graphs
TUNE_LEVELS = (0, 2, 4)
CONFIRM_GRAPHS = range(30, 40)
CONFIRM = list(itertools.product(be.DATASETS, CONFIRM_GRAPHS, range(be.N_LEVELS)))
N_TRIALS = 60
HIDDEN = (32, 64, 128)
DEFAULTS = {"hidden": vw.BASE_HID, "lr": fx.LR, "wd": fx.WD, "dropout": 0.5}
WEIGHT_DEFAULTS = {"floor": 0.0, "power": 1.0, "norm": "degree"}
N_PAIRS, TOP_QUANTILE = 100_000, 0.95
B_ITER, B_BURN = 1500, 500
TESTS = (("O1", "cosB", "plain"), ("O2", "cosB", "cos"), ("O3", "cos", "plain"), ("O4", "wide", "plain"))
CONFIRM_ARMS = ARMS + ("untuned", "oracle")


def own_hash():
    files = ("tune_weights.py", "wide_sage.py", "path_scores.py", "bayes_edges.py")
    return hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in files)).hexdigest()[:16]


# ------------------------------------------------------------------ the anchored Bayesian weight
def rising(values, order):
    """Least-squares non-decreasing fit (pool adjacent violators) of values along order."""
    means, sizes = [], []
    for v in values[order]:
        means.append(float(v))
        sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            total = sizes[-2] + sizes[-1]
            means[-2:] = [(means[-2] * sizes[-2] + means[-1] * sizes[-1]) / total]
            sizes[-2:] = [total]
    out = np.empty(len(values))
    out[order] = np.repeat(means, sizes)
    return out


def anchored_posterior(scores, null_scores, seed):
    """Monotone version of P(real) per edge, and the mean share. Fake density fixed from null_scores; real ~
    Normal(m1, v1); share ~ Beta(1, 1). Gibbs, then isotonic regression on the score (post-processing)."""
    s = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1, 1, 2001)
    f0 = np.interp(s, grid, gaussian_kde(rng.choice(null_scores, 10_000))(grid)) + 1e-12
    pi, m1, v1 = 0.5, np.quantile(s, 0.75), s.var() + 1e-6
    total, shares = np.zeros(len(s)), []
    for it in range(B_ITER):
        real = pi * np.exp(be.log_normal(s, m1, v1))
        p = real / (real + (1 - pi) * f0)
        r = rng.random(len(s)) < p
        pi = np.clip(rng.beta(1 + r.sum(), 1 + (~r).sum()), 1e-9, 1 - 1e-9)
        if r.any():
            m1 = be.draw_mean(rng, s[r], v1)
            v1 = be.draw_var(rng, s[r], m1)
        if it >= B_BURN:
            total += p
            shares.append(pi)
    return rising(total / (B_ITER - B_BURN), np.argsort(s, kind="stable")), float(np.mean(shares))


# ------------------------------------------------------------------ data for one noisy graph
@functools.lru_cache(maxsize=8)
def load_cell(ds, graph, li, blank_test):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    split, n, n_cls = graph % 3, x.size(0), int(y.max()) + 1
    noisy, injected, level = ws.noisy_graph(ei, n, graph, li)
    if blank_test:
        y = torch.where(tem[split], torch.full_like(y, -1), y)
    return {"x": x, "ei": noisy, "injected": injected, "y": y, "tr": trm[split], "va": vam[split], "te": tem[split],
            "n": n, "n_cls": n_cls, "level": level, "seed": 100_000 * (li + 1) + 1000 * graph + split + 700}


@functools.lru_cache(maxsize=32)
def base_score(ds, graph, li, blank_test, arm):
    """Score per directed edge on [0, 1], and the inferred real share for cosB. Never reads y or injected."""
    c = load_cell(ds, graph, li, blank_test)
    x, ei, n = c["x"], c["ei"], c["n"]
    if arm == "cos":
        return be.text_score(x, ei).clamp(0, 1), None
    mask, back = be.undirected_view(ei, n)
    if arm == "wide":
        s = ws.structural_scores(ei, n)["wide"]
        return (s / s[mask].quantile(TOP_QUANTILE).clamp_min(1e-9)).clamp_max(1), None
    if arm == "cosB":
        u, v = ps.random_pairs(ps.adjacency(ei, n), N_PAIRS, 30_000_000 + 10 * graph + li)
        null = be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy()
        p, share = anchored_posterior(be.text_score(x, ei)[mask].numpy(), null, 31_000_000 + 10 * graph + li)
        return torch.from_numpy(p).float()[back], share
    raise ValueError(arm)


def edge_weight(base, floor, power):
    return floor + (1 - floor) * base ** power


def train(cell, weight, cfg, normalise):
    """One fit; returns the model and its validation accuracy."""
    weight = weight / weight.mean()
    fx.seed_all(cell["seed"])
    model = be.FixedWeightSAGE(cell["x"].size(1), cfg["hidden"], cell["n_cls"], weight, cell["ei"], cell["n"], normalise)
    model.dropout = cfg["dropout"]
    val, _ = fx.fit(list(model.parameters()), lambda: model(cell["x"], cell["ei"]), cell["y"], cell["tr"], cell["va"],
                    modules=(model,), lr=cfg["lr"], wd=cfg["wd"])
    model.eval()
    return model, val


def fit_arm(ds, graph, li, blank_test, arm, cfg):
    cell = load_cell(ds, graph, li, blank_test)
    if arm == "plain":
        return train(cell, torch.ones(cell["ei"].size(1)), cfg, False)
    w = edge_weight(base_score(ds, graph, li, blank_test, arm)[0], cfg["floor"], cfg["power"])
    return train(cell, w, cfg, cfg["norm"] == "node")


# ------------------------------------------------------------------ search
def suggest(trial, arm):
    cfg = {"hidden": trial.suggest_categorical("hidden", HIDDEN), "lr": trial.suggest_float("lr", 1e-3, 5e-2, log=True),
           "wd": trial.suggest_float("wd", 1e-6, 1e-2, log=True), "dropout": trial.suggest_float("dropout", 0.0, 0.8)}
    if arm != "plain":
        cfg.update(floor=trial.suggest_float("floor", 0.0, 1.0), power=trial.suggest_float("power", 0.25, 4.0, log=True),
                   norm=trial.suggest_categorical("norm", ("degree", "node")))
    return cfg


def validation_score(args):
    return fit_arm(*args)[1]


def run_study(index, threads):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ds, split, arm = STUDIES[index]
    t0 = time.time()
    cells = [(g, li) for g in TUNE_GRAPHS if g % 3 == split for li in TUNE_LEVELS]
    # one worker per cell, so every worker keeps its own graph and scores in memory
    pools = [ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"), initializer=torch.set_num_threads, initargs=(threads,)) for _ in cells]

    def objective(trial):
        cfg = suggest(trial, arm)
        jobs = [pool.submit(validation_score, (ds, g, li, True, arm, cfg)) for pool, (g, li) in zip(pools, cells)]
        return float(np.mean([j.result() for j in jobs]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + index, n_startup_trials=15, multivariate=True))
    study.enqueue_trial({**DEFAULTS, **({} if arm == "plain" else WEIGHT_DEFAULTS)})
    study.optimize(objective, n_trials=N_TRIALS)
    for pool in pools:
        pool.shutdown()
    save(f"study_{ds}_s{split}_{arm}.json", {
        "hash": own_hash(), "dataset": ds, "split": split, "arm": arm, "best": study.best_params, "best_val": study.best_value,
        "default_val": study.trials[0].value, "trials": [{"params": t.params, "val": t.value} for t in study.trials],
        "seconds": round(time.time() - t0, 1)})


def save(name, blob):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path + ".tmp", "w") as f:
        json.dump(blob, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"done {name} {blob['seconds']}s", flush=True)


def read(name):
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


# ------------------------------------------------------------------ confirmation
def run_confirm(index):
    ds, graph, li = CONFIRM[index]
    t0 = time.time()
    cell = load_cell(ds, graph, li, False)
    best = {arm: read(f"study_{ds}_s{graph % 3}_{arm}.json")["best"] for arm in ARMS}
    fits = {arm: fit_arm(ds, graph, li, False, arm, best[arm]) for arm in ARMS}
    fits["untuned"] = fit_arm(ds, graph, li, False, "plain", DEFAULTS)
    fits["oracle"] = train(cell, (~cell["injected"]).float(), best["plain"], False)
    rows = {}
    for arm, (model, val) in fits.items():
        with torch.no_grad():
            rows[arm] = {"val": val, "acc": fx.acc(model(cell["x"], cell["ei"]), cell["y"], cell["te"])}
    real = ~cell["injected"]
    for arm in ("cos", "cosB", "wide"):
        b, share = base_score(ds, graph, li, False, arm)
        w = edge_weight(b, best[arm]["floor"], best[arm]["power"])
        rows[arm].update(w_real=w[real].mean().item(), w_fake=w[~real].mean().item() if cell["level"] else None, share=share)
    save(f"confirm_{ds}_g{graph}_l{li}.json", {"hash": own_hash(), "dataset": ds, "graph": graph, "level_idx": li, "level": cell["level"],
                                             "true_share": real.float().mean().item(), "rows": rows, "seconds": round(time.time() - t0, 1)})


def verdict(r, p_holm, guard_ok):
    if r["mean"] > 0 and p_holm < be.ALPHA and guard_ok:
        return "SUPPORTED" if r["mean"] >= 2 else "SMALL ADVANTAGE"
    return "AGAINST" if r["hi"] < 1 else "INCONCLUSIVE"


def analyze():
    cells = {key: read("confirm_{}_g{}_l{}.json".format(*key)) for key in CONFIRM}
    col = lambda ds, li, arm, k="acc": np.array([cells[ds, g, li]["rows"][arm][k] for g in CONFIRM_GRAPHS], dtype=float)
    diff = lambda ds, a, b, li: an.paired(col(ds, li, a) - col(ds, li, b))
    tests = {(t, ds): diff(ds, a, b, be.TOP) for t, a, b in TESTS for ds in be.DATASETS}
    ph = an.holm({k: v["p"] for k, v in tests.items()})
    names = {t: (a, b) for t, a, b in TESTS}
    print("## Family O (Amendment 13): 12 tests, one Holm adjustment; test accuracy at the top noise level (points)")
    print("small advantage = mean > 0, Holm p < .05, guardrail met; supported = the same with mean >= +2; against = upper CI < +1;"
          " guardrail = same difference with no fake edges: mean >= -1 and lower CI > -2")
    for (t, ds), r in tests.items():
        a, b = names[t]
        g = diff(ds, a, b, 0)
        print(f"{t} {ds:9s} {a + ' - ' + b:12s} {an.fmt(r)} holm={ph[t, ds]:.4f} -> {verdict(r, ph[t, ds], be.guardrail(g))}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print("\n## Descriptive: mean test accuracy (%) by level")
    for ds in be.DATASETS:
        for li in range(be.N_LEVELS):
            print(f"{ds:9s} +{cells[ds, CONFIRM_GRAPHS[0], li]['level']:<6d} " + "  ".join(f"{a} {100 * col(ds, li, a).mean():.2f}" for a in CONFIRM_ARMS))
    print("\n## Descriptive: difference by level (points, unadjusted)")
    for a, b in [t[1:] for t in TESTS] + [("plain", "untuned"), ("oracle", "plain")]:
        for ds in be.DATASETS:
            for li in range(be.N_LEVELS):
                print(f"{a + ' - ' + b:16s} {ds:9s} L{li} {an.fmt(diff(ds, a, b, li))}")
    print("\n## Descriptive: tuned weights (real / fake) and cosB's inferred real share")
    for ds in be.DATASETS:
        for li in range(be.N_LEVELS):
            parts = [f"{a} {col(ds, li, a, 'w_real').mean():.2f}/{col(ds, li, a, 'w_fake').mean():.2f}" for a in ("cos", "cosB", "wide")]
            print(f"{ds:9s} L{li} " + "  ".join(parts) + f"  share {col(ds, li, 'cosB', 'share').mean():.2f} (true {cells[ds, CONFIRM_GRAPHS[0], li]['true_share']:.2f})")
    print("\n## Search: best against default validation accuracy (%), and the chosen settings")
    for ds, split, arm in STUDIES:
        s = read(f"study_{ds}_s{split}_{arm}.json")
        cfg = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in s["best"].items())
        print(f"{ds:9s} split {split} {arm:5s} {100 * s['default_val']:.2f} -> {100 * s['best_val']:.2f} ({len(s['trials'])} trials, {s['seconds']:.0f}s)  {cfg}")
    print("hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    import optuna
    check = be.check
    print("optuna", optuna.__version__, "defaults", DEFAULTS)
    rng = np.random.default_rng(0)
    v = rng.random(300)
    fit = rising(v, np.arange(300))
    check("rising fit never falls, keeps the mean, and leaves sorted input alone", (np.diff(fit) >= -1e-12).all()
          and abs(fit.mean() - v.mean()) < 1e-9 and np.allclose(rising(np.sort(v), np.arange(300)), np.sort(v)))
    real = rng.random(20_000) < 0.6
    s = np.where(real, rng.normal(.55, .15, 20_000), rng.normal(.2, .1, 20_000)).clip(-1, 1)
    p, share = anchored_posterior(s, rng.normal(.2, .1, 50_000).clip(-1, 1), 1)
    bins = [(p > lo) & (p <= lo + .25) for lo in (0, .25, .5, .75)]
    gap = max(abs(p[b].mean() - real[b].mean()) for b in bins if b.sum() > 200)
    check("anchored model recovers a known share and is calibrated", abs(share - .6) < .03 and gap < .08, f"share {share:.3f}, largest gap {gap:.3f}")
    check("weight rises with the score", (np.diff(p[np.argsort(s, kind='stable')]) >= -1e-12).all())
    ds, g, li = "cora", TUNE_GRAPHS[0], 4
    cell, full = load_cell(ds, g, li, True), load_cell(ds, g, li, False)
    check("tuning data has no test labels", bool((cell["y"][cell["te"]] == -1).all()) and bool((full["y"][full["te"]] >= 0).all())
          and not bool((cell["te"] & (cell["tr"] | cell["va"])).any()) and torch.equal(cell["y"][~cell["te"]], full["y"][~full["te"]]))
    for arm in ("cos", "cosB", "wide"):
        b = base_score(ds, g, li, True, arm)[0]
        check(f"{arm} score is finite and in [0, 1]", bool(torch.isfinite(b).all()) and b.min() >= 0 and b.max() <= 1,
              f"real {b[~cell['injected']].mean():.2f} fake {b[cell['injected']].mean():.2f}")
    print("cosB share on cora, top noise:", round(base_score(ds, g, li, True, "cosB")[1], 3), "true 0.514")
    wide = ws.structural_scores(cell["ei"], cell["n"])["wide"]
    order = torch.argsort(wide)
    check("wide score keeps its order and zeros", bool((base_score(ds, g, li, True, "wide")[0][order].diff() >= 0).all())
          and torch.equal(base_score(ds, g, li, True, "wide")[0] == 0, wide == 0))
    plain = fit_arm(ds, g, li, True, "plain", DEFAULTS)[1]
    floor1 = fit_arm(ds, g, li, True, "cosB", {**DEFAULTS, "floor": 1.0, "power": 1.0, "norm": "degree"})[1]
    old = vw.fit_plain(lambda: be.arm_models.SAGE(cell["x"].size(1), vw.BASE_HID, cell["n_cls"]), cell["x"], cell["ei"],
                       full["y"], cell["tr"], cell["va"], cell["seed"])[1]
    check("floor 1 is plain SAGE, and the default settings reproduce the earlier recipe", plain == floor1 and abs(plain - old) < 1e-6, f"{plain:.4f} {floor1:.4f} {old:.4f}")
    check("tuning and confirmation use different fake edges, and no earlier ones", not set(TUNE_GRAPHS) & set(CONFIRM_GRAPHS)
          and min(TUNE_GRAPHS) > max(ws.GRAPHS) and all(sum(g % 3 == s for g in TUNE_GRAPHS) == 2 for s in SPLITS))
    r = {"mean": 1.0, "hi": 2.0}
    check("verdict rules", verdict(r, .01, True) == "SMALL ADVANTAGE" and verdict({**r, "mean": 2.5}, .01, True) == "SUPPORTED"
          and verdict(r, .01, False) == "INCONCLUSIVE" and verdict({"mean": -.5, "hi": .5}, .01, True) == "AGAINST")
    print("SELFCHECK PASSED", own_hash(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--study", type=int, choices=range(len(STUDIES)), metavar=f"0..{len(STUDIES) - 1}")
    ap.add_argument("--confirm", type=int, choices=range(len(CONFIRM)), metavar=f"0..{len(CONFIRM) - 1}")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        return selfcheck()
    if args.study is not None:
        return run_study(args.study, args.threads)
    if args.confirm is not None:
        return run_confirm(args.confirm)
    if args.analyze:
        return analyze()
    raise SystemExit("give --selfcheck, --study N, --confirm N or --analyze")


if __name__ == "__main__":
    main()
