"""Amendment 15 (family J): the joint text + structure Bayesian weight in GraphSAGE. Text reference study.

Arms: plain, cos, cosB (Amendment 13, with the settings already tuned there) and
  joint  P(real | cosine, bin of the wider path score) from joint_check.py, used as a weight exactly like cosB.
joint gets the same Optuna search as the others had: same tuning graphs, levels, trials, ranges and sampler.
One confirmation on 30 new graph indices with two kinds of fake edges:
  random  both ends uniform, as in every earlier study and in the tuning graphs
  degree  both ends drawn in proportion to their degree, so fake edges attach to hubs as real ones do (never tuned on)

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/joint_sage.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/joint_sage.py --study 0     # 0..8 = dataset x split (joint arm only)
  python STEM-GNN/scripts/vgae_weighting/joint_sage.py --confirm 0   # 0..629 = dataset x graph x condition
  python STEM-GNN/scripts/vgae_weighting/joint_sage.py --analyze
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

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("joint_check", os.path.join(HERE, "joint_check.py"))
jc = importlib.util.module_from_spec(_spec)
sys.modules["joint_check"] = jc
_spec.loader.exec_module(jc)
tw, ps, be, an = jc.tw, jc.ps, jc.be, jc.an
fu, fx = tw.fu, tw.fx

OUT = os.path.join(fu.OUT, "joint_sage")
ARMS = ("plain", "cos", "cosB", "joint")
OLD_ARMS = ARMS[:3]
KINDS = ("random", "degree")
CONDITIONS = tuple(("random", li) for li in range(be.N_LEVELS)) + (("degree", 2), ("degree", be.TOP))
GRAPHS = range(50, 80)  # graph index mod 3 = split: 10 graphs per split
STUDIES = list(itertools.product(be.DATASETS, tw.SPLITS))
CONFIRM = list(itertools.product(be.DATASETS, GRAPHS, CONDITIONS))
TESTS = (("J1", "joint", "cosB"), ("J2", "joint", "cos"), ("J3", "joint", "plain"))
DEGREE_SEED = 30_000_000  # apart from every uniform fake-edge seed


def own_hash():
    files = ("joint_sage.py", "joint_check.py", "tune_weights.py", "wide_sage.py", "path_scores.py", "bayes_edges.py")
    return hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in files)).hexdigest()[:16]


# ------------------------------------------------------------------ data
def inject_by_degree(ei, n, count, seed):
    """Like run.inject, but both ends are drawn in proportion to their degree in the original graph."""
    rng = np.random.default_rng(seed)
    deg = np.bincount(ei[0].numpy(), minlength=n).astype(float)
    taken = set((ei[0] * n + ei[1]).tolist())
    new = []
    while len(new) < count:
        for a, b in rng.choice(n, size=(count, 2), p=deg / deg.sum()).tolist():
            lo, hi = min(a, b), max(a, b)
            if lo != hi and lo * n + hi not in taken and len(new) < count:
                taken.add(lo * n + hi)
                new.append((lo, hi))
    added = torch.tensor(sorted(new), dtype=torch.long).t()
    flags = torch.cat([torch.zeros(ei.size(1), dtype=torch.bool), torch.ones(2 * count, dtype=torch.bool)])
    return torch.cat([ei, added, added.flip(0)], 1), flags


@functools.lru_cache(maxsize=8)
def load_cell(ds, graph, kind, li, blank_test):
    """The Amendment 13 cell; for kind 'degree' only the fake edges are swapped."""
    cell = tw.load_cell(ds, graph, li, blank_test)
    if kind == "random":
        return cell
    noisy, injected = inject_by_degree(cell["ei"][:, ~cell["injected"]], cell["n"], cell["level"], DEGREE_SEED + 100_000 * graph + cell["level"])
    return {**cell, "ei": noisy, "injected": injected}


@functools.lru_cache(maxsize=32)
def base_score(ds, graph, kind, li, blank_test, arm):
    """Score per directed edge on [0, 1] and the inferred real share. Never reads labels or injected flags."""
    cell = load_cell(ds, graph, kind, li, blank_test)
    x, ei, n = cell["x"], cell["ei"], cell["n"]
    if arm == "cos":
        return be.text_score(x, ei).clamp(0, 1), None
    mask, back = be.undirected_view(ei, n)
    adj = ps.adjacency(ei, n)
    u, v = ps.random_pairs(adj, tw.N_PAIRS, 30_000_000 + 10 * graph + li)  # seeds of Amendment 13
    s, null = be.text_score(x, ei)[mask].numpy(), be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy()
    seed = 31_000_000 + 10 * graph + li
    if arm == "cosB":
        p, share = tw.anchored_posterior(s, null, seed)
    elif arm == "joint":
        bins, null_bins = jc.bin_scores(ps.pair_scores(adj, *ei[:, mask].numpy())["wide"], ps.pair_scores(adj, u, v)["wide"])
        p, share = jc.mixture_posterior(bins, null_bins, seed, s, null)
    else:
        raise ValueError(arm)
    return torch.from_numpy(p).float()[back], share


def fit_arm(ds, graph, kind, li, blank_test, arm, cfg):
    cell = load_cell(ds, graph, kind, li, blank_test)
    if arm == "plain":
        return tw.train(cell, torch.ones(cell["ei"].size(1)), cfg, False)
    w = tw.edge_weight(base_score(ds, graph, kind, li, blank_test, arm)[0], cfg["floor"], cfg["power"])
    return tw.train(cell, w, cfg, cfg["norm"] == "node")


# ------------------------------------------------------------------ search (joint arm, recipe of Amendment 13)
def validation_score(args):
    return fit_arm(*args)[1]


def run_study(index, threads):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ds, split = STUDIES[index]
    t0 = time.time()
    cells = [(g, li) for g in tw.TUNE_GRAPHS if g % 3 == split for li in tw.TUNE_LEVELS]
    pools = [ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"), initializer=torch.set_num_threads, initargs=(threads,)) for _ in cells]

    def objective(trial):
        cfg = tw.suggest(trial, "joint")
        jobs = [pool.submit(validation_score, (ds, g, "random", li, True, "joint", cfg)) for pool, (g, li) in zip(pools, cells)]
        return float(np.mean([j.result() for j in jobs]))

    sampler = optuna.samplers.TPESampler(seed=1000 + len(tw.STUDIES) + index, n_startup_trials=15, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({**tw.DEFAULTS, **tw.WEIGHT_DEFAULTS})
    study.optimize(objective, n_trials=tw.N_TRIALS)
    for pool in pools:
        pool.shutdown()
    save(f"study_{ds}_s{split}.json", {"best": study.best_params, "best_val": study.best_value, "default_val": study.trials[0].value,
                                       "trials": [{"params": t.params, "val": t.value} for t in study.trials]}, t0)


def save(name, blob, t0):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    seconds = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": seconds, **blob}, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"done {name} {seconds}s", flush=True)


def read(name):
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


def best_settings(ds, split):
    old = {arm: tw.read(f"study_{ds}_s{split}_{arm}.json")["best"] for arm in OLD_ARMS}
    return {**old, "joint": read(f"study_{ds}_s{split}.json")["best"]}


# ------------------------------------------------------------------ confirmation
def run_confirm(index):
    ds, graph, (kind, li) = CONFIRM[index]
    t0 = time.time()
    cell, best = load_cell(ds, graph, kind, li, False), best_settings(ds, graph % 3)
    real, rows = ~cell["injected"], {}
    fits = {arm: fit_arm(ds, graph, kind, li, False, arm, best[arm]) for arm in ARMS}
    fits["oracle"] = tw.train(cell, real.float(), best["plain"], False)
    for arm, (model, val) in fits.items():
        with torch.no_grad():
            rows[arm] = {"val": val, "acc": fx.acc(model(cell["x"], cell["ei"]), cell["y"], cell["te"])}
    for arm in ARMS[1:]:
        b, share = base_score(ds, graph, kind, li, False, arm)
        w = tw.edge_weight(b, best[arm]["floor"], best[arm]["power"])
        rows[arm].update(w_real=w[real].mean().item(), w_fake=w[~real].mean().item() if cell["level"] else None, share=share,
                         auc=float(ps.auc(b[real].numpy(), b[~real].numpy())) if cell["level"] else None)
    save(f"confirm_{ds}_g{graph}_{kind}_l{li}.json", {"level": cell["level"], "true_share": real.float().mean().item(), "rows": rows}, t0)


def has_advantage(verdict):
    return verdict in ("SUPPORTED", "SMALL ADVANTAGE")


def decision(verdicts):
    """verdicts[test, kind] = one verdict per dataset. Pre-registered in Amendment 15."""
    wins = lambda test, kind: sum(has_advantage(v) for v in verdicts[test, kind])
    if wins("J2", "random") < 2:
        return "DROP: no advantage over raw cosine on at least 2 datasets with random fakes"
    if wins("J2", "degree") < 2:
        return "KEEP FOR RANDOM FAKES ONLY: the advantage over raw cosine does not carry over to degree-matched fakes"
    return "KEEP: advantage over raw cosine on at least 2 datasets with both kinds of fakes"


def analyze():
    cells = {(ds, g, k, li): read(f"confirm_{ds}_g{g}_{k}_l{li}.json") for ds, g, (k, li) in CONFIRM}
    col = lambda ds, k, li, arm, key="acc": np.array([cells[ds, g, k, li]["rows"][arm][key] for g in GRAPHS], dtype=float)
    diff = lambda ds, a, b, k, li: an.paired(col(ds, k, li, a) - col(ds, k, li, b))
    tests = {(t, k, ds): diff(ds, a, b, k, be.TOP) for k in KINDS for t, a, b in TESTS for ds in be.DATASETS}
    ph, names = an.holm({key: r["p"] for key, r in tests.items()}), {t: (a, b) for t, a, b in TESTS}
    print(f"## Family J (Amendment 15): {len(tests)} tests, one Holm adjustment; test accuracy at the top noise level (points), {len(GRAPHS)} graphs")
    verdicts = {}
    for (t, k, ds), r in tests.items():
        a, b = names[t]
        g = diff(ds, a, b, "random", 0)
        v = tw.verdict(r, ph[t, k, ds], be.guardrail(g))
        verdicts.setdefault((t, k), []).append(v)
        print(f"{t} {k:6s} {ds:9s} {a + ' - ' + b:13s} {an.fmt(r)} holm={ph[t, k, ds]:.4f} -> {v}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print("DECISION:", decision(verdicts))
    print("\n## Descriptive: mean test accuracy (%)")
    for ds in be.DATASETS:
        for k, li in CONDITIONS:
            print(f"{ds:9s} {k:6s} +{cells[ds, GRAPHS[0], k, li]['level']:<6d} " + "  ".join(f"{a} {100 * col(ds, k, li, a).mean():.2f}" for a in ARMS + ("oracle",)))
    print("\n## Descriptive: difference by condition (points, unadjusted)")
    for a, b in [t[1:] for t in TESTS] + [("cosB", "cos"), ("cosB", "plain"), ("cos", "plain"), ("oracle", "joint")]:
        for ds in be.DATASETS:
            for k, li in CONDITIONS:
                print(f"{a + ' - ' + b:14s} {ds:9s} {k:6s} L{li} {an.fmt(diff(ds, a, b, k, li))}")
    print("\n## Descriptive: planned differences by split at the top level (10 graphs each)")
    for (t, k, ds), _ in tests.items():
        d = 100 * (col(ds, k, be.TOP, names[t][0]) - col(ds, k, be.TOP, names[t][1]))
        print(f"{t} {k:6s} {ds:9s} " + " / ".join(f"{d[[i for i, g in enumerate(GRAPHS) if g % 3 == s]].mean():+.2f}" for s in tw.SPLITS))
    print("\n## Descriptive: AUC real vs fake; tuned weight real/fake; inferred real share")
    for ds in be.DATASETS:
        for k, li in CONDITIONS[1:]:
            parts = [f"{a} {col(ds, k, li, a, 'auc').mean():.3f} {col(ds, k, li, a, 'w_real').mean():.2f}/{col(ds, k, li, a, 'w_fake').mean():.2f}" for a in ARMS[1:]]
            print(f"{ds:9s} {k:6s} L{li} " + "  ".join(parts) + f"  share cosB {col(ds, k, li, 'cosB', 'share').mean():.2f} joint {col(ds, k, li, 'joint', 'share').mean():.2f}"
                  f" (true {cells[ds, GRAPHS[0], k, li]['true_share']:.2f})")
    print("\n## Search: joint arm, default against best validation accuracy (%), and the chosen settings")
    for ds, split in STUDIES:
        s = read(f"study_{ds}_s{split}.json")
        cfg = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in s["best"].items())
        print(f"{ds:9s} split {split} {100 * s['default_val']:.2f} -> {100 * s['best_val']:.2f} ({len(s['trials'])} trials)  {cfg}")
    print("hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    import optuna
    check = be.check
    print("optuna", optuna.__version__)
    ds, g, li = "cora", 30, be.TOP
    for arm in ("cos", "cosB"):
        a, b = base_score(ds, g, "random", li, False, arm)[0], tw.base_score(ds, g, li, False, arm)[0]
        check(f"{arm} score equals Amendment 13's", torch.equal(a, b))
    saved = tw.read(f"confirm_{ds}_g{g}_l{li}.json")["rows"]["cosB"]
    cell, cfg = load_cell(ds, g, "random", li, False), tw.read(f"study_{ds}_s{g % 3}_cosB.json")["best"]
    w = tw.edge_weight(base_score(ds, g, "random", li, False, "cosB")[0], cfg["floor"], cfg["power"])
    check("the saved Amendment 13 weights are reproduced", abs(w[~cell["injected"]].mean().item() - saved["w_real"]) < 1e-6)
    d = load_cell(ds, g, "degree", li, False)
    ei, inj, n = d["ei"], d["injected"], d["n"]
    key = torch.minimum(ei[0], ei[1]) * n + torch.maximum(ei[0], ei[1])
    check("degree fakes: right number, no repeats, no loops, real edges kept", int(inj.sum()) == 2 * d["level"] and bool((key.unique(return_counts=True)[1] == 2).all())
          and not bool((ei[0] == ei[1]).any()) and torch.equal(ei[:, ~inj], cell["ei"][:, ~cell["injected"]]))
    deg = torch.bincount(ei[0][~inj], minlength=n).float()
    ends = {"real": deg[ei[0][~inj]].mean().item(), "degree fakes": deg[ei[0][inj]].mean().item(), "random fakes": deg[cell["ei"][0][cell["injected"]]].mean().item()}
    check("degree fakes attach to nodes like real edges do", abs(ends["degree fakes"] / ends["real"] - 1) < .15 and ends["random fakes"] < .7 * ends["real"],
          "  ".join(f"{k} {v:.1f}" for k, v in ends.items()))
    for kind in KINDS:
        c = load_cell(ds, g, kind, li, False)
        b, share = base_score(ds, g, kind, li, False, "joint")
        aucs = {a: ps.auc(*(base_score(ds, g, kind, li, False, a)[0][m].numpy() for m in (~c["injected"], c["injected"]))) for a in ARMS[1:]}
        check(f"joint weight is a valid score on {kind} fakes", bool(torch.isfinite(b).all()) and b.min() >= 0 and b.max() <= 1,
              f"share {share:.3f}  AUC " + " ".join(f"{k} {v:.3f}" for k, v in aucs.items()))
    tune = tw.TUNE_GRAPHS[0]
    blank = load_cell(ds, tune, "random", li, True)
    check("tuning data has no test labels", bool((blank["y"][blank["te"]] == -1).all()))
    plain = fit_arm(ds, tune, "random", li, True, "plain", tw.DEFAULTS)[1]
    floor1 = fit_arm(ds, tune, "random", li, True, "joint", {**tw.DEFAULTS, "floor": 1.0, "power": 1.0, "norm": "degree"})[1]
    check("floor 1 is plain SAGE", plain == floor1, f"{plain:.4f}")
    used = set(tw.TUNE_GRAPHS) | set(tw.CONFIRM_GRAPHS) | set(tw.ws.GRAPHS) | set(jc.GRAPHS)
    check("confirmation fakes are new, 10 graphs per split", not used & set(GRAPHS) and all(sum(q % 3 == s for q in GRAPHS) == 10 for s in tw.SPLITS))
    yes, no = ["SMALL ADVANTAGE", "SUPPORTED", "AGAINST"], ["SUPPORTED", "INCONCLUSIVE", "AGAINST"]
    check("decision rule", decision({("J2", "random"): yes, ("J2", "degree"): yes}).startswith("KEEP:")
          and decision({("J2", "random"): yes, ("J2", "degree"): no}).startswith("KEEP FOR") and decision({("J2", "random"): no, ("J2", "degree"): yes}).startswith("DROP"))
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
