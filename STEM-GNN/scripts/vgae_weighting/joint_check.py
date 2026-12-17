"""Amendment 14: does the wider structural score add anything to the text cosine for telling real from fake edges?
No GNN is trained. Text reference study: no structure-only claim may rest on it.

Candidate models, fitted without knowing which edges are fake:
  text   the current model (tune_weights.anchored_posterior on the cosine)
  joint  the same two-group mixture on two clues assumed independent within each group: the cosine, and the bin of the
         wider path score (bin 0 = score exactly 0, then quantile bins of the positive scores). Fake densities of both
         clues are fixed from random unconnected pairs; real ones are inferred (Normal, and Dirichlet(1, ..., 1) bins).
  struct the bins alone (descriptive)
Ceilings, which DO see the injected-edge flags and are not usable models: cross-fitted logistic regression on the
cosine alone (textL) and on the cosine plus bins (jointL). They bound what the second clue could add.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/joint_check.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/joint_check.py --task 0     # 0..29 = dataset x graph, all noise levels
  python STEM-GNN/scripts/vgae_weighting/joint_check.py --analyze
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("tune_weights", os.path.join(HERE, "tune_weights.py"))
tw = importlib.util.module_from_spec(_spec)
sys.modules["tune_weights"] = tw
_spec.loader.exec_module(tw)
ps, be, an = tw.ps, tw.be, tw.an

OUT = os.path.join(tw.fu.OUT, "joint_check")
GRAPHS = range(40, 50)  # fake edges not used by any earlier study
TASKS = list(itertools.product(be.DATASETS, GRAPHS))
MODELS = ("text", "joint", "struct", "textL", "jointL")
N_POSITIVE_BINS = 7
N_BINS = N_POSITIVE_BINS + 1
CLIP = 1e-3  # probabilities are kept this far from 0 and 1 before scoring
FOLDS, RIDGE = 5, 1e-3
MIN_AUC_GAIN, MAX_ECE_RISE = 1.0, 1.0  # points


def own_hash():
    files = ("joint_check.py", "tune_weights.py", "wide_sage.py", "path_scores.py", "bayes_edges.py")
    return hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in files)).hexdigest()[:16]


# ------------------------------------------------------------------ models
def bin_scores(wide, null_wide):
    """Bins for observed edges and random pairs. Cut points are quantiles of the positive observed scores."""
    cuts = np.quantile(wide[wide > 0], np.linspace(0, 1, N_POSITIVE_BINS + 1)[1:-1])
    place = lambda a: np.where(a > 0, 1 + np.searchsorted(cuts, a, side="right"), 0)
    return place(wide), place(null_wide)


def mixture_posterior(bins, null_bins, seed, scores=None, null_scores=None):
    """Mean P(real) per edge and mean real share, from the bins and, if given, the cosines."""
    rng = np.random.default_rng(seed)
    fake = (np.bincount(null_bins, minlength=N_BINS) + 1) / (len(null_bins) + N_BINS)
    f0 = fake[bins]
    if scores is not None:
        s, grid = np.asarray(scores, dtype=np.float64), np.linspace(-1, 1, 2001)
        f0 = f0 * (np.interp(s, grid, gaussian_kde(rng.choice(null_scores, 10_000))(grid)) + 1e-12)
        m1, v1 = np.quantile(s, 0.75), s.var() + 1e-6
    pi, real_bins = 0.5, (np.bincount(bins, minlength=N_BINS) + 1) / (len(bins) + N_BINS)
    total, shares = np.zeros(len(bins)), []
    for it in range(tw.B_ITER):
        f1 = real_bins[bins]
        if scores is not None:
            f1 = f1 * np.exp(be.log_normal(s, m1, v1))
        p = pi * f1 / (pi * f1 + (1 - pi) * f0)
        r = rng.random(len(bins)) < p
        pi = np.clip(rng.beta(1 + r.sum(), 1 + (~r).sum()), 1e-9, 1 - 1e-9)
        real_bins = rng.dirichlet(1 + np.bincount(bins[r], minlength=N_BINS))
        if scores is not None and r.any():
            m1 = be.draw_mean(rng, s[r], v1)
            v1 = be.draw_var(rng, s[r], m1)
        if it >= tw.B_BURN:
            total += p
            shares.append(pi)
    return total / (tw.B_ITER - tw.B_BURN), float(np.mean(shares))


def logistic_ceiling(features, real, seed):
    """Out-of-fold P(real) from ridge logistic regression that sees the injected-edge flags. Reference only."""
    x = np.column_stack([np.ones(len(real)), features])
    fold = np.random.default_rng(seed).integers(0, FOLDS, len(real))
    out = np.empty(len(real))
    for k in range(FOLDS):
        xt, yt, beta = x[fold != k], real[fold != k].astype(float), np.zeros(x.shape[1])
        for _ in range(30):  # Newton steps
            q = 1 / (1 + np.exp(-np.clip(xt @ beta, -30, 30)))
            hess = (xt * (q * (1 - q))[:, None]).T @ xt + RIDGE * np.eye(len(beta))
            step = np.linalg.solve(hess, xt.T @ (yt - q) - RIDGE * beta)
            beta = beta + step
            if np.abs(step).max() < 1e-8:
                break
        out[fold == k] = 1 / (1 + np.exp(-np.clip(x[fold == k] @ beta, -30, 30)))
    return out


# ------------------------------------------------------------------ scoring
def calibration_error(p, real):
    which = np.minimum((p * 10).astype(int), 9)
    return sum(abs(p[which == b].mean() - real[which == b].mean()) * (which == b).mean() for b in range(10) if (which == b).any())


def metrics(p, real):
    q = np.clip(p, CLIP, 1 - CLIP)
    out = {"logloss": float(-np.where(real, np.log(q), np.log(1 - q)).mean()), "brier": float(((p - real) ** 2).mean()),
           "ece": float(calibration_error(p, real)), "p_real": float(p[real].mean())}
    if not real.all():
        out.update(auc=float(ps.auc(p[real], p[~real])), p_fake=float(p[~real].mean()),
                   kept=float(ps.recall_at_5pct(p[real], p[~real])))
    return out


def edge_clues(ds, graph, li):
    """Both clues for observed edges and for random unconnected pairs, plus the flags used only for scoring."""
    c = tw.load_cell(ds, graph, li, False)
    mask, _ = be.undirected_view(c["ei"], c["n"])
    adj = ps.adjacency(c["ei"], c["n"])
    pairs = ps.random_pairs(adj, tw.N_PAIRS, 40_000_000 + 10 * graph + li)
    cosine = lambda u, v: be.text_score(c["x"], torch.from_numpy(np.stack([u, v]))).numpy()
    observed = c["ei"][:, mask].numpy()
    bins, null_bins = bin_scores(ps.pair_scores(adj, *observed)["wide"], ps.pair_scores(adj, *pairs)["wide"])
    return {"cos": cosine(*observed), "null_cos": cosine(*pairs), "bins": bins, "null_bins": null_bins,
            "real": ~c["injected"][mask].numpy(), "level": c["level"]}


def fit_models(e, seed):
    """Every model on one set of clues: {name: (P(real), inferred share or None)}."""
    fits = {"text": tw.anchored_posterior(e["cos"], e["null_cos"], seed),
            "joint": mixture_posterior(e["bins"], e["null_bins"], seed + 1, e["cos"], e["null_cos"]),
            "struct": mixture_posterior(e["bins"], e["null_bins"], seed + 2)}
    if not e["real"].all():
        text = np.column_stack([e["cos"], e["cos"] ** 2])
        both = np.column_stack([text, np.eye(N_BINS)[e["bins"]][:, 1:]])
        fits["textL"] = logistic_ceiling(text, e["real"], seed + 3), None
        fits["jointL"] = logistic_ceiling(both, e["real"], seed + 3), None
    return fits


def run_task(index):
    ds, graph = TASKS[index]
    t0, levels = time.time(), []
    for li in range(be.N_LEVELS):
        e = edge_clues(ds, graph, li)
        real, rows = e["real"], {}
        for name, (p, share) in fit_models(e, 41_000_000 + 100 * graph + 10 * li).items():
            if not (np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1):
                raise ValueError(f"{name}: bad probabilities")
            rows[name] = {**metrics(p, real), "share": share}
        rank = lambda a: np.argsort(np.argsort(a, kind="stable"), kind="stable")
        inside = {k: float(np.corrcoef(rank(e["cos"][m]), e["bins"][m])[0, 1]) for k, m in (("real", real), ("fake", ~real)) if m.any()}
        levels.append({"level": e["level"], "true_share": float(real.mean()), "models": rows, "clue_corr": inside})
        print(f"{ds} g{graph} L{li} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{ds}_g{graph}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "levels": levels, "seconds": round(time.time() - t0, 1)}, f, indent=1)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ analysis
def dataset_passes(loss, p_holm, auc, ece):
    return loss["mean"] < 0 and p_holm < be.ALPHA and auc["mean"] >= MIN_AUC_GAIN and ece["mean"] <= MAX_ECE_RISE


def analyze():
    cells = {}
    for ds, g in TASKS:
        with open(os.path.join(OUT, f"{ds}_g{g}.json")) as f:
            blob = json.load(f)
        if blob["hash"] != own_hash():
            raise SystemExit(f"{ds} g{g}: result comes from other code")
        cells[ds, g] = blob["levels"]
    col = lambda ds, li, m, k: np.array([cells[ds, g][li]["models"][m][k] for g in GRAPHS], dtype=float)
    diff = lambda ds, li, a, b, k: an.paired(col(ds, li, a, k) - col(ds, li, b, k))
    top = {ds: {k: diff(ds, be.TOP, "joint", "text", k) for k in ("logloss", "auc", "ece", "brier", "kept")} for ds in be.DATASETS}
    ph = an.holm({ds: top[ds]["logloss"]["p"] for ds in be.DATASETS})
    print("## Amendment 14: joint (text + structure) minus text only, top noise level. All values x100; log loss in nats")
    passed = []
    for ds in be.DATASETS:
        t = top[ds]
        passed.append(dataset_passes(t["logloss"], ph[ds], t["auc"], t["ece"]))
        print(f"{ds:9s} log loss {an.fmt(t['logloss'])} holm={ph[ds]:.4f} -> {'PASS' if passed[-1] else 'FAIL'}")
        for k in ("auc", "ece", "brier", "kept"):
            print(f"{'':9s} {k:8s} {an.fmt(t[k])}")
    print(f"DECISION: {'GO' if sum(passed) >= 2 else 'STOP'} ({sum(passed)} of 3 datasets pass)")
    print("\n## Descriptive: mean by noise level (AUC; log loss; calibration error; share of real edges kept at 5% fakes)")
    for ds in be.DATASETS:
        for li in range(be.N_LEVELS):
            c = cells[ds, GRAPHS[0]][li]
            names = [m for m in MODELS if m in c["models"]]
            print(f"{ds} +{c['level']} (true share {c['true_share']:.2f})")
            for m in names:
                v = {k: col(ds, li, m, k).mean() for k in c["models"][m] if c["models"][m][k] is not None}
                print(f"    {m:7s} " + "  ".join(f"{k} {v[k]:.3f}" for k in ("auc", "logloss", "ece", "kept", "p_real", "p_fake", "share") if k in v))
    print("\n## Descriptive: ceiling gain, jointL minus textL (x100)")
    for ds in be.DATASETS:
        for li in range(1, be.N_LEVELS):
            print(f"{ds:9s} L{li} auc {an.fmt(diff(ds, li, 'jointL', 'textL', 'auc'))} | log loss {an.fmt(diff(ds, li, 'jointL', 'textL', 'logloss'))}")
    print("\n## Descriptive: joint minus text by level (x100)")
    for ds in be.DATASETS:
        for li in range(1, be.N_LEVELS):
            print(f"{ds:9s} L{li} auc {an.fmt(diff(ds, li, 'joint', 'text', 'auc'))} | log loss {an.fmt(diff(ds, li, 'joint', 'text', 'logloss'))}")
    print("\n## Descriptive: rank correlation of the two clues inside each group, top noise level (the model assumes 0)")
    for ds in be.DATASETS:
        print(f"{ds:9s} " + "  ".join(f"{k} {np.mean([cells[ds, g][be.TOP]['clue_corr'][k] for g in GRAPHS]):+.2f}" for k in ("real", "fake")))
    print("hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def synthetic(rng, informative, n=20_000, share=0.6):
    real = rng.random(n) < share
    draw = lambda flag: np.where(flag, rng.normal(.5, .15, len(flag)), rng.normal(.2, .12, len(flag))).clip(-1, 1)
    low, high = np.full(N_BINS, .02), np.full(N_BINS, .02)
    low[0], high[-1] = 1 - .02 * (N_BINS - 1), 1 - .02 * (N_BINS - 1)
    bins = np.where(real & informative, rng.choice(N_BINS, n, p=.5 * low + .5 * high), rng.choice(N_BINS, n, p=low))
    null = np.zeros(50_000, dtype=bool)
    return {"cos": draw(real), "null_cos": draw(null), "bins": bins, "null_bins": rng.choice(N_BINS, len(null), p=low), "real": real}


def selfcheck():
    check, rng = be.check, np.random.default_rng(0)
    check("perfect and constant predictions score as expected", abs(metrics(np.array([1., 0.]), np.array([True, False]))["logloss"] + np.log(1 - CLIP)) < 1e-9
          and abs(metrics(np.full(4, .5), np.array([1, 1, 0, 0], bool))["logloss"] - np.log(2)) < 1e-9)
    b, nb = bin_scores(np.array([0., 1, 2, 3, 4, 5, 6, 7]), np.array([0., .5, 99]))
    check("bins: 0 stays apart and order is kept", b[0] == 0 and (np.diff(b) >= 0).all() and b.max() == N_BINS - 1 and list(nb) == [0, 1, N_BINS - 1])
    for informative in (True, False):
        e = synthetic(rng, informative)
        fits = fit_models(e, 5)
        m = {k: metrics(p, e["real"]) for k, (p, _) in fits.items()}
        gain = m["joint"]["logloss"] - m["text"]["logloss"]
        detail = "  ".join(f"{k} {v['logloss']:.3f}/{v['auc']:.3f}" for k, v in m.items())
        check(f"second clue informative={informative}: {'better' if informative else 'no change'}",
              (gain < -.05 if informative else abs(gain) < .01) and abs(fits["joint"][1] - .6) < .03 and m["joint"]["ece"] < .03, f"{detail}  share {fits['joint'][1]:.3f}")
        check("ceiling is at least as good as the matching model", m["jointL"]["logloss"] < m["joint"]["logloss"] + .01)
    e = edge_clues("cora", GRAPHS[0], be.TOP)
    check("real clues are finite, and the flags match the level", np.isfinite(e["cos"]).all() and (~e["real"]).sum() == e["level"] and len(e["cos"]) == len(e["bins"]))
    used = set(tw.TUNE_GRAPHS) | set(tw.CONFIRM_GRAPHS) | set(tw.ws.GRAPHS)
    check("fake edges are new", not used & set(GRAPHS))
    ok = {"mean": -1.0}
    check("pass rule", dataset_passes(ok, .01, {"mean": 2.}, {"mean": 0.}) and not dataset_passes(ok, .01, {"mean": .5}, {"mean": 0.})
          and not dataset_passes(ok, .2, {"mean": 2.}, {"mean": 0.}) and not dataset_passes({"mean": 1.}, .01, {"mean": 2.}, {"mean": 0.})
          and not dataset_passes(ok, .01, {"mean": 2.}, {"mean": 1.5}))
    print("SELFCHECK PASSED", own_hash(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--task", type=int, choices=range(len(TASKS)), metavar=f"0..{len(TASKS) - 1}")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if args.task is not None:
        return run_task(args.task)
    if args.analyze:
        return analyze()
    raise SystemExit("give --selfcheck, --task N or --analyze")


if __name__ == "__main__":
    main()
