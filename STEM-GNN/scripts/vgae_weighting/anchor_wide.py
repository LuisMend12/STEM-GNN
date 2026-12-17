"""Share recovery of the anchored hurdle model (bayes_anchor.py) on the wider path score (path_scores.py). Development code.

The sampler is unchanged; only the score differs. The wider score is at most 2, so it enters as t = s / (1 + s), which
keeps its order and its zeros. The fake component is fitted to random non-adjacent pairs of the observed graph.

Pass rule, fixed before the first run: with variant B on the wider score, the inferred real share, averaged over
DRAWS, is within TOLERANCE of the truth at all five noise levels on all three datasets, and every R-hat is below 1.05.
DRAWS are new: the wider score was chosen on draws 0-2. No GNN is trained. No text, injected-edge labels or noise
level enter a score or the model; injected-edge labels are used only to grade the result.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/anchor_wide.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/anchor_wide.py --task 0     # 0..44 = dataset x draw x level
  python STEM-GNN/scripts/vgae_weighting/anchor_wide.py --summary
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

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ps, ba = _load("path_scores"), _load("bayes_anchor")
be, fu, vw = ps.be, ps.fu, ps.vw

OUT = os.path.join(fu.OUT, "anchor_wide")
DRAWS = (3, 4, 5)
LEVELS = range(5)
TASKS = list(itertools.product(be.DATASETS, DRAWS, LEVELS))
N_PAIRS = 100_000
TOLERANCE, MAX_RHAT = 0.10, 1.05
SCORES = ("jaccard", "wide")
MODELS = ("jaccard_B", "wide_A", "wide_B")
N_BINS = 5


def own_hash():
    parts = [open(os.path.join(HERE, f), "rb").read() for f in ("anchor_wide.py", "path_scores.py", "bayes_anchor.py")]
    return hashlib.sha256(b"".join(parts)).hexdigest()[:16]


def scaled_scores(adj, u, v):
    """Both scores on [0, 1), each as if the edge u-v were absent, plus the dead-end flag."""
    s = ps.pair_scores(adj, u, v)
    return {"jaccard": s["jaccard"], "wide": s["wide"] / (1 + s["wide"])}, s["dead_end"]


def clean_zero_share(ds, score):
    x, ei = fu.load_data(ds)[:2]
    u, v = ei.numpy()[:, (ei[0] < ei[1]).numpy()]
    return float((scaled_scores(ps.adjacency(ei, x.size(0)), u, v)[0][score] == 0).mean())


def transferred_prior(ds, score):
    """Beta prior on the real zero share, centred on the other two clean datasets; never reads ds itself."""
    m = float(np.mean([clean_zero_share(other, score) for other in be.DATASETS if other != ds]))
    return ba.Q1_STRENGTH * m, ba.Q1_STRENGTH * (1 - m)


def noisy_graph(ds, graph, li):
    x, ei = fu.load_data(ds)[:2]
    level = fu.level_counts(ei)[li]
    noisy, injected = vw.inject(ei, x.size(0), level, 50_000 + 1000 * graph + level)
    mask = (noisy[0] < noisy[1]).numpy()
    return ps.adjacency(noisy, x.size(0)), noisy.numpy()[:, mask], injected.numpy()[mask]


def grade(s, w, d, fake):
    """Compare the model's output with the truth. Bins: positive-score edges split into equal groups by score."""
    real = ~fake
    order = np.argsort(s, kind="stable")
    order = order[s[order] > 0]
    bins = [(float(w[b].mean()), float(real[b].mean())) for b in np.array_split(order, N_BINS)]
    zero = s == 0
    return {**{k: float(x) for k, x in d.items()}, "true_q1": float(zero[real].mean()), "true_w_zero": float(real[zero].mean()),
            "w_real": float(w[real].mean()), "w_fake": float(w[fake].mean()) if fake.any() else None,
            "auc_weight": float(ps.auc(w[real], w[fake])) if fake.any() else None,
            "auc_score": float(ps.auc(s[real], s[fake])) if fake.any() else None, "bins": bins}


def run_task(index):
    ds, graph, li = TASKS[index]
    t0 = time.time()
    adj, (u, v), fake = noisy_graph(ds, graph, li)
    scores, dead = scaled_scores(adj, u, v)
    pair_scores, pair_dead = scaled_scores(adj, *ps.random_pairs(adj, N_PAIRS, 900_000 + 10 * graph + li))
    out = {"hash": own_hash(), "dataset": ds, "graph": graph, "level": li, "true_pi": float(1 - fake.mean()), "nulls": {}, "models": {},
           "dead_real": float(dead[~fake].mean()), "dead_fake": float(dead[fake].mean()) if fake.any() else None,
           "dead_pairs": float(pair_dead.mean())}
    for score in SCORES:
        null = ba.fit_null(pair_scores[score])
        out["nulls"][score] = {**null, "q0_fake": float((scores[score][fake] == 0).mean()) if fake.any() else None}
        priors = {"A": ((be.PI_A, be.PI_B), (1.0, 1.0)), "B": ((1.0, 1.0), transferred_prior(ds, score))}
        for variant, (pi_prior, q1_prior) in priors.items():
            name = f"{score}_{variant}"
            if name in MODELS:
                w, d = ba.posterior(scores[score], null, pi_prior, q1_prior, 910_000 + 10 * graph + li)
                out["models"][name] = {**grade(scores[score], w, d, fake), "q1_prior_mean": q1_prior[0] / sum(q1_prior)}
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{ds}_g{graph}_l{li}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"done {ds} g{graph} l{li} {out['seconds']}s", flush=True)


def load_cells():
    cells = {}
    for ds, graph, li in TASKS:
        with open(os.path.join(OUT, f"{ds}_g{graph}_l{li}.json")) as f:
            cells[ds, graph, li] = json.load(f)
    hashes = {c["hash"] for c in cells.values()}
    if hashes != {own_hash()}:
        raise SystemExit(f"results come from other code: {hashes}")
    return cells


def summary():
    cells = load_cells()
    passed = {m: True for m in MODELS}
    mean = lambda values: "  --" if values[0] is None else f"{np.mean(values):.2f}"
    for ds in be.DATASETS:
        print(f"\n## {ds}: mean over draws {DRAWS}")
        for li in LEVELS:
            group = [cells[ds, g, li] for g in DRAWS]
            truth = group[0]["true_pi"]
            print(f"L{li} true share {truth:.2f} | dead ends: real {mean([c['dead_real'] for c in group])}"
                  f" fake {mean([c['dead_fake'] for c in group])} pairs {mean([c['dead_pairs'] for c in group])}"
                  f" | wide null q0 {mean([c['nulls']['wide']['q0'] for c in group])} (injected {mean([c['nulls']['wide']['q0_fake'] for c in group])})")
            for m in MODELS:
                r = [c["models"][m] for c in group]
                share, rhat = np.mean([a["pi"] for a in r]), max(a["rhat"] for a in r)
                ok = abs(share - truth) <= TOLERANCE and rhat < MAX_RHAT
                passed[m] &= bool(ok)
                col = lambda k: mean([a[k] for a in r])
                print(f"   {m:9s} share {share:.2f} (draws {min(a['pi'] for a in r):.2f}-{max(a['pi'] for a in r):.2f}; width {np.mean([a['pi_hi'] - a['pi_lo'] for a in r]):.2f})"
                      f" {'ok  ' if ok else 'MISS'} q1 {col('q1')}/{col('true_q1')} (prior {col('q1_prior_mean')}) w0 {col('w_zero')}/{col('true_w_zero')}"
                      f" w real {col('w_real')} fake {col('w_fake')} AUC w {col('auc_weight')} s {col('auc_score')} Rhat {rhat:.3f}")
                if m == "wide_B":
                    bins = np.mean([a["bins"] for a in r], 0)
                    print("             score fifths, weight/real share: " + "  ".join(f"{a:.2f}/{b:.2f}" for a, b in bins))
    print(f"\nPASS RULE (within {TOLERANCE} at every level, Rhat < {MAX_RHAT}):")
    for m in MODELS:
        print(f"   {m}: {'PASS' if passed[m] else 'FAIL'}{'  <- the rule applies to this one' if m == 'wide_B' else ''}")
    print("slowest task", max(c["seconds"] for c in cells.values()), "s; hash", own_hash())


def selfcheck():
    adj, (u, v), fake = noisy_graph("cora", DRAWS[0], 4)
    scores, _ = scaled_scores(adj, u, v)
    raw = ps.pair_scores(adj, u, v)["wide"]
    t = scores["wide"]
    be.check("wide score is at most 2 and its scaled form is in [0, 1)", raw.max() <= 2 and 0 <= t.min() and t.max() < 1, f"max raw {raw.max():.2f}")
    be.check("scaling keeps order and zeros", np.array_equal(np.argsort(raw, kind="stable"), np.argsort(t, kind="stable")) and np.array_equal(raw == 0, t == 0))
    pairs, _ = scaled_scores(adj, *ps.random_pairs(adj, N_PAIRS, 1))
    for k in SCORES:
        a, b = pairs[k], scores[k][fake]
        same_zero = abs((a == 0).mean() - (b == 0).mean()) < 0.03
        same_positive = abs(a[a > 0].mean() / b[b > 0].mean() - 1) < 0.15
        be.check(f"random pairs match injected edges in zero share and mean positive score ({k})", same_zero and same_positive,
                 f"zero share {(a == 0).mean():.3f} vs {(b == 0).mean():.3f}; mean positive {a[a > 0].mean():.4f} vs {b[b > 0].mean():.4f}")
    noisy = noisy_graph("cora", DRAWS[0], 4)
    be.check("same draw twice gives the same graph", (noisy[0] != adj).nnz == 0 and np.array_equal(noisy[2], fake))
    # end to end with a known answer: real scores resampled from true real edges, fakes from random pairs
    rng = np.random.default_rng(0)
    null = ba.fit_null(pairs["wide"])
    real_pool = t[~fake]
    s = np.concatenate([rng.choice(real_pool, 4200), rng.choice(pairs["wide"], 1800)])
    q1 = (real_pool == 0).mean()
    d = ba.posterior(s, null, (1.0, 1.0), (5000 * q1, 5000 * (1 - q1)), 3)[1]
    be.check("recovers a 0.70 share on resampled real scores when q1 is known", abs(d["pi"] - 0.7) < 0.07 and d["rhat"] < MAX_RHAT,
             f"pi {d['pi']:.3f} Rhat {d['rhat']:.3f}")
    print("SELFCHECK PASSED", own_hash(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--task", type=int, choices=range(len(TASKS)))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if args.task is not None:
        return run_task(args.task)
    if args.summary:
        return summary()
    raise SystemExit("give --selfcheck, --task N or --summary")


if __name__ == "__main__":
    main()
