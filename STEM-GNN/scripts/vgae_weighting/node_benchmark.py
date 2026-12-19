"""Diagnostic D2 (written 2026-12-19, before any run): do training-node and degree features rank Metattack's inserted
edges better than cosine alone? A supervised linear benchmark that decides whether a per-node Bayesian model is worth
building. Descriptive only; no GNN is trained.

On every Amendment 16 Metattack graph of Cora and Citeseer at 20% (15 per dataset), per undirected edge, using only
what a defender sees (the attacked graph, the training set and its labels; never the clean graph):
  cos      text cosine of the two endpoints
  train    number of endpoints in the training set (0, 1, 2)
  degree   log(1 + degree) of the lower- and higher-degree endpoint, on the attacked graph
  known    1 if both endpoints are training nodes with different labels (the defender knows this edge joins classes)
Feature sets: cos | cos+train | cos+degree | cos+train+degree | all (= cos+train+degree+known).
A logistic score is fitted with the true real/inserted labels on a random half of the edges and scored on the other
half, both ways (2 folds; metrics averaged over folds). Real defences never see these labels: this estimates what a
linear score on these features adds to cosine; it is not a bound on every model.
Primary measure: inserted edges kept at 95% real-edge recall (the cutoff that keeps 95% of held-out real edges),
relative reduction versus cosine alone on the same held-out edges. Also AUC (real vs inserted).
Readings, fixed before the run (per dataset, on the mean over its 15 graphs, for the "all" set):
  relative reduction >= 25%: NODE FEATURES HELP; <= 10%: NO REAL HELP; otherwise MIXED.
Reads node text cosines and training labels as a diagnostic (no edge weight is built).

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/node_benchmark.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/node_benchmark.py --run
  python STEM-GNN/scripts/vgae_weighting/node_benchmark.py --report
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ap = _load("attack_profile", "attack_profile.py")
ms = ap.ms
be, ps, fu = ms.be, ms.ps, ms.fu

OUT = os.path.join(fu.OUT, "node_benchmark")
GRAPHS = ap.GRAPHS
RECALL = 0.95
FOLD_SEED = 63_000_000
SETS = {"cos": ("cos",), "cos+train": ("cos", "train"), "cos+degree": ("cos", "deg_lo", "deg_hi"),
        "cos+train+degree": ("cos", "train", "deg_lo", "deg_hi"), "all": ("cos", "train", "deg_lo", "deg_hi", "known")}
HELP, NO_HELP = 0.25, 0.10


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ap.own_hash().encode()).hexdigest()[:16]


def kept_fake(score_real, score_fake, recall=RECALL):
    """Share of inserted edges at or above the cutoff that keeps at least `recall` of real edges (ties can keep more),
    and the real-edge recall actually achieved."""
    cut = np.quantile(score_real, 1 - recall, method="lower")
    return float((score_fake >= cut).mean()), float((score_real >= cut).mean())


def reduction(r, name):
    """Relative reduction of inserted edges kept versus cosine; undefined (nan) when cosine keeps none."""
    k, kc = r["sets"][name]["kept"], r["sets"][name]["kept_cos"]
    return 1 - k / kc if kc > 0 else float("nan")


def edge_features(ds, split, a, x, ei, y, trm):
    """Features per undirected edge of the attacked graph, and which edges are real (in the clean graph)."""
    n = x.size(0)
    ai = ms.ATTACKS.index((ds, split, a))
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ei, ms.PRIMARY)]
    graph = ms.apply_flips(ei, n, flips)
    mask, _ = be.undirected_view(graph, n)
    real = torch.isin(graph[0] * n + graph[1], ei[0] * n + ei[1])[mask].numpy()
    cos = be.text_score(x, graph)
    saved = ms.read(f"victim_{ds}_s{split}_a{a}_b{int(round(100 * ms.PRIMARY))}.json")["detection"]["cos"]["auc"]
    rebuilt = float(ps.auc(cos.clamp(0, 1)[mask].numpy()[real], cos.clamp(0, 1)[mask].numpy()[~real]))
    if abs(rebuilt - saved) > 1e-9:
        raise SystemExit(f"{ds} s{split} a{a}: rebuilt cos AUC {rebuilt} != saved {saved}")
    iu, iv = graph[0][mask].numpy(), graph[1][mask].numpy()
    deg = np.bincount(graph[0].numpy(), minlength=n)  # attacked graph: what the defender sees
    tr = trm[split].numpy()
    yy = y.numpy()
    both = tr[iu] & tr[iv]
    feats = {"cos": cos[mask].numpy().astype(np.float64), "train": (tr[iu].astype(int) + tr[iv].astype(int)).astype(np.float64),
             "deg_lo": np.log1p(np.minimum(deg[iu], deg[iv])).astype(np.float64),
             "deg_hi": np.log1p(np.maximum(deg[iu], deg[iv])).astype(np.float64),
             "known": (both & (yy[iu] != yy[iv])).astype(np.float64)}
    return feats, real, 100 * ai + int(round(100 * ms.PRIMARY))


def cross_fit(feats, real, names, seed):
    """Two-fold cross-fitted logistic score on the named features; per-fold metrics on the held-out half, averaged."""
    fold = np.random.default_rng(seed).permutation(len(real)) % 2
    X = np.stack([feats[k] for k in names], 1)
    out = {"auc": [], "kept": [], "recall": [], "auc_cos": [], "kept_cos": [], "recall_cos": []}
    for k in (0, 1):
        train, test = fold != k, fold == k
        keep = X[train].std(0) > 0  # a feature constant on the fitting half (e.g. no known pairs) is dropped
        score = ap.fit_logistic(X[train][:, keep], real[train])(X[test][:, keep])
        r, c = real[test], feats["cos"][test]
        out["auc"].append(float(ps.auc(score[r], score[~r])))
        kept, rec = kept_fake(score[r], score[~r])
        out["kept"].append(kept)
        out["recall"].append(rec)
        out["auc_cos"].append(float(ps.auc(c[r], c[~r])))
        kept, rec = kept_fake(c[r], c[~r])
        out["kept_cos"].append(kept)
        out["recall_cos"].append(rec)
    return {k: float(np.mean(v)) for k, v in out.items()}


def describe(feats, real):
    """Plain shares, no fitting: how often inserted vs real edges touch training nodes, and known cross-class pairs."""
    tr = feats["train"]
    return {"fake_touch_train": float((tr[~real] > 0).mean()), "real_touch_train": float((tr[real] > 0).mean()),
            "fake_known": float(feats["known"][~real].mean()), "real_known": float(feats["known"][real].mean()),
            "fake_known_share_of_fakes": float(feats["known"][~real].sum() / max((~real).sum(), 1))}


def run():
    t0 = time.time()
    rows, data = [], {}
    for ds, split, a in GRAPHS:
        if ds not in data:
            x, ei, y, trm, *_ = fu.load_data(ds)
            data[ds] = (x, ei, y, trm)
        feats, real, tag = edge_features(ds, split, a, *data[ds])
        row = {"ds": ds, "split": split, "a": a, **describe(feats, real),
               "sets": {name: cross_fit(feats, real, cols, FOLD_SEED + tag) for name, cols in SETS.items()}}
        rows.append(row)
        print(f"done {ds} s{split} a{a} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "benchmark.json"), "w") as f:
        json.dump({"hash": own_hash(), "rows": rows, "seconds": round(time.time() - t0, 1)}, f)


def reading(m):
    return "NODE FEATURES HELP" if m >= HELP else "NO REAL HELP" if m <= NO_HELP else "MIXED"


def report():
    with open(os.path.join(OUT, "benchmark.json")) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit("benchmark.json comes from other code")
    print(f"# Diagnostic D2: training-node and degree features vs cosine, Metattack 20%, 15 graphs per dataset "
          f"(mean [min, max]); cross-fitted supervised linear benchmark. hash {own_hash()}")
    for ds in ap.META_DS:
        rows = [r for r in blob["rows"] if r["ds"] == ds]
        mmm = lambda v: f"{np.nanmean(v):.3f} [{np.nanmin(v):.3f}, {np.nanmax(v):.3f}]" if not np.all(np.isnan(v)) else "undefined"
        col = lambda k: [r[k] for r in rows]
        print(f"\n## {ds}")
        print(f"inserted edges touching a training node {mmm(col('fake_touch_train'))} vs real edges {mmm(col('real_touch_train'))}")
        print(f"edges joining two training nodes of different classes: {mmm(col('fake_known_share_of_fakes'))} of inserted edges, "
              f"{mmm(col('real_known'))} of real edges")
        print(f"{'set':18s} {'AUC':24s} {'inserted kept (>=95% real recall)':34s} {'real recall achieved':24s} relative reduction vs cosine")
        for name in SETS:
            auc = [r["sets"][name]["auc"] for r in rows]
            kept = [r["sets"][name]["kept"] for r in rows]
            rec = [r["sets"][name]["recall"] for r in rows]
            red = np.array([reduction(r, name) for r in rows])
            print(f"{name:18s} {mmm(auc):24s} {mmm(kept):34s} {mmm(rec):24s} {mmm(red)}")
        red_all = np.array([reduction(r, "all") for r in rows])
        cos_kept = [r["sets"]["all"]["kept_cos"] for r in rows]
        cos_rec = [r["sets"]["all"]["recall_cos"] for r in rows]
        print(f"cosine alone on the same held-out edges: inserted kept {mmm(cos_kept)}, real recall achieved {mmm(cos_rec)}")
        n_undef = int(np.isnan(red_all).sum())
        if n_undef == len(rows):
            print("Reading (all features): UNDEFINED (cosine keeps no inserted edges on any graph)")
        else:
            print(f"Reading (all features, relative reduction {np.nanmean(red_all):.3f} over {len(rows) - n_undef} graphs; "
                  f"{n_undef} undefined because cosine keeps no inserted edges): {reading(np.nanmean(red_all))}")


def selfcheck():
    rng = np.random.default_rng(0)
    m = 4000
    real = rng.random(m) < 0.8
    feats = {"cos": np.where(real, rng.normal(0.5, 0.15, m), rng.normal(0.15, 0.15, m)),
             "train": rng.integers(0, 3, m).astype(float), "deg_lo": rng.normal(1, 0.3, m), "deg_hi": rng.normal(2, 0.3, m),
             "known": np.zeros(m)}
    null = cross_fit(feats, real, SETS["all"], 1)
    red = 1 - null["kept"] / null["kept_cos"]
    ap.ms.check("node features with no signal give little reduction", abs(red) < 0.10, f"{red:+.3f}")
    feats["train"] = np.where(real, rng.choice([0, 0, 0, 1], m), rng.choice([1, 2], m)).astype(float)
    planted = cross_fit(feats, real, SETS["cos+train"], 1)
    red = 1 - planted["kept"] / planted["kept_cos"]
    ap.ms.check("a planted training-node signal gives a large reduction", red > 0.5, f"{red:+.3f}")
    ap.ms.check("cosine-only set reproduces cosine's own held-out metrics",
                abs(cross_fit(feats, real, SETS["cos"], 2)["auc"] - cross_fit(feats, real, SETS["cos"], 2)["auc_cos"]) < 1e-9)
    kept, rec = kept_fake(np.arange(100.0), np.arange(100.0))
    ap.ms.check("kept_fake: cutoff keeps at least 95% of real edges and reports it", rec >= 0.95 and abs(kept - rec) < 1e-9, f"{kept}, {rec}")
    ap.ms.check("reduction is undefined when cosine keeps nothing", np.isnan(reduction({"sets": {"all": {"kept": 0.0, "kept_cos": 0.0}}}, "all")))
    x, ei, y, trm, *_ = fu.load_data("cora")
    t0 = time.time()
    feats, real, tag = edge_features("cora", 0, 0, x, ei, y, trm)
    res = {name: cross_fit(feats, real, cols, FOLD_SEED + tag) for name, cols in SETS.items()}
    ap.ms.check("Cora s0 a0 runs; cos AUC equals the saved Amendment 16 value (asserted inside)", True,
                json.dumps({**describe(feats, real), **{k: round(v["kept"], 4) for k, v in res.items()}, "kept_cos": round(res["all"]["kept_cos"], 4)})
                + f" {time.time() - t0:.0f}s")
    ap.ms.check("design: 30 graphs, 5 feature sets", len(GRAPHS) == 30 and len(SETS) == 5)
    print("SELFCHECK PASSED", own_hash())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.run:
        run()
    elif args.report:
        report()


if __name__ == "__main__":
    main()
