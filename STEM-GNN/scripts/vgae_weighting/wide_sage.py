"""Amendment 12 (family W): the wider path score used directly as GraphSAGE's edge weight. No Bayesian step.

Weight of an edge = its score from path_scores.py (2- and 3-step paths, the scored edge removed), divided by the mean
score over the observed graph's edges. The scaling needs no labels and puts the average weight at 1, as in plain SAGE.
Layer, training recipe, verdict rules and statistics are those of bayes_edges.py (Amendment 11). Fake edges are new:
graph indices 10-19 with their own seed range. No text, class labels or injected-edge flags enter a structural weight.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/wide_sage.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/wide_sage.py --task 0     # 0..149 = dataset x graph x level
  python STEM-GNN/scripts/vgae_weighting/wide_sage.py --analyze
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

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("path_scores", os.path.join(HERE, "path_scores.py"))
ps = importlib.util.module_from_spec(_spec)
sys.modules["path_scores"] = ps
_spec.loader.exec_module(ps)
be, fu, vw, an = ps.be, ps.fu, ps.vw, ps.be.an

OUT = os.path.join(fu.OUT, "wide_sage")
GRAPHS = range(10, 20)
LEVELS = range(be.N_LEVELS)
TASKS = list(itertools.product(be.DATASETS, GRAPHS, LEVELS))
INJECT_SEED = 7_000_000  # apart from every earlier fake-edge seed (all below 1,000,000)
# wide, sj: scaled to mean 1 (the planned tests). wideU: unscaled. wideN: each node's weights normalised to sum to 1.
WEIGHT_ARMS = ("SAGE", "SAGE-wide", "SAGE-sj", "SAGE-wideU", "SAGE-wideN", "SAGE-orc")
ARMS = WEIGHT_ARMS + ("MLP",)
TESTS = (("W1", "SAGE-wide", "SAGE"), ("W2", "SAGE-wide", "SAGE-sj"))


def own_hash():
    parts = [open(os.path.join(HERE, f), "rb").read() for f in ("wide_sage.py", "path_scores.py", "bayes_edges.py")]
    return hashlib.sha256(b"".join(parts)).hexdigest()[:16]


def inject_seed(graph, level):
    return INJECT_SEED + 100_000 * graph + level


def noisy_graph(ei, n, graph, li):
    level = fu.level_counts(ei)[li]
    return (*vw.inject(ei, n, level, inject_seed(graph, level)), level)


def structural_scores(ei, n):
    """Wider score and Jaccard per directed edge, from the observed edges only."""
    mask, back = be.undirected_view(ei, n)
    s = ps.pair_scores(ps.adjacency(ei, n), *ei[:, mask].numpy())
    return {k: torch.from_numpy(s[k]).float()[back] for k in ("wide", "jaccard")}


def edge_weights(ei, n, injected):
    """Fixed weights per arm. `injected` is used by the oracle arm only."""
    s = structural_scores(ei, n)
    wide, sj = s["wide"], s["jaccard"]
    if not all(torch.isfinite(v).all() and v.mean() > 0 for v in (wide, sj)):
        raise ValueError("a structural score is not finite or is 0 on every edge")
    return {"SAGE": torch.ones(ei.size(1)), "SAGE-wide": wide / wide.mean(), "SAGE-sj": sj / sj.mean(),
            "SAGE-wideU": wide, "SAGE-wideN": wide, "SAGE-orc": (~injected).float()}


def run_task(index, threads):
    ds, graph, li = TASKS[index]
    t0 = time.time()
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    split = graph % 3
    tr, va, te = trm[split], vam[split], tem[split]
    n, n_cls = x.size(0), int(y.max()) + 1
    base = 100_000 * (li + 1) + 1000 * graph + split  # same formula as Amendment 11
    noisy, injected, level = noisy_graph(ei, n, graph, li)
    weights, rows = edge_weights(noisy, n, injected), []
    for arm in WEIGHT_ARMS:
        w = weights[arm]
        model, val = vw.fit_plain(lambda: be.FixedWeightSAGE(x.size(1), vw.BASE_HID, n_cls, w, noisy, n, arm == "SAGE-wideN"),
                                  x, noisy, y, tr, va, base + 700)
        with torch.no_grad():
            acc = be.fx.acc(model(x, noisy), y, te)
        rows.append({"arm": arm, "val": val, "acc": acc, "w_real": w[~injected].mean().item(),
                     "w_fake": w[injected].mean().item() if level else None, "w_max": w.max().item(),
                     "zero_real": (w[~injected] == 0).float().mean().item(), "auc": vw.auc(w[~injected], w[injected])})
    mlp = be.s2.fit_mlp(x, y, tr, va, base)
    with torch.no_grad():
        rows.append({"arm": "MLP", "acc": be.fx.acc(mlp(x), y, te)})
    out = {"hash": own_hash(), "dataset": ds, "graph": graph, "level_idx": li, "level": level, "split": split,
           "threads": threads, "rows": rows, "seconds": round(time.time() - t0, 1)}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{ds}_g{graph}_l{li}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"done {ds} g{graph} l{li} {out['seconds']}s", flush=True)


# ------------------------------------------------------------------ analysis
def load_cells():
    cells = {}
    for ds, graph, li in TASKS:
        with open(os.path.join(OUT, f"{ds}_g{graph}_l{li}.json")) as f:
            c = json.load(f)
        if c["hash"] != own_hash() or [r["arm"] for r in c["rows"]] != list(ARMS):
            raise SystemExit(f"{ds} g{graph} l{li}: result comes from other code")
        cells[ds, graph, li] = c
    return cells


def column(cells, ds, li, arm, key="acc"):
    k = ARMS.index(arm)
    return np.array([cells[ds, g, li]["rows"][k][key] for g in GRAPHS], dtype=float)


def decision(verdicts):
    """Pre-registered: the structural score is worth pursuing only if W1 is supported on at least 2 of 3 datasets."""
    return "PURSUE" if sum(v == "SUPPORTED" for v in verdicts) >= 2 else "CLOSE"


def analyze():
    cells = load_cells()
    diff = lambda ds, a, b, li: an.paired(column(cells, ds, li, a) - column(cells, ds, li, b))
    tests = {(t, ds): diff(ds, a, b, be.TOP) for t, a, b in TESTS for ds in be.DATASETS}
    ph = an.holm({k: v["p"] for k, v in tests.items()})
    names, verdicts = {t: (a, b) for t, a, b in TESTS}, {}
    print("## Family W (Amendment 12): 6 tests, one Holm adjustment; test accuracy at the top noise level (points)")
    print("support = mean >= +2, Holm p < .05, guardrail met; against = upper CI < +1; guardrail = same difference with"
          " no fake edges: mean >= -1 and lower CI > -2")
    for (t, ds), r in tests.items():
        a, b = names[t]
        g = diff(ds, a, b, 0)
        verdicts[t, ds] = be.verdict(r, ph[t, ds], be.guardrail(g))
        print(f"{t} {ds:9s} {a} - {b:8s} {an.fmt(r)} holm={ph[t, ds]:.4f} -> {verdicts[t, ds]}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print(f"DECISION RULE (W1 supported on >= 2 of 3): {decision([verdicts['W1', ds] for ds in be.DATASETS])}")
    print("\n## Descriptive: mean test accuracy (%) by level")
    for ds in be.DATASETS:
        for li in LEVELS:
            accs = "  ".join(f"{arm.replace('SAGE-', '')} {100 * column(cells, ds, li, arm).mean():.2f}" for arm in ARMS)
            print(f"{ds:9s} +{cells[ds, GRAPHS[0], li]['level']:<6d} {accs}")
    print("\n## Descriptive: difference by level (points, unadjusted)")
    for a, b in [t[1:] for t in TESTS] + [("SAGE-wideU", "SAGE"), ("SAGE-wideN", "SAGE"), ("SAGE-orc", "SAGE")]:
        for ds in be.DATASETS:
            for li in LEVELS:
                print(f"{a + ' - ' + b:21s} {ds:9s} L{li} {an.fmt(diff(ds, a, b, li))}")
    print("\n## Descriptive: scaled weights (real / fake), largest weight, real edges at weight 0, ranking AUC")
    for ds in be.DATASETS:
        for li in LEVELS:
            for arm in ("SAGE-wide", "SAGE-sj"):
                m = {k: column(cells, ds, li, arm, k).mean() for k in ("w_real", "w_fake", "w_max", "zero_real", "auc")}
                print(f"{ds:9s} L{li} {arm:9s} w {m['w_real']:.2f} / {m['w_fake']:.2f}  max {m['w_max']:.1f}"
                      f"  zero {m['zero_real']:.2f}  AUC {m['auc']:.3f}")
    print("slowest task", max(c["seconds"] for c in cells.values()), "s; hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    check = be.check
    x, ei, y = fu.load_data("cora")[:3]
    n = x.size(0)
    noisy, injected, level = noisy_graph(ei, n, GRAPHS[0], be.TOP)
    check("top level adds the planned number of fake edges", int(injected.sum()) == 2 * level and level == 5000)
    w = edge_weights(noisy, n, injected)
    check("scaled weights average 1", all(abs(w[a].mean().item() - 1) < 1e-4 for a in ("SAGE-wide", "SAGE-sj")))
    check("weights are finite and not negative", all(torch.isfinite(v).all() and v.min() >= 0 for v in w.values()))
    check("sj arm is the project's Jaccard, rescaled", torch.allclose(w["SAGE-sj"], (lambda s: s / s.mean())(fu.sparse_jaccard(noisy, n)), atol=1e-4))
    key = {(a, b): v for (a, b), v in zip(noisy.t().tolist(), w["SAGE-wide"].tolist())}
    check("both directions of an edge share one weight", all(key[b, a] == v for (a, b), v in key.items()))
    adj = ps.adjacency(noisy, n)
    direct = ps.pair_scores(adj, *noisy.numpy())["wide"]
    check("every directed edge carries its own score", np.allclose(direct, w["SAGE-wideU"].numpy(), atol=1e-6))
    w_i = edge_weights(noisy, n, torch.zeros_like(injected))
    check("only the oracle sees which edges are fake", all(torch.equal(w[a], w_i[a]) for a in WEIGHT_ARMS if a != "SAGE-orc")
          and not torch.equal(w["SAGE-orc"], w_i["SAGE-orc"]))
    model = be.FixedWeightSAGE(x.size(1), 8, 3, w["SAGE-wide"], noisy, n, False).eval()
    out = model.l1(x, noisy, *model._coeff_mass(x, noisy, None))
    total = torch.zeros(n).index_add_(0, noisy[1], w["SAGE-wide"])
    v = int((total == 0).nonzero()[0])
    check("a node whose edges all score 0 uses only its own features", torch.allclose(out[v], model.l1.lin_self(x[v]), atol=1e-5))
    u = int(total.argmax())
    into = noisy[1] == u
    by_hand = model.l1.lin_self(x[u]) + model.l1.lin_nb((w["SAGE-wide"][into, None] * x[noisy[0, into]]).sum(0) / into.sum())
    check("layer equals W_self x + W_nb sum(w x_j) / degree", torch.allclose(out[u], by_hand, atol=1e-4))
    seeds = [inject_seed(g, lv) for ds in be.DATASETS for g in GRAPHS for lv in fu.level_counts(fu.load_data(ds)[1]) if lv]
    per_ds = [inject_seed(g, lv) for g in GRAPHS for lv in fu.level_counts(ei)]
    check("fake-edge seeds are new and distinct", min(seeds) > 1_000_000 and len(set(per_ds)) == len(per_ds))
    check("decision rule", decision(["SUPPORTED", "SUPPORTED", "AGAINST"]) == "PURSUE" and decision(["SUPPORTED", "INCONCLUSIVE", "INCONCLUSIVE"]) == "CLOSE")
    print("SELFCHECK PASSED", own_hash(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--task", type=int, choices=range(len(TASKS)), metavar=f"0..{len(TASKS) - 1}")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        return selfcheck()
    if args.task is not None:
        return run_task(args.task, args.threads)
    if args.analyze:
        return analyze()
    raise SystemExit("give --selfcheck, --task N or --analyze")


if __name__ == "__main__":
    main()
