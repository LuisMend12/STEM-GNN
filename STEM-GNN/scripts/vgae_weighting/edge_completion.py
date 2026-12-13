"""Edge completion with a structure-only VGAE (experiments/vgae-followup/protocol.md, Amendment 9).

Family P found no gain from reweighting under inference-time edge deletion and degree shift: reweighting can
only redistribute weight among the edges a node still has. Completion adds edges instead. For every evaluated
node, the top-K non-neighbours under a structure-only VGAE (inner-product decoder on posterior means) are added,
both directions, weight 1. The completion VGAE is refitted on the graph that is actually observed (after
deletion), so it cannot recall deleted edges from training. No text is read by any scorer.

Arms (family P recipes and seeds, via paper_rqs / followup.train_ext): S0, S-VG (STEM-lite), SAGE, SAGE-VG.
Each is evaluated on the observed graph and on its completion.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/edge_completion.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/edge_completion.py --dataset cora --protocol std --seed 0
  python STEM-GNN/scripts/vgae_weighting/edge_completion.py --analyze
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
_spec = importlib.util.spec_from_file_location("vgae_paper_rqs", os.path.join(HERE, "paper_rqs.py"))
pr = importlib.util.module_from_spec(_spec)
sys.modules["vgae_paper_rqs"] = pr
_spec.loader.exec_module(pr)
fu, vw, ja = pr.fu, pr.vw, pr.ja
_an = importlib.util.spec_from_file_location("cap_an", os.path.join(HERE, "..", "capped", "analyze.py"))
an = importlib.util.module_from_spec(_an)
_an.loader.exec_module(an)

OUT = os.path.join(fu.OUT, "completion")
DATASETS = ("cora", "pubmed", "citeseer")
PROTOCOLS = ("std", "degree")
SEEDS = 10
ARMS = ("S0", "S-VG", "SAGE", "SAGE-VG")
K_MAIN = 3
K_ALL = (1, 3, 5)  # K_MAIN confirmatory; 1 and 5 descriptive
COMP_SHIFT = 960  # completion-VGAE seed offset (train_ext uses 900-902 for its scorers)
CHUNK = 2048
ENDPOINTS = (("E1", "std", "edge@0.5"), ("E2", "degree", "ood_worst"))
GUARD = {"std": "clean", "degree": "id"}
ALPHA = 0.05


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ completion
def completion_candidates(ei, n, scope, seed, k_max):
    """Top-k_max non-neighbours (by mu_u . mu_v of a VGAE refitted on ei) for every node in scope."""
    vg = vw.train_vgae(n, ei, seed)
    with torch.no_grad():
        mu, _ = vg.encode(ei)
    nodes = scope.nonzero().view(-1)
    src_sorted = ei[0]
    top = torch.empty(nodes.numel(), k_max, dtype=torch.long)
    for lo in range(0, nodes.numel(), CHUNK):
        rows = nodes[lo:lo + CHUNK]
        s = mu[rows] @ mu.t()
        s[torch.arange(rows.numel()), rows] = -float("inf")  # no self loops
        mask = torch.isin(src_sorted, rows)
        pos = {int(r): i for i, r in enumerate(rows.tolist())}
        r_idx = torch.tensor([pos[int(a)] for a in src_sorted[mask].tolist()], dtype=torch.long)
        s[r_idx, ei[1][mask]] = -float("inf")  # existing neighbours are not candidates
        top[lo:lo + rows.numel()] = s.topk(k_max, dim=1).indices
    return nodes, top


def complete(ei, n, nodes, top, k):
    """ei plus the first k candidates of every scoped node, both directions, without duplicates."""
    if k == 0:
        return ei
    src = nodes.repeat_interleave(k)
    dst = top[:, :k].reshape(-1)
    add = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    keys = torch.unique(torch.cat([ei, add], 1)[0] * n + torch.cat([ei, add], 1)[1])
    return torch.stack([keys // n, keys % n])


def added_stats(ei, g, n, y, deleted_keys=None):
    """Descriptives of the added edges: count, label agreement, and (std) share that restores a deleted edge."""
    old = ei[0] * n + ei[1]
    new = g[0] * n + g[1]
    added = new[~torch.isin(new, old)]
    out = {"added": int(added.numel()),
           "same_label": (y[added // n] == y[added % n]).float().mean().item() if added.numel() else None}
    if deleted_keys is not None:
        out["restored"] = torch.isin(added, deleted_keys).float().mean().item() if added.numel() else None
    return out


# ------------------------------------------------------------------ runs
def train(x, ei, y, tr, va, base):
    models, meta, _ = fu.train_ext(x, ei, y, tr, va, base, ARMS)
    return {a: models[a] for a in ARMS}, {a: meta[a] for a in ARMS}


@torch.no_grad()
def acc_all(models, x, g, y, mask):
    return {a: pr.accuracy(m(x, g).argmax(-1), y, mask) for a, m in models.items()}


def evaluate(models, x, y, g, scope, masks, seed, extra=None):
    """Accuracy of every arm on g and on its K-completions (K in K_ALL) over each named mask."""
    n = x.size(0)
    nodes, top = completion_candidates(g, n, scope, seed, max(K_ALL))
    res = {f"k{k}": {} for k in (0,) + K_ALL}
    stats = {}
    for k in (0,) + K_ALL:
        gk = complete(g, n, nodes, top, k)
        for name, m in masks.items():
            res[f"k{k}"][name] = acc_all(models, x, gk, y, m)
        if k:
            stats[f"k{k}"] = added_stats(g, gk, n, y, extra)
    return res, stats


def run_std(x, ei, y, trm, vam, tem, seed):
    split = seed % len(trm)
    tr, va, te = trm[split], vam[split], tem[split]
    base = pr.base_seed("std", seed)
    models, meta = train(x, ei, y, tr, va, base)
    n = x.size(0)
    out, stats = {}, {}
    graphs = {"clean": ei, **{f"edge@{p}": pr.edge_drop(ei, n, te, p, 1 + 1000 * split) for p in pr.EDGE_P}}
    clean_keys = ei[0] * n + ei[1]
    for name, g in graphs.items():
        g_keys = g[0] * n + g[1]
        deleted = clean_keys[~torch.isin(clean_keys, g_keys)]
        r, s = evaluate(models, x, y, g, te, {"test": te}, base + COMP_SHIFT, deleted)
        out[name] = {k: v["test"] for k, v in r.items()}
        stats[name] = s
    return {"split": split, "val": {a: meta[a]["val"] for a in ARMS}}, out, stats


def run_degree(x, ei, y, seed):
    n = x.size(0)
    data = pr.bucket_data(x, ei)
    _, bounds, buckets = pr.DEG["compute_degree_buckets"](data)
    tr_idx, va_idx, te_idx = pr.DEG["stratified_split"](buckets["ID"], y, seed)
    tr, va, te = pr.to_mask(tr_idx, n), pr.to_mask(va_idx, n), pr.to_mask(te_idx, n)
    oods = {name: pr.to_mask(buckets[name], n) for name in ("OOD-low", "OOD-high")}
    base = pr.base_seed("degree", seed)
    models, meta = train(x, ei, y, tr, va, base)
    scope = te | oods["OOD-low"] | oods["OOD-high"]
    r, s = evaluate(models, x, y, ei, scope, {"id": te, **oods}, base + COMP_SHIFT)
    out = {}
    for k, per in r.items():
        out[k] = {"id": per["id"], "OOD-low": per["OOD-low"], "OOD-high": per["OOD-high"],
                  "ood_worst": {a: min(per["OOD-low"][a], per["OOD-high"][a]) for a in ARMS}}
    return {"bounds": list(bounds), "val": {a: meta[a]["val"] for a in ARMS}}, {"observed": out}, {"observed": s}


def cell_path(ds, protocol, seed):
    return os.path.join(OUT, f"{ds}_{protocol}_s{seed}.json")


def compute(ds, protocol, seed):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    t0 = time.time()
    if protocol == "std":
        info, acc, stats = run_std(x, ei, y, trm, vam, tem, seed)
    else:
        info, acc, stats = run_degree(x, ei, y, seed)
    os.makedirs(OUT, exist_ok=True)
    path = cell_path(ds, protocol, seed)
    blob = {"dataset": ds, "protocol": protocol, "seed": seed, "info": info, "acc": acc, "stats": stats,
            "own_hash": own_hash(), "seconds": round(time.time() - t0, 1), "torch": torch.__version__}
    with open(path + ".tmp", "w") as f:
        json.dump(blob, f, indent=1)
    os.replace(path + ".tmp", path)
    print(json.dumps({"dataset": ds, "protocol": protocol, "seed": seed, "seconds": blob["seconds"]}), flush=True)


# ------------------------------------------------------------------ analysis
def load():
    res = {}
    for ds in DATASETS:
        for proto in PROTOCOLS:
            cells = []
            for s in range(SEEDS):
                with open(cell_path(ds, proto, s)) as f:
                    c = json.load(f)
                assert c["own_hash"] == own_hash(), f"{ds} {proto} s{s}: other script version"
                cells.append(c)
            res[(ds, proto)] = cells
    return res


def metric(c, proto, metric_name, k, arm):
    if proto == "std":
        return c["acc"][metric_name][f"k{k}"][arm]
    return c["acc"]["observed"][f"k{k}"][metric_name][arm]


def verdict(r, p_holm, guard_ok):
    if r["mean"] >= 2 and p_holm < ALPHA and guard_ok:
        return "SUPPORTED"
    return "AGAINST" if r["hi"] < 1 else "INCONCLUSIVE"


def analyze():
    res = load()
    tests, guards = {}, {}
    for eid, proto, m in ENDPOINTS:
        for ds in DATASETS:
            cells = res[(ds, proto)]
            for arm in ARMS:
                d = np.array([metric(c, proto, m, K_MAIN, arm) - metric(c, proto, m, 0, arm) for c in cells])
                tests[(eid, ds, arm)] = an.paired(d)
                if proto == "std":
                    g = np.array([metric(c, proto, "clean", K_MAIN, arm) - metric(c, proto, "clean", 0, arm)
                                  for c in cells])
                else:
                    g = np.array([metric(c, proto, "id", K_MAIN, arm) - metric(c, proto, "id", 0, arm) for c in cells])
                guards[(eid, ds, arm)] = an.paired(g)
    ph = an.holm({k: t["p"] for k, t in tests.items()})
    print(f"## Family C (Amendment 9): {len(tests)} tests, one Holm adjustment; completion K={K_MAIN} minus none (points)")
    print("support = mean >= +2, Holm p < .05 and guardrail met; against = upper CI < +1;"
          " guardrail = completion on the unperturbed graph: mean >= -1 and lower CI > -2")
    for key, r in tests.items():
        g = guards[key]
        ok = g["mean"] >= -1 and g["lo"] > -2
        print(f"{key[0]} {key[1]:9s} {key[2]:8s} {an.fmt(r)} holm={ph[key]:.4f} -> {verdict(r, ph[key], ok)}"
              f"   [guard {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if ok else 'NOT MET'}]")
    print("\n## Descriptive: accuracy by K (mean over seeds, %)")
    for (ds, proto), cells in res.items():
        names = ("clean", "edge@0.4", "edge@0.5", "edge@0.6") if proto == "std" else ("id", "OOD-low", "OOD-high", "ood_worst")
        for name in names:
            for arm in ARMS:
                vals = "  ".join(f"K{k} {100 * np.mean([metric(c, proto, name, k, arm) for c in cells]):.2f}"
                                 for k in (0,) + K_ALL)
                print(f"{ds:9s} {proto:6s} {name:9s} {arm:8s} {vals}")
    print("\n## Descriptive: added edges (mean over seeds): count, same-label share, share restoring a deleted edge")
    for (ds, proto), cells in res.items():
        for gname in cells[0]["stats"]:
            for k in K_ALL:
                st = [c["stats"][gname][f"k{k}"] for c in cells]
                rest = [s["restored"] for s in st if s.get("restored") is not None]
                print(f"{ds:9s} {proto:6s} {gname:9s} K{k} added {np.mean([s['added'] for s in st]):.0f}  same-label "
                      f"{100 * np.mean([s['same_label'] for s in st if s['same_label'] is not None]):.1f}%"
                      + (f"  restored {100 * np.mean(rest):.1f}%" if rest else ""))


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

    x, ei, y, trm, vam, tem = fu.load_data("cora")
    n, te = x.size(0), tem[0]
    nodes, top = completion_candidates(ei, n, te, 123, max(K_ALL))
    nb = set(map(tuple, ei.t().tolist()))
    check("candidates exclude self and existing neighbours",
          all(int(v) != int(u) and (int(u), int(v)) not in nb for u, row in zip(nodes, top) for v in row))
    g3 = complete(ei, n, nodes, top, 3)
    s3 = set(map(tuple, g3.t().tolist()))
    check("completion keeps every observed edge", nb <= s3)
    check("completion is symmetric", all((b, a) in s3 for a, b in s3))
    check("completion adds at most 2K edges per scoped node", len(s3) - len(nb) <= 2 * 3 * int(te.sum()))
    check("K=0 returns the observed graph", torch.equal(complete(ei, n, nodes, top, 0), ei))
    g1, g5 = complete(ei, n, nodes, top, 1), complete(ei, n, nodes, top, 5)
    s1, s5 = set(map(tuple, g1.t().tolist())), set(map(tuple, g5.t().tolist()))
    check("completions are nested in K", s1 <= s3 <= s5)
    a = completion_candidates(ei, n, te, 123, 5)[1]
    xa = completion_candidates(ei, n, te, 123, 5)[1]
    check("candidate choice reproducible", torch.equal(a, xa))
    g = pr.edge_drop(ei, n, te, 0.5, 1)
    _, top_g = completion_candidates(g, n, te, 123, 5)
    import inspect
    check("completion scorer takes only (n, edge_index, seed, epochs): no node features",
          list(inspect.signature(vw.train_vgae).parameters) == ["n", "ei", "seed", "epochs"]
          and list(inspect.signature(completion_candidates).parameters) == ["ei", "n", "scope", "seed", "k_max"])
    gk = complete(g, n, *completion_candidates(g, n, te, 123, 3), 3)
    dk = set(map(tuple, ei.t().tolist())) - set(map(tuple, g.t().tolist()))
    added = set(map(tuple, gk.t().tolist())) - set(map(tuple, g.t().tolist()))
    print(f"(info) Cora 50% deletion, K=3: added {len(added)}, restoring a deleted edge "
          f"{100 * len(added & dk) / max(len(added), 1):.1f}%")
    print("SELFCHECK", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--protocol", choices=PROTOCOLS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.selfcheck:
        return selfcheck()
    if args.analyze:
        return analyze()
    if args.dataset is None or args.protocol is None or args.seed is None or not 0 <= args.seed < SEEDS:
        raise SystemExit("give --selfcheck, --analyze, or --dataset/--protocol/--seed (seed in [0, 10))")
    compute(args.dataset, args.protocol, args.seed)


if __name__ == "__main__":
    main()
