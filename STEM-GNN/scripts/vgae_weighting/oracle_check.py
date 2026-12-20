"""Diagnostic D3: where the oracle's Metattack gap comes from (degree-mass shrinkage vs the residual, which holds
Metattack's edge removals).

FixedWeightSAGE's neighbour term is mass_i * (weighted mean over neighbours). A weight-0 edge adds nothing to the mean,
but with degree normalisation mass_i = (sum of weights) / (number of edges), so a node with many inserted edges has its
neighbour term shrunk. Node normalisation sets mass_i = 1.

Arms per Amendment 16 Metattack graph (Cora, Citeseer; budgets 0, 5..25%), all with Amendment 16's seed and settings:
  oDeg      inserted edges weighted 0, degree normalisation (the Amendment 16 oracle; must reproduce it)
  oNode     inserted edges weighted 0, node normalisation
  oRemoved  plain SAGE on the attacked graph with inserted edges deleted (the same model as oNode, up to summation order)
  cos / cosB / cosN with normalisation forced to degree and to node (text arms, descriptive references)
The oracle arms read the attack's flip records: reference only, never a defence.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/oracle_check.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/oracle_check.py --job 0      # CPU: 0..179 = graph x budget
  python STEM-GNN/scripts/vgae_weighting/oracle_check.py --analyze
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


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


npr = _load("node_prior", "node_prior.py")
ms, tw, be, an, fx = npr.ms, npr.tw, npr.be, npr.an, npr.fx

OUT = os.path.join(ms.fu.OUT, "oracle_check")
BUDGETS = (0.0,) + ms.BUDGETS
JOBS = [(ai, b) for ai in npr.ATTACKS for b in BUDGETS]
ORACLES = ("oDeg", "oNode", "oRemoved")
FREE = ("cos", "cosB", "cosN")
NORMS = ("degree", "node")
EXACT = 1e-9
SAME_MODEL_TOL = 1e-5
BOTTLENECK_POINTS, NOT_BOTTLENECK_POINTS, PREDICTION_POINTS = 2.0, 1.0, 10.0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + npr.own_hash().encode()).hexdigest()[:16]


def job_name(ai: int, budget: float) -> str:
    return "job_{}_s{}_a{}_b{}.json".format(*ms.ATTACKS[ai], int(round(100 * budget)))


def save(name: str, blob: dict, t0: float) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    seconds = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": seconds, **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name} {seconds}s", flush=True)


def read(name: str) -> dict:
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


# ------------------------------------------------------------------ one graph
def touched_nodes(graph: torch.Tensor, original: torch.Tensor, n: int) -> torch.Tensor:
    """Nodes with at least one inserted edge (edges are stored in both directions)."""
    out = torch.zeros(n, dtype=torch.bool)
    out[graph[1][~original]] = True
    return out


def evaluate(model, x, g, y, te, touched) -> dict:
    with torch.no_grad():
        right = model(x, g).argmax(-1) == y
    part = lambda m: float(right[m].float().mean()) if bool(m.any()) else None
    return {"acc": float(right[te].float().mean()), "acc_touched": part(te & touched), "acc_untouched": part(te & ~touched)}


def oracle_rows(cell, x, y, n, graph, original, cfg, touched) -> dict:
    rows = {}
    for arm, node in (("oDeg", False), ("oNode", True)):
        model, val = tw.train(cell, original.float(), cfg, node)
        rows[arm] = {"val": val, **evaluate(model, x, graph, y, cell["te"], touched)}
        if not node:
            rows[arm]["mass_touched_test"] = float(model.mass[cell["te"] & touched].mean()) if bool((cell["te"] & touched).any()) else None
    kept = graph[:, original]
    model, val = tw.train({**cell, "ei": kept}, torch.ones(kept.size(1)), cfg, False)
    rows["oRemoved"] = {"val": val, **evaluate(model, x, kept, y, cell["te"], touched)}
    return rows


def free_rows(cell, x, y, graph, scores, best, touched) -> dict:
    rows = {}
    for arm in FREE:
        tuned = best["cosB" if arm == "cosN" else arm]
        for norm in NORMS:
            cfg = {**tuned, "norm": norm}
            model, val = tw.train(cell, tw.edge_weight(scores[arm], cfg["floor"], cfg["power"]), cfg, norm == "node")
            rows[f"{arm}_{norm}"] = {"val": val, "tuned_norm": tuned["norm"], **evaluate(model, x, graph, y, cell["te"], touched)}
    return rows


def reproduction(rows: dict, ai: int, budget: float) -> dict:
    """|this run - saved run| test accuracy for every arm whose saved twin exists (same graph, seed and settings)."""
    ds, split, a = ms.ATTACKS[ai]
    saved = ms.read(job_name(ai, budget).replace("job_", "victim_"))["rows"]
    gaps = {"oDeg": abs(rows["oDeg"]["acc"] - saved["oracle"]["acc"])}
    for arm in ("cos", "cosB"):
        gaps[arm] = abs(rows[f"{arm}_{rows[arm + '_degree']['tuned_norm']}"]["acc"] - saved[arm]["acc"])
    if budget in (0.0, ms.PRIMARY):
        a20 = npr.read("m_" + job_name(ai, budget).replace("job_", "victim_"))["cosN"]["acc"]
        gaps["cosN"] = abs(rows[f"cosN_{rows['cosN_degree']['tuned_norm']}"]["acc"] - a20)
    return gaps


def run_job(k: int) -> tuple:
    ai, budget = JOBS[k]
    ds, split, a = ms.ATTACKS[ai]
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)] if budget else []
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    if cell["te"].dtype != torch.bool:
        raise SystemExit(f"test mask is {cell['te'].dtype}, not bool: the touched / untouched split would index wrongly")
    tag = 100 * ai + int(round(100 * budget))  # Amendment 16 / 20 seeds, so the scores match theirs
    scores, _, _, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + tag, 44_000_000 + tag, npr.N_POST_SEED + tag)
    best = ms.best_settings(ds, split)
    touched = touched_nodes(graph, original, n)
    rows = {**oracle_rows(cell, x, y, n, graph, original, best["plain"], touched),
            **free_rows(cell, x, y, graph, scores, best, touched)}
    blob = {"budget": budget, "inserted": int((~original).sum()) // 2, "removed": sum(1 for f in flips if f[2] == -1),
            "touched_test": int((cell["te"] & touched).sum()), "test": int(cell["te"].sum()), "rows": rows,
            "repro": reproduction(rows, ai, budget)}
    return job_name(ai, budget), blob


# ------------------------------------------------------------------ analysis
def analyze() -> None:
    cells = lambda ds: [ai for ai in npr.ATTACKS if ms.ATTACKS[ai][0] == ds]
    blob = lambda ai, b: read(job_name(ai, b))
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, b, arm, key="acc": arr([blob(ai, b)["rows"][arm][key] for ai in cells(ds)])
    clean = lambda ds: arr([ms.read(job_name(ai, 0.0).replace("job_", "victim_"))["rows"]["plain"]["acc"] for ai in cells(ds)])
    print(f"## Diagnostic D3: oracle decomposition under Metattack (points). hash {own_hash()}")
    print("S = oNode - oDeg (shrinkage cost), R = clean - oNode (residual: removals and other graph effects); paired over 15 graphs (3 splits x 5 attack seeds)")
    reading = {}
    for ds in npr.META:
        print(f"\n{ds}")
        for b in BUDGETS:
            means = "  ".join(f"{arm} {100 * acc(ds, b, arm).mean():.2f}" for arm in ORACLES)
            removed = np.mean([blob(ai, b)["removed"] for ai in cells(ds)])
            print(f"  {b:4.0%} clean {100 * clean(ds).mean():.2f}  {means}  removed {removed:.1f}")
            if not b:
                continue  # no inserted edge: every oracle arm is plain SAGE
            s, r = an.paired(acc(ds, b, "oNode") - acc(ds, b, "oDeg")), an.paired(clean(ds) - acc(ds, b, "oNode"))
            print(f"        S {an.fmt(s)}\n        R {an.fmt(r)}")
            if b == ms.PRIMARY:
                reading[ds] = s
    print("\n## Pre-set reading at 20%")
    for ds, s in reading.items():
        word = "BOTTLENECK" if s["mean"] >= BOTTLENECK_POINTS and s["lo"] > 0 else "NOT A BOTTLENECK" if s["hi"] < NOT_BOTTLENECK_POINTS else "UNCLEAR"
        print(f"{ds:9s} shrinkage S {s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] -> {word}")
    cora = reading["cora"]["mean"]
    print(f"Learner's prediction (Cora S > +{PREDICTION_POINTS:.0f}): {cora:+.2f} -> {'RIGHT' if cora > PREDICTION_POINTS else 'WRONG'}")
    print("\n## Descriptive: S by split at 20%")
    for ds in npr.META:
        keys = np.array([ms.ATTACKS[ai][1] for ai in cells(ds)])
        d = acc(ds, ms.PRIMARY, "oNode") - acc(ds, ms.PRIMARY, "oDeg")
        print(f"{ds:9s} " + "  ".join(f"s{k} {100 * d[keys == k].mean():+.2f}" for k in ms.SPLITS))
    print("\n## Descriptive: test nodes with / without an inserted edge at 20% (accuracy %, mean over graphs; oDeg mass at touched test nodes)")
    for ds in npr.META:
        g = [blob(ai, ms.PRIMARY) for ai in cells(ds)]
        share = np.mean([x["touched_test"] / x["test"] for x in g])
        defined = lambda vals: [v for v in vals if v is not None]

        def part(arm: str, key: str) -> str:
            vals = defined([x["rows"][arm][key] for x in g])
            return f"{100 * np.mean(vals):.2f} (n={len(vals)})" if vals else "undefined (n=0)"

        mass = defined([x["rows"]["oDeg"]["mass_touched_test"] for x in g])
        mass_txt = f"{np.mean(mass):.3f} (n={len(mass)})" if mass else "undefined (n=0)"
        print(f"{ds:9s} touched {100 * share:.1f}% of test  " + "  ".join(
            f"{arm} {part(arm, 'acc_touched')} / {part(arm, 'acc_untouched')}" for arm in ORACLES) + f"  oDeg mass {mass_txt}")
    print("(n = graphs where the group is non-empty; graphs with an empty group are left out of that mean)")
    print("\n## Descriptive: label-free text arms, node - degree normalisation (points, unadjusted; budget 0 = clean cost)")
    for ds in npr.META:
        for arm in FREE:
            tuned = sorted({blob(ai, 0.0)["rows"][f"{arm}_degree"]["tuned_norm"] for ai in cells(ds)})
            line = "  ".join(f"{b:.0%} {an.paired(acc(ds, b, f'{arm}_node') - acc(ds, b, f'{arm}_degree'))['mean']:+.2f}" for b in BUDGETS)
            r = an.paired(acc(ds, ms.PRIMARY, f"{arm}_node") - acc(ds, ms.PRIMARY, f"{arm}_degree"))
            print(f"{ds:9s} {arm:5s} {line}   | 20%: {an.fmt(r)}   tuned norms {tuned}")
        for b in (0.0, ms.PRIMARY):
            print(f"{ds:9s} {b:4.0%} " + "  ".join(f"{arm}_{nm} {100 * acc(ds, b, f'{arm}_{nm}').mean():.2f}" for arm in FREE for nm in NORMS))
    print("\n## Checks")
    gaps = {}
    for ds in npr.META:
        for ai in cells(ds):
            for b in BUDGETS:
                for arm, gap in blob(ai, b)["repro"].items():
                    gaps[arm] = max(gaps.get(arm, 0.0), gap)
    print("largest |rerun - saved| test accuracy:", {k: round(v, 5) for k, v in gaps.items()})
    same = max(abs(blob(ai, b)["rows"]["oNode"]["acc"] - blob(ai, b)["rows"]["oRemoved"]["acc"]) for ds in npr.META for ai in cells(ds) for b in BUDGETS)
    print(f"largest |oNode - oRemoved| test accuracy (same model, summation order only): {100 * same:.2f} points")
    print("hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def same_model_gap(ai: int, budget: float) -> tuple:
    """Untrained oNode on the attacked graph vs untrained plain SAGE on the graph without inserted edges, same init."""
    ds, split, a = ms.ATTACKS[ai]
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)]
    ds, split, a, x, y, n, graph, cell, original, _ = npr.setup(ai, flips)
    hid, kept = ms.best_settings(ds, split)["plain"]["hidden"], graph[:, original]
    w = original.float() / original.float().mean()
    fx.seed_all(1)
    node = be.FixedWeightSAGE(x.size(1), hid, cell["n_cls"], w, graph, n, True).eval()
    fx.seed_all(1)
    removed = be.FixedWeightSAGE(x.size(1), hid, cell["n_cls"], torch.ones(kept.size(1)), kept, n, False).eval()
    fx.seed_all(1)
    deg = be.FixedWeightSAGE(x.size(1), hid, cell["n_cls"], w, graph, n, False).eval()
    with torch.no_grad():
        a_node, a_removed, a_deg = node(x, graph), removed(x, kept), deg(x, graph)
    return float((a_node - a_removed).abs().max()), float((a_node - a_deg).abs().max()), float(deg.mass.min())


def selfcheck() -> None:
    t_all = time.time()
    ai = npr.ATTACKS[0]
    gap, shrink, low = same_model_gap(ai, ms.PRIMARY)
    check("oNode = oRemoved before training (same init)", gap < SAME_MODEL_TOL, f"max |logit gap| {gap:.2e}")
    check("oDeg differs from oNode (mass < 1 at attacked nodes)", shrink > SAME_MODEL_TOL and low < 1, f"gap {shrink:.3f}, min mass {low:.3f}")
    for b in (0.0, ms.PRIMARY):
        t0 = time.time()
        name, blob = run_job(JOBS.index((ai, b)))
        check(f"{name}: oDeg, cos, cosB (tuned norm) and cosN reproduce the saved runs exactly",
              all(v <= EXACT for v in blob["repro"].values()),
              f"{json.dumps(blob['repro'])} oracles {json.dumps({k: round(blob['rows'][k]['acc'], 4) for k in ORACLES})} "
              f"inserted {blob['inserted']} removed {blob['removed']} {time.time() - t0:.0f}s")
        if not b:
            check("budget 0: no inserted edge, so oDeg = oNode", blob["inserted"] == 0 and blob["rows"]["oDeg"]["acc"] == blob["rows"]["oNode"]["acc"])
    check("design size", len(JOBS) == 180)
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--job", type=int)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.analyze:
        analyze()
    elif args.job is not None:
        t0 = time.time()
        name, blob = run_job(args.job)
        save(name, blob, t0)


if __name__ == "__main__":
    main()
