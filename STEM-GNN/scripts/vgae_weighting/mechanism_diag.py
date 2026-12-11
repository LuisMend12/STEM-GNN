"""Mechanism diagnostic for the SAGE gain (experiments/vgae-followup/protocol.md, Amendment 7).

For every confirmatory Part A cell, the 20%-budget attack graphs aimed at SAGE-VG (16) and at SAGE-SJ (16) are
loaded from their checkpoints and validated. On each graph, both structure-only scorers are evaluated as the
models see it (VGAE: the stored SAGE-VG scorer re-encoding the attacked graph; Jaccard: unweighted structural
Jaccard of the attacked graph). No training, no attacks, no text.

  D1 = AUC(retained vs inserted edges) of VGAE minus that of Jaccard          (AUC points)
  D2 = weight share on inserted edges under Jaccard minus under VGAE weights  (percentage points)
       mean over test nodes receiving >= 1 inserted edge, SAGE targets (tgt = 1)

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/mechanism_diag.py --dataset cora      # per-graph values -> JSON
  python STEM-GNN/scripts/vgae_weighting/mechanism_diag.py --analyze           # family D + descriptives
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
from torch_geometric.utils import scatter

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("vgae_followup_cs", os.path.join(HERE, "followup_cs.py"))
cs = importlib.util.module_from_spec(_spec)
sys.modules["vgae_followup_cs"] = cs
_spec.loader.exec_module(cs)  # registers Citeseer and its parent hash; imports jaccard_arms -> followup
ja, fu = cs.ja, cs.fu
vw, cr, ls = fu.vw, fu.cr, fu.ls
_an = importlib.util.spec_from_file_location("cap_an", os.path.join(HERE, "..", "capped", "analyze.py"))
an = importlib.util.module_from_spec(_an)
_an.loader.exec_module(an)

OUT = os.path.join(HERE, "..", "..", "..", "experiments", "vgae-followup", "results_mech")
DATASETS = ("cora", "pubmed", "citeseer")
RATE = 0.2
VG_ARM, SJ_ARM = "SAGE-VG", "SAGE-SJ"
N_OWN = 16  # 5 standard + 8 strong + 3 weight-aware, per arm and budget
RULES = {"D1": (5.0, 2.0), "D2": (2.0, 1.0)}  # (support min, against upper-CI bound), in points
ALPHA = 0.05


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ per-graph quantities
def edge_keys(ei, n):
    return ei[0].long() * n + ei[1].long()


def sharpness(s, ei, te):
    """Clean-graph descriptives over test nodes with degree >= 2: effective neighbors / degree, std of s / tau."""
    a = vw.neighbor_weights(s, ei, None, fu.TAU, fu.EPS, tgt=1)
    dst, n = ei[1], te.numel()
    deg = scatter(torch.ones_like(a), dst, dim=0, dim_size=n, reduce="sum")
    ent = scatter(-a * torch.log(a.clamp_min(1e-30)), dst, dim=0, dim_size=n, reduce="sum")
    z = s / fu.TAU
    m1 = scatter(z, dst, dim=0, dim_size=n, reduce="mean")
    m2 = scatter(z * z, dst, dim=0, dim_size=n, reduce="mean")
    sd = (m2 - m1 * m1).clamp_min(0).sqrt()
    keep = te & (deg >= 2)
    return {"eff_over_deg": (ent.exp() / deg)[keep].mean().item(), "sd_logit": sd[keep].mean().item(),
            "nodes": int(keep.sum())}


def graph_stats(g, clean_keys, n, te, vg_scorer):
    """AUC and inserted-edge weight share for both scorers on one attacked graph (None if nothing inserted)."""
    ins = ~torch.isin(edge_keys(g, n), clean_keys)
    if not bool(ins.any()):
        return None
    dst = g[1]
    has = scatter(ins.float(), dst, dim=0, dim_size=n, reduce="sum") > 0
    nodes = te & has
    deg = scatter(torch.ones(g.size(1)), dst, dim=0, dim_size=n, reduce="sum")
    reach = bool(nodes.any())  # no test node receives an inserted edge: shares are undefined (None)
    out = {"inserted": int(ins.sum()), "nodes": int(nodes.sum()),
           "share_uniform": (scatter(ins.float(), dst, dim=0, dim_size=n, reduce="sum") / deg.clamp_min(1))[nodes]
           .mean().item() if reach else None}
    with torch.no_grad():
        scores = {"vg": vg_scorer.scores(g), "sj": fu.sparse_jaccard(g, n)}
    for name, s in scores.items():
        assert s.shape == (g.size(1),) and bool(torch.isfinite(s).all()), name
        out[f"auc_{name}"] = vw.auc(s[~ins], s[ins])
        a = vw.neighbor_weights(s, g, None, fu.TAU, fu.EPS, tgt=1)
        out[f"share_{name}"] = (scatter(a * ins.float(), dst, dim=0, dim_size=n, reduce="sum")[nodes].mean().item()
                                if reach else None)
    return out


# ------------------------------------------------------------------ loading stored graphs
def sj_graphs(name, ei, n, budgets):
    """SAGE-SJ's own graphs at RATE from the Amendment 4 checkpoint, validated as run_a does."""
    ckpt = os.path.join(fu.OUT, f"{name}_sj_ckpt.pt")
    state = torch.load(ckpt, weights_only=False)
    ds = name.split("_A_")[0]
    if state["config"]["own_hash"] != ja.own_hash() or state["config"]["parent_hash"] != ja.parent_hash(ds):
        raise RuntimeError(f"{ckpt}: jaccard_arms code changed since the cell ran")
    gdir = ckpt[:-3] + "_graphs"
    out = {}
    for tgt, attack, kind, _ in ja.new_jobs(state["models"]):
        if tgt != SJ_ARM:
            continue
        k = (tgt, attack, RATE)
        d = torch.load(os.path.join(gdir, fu.key_name(k).replace("|", "__") + ".pt"), weights_only=False)
        if not (d.get("key") == k and d.get("config") == state["config"]
                and d.get("checkpoint_id") == state["checkpoint_id"]
                and cr.validate(ei, d["g"], n, budgets[RATE]) == d["edits"]):
            raise RuntimeError(f"{gdir}: graph {k} does not belong to the checkpoint or fails validation")
        out[k] = (d["g"], kind, d["edits"])
    return out, state["config"]


def run_cell(ds, split, seed, x, ei, te):
    n = x.size(0)
    budgets = {r: int(r * len(cr.undirected(ei))) for r in ls.RATES}
    name, parent, _, graphs, kinds = ja.load_parent(ds, split, seed, ei, n, budgets)
    vg_model = parent["models"][VG_ARM]
    vg_graphs = {k: (g, kinds[k], cr.validate(ei, g, n, budgets[RATE])) for k, g in graphs.items()
                 if k[0] == VG_ARM and k[2] == RATE}
    sj, sj_config = sj_graphs(name, ei, n, budgets)
    assert len(vg_graphs) == N_OWN and len(sj) == N_OWN, (len(vg_graphs), len(sj))
    clean_keys = edge_keys(ei, n)
    rows = []
    for k, (g, kind, edits) in {**vg_graphs, **sj}.items():
        st = graph_stats(g, clean_keys, n, te, vg_model.scorer)
        rows.append({"key": fu.key_name(k), "attacked": k[0], "kind": kind, "adds": edits[0], "dels": edits[1],
                     "stats": st})
    with torch.no_grad():
        clean = {"vg": sharpness(vg_model.scorer.scores(ei), ei, te), "sj": sharpness(fu.sparse_jaccard(ei, n), ei, te)}
    return {"split": split, "seed": seed, "parent": name, "parent_code_hash": parent["config"]["code_hash"],
            "sj_own_hash": sj_config["own_hash"], "graphs": rows, "clean": clean}


def compute(ds):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    splits, seeds = fu.A_CELLS[ds]
    t0, cells = time.time(), []
    for split in range(splits):
        for seed in range(seeds):
            cells.append(run_cell(ds, split, seed, x, ei, tem[split]))
            print(json.dumps({"dataset": ds, "split": split, "seed": seed, "seconds": round(time.time() - t0, 1)}),
                  flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{ds}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"dataset": ds, "own_hash": own_hash(), "tau": fu.TAU, "eps": fu.EPS, "rate": RATE,
                   "cells": cells}, f, indent=1)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ analysis
def load_all():
    data = {}
    for ds in DATASETS:
        with open(os.path.join(OUT, f"{ds}.json")) as f:
            blob = json.load(f)
        splits, seeds = fu.A_CELLS[ds]
        assert blob["own_hash"] == own_hash(), f"{ds}: computed with a different version of this script"
        assert [(c["split"], c["seed"]) for c in blob["cells"]] == [(s, e) for s in range(splits) for e in range(seeds)]
        for c in blob["cells"]:
            assert len(c["graphs"]) == 2 * N_OWN, (ds, c["split"], c["seed"])
        data[ds] = blob["cells"]
    return data


def cell_mean(cell, field, pick=lambda r: True, required=True):
    """Mean over the cell's graphs where the field is defined (Amendment 7); None if none and not required."""
    vals = [r["stats"][field] for r in cell["graphs"] if r["stats"] is not None and pick(r)
            and r["stats"][field] is not None]
    if not vals:
        assert not required, ("confirmatory cell with no defined graph", cell["split"], cell["seed"], field)
        return None
    return float(np.mean(vals))


def defined(cell, field):
    return sum(r["stats"] is not None and r["stats"][field] is not None for r in cell["graphs"])


def verdict(r, p_holm, test):
    lo_bar, hi_bar = RULES[test]
    if r["mean"] >= lo_bar and p_holm < ALPHA:
        return "SUPPORTED"
    return "AGAINST" if r["hi"] < hi_bar else "INCONCLUSIVE"


def reading(v1, v2):
    if v2 == "AGAINST":
        return "less weight on attacker edges does not explain the gain"
    if v2 == "SUPPORTED":
        return {"SUPPORTED": "detection", "AGAINST": "scale"}.get(v1, "weights explain the gain, ranking unresolved")
    return "inconclusive"


def analyze():
    data = load_all()
    tests = {}
    for ds, cells in data.items():
        tests[("D1", ds)] = an.paired(np.array([cell_mean(c, "auc_vg") - cell_mean(c, "auc_sj") for c in cells]))
        tests[("D2", ds)] = an.paired(np.array([cell_mean(c, "share_sj") - cell_mean(c, "share_vg") for c in cells]))
    ph = an.holm({k: t["p"] for k, t in tests.items()})
    print("## Family D (Amendment 7): 6 tests, one Holm adjustment")
    print("D1 = AUC(VGAE) - AUC(Jaccard), retained vs inserted edges (AUC points); support >= +5, against upper CI < +2")
    print("D2 = inserted-edge weight share, Jaccard minus VGAE (percentage points); support >= +2, against upper CI < +1")
    v = {}
    for (t, ds), r in tests.items():
        v[(t, ds)] = verdict(r, ph[(t, ds)], t)
        print(f"{t} {ds:9s} {an.fmt(r)} holm={ph[(t, ds)]:.4f} -> {v[(t, ds)]}")
    print("\n## Reading (fixed in advance)")
    for ds in DATASETS:
        print(f"{ds:9s} D1 {v[('D1', ds)]:12s} D2 {v[('D2', ds)]:12s} -> {reading(v[('D1', ds)], v[('D2', ds)])}")
    describe(data)


def describe(data):
    print("\n## Descriptive: per-scorer means over cells")
    for ds, cells in data.items():
        m = {f: np.mean([cell_mean(c, f) for c in cells]) for f in
             ("auc_vg", "auc_sj", "share_vg", "share_sj", "share_uniform")}
        print(f"{ds:9s} AUC VGAE {m['auc_vg']:.3f}  Jaccard {m['auc_sj']:.3f} | inserted-edge weight share: "
              f"VGAE {100 * m['share_vg']:.2f}%  Jaccard {100 * m['share_sj']:.2f}%  uniform {100 * m['share_uniform']:.2f}%")
    for label, pick in (("by attack kind", lambda kind: (lambda r: r["kind"] == kind)),
                        ("by attacked arm", lambda arm: (lambda r: r["attacked"] == arm))):
        print(f"\n## Descriptive: D1 and D2 {label} (points)")
        groups = ("std", "strong", "weight") if label.endswith("kind") else (VG_ARM, SJ_ARM)
        for ds, cells in data.items():
            for gname in groups:
                out = []
                for a_f, b_f in (("auc_vg", "auc_sj"), ("share_sj", "share_vg")):
                    pairs = [(cell_mean(c, a_f, pick(gname), False), cell_mean(c, b_f, pick(gname), False)) for c in cells]
                    d = np.array([a - b for a, b in pairs if a is not None and b is not None])
                    out.append(f"{an.fmt(an.paired(d))} (cells {len(d)}/{len(cells)})" if len(d) >= 2 else "unavailable")
                print(f"{ds:9s} {gname:8s} D1 {out[0]} | D2 {out[1]}")
    print("\n## Descriptive: clean-graph weight sharpness (test nodes with degree >= 2)")
    for ds, cells in data.items():
        for sc in ("vg", "sj"):
            e = np.mean([c["clean"][sc]["eff_over_deg"] for c in cells])
            s = np.mean([c["clean"][sc]["sd_logit"] for c in cells])
            print(f"{ds:9s} {'VGAE' if sc == 'vg' else 'Jaccard':8s} effective neighbors / degree {e:.3f}  "
                  f"within-neighborhood sd of score/tau {s:.3f}")
    print("\n## Descriptive: attack edits that are deletions, and graphs with no inserted edge")
    for ds, cells in data.items():
        rows = [r for c in cells for r in c["graphs"]]
        adds, dels = sum(r["adds"] for r in rows), sum(r["dels"] for r in rows)
        empty = sum(r["stats"] is None for r in rows)
        no_test = sum(r["stats"] is not None and r["stats"]["share_vg"] is None for r in rows)
        d1n = sum(defined(c, "auc_vg") for c in cells)
        d2n = sum(defined(c, "share_vg") for c in cells)
        print(f"{ds:9s} deletions {100 * dels / max(adds + dels, 1):.2f}% of edits; graphs without insertions {empty}, "
              f"with insertions but none reaching a test node {no_test}, of {len(rows)}; "
              f"graphs used: D1 {d1n}, D2 {d2n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.analyze:
        return analyze()
    if args.dataset is None:
        raise SystemExit("give --dataset or --analyze")
    compute(args.dataset)


if __name__ == "__main__":
    main()
