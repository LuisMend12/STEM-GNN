"""Diagnostic D9: a structure-only VGAE with every test-node edge held out, as a Bayesian cut (descriptive).

Per graph (D3-D8's 30 Cora/Citeseer graphs) and kind (clean, ordinary Metattack 20%, D8's cut-aware Metattack 20%):
  the defender receives the graph, trains run.py's StructVGAE (learned node vectors, no text, no labels) on the
  edges that touch no test node, encodes the full received graph, scores each edge by the cosine of the endpoints'
  means, and fits node_prior's per-group Bayesian model (training-endpoint groups) on that score.
Arms (0/1 weights, node normalisation):
  plain       plain SAGE (plain settings, degree normalisation), reference
  oNode       oracle: inserted edges removed (plain settings)
  cosN_cut    D7's text cut (cosB settings), reference; reproduces D7 / D8
  vgN_cut     structure-only cut: keep P_struct >= 0.5 (plain SAGE settings, no text anywhere)
  both_cut    keep only edges both cuts call real (cosB settings)

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/vgae_holdout.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/vgae_holdout.py --job 0      # CPU: 0..89 = graph x kind
  python STEM-GNN/scripts/vgae_weighting/vgae_holdout.py --analyze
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ca = _load("cut_attack", "cut_attack.py")
cs, cc, mf, oc, npr, ms, tw, be, an, fx, ps = ca.cs, ca.cc, ca.mf, ca.oc, ca.npr, ca.ms, ca.tw, ca.be, ca.an, ca.fx, ca.ps
vw = sys.modules.get("vgae_weighting") or _load("vgae_weighting", "run.py")
if os.path.abspath(vw.__file__) != os.path.join(HERE, "run.py"):
    raise SystemExit(f"vgae_weighting is {vw.__file__}, not run.py")

OUT = os.path.join(ms.fu.OUT, "vgae_holdout")
KINDS = ("clean", "meta", "aware")
JOBS = [(ai, kind) for ai in ca.JOBS for kind in KINDS]
ARMS = ("plain", "oNode", "cosN_cut", "vgN_cut", "both_cut")
CUT = 0.5
BIG, SOME = 10.0, 2.0  # structure-only reading thresholds (points)
ADDS = 1.0             # second-check reading threshold (points)
CLEAN_MEAN, CLEAN_LO = -1.0, -2.0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ca.own_hash().encode()).hexdigest()[:16]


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


def job_name(ai: int, kind: str) -> str:
    return f"{kind}_{ca.tag(ai)}.json"


# ------------------------------------------------------------------ the held-out structural score
def heldout_edges(graph: torch.Tensor, test_mask: torch.Tensor) -> torch.Tensor:
    """Edges with no test-node endpoint: the only edges the VGAE trains on."""
    return graph[:, ~(test_mask[graph[0]] | test_mask[graph[1]])]


def struct_posterior(graph, n, train_mask, test_mask, k) -> dict:
    """Train the VGAE without test-node edges, encode the full received graph, fit the per-group Bayesian model."""
    train_graph = heldout_edges(graph, test_mask)
    model = vw.train_vgae(n, train_graph, 1_000_000 + k)  # run.py seeds epochs with seed * 1009 + epoch: must stay < 2**32
    with torch.no_grad():
        mu, _ = model.encode(graph)
    mask, back = be.undirected_view(graph, n)
    u, v = ps.random_pairs(ps.adjacency(graph, n), tw.N_PAIRS, 50_000_000 + k)
    cos = lambda a, b: F.cosine_similarity(mu[a], mu[b], dim=-1).double().numpy()
    s, null = cos(graph[0][mask], graph[1][mask]), cos(torch.from_numpy(u), torch.from_numpy(v))
    groups = npr.edge_groups((graph[0][mask], graph[1][mask]), train_mask)
    p, share = npr.grouped_posterior(s, null, groups, 51_000_000 + k)
    return {"p": p, "s": s, "share": share, "mask": mask, "back": back,
            "train_edges": int(train_graph.size(1)), "leak": int((test_mask[train_graph[0]] | test_mask[train_graph[1]]).sum())}


# ------------------------------------------------------------------ one graph
def flips_for(ai: int, kind: str) -> list:
    ds, split, a = ms.ATTACKS[ai]
    if kind == "clean":
        return []
    if kind == "meta":
        return ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], ms.PRIMARY)]
    return ca.read(f"aware_{ca.tag(ai)}.json")["flips"]


def run_job(j: int) -> tuple:
    ai, kind = JOBS[j]
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips_for(ai, kind))
    test_mask = cell["te"]
    budget = 0.0 if kind == "clean" else ms.PRIMARY
    k = 100 * ai + int(round(100 * budget))  # D3's seeds for the text scores
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + k, 44_000_000 + k, npr.N_POST_SEED + k)
    st = struct_posterior(graph, n, train_mask, test_mask, k + (50 if kind == "aware" else 0))
    if st["leak"]:
        raise SystemExit(f"{st['leak']} VGAE training edges touch a test node")
    best = ms.best_settings(ds, split)
    cfg_b, cfg_p = best["cosB"], best["plain"]
    acc = lambda model: fx.acc(model(x, graph), y, cell["te"])
    keep_text = scores["cosN"][mask].numpy() >= CUT
    keep_struct = st["p"] >= CUT
    to_w = lambda keep: torch.from_numpy(keep.astype(np.float32))[st["back"]]
    rows = {}
    model, _ = tw.train(cell, torch.ones(graph.size(1)), cfg_p, False)
    rows["plain"] = acc(model)
    model, _ = tw.train(cell, original.float(), cfg_p, True)
    rows["oNode"] = acc(model)
    for arm, keep, cfg in (("cosN_cut", keep_text, cfg_b), ("vgN_cut", keep_struct, cfg_p), ("both_cut", keep_text & keep_struct, cfg_b)):
        if not keep.any():
            raise SystemExit(f"{arm}: every edge cut")
        model, _ = mf.train(cell, to_w(keep), cfg, "node")
        rows[arm] = acc(model)
    real = original[mask].numpy()
    fake = ~real
    detect = {"inserted": int(fake.sum()), "vg_real_kept": float(keep_struct[real].mean()),
              "vg_cut": int((~keep_struct).sum()), "both_cut": int((~(keep_text & keep_struct)).sum())}
    if fake.any():
        detect.update({"vg_auc_score": float(ps.auc(st["s"][real], st["s"][fake])), "vg_auc_p": float(ps.auc(st["p"][real], st["p"][fake])),
                       "vg_inserted_surviving": float(keep_struct[fake].mean()),
                       "both_inserted_surviving": float((keep_text & keep_struct)[fake].mean())})
    repro = {"plain_vs_a16": None, "cosN_cut_vs_saved": None}
    if kind in ("clean", "meta"):
        repro["cosN_cut_vs_saved"] = abs(rows["cosN_cut"] - cs.read(oc.job_name(ai, budget))["rows"]["cosN_cut"]["acc"])
        repro["plain_vs_a16"] = abs(rows["plain"] - ms.read(oc.job_name(ai, budget).replace("job_", "victim_"))["rows"]["plain"]["acc"])
    else:
        d8 = ca.read(f"victim_{ca.tag(ai)}.json")["aware"]["acc"]
        repro["cosN_cut_vs_saved"] = abs(rows["cosN_cut"] - d8["cosN_cut"])
        repro["plain_vs_a16"] = abs(rows["plain"] - d8["plain"])  # D8's own plain on the same graph
    return job_name(ai, kind), {"kind": kind, "acc": rows, "detect": detect, "share": st["share"],
                                "train_edges": st["train_edges"], "edges": int(graph.size(1)), "repro": repro}


# ------------------------------------------------------------------ pre-set readings
def struct_reading(r: dict) -> str:
    if r["mean"] > BIG and r["lo"] > 0:
        return "BIG GAIN"
    if r["mean"] >= SOME and r["lo"] > 0:
        return "SOME GAIN"
    if r["hi"] < SOME:
        return "LITTLE OR NONE"
    return "UNCLEAR"


def analyze() -> None:
    cells = lambda ds: [ai for ai in ca.JOBS if ms.ATTACKS[ai][0] == ds]
    get = lambda ai, kind: read(job_name(ai, kind))
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, kind, arm: arr([get(ai, kind)["acc"][arm] for ai in cells(ds)])
    print(f"## Diagnostic D9: structure-only VGAE, test-node edges held out, as a Bayesian cut (points, paired over 15 graphs). hash {own_hash()}")
    verdicts = {}
    for ds in npr.META:
        print(f"\n{ds}: mean test accuracy (%)")
        print(f"  {'arm':9s} {'clean':>7s} {'Metattack':>10s} {'cut-aware':>10s}")
        for arm in ARMS:
            print(f"  {arm:9s} " + " ".join(f"{100 * acc(ds, kind, arm).mean():{w}.2f}" for kind, w in zip(KINDS, (7, 10, 10))))
        for kind in ("meta", "aware"):
            d = lambda key: np.mean([get(ai, kind)["detect"][key] for ai in cells(ds)])
            print(f"  {kind:5s} detection: VGAE score AUC {d('vg_auc_score'):.3f}, P AUC {d('vg_auc_p'):.3f}; inserted surviving vgN cut"
                  f" {d('vg_inserted_surviving'):.3f}, both {d('both_inserted_surviving'):.3f}; real kept by vgN {d('vg_real_kept'):.3f}")
        g = an.paired(acc(ds, "meta", "vgN_cut") - acc(ds, "meta", "plain"))
        c = an.paired(acc(ds, "clean", "vgN_cut") - acc(ds, "clean", "plain"))
        guard = c["mean"] >= CLEAN_MEAN and c["lo"] > CLEAN_LO
        verdicts[ds] = struct_reading(g) + ("" if guard else " (clean guardrail failed)")
        print(f"  structure-only: vgN_cut - plain, Metattack {an.fmt(g)} -> {verdicts[ds]}; clean {an.fmt(c)}")
        for kind in ("meta", "aware"):
            b = an.paired(acc(ds, kind, "both_cut") - acc(ds, kind, "cosN_cut"))
            adds = "ADDS" if b["mean"] >= ADDS and b["lo"] > 0 else "DOES NOT ADD"
            print(f"  second check, {kind}: both_cut - cosN_cut {an.fmt(b)} -> {adds}")
        cb = an.paired(acc(ds, "clean", "both_cut") - acc(ds, "clean", "cosN_cut"))
        print(f"  second check, clean cost: both_cut - cosN_cut {an.fmt(cb)}")
    print("\n## Pre-set reading (structure-only cut vs plain SAGE under ordinary Metattack 20%)")
    for ds, v in verdicts.items():
        print(f"{ds:9s} {v}")
    print(f"Learner's prediction (Cora big gain, over +10): {'RIGHT' if verdicts['cora'].startswith('BIG') else 'WRONG'}")
    gaps = {}
    for ai, kind in JOBS:
        for key, gap in get(ai, kind)["repro"].items():
            gaps[f"{kind}:{key}"] = max(gaps.get(f"{kind}:{key}", 0.0), gap)
    bad = sum(1 for ai, kind in JOBS for v in get(ai, kind)["repro"].values() if v is not None and v > oc.EXACT)
    print(f"\n## Check: largest reproduction gaps {json.dumps({k: round(v, 4) for k, v in gaps.items()})}")
    n_checks = sum(len(get(ai, kind)["repro"]) for ai, kind in JOBS)
    print(f"non-exact reproduction checks: {bad} of {n_checks}" + (" -- INSPECT BEFORE READING" if bad else ""))
    print(f"hash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def selfcheck() -> None:
    t_all = time.time()
    ca.check("design size", len(JOBS) == 90)
    g = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    kept = heldout_edges(g, torch.tensor([False, False, False, True]))
    ca.check("held-out edges drop every edge touching a test node", kept.tolist() == [[0, 1, 1, 2], [1, 0, 2, 1]])
    for kind in ("clean", "meta"):
        t0 = time.time()
        name, blob = run_job(JOBS.index((ca.JOBS[0], kind)))
        ca.check(f"{name}: no leak, text cut and plain reproduce saved runs exactly",
                 all(v is not None and v <= oc.EXACT for v in blob["repro"].values()),
                 json.dumps(blob["repro"]) + " " + json.dumps({k: round(v, 4) for k, v in blob["acc"].items()})
                 + f" detect {json.dumps(blob['detect'])} share {blob['share']} train edges {blob['train_edges']}/{blob['edges']} {time.time() - t0:.0f}s")
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--job", type=int)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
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
