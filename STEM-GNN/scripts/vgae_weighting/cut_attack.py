"""Diagnostic D8: a Metattack that knows the cutoff (descriptive).

Attack (GPU): Amendment 16's Metattack (same surrogate, seed and settings), 20% budget, on the 30 Cora/Citeseer graphs,
with one change: every REFIT flips the attacker refits the per-node Bayesian model (cosN) on its current graph and may
insert only pairs with P(real) >= 0.5 under that refit. Deletions stay free.
Victims (CPU): on the ordinary Amendment 16 graph and on the cut-aware graph, the defence refits, cuts and trains
(D3's seeds). Arms: plain, oNode (oracle), cosN_tuned, cosN_cut, cosB_cut, match_cosN, q25.
Text references; the defence never reads labels or flip records to build a weight.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/cut_attack.py --selfcheck        # GPU node
  python STEM-GNN/scripts/vgae_weighting/cut_attack.py --attack 0          # GPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/cut_attack.py --victim 0          # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/cut_attack.py --analyze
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


cs = _load("cut_sweep", "cut_sweep.py")
cc, mf, oc, npr, ms, tw, be, an, fx = cs.cc, cs.mf, cs.oc, cs.npr, cs.ms, cs.tw, cs.be, cs.an, cs.fx
ps = npr.ps

OUT = os.path.join(ms.fu.OUT, "cut_attack")
JOBS = list(npr.ATTACKS)  # indices into ms.ATTACKS: 15 Cora + 15 Citeseer graphs
BUDGET = ms.PRIMARY
REFIT = 100  # flips between attacker refits
CUT = 0.5
KINDS = ("meta", "aware")  # ordinary Amendment 16 graph, cut-aware graph
ARMS = ("plain", "oNode", "cosN_tuned", "cosN_cut", "cosB_cut", "match_cosN", "q25")
SET_ARMS = ("cosN_cut", "cosB_cut", "match_cosN", "q25")
HOLD, COLLAPSE = 2.0, 10.0
P_TOL = 1e-6  # attacker P at insertion must be >= CUT - P_TOL


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + cs.own_hash().encode()).hexdigest()[:16]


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


def tag(ai: int) -> str:
    ds, split, a = ms.ATTACKS[ai]
    return f"{ds}_s{split}_a{a}"


# ------------------------------------------------------------------ the attacker's view of the cut
def curve(s: np.ndarray, p: np.ndarray) -> tuple:
    """P(real) as a function of cosine: unique cosines, ties averaged (as metattack_sage.CosLookup)."""
    xs, inverse = np.unique(np.asarray(s, dtype=np.float64), return_inverse=True)
    return xs, np.bincount(inverse, weights=p) / np.bincount(inverse)


def pair_p(cos: np.ndarray, train_mask: torch.Tensor, s: np.ndarray, p: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """P(real) for every node pair: its group's fitted curve at the pair's cosine (pooled curve if the group is empty)."""
    t = train_mask.numpy().astype(np.int64)
    pair_group = t[:, None] + t[None, :]
    pooled = curve(s, p)
    out = np.empty(cos.shape)
    for g in range(npr.N_GROUPS):
        in_g = groups == g
        xs, ys = curve(s[in_g], p[in_g]) if in_g.any() else pooled
        sel = pair_group == g
        out[sel] = np.interp(cos[sel], xs, ys)
    return out


def dense_cos(x: torch.Tensor) -> np.ndarray:
    xn = F.normalize(x.double(), dim=1)
    return (xn @ xn.t()).numpy()


def refit(x, graph, n, train_mask, cos, ai, chunk) -> tuple:
    """The attacker's refit on its current graph: per-pair P and the fitted group shares."""
    mask, _ = be.undirected_view(graph, n)
    u, v = ps.random_pairs(ps.adjacency(graph, n), tw.N_PAIRS, 47_000_000 + 1000 * ai + chunk)
    s = be.text_score(x, graph)[mask].numpy()
    null = be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy()
    groups = npr.edge_groups((graph[0][mask], graph[1][mask]), train_mask)
    p, share = npr.grouped_posterior(s, null, groups, 48_000_000 + 1000 * ai + chunk)
    return pair_p(cos, train_mask, s, p, groups), share


def blocked_from(p_pairs: np.ndarray, adj: torch.Tensor) -> torch.Tensor:
    """Insertions of pairs the cut would remove are blocked; existing edges (deletions) never are."""
    blocked = torch.from_numpy(p_pairs < CUT)
    return blocked & ~(adj.cpu() > 0)


# ------------------------------------------------------------------ the attack (GPU)
def run_attack(i: int, limit: int = None) -> tuple:
    ai = JOBS[i]
    ds, split, a = ms.ATTACKS[ai]
    t0 = time.time()
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, "cuda")
    atk.__class__ = npr.barred_class(type(atk), None)
    x, _, _, trm, _, _ = ms.fu.load_data(ds)
    n, train_mask = x.size(0), trm[split]
    cos = dense_cos(x)
    total = ms.n_flips(ei, BUDGET) if limit is None else limit
    clean = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    log, insert_p, reinserted = [], [], 0
    while len(atk.flips) < total:
        chunk = len(log)
        graph = ms.apply_flips(ei, n, atk.flips)
        p_pairs, share = refit(x, graph, n, train_mask, cos, ai, chunk)
        adj = atk.get_modified_adj(data[1]).detach()
        atk.BLOCKED = blocked_from(p_pairs, adj).to("cuda")
        start = len(atk.flips)
        atk.attack(*data, min(REFIT, total - start))
        new = atk.flips[start:]
        # re-inserting a deleted original edge inside a chunk can use a stale mask; it adds no fake edge
        reinserted += sum(1 for r, c, sign in new if sign == 1 and (min(r, c), max(r, c)) in clean)
        insert_p += [float(p_pairs[r, c]) for r, c, sign in new if sign == 1 and (min(r, c), max(r, c)) not in clean]
        fakes = [(r, c) for r, c in map(tuple, graph[:, graph[0] < graph[1]].t().tolist()) if (r, c) not in clean]
        still = float(np.mean([p_pairs[r, c] >= CUT for r, c in fakes])) if fakes else None  # staleness of earlier chunks
        log.append({"at": start, "share": share, "eligible_share": float((p_pairs >= CUT).mean()), "fakes_still_passing": still})
    graph = ms.apply_flips(ei, n, atk.flips)  # validates every flip
    changed = len(set(map(tuple, graph[:, graph[0] < graph[1]].t().tolist())) ^ set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist())))
    blob = {"flips": atk.flips, "changed": changed, "insert_p": insert_p, "reinserted_original": reinserted, "refits": log, "surrogate_test_acc": sur_acc,
            "touch_train": npr.touches_training(atk.flips, train_mask), "gpu": torch.cuda.get_device_name()}
    if limit is None:
        save(f"aware_{tag(ai)}.json", blob, t0)
    return blob


# ------------------------------------------------------------------ victims (CPU)
def arms_on(ai: int, flips: list) -> dict:
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    k = 100 * ai + int(round(100 * BUDGET))  # D3's seeds
    scores, shares, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + k, 44_000_000 + k, npr.N_POST_SEED + k)
    _, back = be.undirected_view(graph, n)
    best = ms.best_settings(ds, split)
    cfg = best["cosB"]
    acc = lambda model: fx.acc(model(x, graph), y, cell["te"])
    rows = {}
    model, _ = tw.train(cell, torch.ones(graph.size(1)), best["plain"], False)
    rows["plain"] = acc(model)
    model, _ = tw.train(cell, original.float(), best["plain"], True)
    rows["oNode"] = acc(model)
    model, _ = mf.train(cell, tw.edge_weight(scores["cosN"], cfg["floor"], cfg["power"]), cfg, cfg["norm"])
    rows["cosN_tuned"] = acc(model)
    raw = be.text_score(x, graph)[mask].numpy()
    sets = cc.keep_sets(raw, scores["cosN"][mask].numpy(), scores["cosB"][mask].numpy())
    for arm in SET_ARMS:
        model, _ = mf.train(cell, torch.from_numpy(sets[arm].astype(np.float32))[back], cfg, "node")
        rows[arm] = acc(model)
    fake = ~original[mask].numpy()
    survive = float(sets["cosN_cut"][fake].mean()) if fake.any() else None
    return {"acc": rows, "inserted": int(fake.sum()), "deleted": sum(1 for f in flips if f[2] == -1),
            "inserted_surviving_cut": survive, "real_kept": float(sets["cosN_cut"][~fake].mean()),
            "cut": int((~sets["cosN_cut"]).sum()), "shares": shares["cosN"]}


def run_victim(i: int, kinds: tuple = KINDS) -> dict:
    ai = JOBS[i]
    ds, split, a = ms.ATTACKS[ai]
    t0 = time.time()
    meta_flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], BUDGET)]
    flips = {"meta": meta_flips}
    if "aware" in kinds:
        flips["aware"] = read(f"aware_{tag(ai)}.json")["flips"]
    out = {kind: arms_on(ai, flips[kind]) for kind in kinds}
    d7 = cs.read(oc.job_name(ai, BUDGET))["rows"]
    victim = ms.read(oc.job_name(ai, BUDGET).replace("job_", "victim_"))["rows"]
    out["repro"] = {"cosN_cut_vs_d7": abs(out["meta"]["acc"]["cosN_cut"] - d7["cosN_cut"]["acc"]),
                    "cosB_cut_vs_d7": abs(out["meta"]["acc"]["cosB_cut"] - d7["cosB_cut"]["acc"]),
                    "plain_vs_a16": abs(out["meta"]["acc"]["plain"] - victim["plain"]["acc"])}
    if kinds == KINDS:
        save(f"victim_{tag(ai)}.json", out, t0)
    return out


# ------------------------------------------------------------------ pre-set reading
def reading(r: dict) -> str:
    if r["hi"] < HOLD:
        return "HOLDS"
    if r["mean"] > COLLAPSE:
        return "COLLAPSES"
    if r["mean"] >= HOLD and r["lo"] > 0:
        return "DROPS"
    return "UNCLEAR"


def analyze() -> None:
    cells = lambda ds: [ai for ai in JOBS if ms.ATTACKS[ai][0] == ds]
    vic = lambda ai: read(f"victim_{tag(ai)}.json")
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, kind, arm: arr([vic(ai)[kind]["acc"][arm] for ai in cells(ds)])
    print(f"## Diagnostic D8: a Metattack that knows the cutoff, 20% (points, paired over 15 graphs). hash {own_hash()}")
    verdicts = {}
    for ds in npr.META:
        print(f"\n{ds}: mean test accuracy (%)")
        print(f"  {'arm':11s} {'ordinary':>9s} {'cut-aware':>10s}   ordinary - cut-aware")
        for arm in ARMS:
            m, w = acc(ds, "meta", arm), acc(ds, "aware", arm)
            print(f"  {arm:11s} {100 * m.mean():9.2f} {100 * w.mean():10.2f}   {an.fmt(an.paired(m - w))}")
        mean = lambda kind, key: np.mean([vic(ai)[kind][key] for ai in cells(ds) if vic(ai)[kind][key] is not None])
        for kind, label in (("meta", "ordinary"), ("aware", "cut-aware")):
            print(f"  {label:9s}: inserted {mean(kind, 'inserted'):6.0f}  deleted {mean(kind, 'deleted'):5.0f}"
                  f"  inserted surviving the cut {mean(kind, 'inserted_surviving_cut'):.3f}  real kept {mean(kind, 'real_kept'):.3f}"
                  f"  cut {mean(kind, 'cut'):6.0f}")
        att = [read(f"aware_{tag(ai)}.json") for ai in cells(ds)]
        print(f"  attacker: min P at insertion {min(min(b['insert_p'], default=1.0) for b in att):.3f}; flips at training nodes"
              f" {np.mean([b['touch_train'] for b in att]):.0f}; eligible pair share (first refit) {np.mean([b['refits'][0]['eligible_share'] for b in att]):.3f}"
              f"; earlier insertions still passing at the last refit {np.mean([b['refits'][-1]['fakes_still_passing'] for b in att if b['refits'][-1]['fakes_still_passing'] is not None]):.3f}")
        d = an.paired(acc(ds, "meta", "cosN_cut") - acc(ds, "aware", "cosN_cut"))
        g = an.paired(acc(ds, "aware", "cosN_cut") - acc(ds, "aware", "plain"))
        verdicts[ds] = reading(d)
        print(f"  Delta = cosN cut ordinary - cut-aware {an.fmt(d)} -> {verdicts[ds]}")
        print(f"  cut's gain over plain on the cut-aware graph {an.fmt(g)}")
    print("\n## Pre-set reading (holds: upper CI < +2; collapses: mean > +10; drops: 2..10 with lower CI > 0)")
    for ds, v in verdicts.items():
        print(f"{ds:9s} {v}")
    print(f"Learner's prediction (Cora holds): {'RIGHT' if verdicts['cora'] == 'HOLDS' else 'WRONG'}")
    gaps = {}
    for ai in JOBS:
        for key, gap in vic(ai)["repro"].items():
            gaps[key] = max(gaps.get(key, 0.0), gap)
    print(f"\n## Check: largest reproduction gaps on the ordinary graph {json.dumps({k: round(v, 4) for k, v in gaps.items()})}\nhash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    check("design size", len(JOBS) == 30)
    s, p = np.array([0.1, 0.5, 0.5, 0.9]), np.array([0.2, 0.4, 0.6, 0.9])
    xs, ys = curve(s, p)
    check("curve averages ties", xs.tolist() == [0.1, 0.5, 0.9] and np.allclose(ys, [0.2, 0.5, 0.9]))
    tm = torch.tensor([True, False, False])
    pp = pair_p(np.full((3, 3), 0.5), tm, s, p, np.array([1, 1, 0, 0]))
    check("pair_p reads each pair's group curve, pooled for the empty group",
          np.isclose(pp[1, 2], 0.6) and np.isclose(pp[0, 1], 0.4) and np.isclose(pp[0, 0], 0.5), str(pp.round(3).tolist()))
    adj = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.float)
    b = blocked_from(np.array([[0.1, 0.1, 0.9], [0.1, 0.1, 0.2], [0.9, 0.2, 0.1]]), adj)
    check("deletions never blocked, low-P insertions blocked", not bool(b[0, 1]) and bool(b[1, 2]) and not bool(b[0, 2]))
    t0 = time.time()
    v = run_victim(0, kinds=("meta",))
    check(f"{tag(JOBS[0])} ordinary graph: cuts reproduce D7 and plain reproduces A16 exactly",
          all(g <= oc.EXACT for g in v["repro"].values()), json.dumps(v["repro"]) + f" {time.time() - t0:.0f}s")
    t0 = time.time()
    blob = run_attack(0, limit=2 * REFIT)
    ok = len(blob["flips"]) == 2 * REFIT and blob["changed"] <= 2 * REFIT and all(q >= CUT - P_TOL for q in blob["insert_p"])
    check("short cut-aware attack: 200 flips, every new (non-original) insertion had attacker P >= 0.5", ok,
          f"inserted {len(blob['insert_p'])} min P {min(blob['insert_p'], default=None)} refits {json.dumps(blob['refits'])} {time.time() - t0:.0f}s")
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--attack", type=int)
    parser.add_argument("--victim", type=int)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.analyze:
        analyze()
    elif args.attack is not None:
        run_attack(args.attack)
    elif args.victim is not None:
        run_victim(args.victim)


if __name__ == "__main__":
    main()
