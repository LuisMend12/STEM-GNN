"""Diagnostic D13: the group-0 anchor for f_real (descriptive, text references).

D12's leftover model (leftover_cut.fit_model) with a different anchor: R = the text cosines of all received edges
with no training endpoint ("group 0"), taken from the received graph as is. Everything else is D12's model.
Group 0's own curve compares group 0 with itself, so its edges get P ~ 1 (known by construction).
Arms (0/1 weights, node normalisation, cosB's settings, D3's seeds):
  g0_cut   keep P >= 0.5
  plain, oNode, cosN_cut, lpN_cut (D12, k-NN anchor) as references
Graphs: clean, D7's ordinary 20%, D8's cut-aware graph, D12's lpN-aware graph, and a cut-aware Metattack against
g0_cut (D8's loop: refit every 100 flips, insert only pairs with dense P >= 0.5).

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/group0_cut.py --selfcheck     # GPU node
  python STEM-GNN/scripts/vgae_weighting/group0_cut.py --attack 0      # GPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/group0_cut.py --victim 0      # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/group0_cut.py --analyze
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


lc = _load("leftover_cut", "leftover_cut.py")
ca, mf, oc, npr, ms, be, an, fx = lc.ca, lc.mf, lc.oc, lc.npr, lc.ms, lc.be, lc.an, lc.fx

OUT = os.path.join(ms.fu.OUT, "group0_cut")
GRAPHS = list(lc.GRAPHS)  # 15 Cora + 15 Citeseer
KINDS = ("clean", "meta", "d8aware", "aware_lpN", "aware_g0")
REF_KINDS = ("clean", "meta", "d8aware", "aware_lpN")  # D12 saved these
REF_ARMS = ("plain", "oNode", "cosN_cut", "lpN_cut")
ARMS = REF_ARMS + ("g0_cut",)
CUT_ARMS = ("cosN_cut", "lpN_cut", "g0_cut")
BUDGET = lc.BUDGET
REFIT = lc.REFIT
CUT = lc.CUT
PRED_SHARE = 0.30  # learner's prediction: under 30% of the g0-aware attacker's fresh insertions in group 0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + lc.own_hash().encode()).hexdigest()[:16]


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


# ------------------------------------------------------------------ the model
def g0_anchor(cos: np.ndarray, graph: torch.Tensor, n: int, train_mask: torch.Tensor) -> np.ndarray:
    """Cosines of the received undirected edges with no training endpoint."""
    mask, _ = be.undirected_view(graph, n)
    u, v = graph[0][mask], graph[1][mask]
    groups = npr.edge_groups((u, v), train_mask)
    anchor = cos[u.numpy(), v.numpy()][groups == 0]
    if len(anchor) < lc.MIN_GROUP:
        raise SystemExit(f"only {len(anchor)} group-0 edges; the anchor needs at least {lc.MIN_GROUP}")
    return anchor


def g0_model(cos: np.ndarray, graph: torch.Tensor, n: int, train_mask: torch.Tensor) -> tuple:
    anchor = g0_anchor(cos, graph, n, train_mask)
    return lc.fit_model(cos, anchor, graph, n, train_mask), anchor


def fresh_group0_share(flips: list, ei: torch.Tensor, train_mask: torch.Tensor) -> float:
    """Share of the flips' new insertions (not re-insertions of clean edges) with no training endpoint."""
    clean = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    fresh = [(r, c) for r, c, sign in flips if sign == 1 and (min(r, c), max(r, c)) not in clean]
    if not fresh:
        return None
    return float(np.mean([not (bool(train_mask[r]) or bool(train_mask[c])) for r, c in fresh]))


def flips_of(ai: int, kind: str) -> list:
    if kind == "aware_g0":
        return read(f"attack_g0_{ca.tag(ai)}.json")["flips"]
    return lc.flips_of(ai, kind)


# ------------------------------------------------------------------ victims (CPU)
def g0_on(ai: int, flips: list, cos: np.ndarray) -> dict:
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    model, anchor = g0_model(cos, graph, n, train_mask)
    keep = model["p"] >= CUT
    cfg = ms.best_settings(ds, split)["cosB"]
    m, _ = mf.train(cell, torch.from_numpy(keep.astype(np.float32))[model["back"]], cfg, "node")
    fake = ~original[model["mask"]].numpy()
    det = {"cut": int((~keep).sum()), "inserted_surviving": float(keep[fake].mean()) if fake.any() else None,
           "real_kept": float(keep[~fake].mean()),
           "cut_in_group0": int((~keep[model["groups"] == 0]).sum())}
    return {"acc": fx.acc(m(x, graph), y, cell["te"]), "det": det, "share": model["share"], "n_anchor": int(len(anchor)),
            "anchor_fake": float(fake[model["groups"] == 0].mean())}


def run_victim(i: int, kinds: tuple = KINDS, write: bool = True) -> dict:
    ai = GRAPHS[i]
    ds, split, _ = ms.ATTACKS[ai]
    t0 = time.time()
    x, ei, y, trm, _, _ = ms.fu.load_data(ds)
    cos = ca.dense_cos(x)
    ref = lc.reference(x, y, trm[split], lc.calibrate()["k"])
    d12 = lc.read(f"victim_{ca.tag(ai)}.json")
    out, repro = {}, {}
    for kind in kinds:
        k = 100 * ai + (0 if kind == "clean" else int(round(100 * BUDGET)))  # D3's seeds
        flips = flips_of(ai, kind)
        base = lc.arms_on(ai, flips, k, cos, ref)
        g0 = g0_on(ai, flips, cos)
        out[kind] = {"acc": {**{arm: base["acc"][arm] for arm in REF_ARMS}, "g0_cut": g0["acc"]},
                     "det": {**{arm: base["det"][arm] for arm in ("cosN_cut", "lpN_cut")}, "g0_cut": g0["det"]},
                     "share_g0": g0["share"], "n_anchor": g0["n_anchor"], "anchor_fake": g0["anchor_fake"],
                     "fresh_group0": fresh_group0_share(flips, ei, trm[split])}
        if kind in REF_KINDS:
            for arm in REF_ARMS:
                repro[f"{kind}:{arm}_vs_d12"] = abs(out[kind]["acc"][arm] - d12[kind]["acc"][arm])
    out["repro"] = repro
    if write:
        save(f"victim_{ca.tag(ai)}.json", out, t0)
    return out


# ------------------------------------------------------------------ the cut-aware attack (GPU)
def run_attack(i: int, limit: int = None) -> dict:
    ai = GRAPHS[i]
    ds, split, a = ms.ATTACKS[ai]
    t0 = time.time()
    x, _, y, trm, _, _ = ms.fu.load_data(ds)
    n, train_mask = x.size(0), trm[split]
    cos = ca.dense_cos(x)
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, "cuda")
    atk.__class__ = npr.barred_class(type(atk), None)  # restricted only by the survival mask, as D8 and D12
    total = ms.n_flips(ei, BUDGET) if limit is None else limit
    clean = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    log, insert_p, insert_ok, insert_g0, reinserted = [], [], [], [], 0
    while len(atk.flips) < total:
        graph = ms.apply_flips(ei, n, atk.flips)
        model, anchor = g0_model(cos, graph, n, train_mask)
        pd = lc.dense_p(model, cos, train_mask)
        eligible = pd >= CUT
        keep = model["p"] >= CUT
        adj = atk.get_modified_adj(data[1]).detach()
        atk.BLOCKED = (torch.from_numpy(~eligible) & ~(adj.cpu() > 0)).to("cuda")
        start = len(atk.flips)
        atk.attack(*data, min(REFIT, total - start))
        new = [(r, c) for r, c, sign in atk.flips[start:] if sign == 1]
        reinserted += sum(1 for r, c in new if (min(r, c), max(r, c)) in clean)
        fresh = [(r, c) for r, c in new if (min(r, c), max(r, c)) not in clean]
        insert_p += [float(pd[r, c]) for r, c in fresh]
        insert_ok += [bool(eligible[r, c]) for r, c in fresh]
        insert_g0 += [not (bool(train_mask[r]) or bool(train_mask[c])) for r, c in fresh]
        fake = np.array([(min(r, c), max(r, c)) not in clean for r, c in zip(model["u"], model["v"])])
        still = float(keep[fake].mean()) if fake.any() else None
        log.append({"at": start, "share": model["share"], "n_anchor": int(len(anchor)),
                    "eligible_share": float(eligible.mean()), "fakes_surviving": still})
    graph = ms.apply_flips(ei, n, atk.flips)  # validates every flip
    changed = len(set(map(tuple, graph[:, graph[0] < graph[1]].t().tolist())) ^ clean)
    blob = {"arm": "g0", "flips": atk.flips, "changed": changed, "insert_p": insert_p, "insert_ok": insert_ok,
            "insert_group0": insert_g0, "reinserted_original": reinserted, "refits": log, "surrogate_test_acc": sur_acc,
            "touch_train": npr.touches_training(atk.flips, train_mask), "gpu": torch.cuda.get_device_name()}
    if limit is None:
        save(f"attack_g0_{ca.tag(ai)}.json", blob, t0)
    return blob


# ------------------------------------------------------------------ analysis
def print_tables(c: list, vic) -> None:
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda kind, arm: arr([vic(ai)[kind]["acc"][arm] for ai in c])
    print("mean test accuracy (%)\n  arm        " + "".join(f"{k:>11s}" for k in KINDS))
    for arm in ARMS:
        print(f"  {arm:10s} " + "".join(f"{100 * acc(k, arm).mean():11.2f}" for k in KINDS))
    print("detection (cut edges / inserted surviving / real kept; g0_cut also cuts inside group 0):")
    for kind in KINDS:
        for arm in CUT_ARMS:
            dm = lambda key: np.mean([vic(ai)[kind]["det"][arm][key] for ai in c if vic(ai)[kind]["det"][arm][key] is not None] or [np.nan])
            extra = f"  in group 0 {dm('cut_in_group0'):.0f}" if arm == "g0_cut" else ""
            print(f"  {kind:10s} {arm:9s} {dm('cut'):7.0f} {dm('inserted_surviving'):7.3f} {dm('real_kept'):7.3f}{extra}")
    print("g0 model: fitted fake share per group (0/1/2), anchor size, fakes inside anchor, attacker's fresh insertions in group 0:")
    for kind in KINDS:
        sh = np.nanmean(arr([[np.nan if t is None else t for t in vic(ai)[kind]["share_g0"]] for ai in c]), 0)
        fg = [vic(ai)[kind]["fresh_group0"] for ai in c if vic(ai)[kind]["fresh_group0"] is not None]
        print(f"  {kind:10s} " + " ".join(f"{t:.3f}" for t in sh)
              + f"   anchor {np.mean([vic(ai)[kind]['n_anchor'] for ai in c]):.0f}"
              + f"   fakes in anchor {np.mean([vic(ai)[kind]['anchor_fake'] for ai in c]):.3f}"
              + (f"   fresh in group 0 {np.mean(fg):.3f}" if fg else ""))


def analyze() -> None:
    arr = lambda xs: np.array(xs, dtype=float)
    cells = lambda ds: [ai for ai in GRAPHS if ms.ATTACKS[ai][0] == ds]
    vic = lambda ai: read(f"victim_{ca.tag(ai)}.json")
    att = lambda ai: read(f"attack_g0_{ca.tag(ai)}.json")
    print(f"## Diagnostic D13: the group-0 anchor for f_real (points, paired over 15 graphs). hash {own_hash()}")
    gaps = [(ai, key, g) for ai in GRAPHS for key, g in vic(ai)["repro"].items()]
    bad = [t for t in gaps if t[2] > oc.EXACT]
    print(f"Reproduction of D12's reference arms: {len(bad)} of {len(gaps)} checks not exact" + ("  INSPECT BEFORE READING" if bad else ""))
    for ai, key, g in bad:
        print(f"  not exact: {ca.tag(ai)} {key} gap {g:.4f}")
    guard, share = {}, {}
    for ds in npr.META:
        c = cells(ds)
        acc = lambda kind, arm: arr([vic(ai)[kind]["acc"][arm] for ai in c])
        print(f"\n# {ds}")
        print_tables(c, vic)
        g = an.paired(acc("clean", "g0_cut") - acc("clean", "plain"))
        guard[ds] = be.guardrail(g)
        print(f"  PRIMARY clean guardrail g0_cut - plain {an.fmt(g)} -> {'MET' if guard[ds] else 'NOT MET'}")
        own = acc("aware_g0", "g0_cut")
        w = an.paired(own - acc("d8aware", "cosN_cut"))
        print(f"  win-back = g0_cut on its own cut-aware - cosN_cut on D8's cut-aware {an.fmt(w)} -> {lc.win_reading(w)}")
        drop = an.paired(acc("meta", "g0_cut") - own)
        print(f"  ordinary - own cut-aware {an.fmt(drop)} -> {ca.reading(drop)}")
        print(f"  own cut-aware - plain {an.fmt(an.paired(own - acc('aware_g0', 'plain')))}")
        for kind in ("clean", "meta", "d8aware", "aware_lpN"):
            print(f"  g0_cut - lpN_cut on {kind:9s} {an.fmt(an.paired(acc(kind, 'g0_cut') - acc(kind, 'lpN_cut')))}")
        blobs = [att(ai) for ai in c]
        share[ds] = float(np.mean([np.mean(bl["insert_group0"]) for bl in blobs if bl["insert_group0"]]))
        print(f"  attacker: insertions eligible when made {np.mean([np.mean(bl['insert_ok']) for bl in blobs if bl['insert_ok']]):.3f};"
              f" fresh insertions in group 0 {share[ds]:.3f}; eligible pair share (first refit) {np.mean([bl['refits'][0]['eligible_share'] for bl in blobs]):.3f};"
              f" flips at training nodes {np.mean([bl['touch_train'] for bl in blobs]):.0f}")
    print("\n## Pre-set readings")
    for ds in guard:
        print(f"{ds:9s} PRIMARY clean guardrail {'MET' if guard[ds] else 'NOT MET'}")
    print(f"Learner's prediction (Cora's clean guardrail passes): {'RIGHT' if guard.get('cora') else 'WRONG'}")
    for ds, s in share.items():
        print(f"Learner's prediction (under {PRED_SHARE:.0%} of the g0-aware attacker's fresh insertions in group 0), {ds}: "
              f"{s:.3f} -> {'RIGHT' if s < PRED_SHARE else 'WRONG'}")
    print(f"hash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    check("design size", len(GRAPHS) == 30)
    tm = torch.tensor([True, False, False, False])
    ei = torch.tensor([[0, 1, 2, 1, 2, 3], [1, 0, 1, 2, 3, 2]])
    check("fresh group-0 share by hand", fresh_group0_share([(1, 3, 1), (0, 3, 1), (1, 2, -1), (1, 2, 1)], ei, tm) == 0.5)
    ai = GRAPHS[0]
    ds, split, _ = ms.ATTACKS[ai]
    x, ei, y, trm, _, _ = ms.fu.load_data(ds)
    n, train_mask = x.size(0), trm[split]
    cos = ca.dense_cos(x)
    graph = ms.apply_flips(ei, n, flips_of(ai, "meta"))
    model, anchor = g0_model(cos, graph, n, train_mask)
    check("anchor equals the group-0 edge cosines", np.array_equal(np.sort(anchor), np.sort(model["s"][model["groups"] == 0])),
          f"n {len(anchor)}")
    pd = lc.dense_p(model, cos, train_mask)
    check("attacker's dense P equals the defence's per-edge P", np.array_equal(pd[model["u"], model["v"]], model["p"]),
          f"share {model['share']}")
    again, _ = g0_model(cos, graph, n, train_mask)
    check("the fit is deterministic", np.array_equal(again["p"], model["p"]))
    print(f"  group-0 edges cut on this graph: {int((model['p'][model['groups'] == 0] < CUT).sum())} of {len(anchor)}", flush=True)
    t0 = time.time()
    o = run_victim(0, kinds=REF_KINDS, write=False)
    check("reproduction: reference arms match D12 on clean, meta, d8aware, aware_lpN", all(g <= oc.EXACT for g in o["repro"].values()),
          json.dumps(o["repro"]) + f" {time.time() - t0:.0f}s")
    for k in REF_KINDS:
        print(f"  {k}: acc {json.dumps(o[k]['acc'])} g0 det {json.dumps(o[k]['det']['g0_cut'])} fresh g0 {o[k]['fresh_group0']}", flush=True)
    t0 = time.time()
    blob = run_attack(0, limit=2 * REFIT)
    ok = len(blob["flips"]) == 2 * REFIT and blob["changed"] <= 2 * REFIT and len(blob["insert_ok"]) > 0 and all(blob["insert_ok"])
    check("short g0-aware attack: 200 flips, at least one insertion, each eligible when made", ok,
          f"inserted {len(blob['insert_ok'])} in group 0 {np.mean(blob['insert_group0']) if blob['insert_group0'] else None}"
          f" refits {json.dumps(blob['refits'])} {time.time() - t0:.0f}s")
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
