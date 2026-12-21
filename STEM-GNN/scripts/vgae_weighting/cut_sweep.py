"""Diagnostic D7: does the Bayesian cut adapt how many edges it cuts as the attack grows? (descriptive)

D6's arms (0/1 edge weights, node normalisation, cosB's tuned SAGE settings) on all of D3's 180 graphs:
30 Cora/Citeseer Metattack graphs x budgets 0, 5, 10, 15, 20, 25%.
  q<p>        drop the lowest p% of undirected edges by raw cosine (fixed fraction, blind to the budget)
  match_cosN  drop as many lowest-cosine edges as cosN cuts (same count, cosine order)
  cosN_cut / cosB_cut  keep edges with P(real) >= 0.5
  (t0.1 and match_cosB are carried along from D6's keep_sets.)
Text references; no labels or flip records are used to build any weight.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/cut_sweep.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/cut_sweep.py --job 0      # CPU: 0..179 = graph x budget
  python STEM-GNN/scripts/vgae_weighting/cut_sweep.py --analyze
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


cc = _load("cos_cut", "cos_cut.py")
mf, oc, npr, ms, tw, be, an, fx = cc.mf, cc.oc, cc.npr, cc.ms, cc.tw, cc.be, cc.an, cc.fx

OUT = os.path.join(ms.fu.OUT, "cut_sweep")
BUDGETS = oc.BUDGETS  # 0, 5, 10, 15, 20, 25%
JOBS = [(ai, b) for ai in npr.ATTACKS for b in BUDGETS]
D6_BUDGETS = cc.BUDGETS  # 0 and 20%: D6 saved these graphs
ARMS = cc.ARMS
FIXED = tuple(f"q{q}" for q in cc.QUANTS)
WITHIN = 1.0  # points: a fixed fraction "matches" at a budget if the upper CI of (cosN_cut - q) < +1
AHEAD = 1.0   # points: cosN_cut is "ahead" of q at a budget if mean >= +1 and lower CI > 0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + cc.own_hash().encode()).hexdigest()[:16]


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
def reproduction(ai: int, budget: float, rows: dict, tuned_acc: float, norm: str) -> dict:
    """|this run - saved run|: tuned cosN vs D3 at every budget; the cut arms vs D6 at 0 and 20%."""
    d3 = oc.read(oc.job_name(ai, budget))["rows"]
    gaps = {"cosN_tuned_vs_d3": abs(tuned_acc - d3[f"cosN_{norm}"]["acc"])}
    if budget in D6_BUDGETS:
        d6 = cc.read(oc.job_name(ai, budget))["rows"]
        for arm in ARMS:
            gaps[f"{arm}_vs_d6"] = abs(rows[arm]["acc"] - d6[arm]["acc"])
    return gaps


def run_job(k: int) -> tuple:
    ai, budget = JOBS[k]
    ds, split, a = ms.ATTACKS[ai]
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)] if budget else []
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    tag = 100 * ai + int(round(100 * budget))  # D3's seeds
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + tag, 44_000_000 + tag, npr.N_POST_SEED + tag)
    _, back = be.undirected_view(graph, n)
    cfg = ms.best_settings(ds, split)["cosB"]
    raw = be.text_score(x, graph)[mask].numpy()  # unclamped, as in D6
    sets = cc.keep_sets(raw, scores["cosN"][mask].numpy(), scores["cosB"][mask].numpy())
    real = original[mask].numpy()
    rows = {}
    for arm in ARMS:
        w = torch.from_numpy(sets[arm].astype(np.float32))[back]
        model, val = mf.train(cell, w, cfg, "node")
        cut = ~sets[arm]
        rows[arm] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"]), "cut": int(cut.sum()),
                     "cut_inserted": int((~real[cut]).sum()),
                     "real_kept": float(sets[arm][real].mean())}
    soft = tw.edge_weight(scores["cosN"], cfg["floor"], cfg["power"])
    model, _ = mf.train(cell, soft, cfg, cfg["norm"])
    tuned_acc = fx.acc(model(x, graph), y, cell["te"])
    plain = ms.read(oc.job_name(ai, budget).replace("job_", "victim_"))["rows"]["plain"]["acc"]
    onode = oc.read(oc.job_name(ai, budget))["rows"]["oNode"]["acc"]
    return oc.job_name(ai, budget), {"budget": budget, "rows": rows, "plain": plain, "oNode": onode,
                                     "edges": int(mask.sum()), "inserted": int((~real).sum()),
                                     "repro": reproduction(ai, budget, rows, tuned_acc, cfg["norm"])}


# ------------------------------------------------------------------ pre-set reading
def reading(diffs: dict) -> tuple:
    """diffs[q][b] = paired summary of (cosN_cut - q) at budget b. Returns (verdict, matching qs)."""
    matches = [q for q in FIXED if all(diffs[q][b]["hi"] < WITHIN for b in BUDGETS)]
    if matches:
        return "NO ADDED VALUE (a fixed fraction is within 1 point at every budget)", matches
    attacked = [b for b in BUDGETS if b > 0]  # clean losses alone do not count as adapting to the attack
    beaten = all(any(diffs[q][b]["mean"] >= AHEAD and diffs[q][b]["lo"] > 0 for b in attacked) for q in FIXED)
    return ("ADAPTS (every tested fixed fraction trails by >= 1 point at some attacked budget)" if beaten else "MIXED"), []


# ------------------------------------------------------------------ analysis
def analyze() -> None:
    cells = lambda ds: [ai for ai in npr.ATTACKS if ms.ATTACKS[ai][0] == ds]
    get = lambda ai, b: read(oc.job_name(ai, b))
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, b, arm: arr([get(ai, b)["rows"][arm]["acc"] for ai in cells(ds)])
    pct = lambda b: f"{b:.0%}"
    print(f"## Diagnostic D7: the cut vs fixed fractions at every budget (0/1 weights, node normalisation; points, paired over 15 graphs). hash {own_hash()}")
    verdicts = {}
    for ds in npr.META:
        print(f"\n{ds}: mean test accuracy")
        print("  " + f"{'arm':11s}" + "".join(f"{pct(b):>8s}" for b in BUDGETS))
        for arm in ("plain", "oNode"):
            print("  " + f"{arm:11s}" + "".join(f"{100 * arr([get(ai, b)[arm] for ai in cells(ds)]).mean():8.2f}" for b in BUDGETS))
        for arm in ARMS:
            print("  " + f"{arm:11s}" + "".join(f"{100 * acc(ds, b, arm).mean():8.2f}" for b in BUDGETS))
        mean_of = lambda b, f: np.mean([f(get(ai, b)) for ai in cells(ds)])
        print("  edges cut / inserted present / inserted among cosN's cut")
        for b in BUDGETS:
            print(f"    {pct(b):>4s}  cosN cuts {mean_of(b, lambda x: x['rows']['cosN_cut']['cut']):6.0f}"
                  f"  inserted {mean_of(b, lambda x: x['inserted']):5.0f}"
                  f"  inserted in cosN's cut {mean_of(b, lambda x: x['rows']['cosN_cut']['cut_inserted']):5.0f}"
                  f"  ({100 * mean_of(b, lambda x: x['rows']['cosN_cut']['cut'] / x['edges']):.1f}% of edges)")
        print("  cosN_cut - arm, by budget")
        diffs = {}
        cosn = {b: acc(ds, b, "cosN_cut") for b in BUDGETS}
        for arm in FIXED + ("match_cosN", "cosB_cut"):
            diffs[arm] = {b: an.paired(cosn[b] - acc(ds, b, arm)) for b in BUDGETS}
            print(f"    {arm:11s}" + "  ".join(f"{pct(b)} {an.fmt(diffs[arm][b])}" for b in BUDGETS))
        best = {b: max(FIXED, key=lambda q: acc(ds, b, q).mean()) for b in BUDGETS}
        env = "  ".join(f"{pct(b)} {best[b]} {an.fmt(an.paired(cosn[b] - acc(ds, b, best[b])))}" for b in BUDGETS)
        print(f"  vs the best q chosen after the fact per budget (favours the baseline): {env}")
        verdicts[ds] = reading(diffs)
    print("\n## Pre-set reading (cosN_cut vs each fixed fraction q5..q25 across 0-25%)")
    for ds, (v, m) in verdicts.items():
        print(f"{ds:9s} {v}" + (f": {', '.join(m)}" if m else ""))
    print("The cut adapts the count where a tested fixed fraction (q5-q25) cannot:",
          "YES" if all(v.startswith("ADAPTS") for v, _ in verdicts.values()) else "NOT ESTABLISHED")
    gaps = {}
    for ds in npr.META:
        for ai in cells(ds):
            for b in BUDGETS:
                for key, g in get(ai, b)["repro"].items():
                    gaps[key] = max(gaps.get(key, 0.0), g)
    worst_d6 = max(g for key, g in gaps.items() if key.endswith("_vs_d6"))
    print(f"\n## Check: largest |tuned cosN - D3| {gaps['cosN_tuned_vs_d3']:.4f}; largest |arm - D6| at 0/20% {worst_d6:.4f}\nhash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def fake(mean: float, lo: float, hi: float) -> dict:
    return {"mean": mean, "lo": lo, "hi": hi}


def selfcheck() -> None:
    t_all = time.time()
    check("design size", len(JOBS) == 180 and len(BUDGETS) == 6)
    near = {q: {b: fake(0.0, -0.5, 0.5) for b in BUDGETS} for q in FIXED}
    check("reading: a q within 1 point everywhere -> NO ADDED VALUE", reading(near)[0].startswith("NO ADDED"))
    ahead = {q: {b: fake(2.0, 1.0, 3.0) if b == BUDGETS[1 + i] else fake(0.0, -2.0, 2.0)
                 for b in BUDGETS} for i, q in enumerate(FIXED)}
    check("reading: each q trails at some attacked budget -> ADAPTS", reading(ahead)[0].startswith("ADAPTS"))
    clean_only = {q: {b: fake(2.0, 1.0, 3.0) if b == 0.0 else fake(0.0, -2.0, 2.0) for b in BUDGETS} for q in FIXED}
    check("reading: trailing only on the clean graph -> MIXED", reading(clean_only)[0] == "MIXED")
    flat = {q: {b: fake(0.5, -1.0, 2.0) for b in BUDGETS} for q in FIXED}
    check("reading: neither -> MIXED", reading(flat)[0] == "MIXED")
    for b in (ms.PRIMARY, 0.10):  # one D6 budget (exact reproduction of every arm) and one new budget
        t0 = time.time()
        name, blob = run_job(JOBS.index((npr.ATTACKS[0], b)))
        check(f"{name}: reproduces D3 (and D6 at 0/20%) exactly", all(g <= oc.EXACT for g in blob["repro"].values()),
              json.dumps({k: round(g, 6) for k, g in blob["repro"].items()}) + " "
              + json.dumps({k: (round(r["acc"], 4), r["cut"]) for k, r in blob["rows"].items()}) + f" {time.time() - t0:.0f}s")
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
