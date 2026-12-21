"""Diagnostic D6: a plain cosine cutoff baseline for D5's hard cut (descriptive).

Every arm: 0/1 edge weights, node normalisation, cosB's tuned SAGE settings; only the set of kept edges differs.
  q<p>        drop the lowest p% of undirected edges by cosine (model-free fixed fraction)
  t0.1        drop edges with cosine < 0.1 (GNNGuard's default threshold)
  match_cosN  drop as many lowest-cosine edges as cosN cuts at P(real) < 0.5 (same count, cosine order)
  match_cosB  the same for cosB (cosB's P is monotone in cosine, so this should equal cosB's cut up to ties)
  cosN_cut / cosB_cut  D5's cut0.5_node arms, retrained here (must reproduce D5 exactly)
Text references; no labels or flip records are used to build any weight.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/cos_cut.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/cos_cut.py --job 0      # CPU: 0..59 = graph x budget (0, 20%)
  python STEM-GNN/scripts/vgae_weighting/cos_cut.py --analyze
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


mf = _load("mass_fix", "mass_fix.py")
oc, npr, ms, tw, be, an, fx = mf.oc, mf.npr, mf.ms, mf.tw, mf.be, mf.an, mf.fx

OUT = os.path.join(ms.fu.OUT, "cos_cut")
BUDGETS = mf.BUDGETS
JOBS = mf.JOBS
QUANTS = (5, 10, 15, 20, 25)
FIXED = 0.1
CUT = 0.5
BASELINES = tuple(f"q{q}" for q in QUANTS) + ("t0.1", "match_cosN", "match_cosB")
ARMS = BASELINES + ("cosN_cut", "cosB_cut")
ADDS_POINTS = 1.0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + mf.own_hash().encode()).hexdigest()[:16]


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


# ------------------------------------------------------------------ kept-edge sets on undirected edges
def lowest(values: np.ndarray, k: int) -> np.ndarray:
    """Boolean keep-mask that drops the k lowest values (stable order on ties)."""
    keep = np.ones(len(values), dtype=bool)
    keep[np.argsort(values, kind="stable")[:k]] = False
    return keep


def keep_sets(cos_u: np.ndarray, p_n: np.ndarray, p_b: np.ndarray) -> dict:
    sets = {f"q{q}": lowest(cos_u, int(round(q / 100 * len(cos_u)))) for q in QUANTS}
    sets["t0.1"] = cos_u >= FIXED
    sets["match_cosN"] = lowest(cos_u, int((p_n < CUT).sum()))
    sets["match_cosB"] = lowest(cos_u, int((p_b < CUT).sum()))
    sets["cosN_cut"], sets["cosB_cut"] = p_n >= CUT, p_b >= CUT
    return sets


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


# ------------------------------------------------------------------ one graph
def run_job(k: int) -> tuple:
    ai, budget = JOBS[k]
    ds, split, a = ms.ATTACKS[ai]
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)] if budget else []
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    tag = 100 * ai + int(round(100 * budget))  # D3's seeds
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + tag, 44_000_000 + tag, npr.N_POST_SEED + tag)
    _, back = be.undirected_view(graph, n)
    cfg = ms.best_settings(ds, split)["cosB"]
    raw = be.text_score(x, graph)[mask].numpy()  # unclamped, the order cosB was fitted on (clamping ties negatives at 0)
    sets = keep_sets(raw, scores["cosN"][mask].numpy(), scores["cosB"][mask].numpy())
    real = original[mask].numpy()
    rows = {}
    for arm in ARMS:
        w = torch.from_numpy(sets[arm].astype(np.float32))[back]
        model, val = mf.train(cell, w, cfg, "node")
        cut = ~sets[arm]
        rows[arm] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"]), "cut": int(cut.sum()),
                     "cut_inserted_share": float((~real[cut]).mean()) if cut.any() else None,
                     "real_kept": float(sets[arm][real].mean())}
    d5 = mf.read(oc.job_name(ai, budget))["rows"]
    repro = {b: abs(rows[f"{b}_cut"]["acc"] - d5[f"{b}_cut0.5_node"]["acc"]) for b in ("cosN", "cosB")}
    plain = ms.read(oc.job_name(ai, budget).replace("job_", "victim_"))["rows"]["plain"]["acc"]
    overlap = {"cosN_vs_match": jaccard(~sets["cosN_cut"], ~sets["match_cosN"]),
               "cosB_vs_match": jaccard(~sets["cosB_cut"], ~sets["match_cosB"])}
    return oc.job_name(ai, budget), {"budget": budget, "rows": rows, "plain": plain, "repro_vs_d5": repro,
                                     "overlap": overlap, "edges": int(mask.sum()),
                                     "match_cosB_equal": bool(np.array_equal(sets["match_cosB"], sets["cosB_cut"]))}


# ------------------------------------------------------------------ analysis
def analyze() -> None:
    cells = lambda ds: [ai for ai in npr.ATTACKS if ms.ATTACKS[ai][0] == ds]
    get = lambda ai, b: read(oc.job_name(ai, b))
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, b, arm: arr([get(ai, b)["rows"][arm]["acc"] for ai in cells(ds)])
    print(f"## Diagnostic D6: plain cosine cutoff vs the Bayesian cut (0/1 weights, node normalisation; points, paired over 15 graphs). hash {own_hash()}")
    verdicts = {}
    for ds in npr.META:
        g20 = [get(ai, ms.PRIMARY) for ai in cells(ds)]
        mean = lambda arm, key: np.mean([x["rows"][arm][key] for x in g20 if x["rows"][arm][key] is not None])
        print(f"\n{ds}: plain 20% {100 * arr([x['plain'] for x in g20]).mean():.2f}")
        print(f"  {'arm':11s} {'20%':>6s} {'clean':>6s}  cut edges  inserted share of cut  real kept   cosN_cut - arm (20%)")
        cosn = acc(ds, ms.PRIMARY, "cosN_cut")
        beats_all, near = True, []
        for arm in ARMS:
            a20, a0 = acc(ds, ms.PRIMARY, arm), acc(ds, 0.0, arm)
            line = f"  {arm:11s} {100 * a20.mean():6.2f} {100 * a0.mean():6.2f}  {mean(arm, 'cut'):9.0f}  {mean(arm, 'cut_inserted_share'):21.3f}  {mean(arm, 'real_kept'):9.3f}"
            if arm in BASELINES and arm != "match_cosB" and arm != "t0.1":
                r = an.paired(cosn - a20)
                beats_all &= r["mean"] >= ADDS_POINTS and r["lo"] > 0
                if r["hi"] < ADDS_POINTS:
                    near.append(arm)
                line += f"   {an.fmt(r)}"
            elif arm in ("match_cosB", "t0.1", "cosB_cut"):
                line += f"   {an.fmt(an.paired(cosn - a20))}"
            print(line)
        c = an.paired(acc(ds, 0.0, "cosN_cut") - acc(ds, 0.0, "match_cosN"))
        print(f"  clean: cosN_cut - match_cosN {an.fmt(c)}")
        ov = np.mean([x["overlap"]["cosN_vs_match"] for x in g20]), np.mean([x["overlap"]["cosB_vs_match"] for x in g20])
        print(f"  overlap (Jaccard) of cut sets: cosN vs match_cosN {ov[0]:.3f}; cosB vs match_cosB {ov[1]:.3f}")
        verdicts[ds] = "ADDS" if beats_all else ("NO ADDED VALUE (within 1 point of " + ", ".join(near) + ")" if near else "MIXED")
    print("\n## Pre-set reading (cosN cut vs match_cosN and every q cutoff; q chosen after the fact favours the baseline)")
    for ds, v in verdicts.items():
        print(f"{ds:9s} {v}")
    both = all(v == "ADDS" for v in verdicts.values())
    print("The Bayesian model adds over a plain cosine cutoff:", "YES" if both else "NOT ESTABLISHED")
    gaps = {b: max(get(ai, bud)["repro_vs_d5"][b] for ds in npr.META for ai in cells(ds) for bud in BUDGETS) for b in ("cosN", "cosB")}
    same = sum(get(ai, bud)["match_cosB_equal"] for ds in npr.META for ai in cells(ds) for bud in BUDGETS)
    print(f"\n## Check: largest |cut - D5| test accuracy: {gaps}; match_cosB equals cosB's cut on {same}/{len(JOBS)} graphs\nhash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    v = np.array([0.5, 0.1, 0.9, 0.1, 0.3])
    check("lowest drops the k lowest, stable on ties", lowest(v, 2).tolist() == [True, False, True, False, True])
    p_b = np.array([0.7, 0.2, 0.95, 0.3, 0.6])  # monotone in v
    s = keep_sets(v, np.array([0.9, 0.1, 0.9, 0.8, 0.2]), p_b)
    check("match_cosB equals cosB's cut when P is monotone in cosine", np.array_equal(s["match_cosB"], s["cosB_cut"]))
    check("match_cosN cuts as many edges as cosN", (~s["match_cosN"]).sum() == (~s["cosN_cut"]).sum())
    t0 = time.time()
    name, blob = run_job(JOBS.index((npr.ATTACKS[0], ms.PRIMARY)))
    check(f"{name}: cosN and cosB cuts reproduce D5 exactly", all(g <= oc.EXACT for g in blob["repro_vs_d5"].values()),
          f"{blob['repro_vs_d5']} " + json.dumps({k: (round(r['acc'], 4), r['cut']) for k, r in blob['rows'].items()})
          + f" overlap {json.dumps(blob['overlap'])} {time.time() - t0:.0f}s")
    check("match_cosB cuts the same number as cosB", blob["rows"]["match_cosB"]["cut"] == blob["rows"]["cosB_cut"]["cut"],
          f"same set: {blob['match_cosB_equal']}")
    check("design size", len(JOBS) == 60)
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
