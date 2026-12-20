"""Diagnostic D4: how much of the weighting gain comes from the order (which edge gets which weight).

For cosN and cos (text references, tuned settings) on the Amendment 16 Metattack graphs of Cora and Citeseer
(budgets 0 and 20%), the weight values are kept and their order is destroyed on purpose:
  real          the weights as computed (must reproduce D3 exactly)
  within        each node's incoming weights permuted among its own incoming edges (per-node totals, so mass, kept)
  global        undirected weights permuted across the graph (the multiset kept; order and totals destroyed)
  dose_<sigma>  key = rank / E + sigma * N(0, 1) on undirected edges; sorted weight values dealt out in key order
Descriptive only; no labels or flip records are used to build any weight.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/shuffle_check.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/shuffle_check.py --job 0      # CPU: 0..59 = graph x budget (0, 20%)
  python STEM-GNN/scripts/vgae_weighting/shuffle_check.py --analyze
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
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


oc = _load("oracle_check", "oracle_check.py")
npr, ms, tw, be, an, ps = oc.npr, oc.ms, oc.tw, oc.be, oc.an, oc.npr.ps

OUT = os.path.join(ms.fu.OUT, "shuffle_check")
BUDGETS = (0.0, ms.PRIMARY)
JOBS = [(ai, b) for ai in npr.ATTACKS for b in BUDGETS]
ARMS = ("cosN", "cos")
SIGMAS = (0.02, 0.05, 0.1, 0.2, 0.5)
REPEATS = 3
SEED = 52_000_000
PAYS_POINTS = 1.0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + oc.own_hash().encode()).hexdigest()[:16]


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


# ------------------------------------------------------------------ ways to destroy the order
def deal(values: np.ndarray, key: np.ndarray) -> np.ndarray:
    """The edge with the k-th smallest key gets the k-th smallest value (stable), so key = values returns values."""
    out = np.empty_like(values)
    out[np.argsort(key, kind="stable")] = np.sort(values, kind="stable")
    return out


def noisy_order(values: np.ndarray, sigma: float, rng) -> np.ndarray:
    return deal(values, rankdata(values) / len(values) + sigma * rng.standard_normal(len(values)))


def global_shuffle(values: np.ndarray, rng) -> np.ndarray:
    return values[rng.permutation(len(values))]


def within_node(values: np.ndarray, target: np.ndarray, rng) -> np.ndarray:
    """Permute values among the edges that share a target node; every node's total is kept."""
    keep = np.lexsort((np.arange(len(values)), target))
    mixed = np.lexsort((rng.random(len(values)), target))
    out = np.empty_like(values)
    out[mixed] = values[keep]
    return out


# ------------------------------------------------------------------ one graph
def controls(w: torch.Tensor, mask: torch.Tensor, back: torch.Tensor, target: np.ndarray, seed: int) -> dict:
    """name -> list of directed weight tensors (one per repeat)."""
    und = w[mask].numpy().astype(np.float64)
    to_dir = lambda u: torch.from_numpy(u).to(w.dtype)[back]
    out = {"real": [w]}
    rng = lambda r, k: np.random.default_rng(seed + 100 * r + k)
    out["within"] = [torch.from_numpy(within_node(w.numpy().astype(np.float64), target, rng(r, 1))).to(w.dtype) for r in range(REPEATS)]
    out["global"] = [to_dir(global_shuffle(und, rng(r, 2))) for r in range(REPEATS)]
    for i, s in enumerate(SIGMAS):
        out[f"dose_{s}"] = [to_dir(noisy_order(und, s, rng(r, 10 + i))) for r in range(REPEATS)]
    return out


def run_job(k: int) -> tuple:
    ai, budget = JOBS[k]
    ds, split, a = ms.ATTACKS[ai]
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)] if budget else []
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    tag = 100 * ai + int(round(100 * budget))  # D3's seeds
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + tag, 44_000_000 + tag, npr.N_POST_SEED + tag)
    _, back = be.undirected_view(graph, n)
    best = ms.best_settings(ds, split)
    target = graph[1].numpy()
    real_und, fake_und = original[mask].numpy(), ~original[mask].numpy()
    rows = {}
    for j, arm in enumerate(ARMS):
        cfg = best["cosB" if arm == "cosN" else arm]
        w = tw.edge_weight(scores[arm], cfg["floor"], cfg["power"])
        if not torch.allclose(w[mask][back], w, rtol=0, atol=1e-6):  # cosine of (u, v) vs (v, u) may differ in the last bit
            raise SystemExit(f"{arm}: weights are not symmetric, so undirected controls would change them")
        for name, ws in controls(w, mask, back, target, SEED + 10_000 * k + 1000 * j).items():
            accs, aucs = [], []
            for wc in ws:
                model, _ = tw.train(cell, wc, cfg, cfg["norm"] == "node")
                accs.append(ms.fx.acc(model(x, graph), y, cell["te"]))
                if budget and name != "within":
                    u = wc[mask].numpy()
                    aucs.append(float(ps.auc(u[real_und], u[fake_und])))
            rows[f"{arm}_{name}"] = {"accs": accs, "acc": float(np.mean(accs)), "auc": float(np.mean(aucs)) if aucs else None}
    d3 = oc.read(oc.job_name(ai, budget))["rows"]
    repro = {arm: abs(rows[f"{arm}_real"]["acc"] - d3[f"{arm}_{best['cosB' if arm == 'cosN' else arm]['norm']}"]["acc"]) for arm in ARMS}
    plain = ms.read(oc.job_name(ai, budget).replace("job_", "victim_"))["rows"]["plain"]["acc"]
    return oc.job_name(ai, budget), {"budget": budget, "rows": rows, "plain": plain, "repro_vs_d3": repro}


# ------------------------------------------------------------------ analysis
def analyze() -> None:
    cells = lambda ds: [ai for ai in npr.ATTACKS if ms.ATTACKS[ai][0] == ds]
    get = lambda ai, b: read(oc.job_name(ai, b))
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, b, key: arr([get(ai, b)["rows"][key]["acc"] for ai in cells(ds)])
    plain = lambda ds, b: arr([get(ai, b)["plain"] for ai in cells(ds)])
    print(f"## Diagnostic D4: order controls (points; paired over 15 graphs; random controls averaged over {REPEATS} repeats). hash {own_hash()}")
    print("O = real - within (order inside the average), M = within - global (per-node totals), U = global - plain")
    for ds in npr.META:
        for arm in ARMS:
            for b in BUDGETS:
                m = lambda key: 100 * acc(ds, b, f"{arm}_{key}").mean()
                print(f"\n{ds} {arm} {b:.0%}: plain {100 * plain(ds, b).mean():.2f}  real {m('real'):.2f}  within {m('within'):.2f}  global {m('global'):.2f}")
                d = lambda a_, b_: an.fmt(an.paired(a_ - b_))
                print(f"  O {d(acc(ds, b, f'{arm}_real'), acc(ds, b, f'{arm}_within'))}")
                print(f"  M {d(acc(ds, b, f'{arm}_within'), acc(ds, b, f'{arm}_global'))}")
                print(f"  U {d(acc(ds, b, f'{arm}_global'), plain(ds, b))}")
    print("\n## Dose-response at 20%: sigma, mean weight AUC (real vs inserted), mean accuracy, real - this (paired)")
    for ds in npr.META:
        for arm in ARMS:
            print(f"\n{ds} {arm}")
            auc = lambda key: np.mean([get(ai, ms.PRIMARY)["rows"][f"{arm}_{key}"]["auc"] for ai in cells(ds)])
            real = acc(ds, ms.PRIMARY, f"{arm}_real")
            print(f"  real      auc {auc('real'):.4f}  acc {100 * real.mean():.2f}")
            for s in SIGMAS:
                key = f"dose_{s}"
                print(f"  sigma {s:<4} auc {auc(key):.4f}  acc {100 * acc(ds, ms.PRIMARY, f'{arm}_{key}').mean():.2f}  real - this {an.fmt(an.paired(real - acc(ds, ms.PRIMARY, f'{arm}_{key}')))}")
            g = acc(ds, ms.PRIMARY, f"{arm}_global")
            print(f"  global    auc {auc('global'):.4f}  acc {100 * g.mean():.2f}")
            r = an.paired(real - acc(ds, ms.PRIMARY, f"{arm}_dose_{SIGMAS[0]}"))
            word = "DETECTION STILL PAYS NEAR THE TOP" if r["mean"] >= PAYS_POINTS and r["lo"] > 0 else "FLAT NEAR THE TOP"
            print(f"  reading (real - sigma {SIGMAS[0]} >= +{PAYS_POINTS:.0f} with lower CI > 0): {word}")
    gaps = max(v for ds in npr.META for ai in cells(ds) for b in BUDGETS for v in get(ai, b)["repro_vs_d3"].values())
    print(f"\n## Check: largest |real - D3| test accuracy: {gaps:.5f}\nhash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    rng = np.random.default_rng(5)
    v = np.round(rng.random(400), 2)  # ties on purpose
    target = rng.integers(0, 30, 400)
    check("deal with key = values returns the values", np.array_equal(deal(v, v), v))
    check("sigma 0 returns the real order", np.array_equal(noisy_order(v, 0.0, rng), v))
    for name, out in (("global", global_shuffle(v, rng)), ("dose 0.5", noisy_order(v, 0.5, rng))):
        check(f"{name} keeps the multiset of values", np.array_equal(np.sort(out), np.sort(v)))
    wn = within_node(v, target, rng)
    totals = lambda z: np.bincount(target, weights=z, minlength=30)
    check("within-node keeps every node's total and each node's values", np.allclose(totals(wn), totals(v), atol=1e-12)
          and all(np.array_equal(np.sort(wn[target == t]), np.sort(v[target == t])) for t in range(30)))
    check("within-node changes the order", not np.array_equal(wn, v))
    c = [np.corrcoef(v, noisy_order(v, s, np.random.default_rng(1)))[0, 1] for s in (0.02, 0.2, 5.0)]
    check("more noise, less order", c[0] > c[1] > c[2], f"{np.round(c, 3)}")
    t0 = time.time()
    name, blob = run_job(JOBS.index((npr.ATTACKS[0], ms.PRIMARY)))
    check(f"{name}: real reproduces D3 exactly", all(g <= oc.EXACT for g in blob["repro_vs_d3"].values()),
          f"{blob['repro_vs_d3']} " + json.dumps({k: (round(r['acc'], 4), None if r['auc'] is None else round(r['auc'], 4)) for k, r in blob["rows"].items()})
          + f" plain {blob['plain']:.4f} {time.time() - t0:.0f}s")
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
