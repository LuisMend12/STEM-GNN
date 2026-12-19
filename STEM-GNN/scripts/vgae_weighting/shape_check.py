"""Shape check after Amendment 16 (descriptive only, no tests): where the Bayesian weight (cosB) and the raw text
cosine (cos) put their weight. Both arms read node text; this is a reference diagnostic, not a structure-only claim.

Question: cosB ranks edges exactly like cos, yet loses to it, most under the attack that sees the weights. Does
cosB's S-shaped curve give attacker-useful edges MORE weight than cos (saturation), or does it lose by cutting
real edges (calibration)? Readings are fixed in the protocol (Amendment 16, shape check) before any run.

Part C (clean graph, every dataset and split; the exact cosB lookup of the adaptive run with seed 0):
  share         real share the model infers on the clean graph (truly 1)
  c95           smallest cosine with P(real) >= .95, and the share of real edges / harmful pairs above it
  harmful pairs random non-edges whose endpoints have different labels (the attacker knows labels in Part A);
                "top" = the 1% of them with the highest cosine, the ones a weight-aware attacker can use most
  weights       relative weight = tuned weight / mean tuned weight on the clean graph (as in training)
Part M (Cora, Citeseer; every Metattack graph at 20%; scores rebuilt exactly as the victim runs did):
  mass_fake     share of all edge weight that sits on inserted edges (plain SAGE: share of edges)
  cut_real      share of original edges with relative weight below CUT
  The rebuilt cosB AUC must match the saved victim file, or the run stops.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/shape_check.py --cell 0     # 0..8 = dataset x split
  python STEM-GNN/scripts/vgae_weighting/shape_check.py --report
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ms = _load("metattack_sage", "metattack_sage.py")
tw, be, ps = ms.tw, ms.be, ms.ps

OUT = os.path.join(ms.fu.OUT, "shape_check")
CELLS = list(itertools.product(ms.DATASETS, ms.SPLITS))
ARMS = ("cos", "cosB")
META_DS = ("cora", "citeseer")  # Pubmed has no Metattack (gate plan "none"); ms.max_budget would exit on it
N_CAND, CAND_SEED = 200_000, 47_000_000
TOP = 0.01   # top share of harmful pairs by cosine
CUT = 0.25   # relative weight below which a real edge counts as cut
SAT = 0.95   # P(real) level that counts as saturated
REAL_Q = (0.05, 0.25, 0.50)
HARM_Q = (0.50, 0.90, 0.99, 0.999)


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ms.own_hash().encode()).hexdigest()[:16]


def relative(score, cfg, scale):
    return (tw.edge_weight(score, cfg["floor"], cfg["power"]) / scale).double().numpy()


def clean_part(ds, split, x, ei, y):
    """Part C: the cosB lookup of adaptive run (ds, split, seed 0) and where both arms put weight."""
    n = x.size(0)
    seed = ms.seed_of("adapt", ds, split, 0)
    mask, _ = be.undirected_view(ei, n)
    adj = ps.adjacency(ei, n)
    u, v = ps.random_pairs(adj, tw.N_PAIRS, 45_000_000 + seed)
    s = be.text_score(x, ei)[mask].numpy()
    p, share = tw.anchored_posterior(s, be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy(), 46_000_000 + seed)
    lookup = ms.CosLookup(s, p)
    fns = {"cos": ms.cos_score, "cosB": lookup}
    best = ms.best_settings(ds, split)
    cu, cv = ps.random_pairs(adj, N_CAND, CAND_SEED + seed)
    cand = torch.from_numpy(np.stack([cu, cv]))
    harm = (y[cand[0]] != y[cand[1]]).numpy()
    ccos = be.text_score(x, cand).double().numpy()
    hcos = ccos[harm]
    harm_idx = np.flatnonzero(harm)
    top = np.zeros(len(ccos), dtype=bool)
    top[harm_idx[np.argsort(-ccos[harm_idx], kind="stable")[: max(1, int(round(TOP * len(harm_idx))))]]] = True
    sat = lookup.xs[lookup.ys >= SAT]
    c95 = float(sat.min()) if len(sat) else None
    out = {"share": share, "c95": c95,
           "real_above_c95": float((s >= c95).mean()) if c95 is not None else 0.0,
           "harm_above_c95": float((hcos >= c95).mean()) if c95 is not None else 0.0,
           "settings": {a: {k: best[a][k] for k in ("floor", "power", "norm")} for a in ARMS}, "arms": {}, "curve": []}
    scales = {}
    for arm in ARMS:
        cfg = best[arm]
        scales[arm] = tw.edge_weight(fns[arm](x, ei), cfg["floor"], cfg["power"]).mean()
        wr = relative(fns[arm](x, ei), cfg, scales[arm])
        wc = relative(fns[arm](x, cand), cfg, scales[arm])
        med = float(np.median(wr))
        out["arms"][arm] = {"real_median": med, "cut_real": float((wr < CUT).mean()),
                            "harm_mean": float(wc[harm].mean()), "top_mean": float(wc[top].mean()),
                            "top_over_real_median": float(wc[top].mean() / med)}
    points = [("real", q, float(np.quantile(s, q))) for q in REAL_Q] + [("harm", q, float(np.quantile(hcos, q))) for q in HARM_Q]
    for kind, q, c in points:
        row = {"kind": kind, "q": q, "c": c, "p_real": float(np.interp(c, lookup.xs, lookup.ys))}
        for arm in ARMS:
            base = min(max(c, 0.0), 1.0) if arm == "cos" else row["p_real"]
            cfg = best[arm]
            row["w_" + arm] = float((cfg["floor"] + (1 - cfg["floor"]) * base ** cfg["power"]) / scales[arm])
        out["curve"].append(row)
    return out


def metattack_part(ds, split, x, ei, y):
    """Part M: weight on inserted edges in every Metattack graph of this split at the primary budget."""
    n = x.size(0)
    best = ms.best_settings(ds, split)
    rows = []
    for a in range(ms.N_SEEDS[ds]):
        ai = ms.ATTACKS.index((ds, split, a))
        flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"]
        graph = ms.apply_flips(ei, n, flips[: ms.n_flips(ei, ms.PRIMARY)])
        tag = 100 * ai + int(round(100 * ms.PRIMARY))
        scores, _ = ms.edge_scores(x, graph, n, 43_000_000 + tag, 44_000_000 + tag)
        original = torch.isin(graph[0] * n + graph[1], ei[0] * n + ei[1])
        mask, _ = be.undirected_view(graph, n)
        saved = ms.read(f"victim_{ds}_s{split}_a{a}_b{int(round(100 * ms.PRIMARY))}.json")["detection"]["cosB"]["auc"]
        real, fake = original[mask].numpy(), ~original[mask].numpy()
        rebuilt = float(ps.auc(scores["cosB"][mask].numpy()[real], scores["cosB"][mask].numpy()[fake]))
        if abs(rebuilt - saved) > 1e-6:
            raise SystemExit(f"{ds} s{split} a{a}: rebuilt cosB AUC {rebuilt} != saved {saved}")
        harmful = (y[graph[0]] != y[graph[1]]) & ~original
        row = {"a": a, "plain": {"mass_fake": float((~original).float().mean())}}
        for arm in ARMS:
            cfg = best[arm]
            w = tw.edge_weight(scores[arm], cfg["floor"], cfg["power"])
            w = w / w.mean()
            row[arm] = {"mass_fake": float(w[~original].sum() / w.sum()),
                        "mass_harmful": float(w[harmful].sum() / w.sum()),
                        "cut_real": float((w[original] < CUT).float().mean()),
                        "fake_over_real": float(w[~original].mean() / w[original].mean())}
        rows.append(row)
    return rows


def run_cell(index):
    ds, split = CELLS[index]
    t0 = time.time()
    x, ei, y, *_ = ms.fu.load_data(ds)
    blob = {"hash": own_hash(), "clean": clean_part(ds, split, x, ei, y),
            "metattack": metattack_part(ds, split, x, ei, y) if ds in META_DS else None}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"cell_{ds}_s{split}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({**blob, "seconds": round(time.time() - t0, 1)}, f)
    os.replace(path + ".tmp", path)
    print(f"done {ds} s{split} {time.time() - t0:.0f}s", flush=True)


def load_cells():
    data = {}
    for ds, split in CELLS:
        with open(os.path.join(OUT, f"cell_{ds}_s{split}.json")) as f:
            blob = json.load(f)
        if blob["hash"] != own_hash():
            raise SystemExit(f"cell {ds} s{split} comes from other code")
        data[ds, split] = blob
    return data


def report():
    data = load_cells()
    print("# Shape check after Amendment 16 (descriptive, text arms are references). hash", own_hash())
    print("\n## Part C: clean graph, cosB lookup of the adaptive runs (seed 0)")
    for (ds, split), b in data.items():
        c = b["clean"]
        c95 = "none" if c["c95"] is None else f"{c['c95']:.3f}"
        print(f"{ds:9s} s{split} inferred real share {c['share']:.3f} (true 1) | P(real)>={SAT} from cos {c95}: "
              f"real edges above {c['real_above_c95']:.2f}, harmful pairs above {c['harm_above_c95']:.4f}")
        for arm in ARMS:
            r = c["arms"][arm]
            st = c["settings"][arm]
            print(f"    {arm:4s} floor {st['floor']:.3f} power {st['power']:.2f} norm {st['norm']:6s} | real median {r['real_median']:.2f} "
                  f"cut<{CUT} {r['cut_real']:.3f} | harmful mean {r['harm_mean']:.3f} top{int(100 * TOP)}% {r['top_mean']:.3f} "
                  f"(x{r['top_over_real_median']:.2f} of real median)")
    print("\n## Part C: the curve (cosine c, P(real), relative weight of cos and cosB at quantiles of real edges and harmful pairs)")
    for (ds, split), b in data.items():
        print(f"{ds:9s} s{split}")
        for r in b["clean"]["curve"]:
            print(f"    {r['kind']:4s} q{r['q']:<5g} c {r['c']:.3f}  P(real) {r['p_real']:.3f}  w_cos {r['w_cos']:.3f}  w_cosB {r['w_cosB']:.3f}")
    print("\n## Part M: Metattack graphs at 20% (mean over attack seeds)")
    for (ds, split), b in data.items():
        if not b["metattack"]:
            continue
        rows = b["metattack"]
        m = lambda arm, k: np.mean([r[arm][k] for r in rows])
        print(f"{ds:9s} s{split} weight mass on inserted edges: plain {m('plain', 'mass_fake'):.3f} cos {m('cos', 'mass_fake'):.3f} "
              f"cosB {m('cosB', 'mass_fake'):.3f} | on harmful inserted: cos {m('cos', 'mass_harmful'):.3f} cosB {m('cosB', 'mass_harmful'):.3f} "
              f"| real edges cut: cos {m('cos', 'cut_real'):.3f} cosB {m('cosB', 'cut_real'):.3f}")
    readings(data)


def readings(data):
    sat = sum(b["clean"]["arms"]["cosB"]["top_mean"] > b["clean"]["arms"]["cos"]["top_mean"] for b in data.values())
    cut = sum(b["clean"]["arms"]["cosB"]["cut_real"] > b["clean"]["arms"]["cos"]["cut_real"] for b in data.values())
    meta = [b["metattack"] for b in data.values() if b["metattack"]]
    mass = sum(np.mean([r["cosB"]["mass_fake"] for r in rows]) > np.mean([r["cos"]["mass_fake"] for r in rows]) for rows in meta)
    mcut = sum(np.mean([r["cosB"]["cut_real"] for r in rows]) > np.mean([r["cos"]["cut_real"] for r in rows]) for rows in meta)
    print("\n## Pre-stated readings")
    print(f"Saturation (cosB gives the top harmful pairs more weight than cos): {sat}/{len(data)} cells -> "
          + ("SUPPORTED" if sat >= 7 else "NOT SUPPORTED" if sat <= 2 else "MIXED"))
    print(f"Over-cutting (cosB cuts more real edges than cos, clean graph): {cut}/{len(data)} cells -> "
          + ("SUPPORTED" if cut >= 7 else "NOT SUPPORTED" if cut <= 2 else "MIXED"))
    print(f"Metattack: cosB leaves more weight on inserted edges than cos in {mass}/{len(meta)} cells; cuts more real edges in {mcut}/{len(meta)}")


def selfcheck():
    ds, split = "cora", 0
    x, ei, y, *_ = ms.fu.load_data(ds)
    c = clean_part(ds, split, x, ei, y)
    assert 0 < c["share"] <= 1, c["share"]
    p_curve = [r["p_real"] for r in sorted(c["curve"], key=lambda r: r["c"])]
    assert all(a <= b + 1e-9 for a, b in zip(p_curve, p_curve[1:])), "P(real) must rise with the cosine"
    for arm in ARMS:
        assert abs(c["arms"][arm]["real_median"]) > 0
    rows = metattack_part(ds, split, x, ei, y)  # stops unless every rebuilt cosB AUC equals the saved victim file
    assert all(0 < r["plain"]["mass_fake"] < 1 for r in rows)
    print("SELFCHECK PASSED", own_hash(), json.dumps({"share": c["share"], "c95": c["c95"], "arms": c["arms"]}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", type=int)
    p.add_argument("--report", action="store_true")
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.report:
        report()
    elif args.cell is not None:
        run_cell(args.cell)


if __name__ == "__main__":
    main()
