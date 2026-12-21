"""Diagnostic D5: two fixes for the mass bottleneck found in D3 (exploratory, descriptive).

(1) Hard cut: w = 1 if P(real) >= tau else 0 (or the soft weight above the cut), so inserted edges below the cut get
    exactly 0, as the oracle's do.
(2) Trust mass: neighbour volume mass_i = S_i / (S_i + kappa), S_i = node i's total weight after the global mean
    rescale (roughly "how many trusted friends"), in place of S_i / degree_i (degree) or 1 (node).
Bases cosB and cosN (text references), cosB's tuned SAGE settings, D3's graphs, seeds and scores.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/mass_fix.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/mass_fix.py --job 0      # CPU: 0..59 = graph x budget (0, 20%)
  python STEM-GNN/scripts/vgae_weighting/mass_fix.py --analyze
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


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


oc = _load("oracle_check", "oracle_check.py")
npr, ms, tw, be, an, fx = oc.npr, oc.ms, oc.tw, oc.be, oc.an, oc.fx

OUT = os.path.join(ms.fu.OUT, "mass_fix")
BUDGETS = (0.0, ms.PRIMARY)
JOBS = [(ai, b) for ai in npr.ATTACKS for b in BUDGETS]
BASES = ("cosB", "cosN")
TAUS = (0.5, 0.9)
KAPPAS = (0.5, 1.0, 2.0)
CUT_TRUST_TAU, CUT_TRUST_KAPPA, ORACLE_KAPPA = 0.5, 1.0, 1.0
VARIANTS = tuple(f"cut{t}_{nm}" for t in TAUS for nm in ("node", "deg")) + ("cutsoft_node",) + tuple(f"trust{k}" for k in KAPPAS) + ("cut_trust",)
PROMISING_POINTS, CLEAN_MEAN, CLEAN_LO = 2.0, -1.0, -2.0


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


# ------------------------------------------------------------------ the trust mass
class TrustSAGE(be.FixedWeightSAGE):
    """FixedWeightSAGE with mass_i = S_i / (S_i + kappa) on the (mean-rescaled) weights."""

    def __init__(self, in_dim, hid, out_dim, weight, ei, n, kappa):
        super().__init__(in_dim, hid, out_dim, weight, ei, n, False)
        total = scatter(weight, ei[1], dim=0, dim_size=n, reduce="sum")
        self.mass = total / (total + kappa)


def train(cell: dict, weight: torch.Tensor, cfg: dict, mass: str, kappa: float = None):
    """tw.train with a choice of mass ('node', 'degree' or 'trust'); identical to tw.train for node and degree."""
    if mass in ("node", "degree"):
        return tw.train(cell, weight, cfg, mass == "node")
    weight = weight / weight.mean()
    fx.seed_all(cell["seed"])
    model = TrustSAGE(cell["x"].size(1), cfg["hidden"], cell["n_cls"], weight, cell["ei"], cell["n"], kappa)
    model.dropout = cfg["dropout"]
    val, _ = fx.fit(list(model.parameters()), lambda: model(cell["x"], cell["ei"]), cell["y"], cell["tr"], cell["va"],
                    modules=(model,), lr=cfg["lr"], wd=cfg["wd"])
    model.eval()
    return model, val


def variant_weights(p: torch.Tensor, soft: torch.Tensor) -> dict:
    """name -> (weight, mass, kappa)."""
    out = {}
    for t in TAUS:
        hard = (p >= t).float()
        out[f"cut{t}_node"], out[f"cut{t}_deg"] = (hard, "node", None), (hard, "degree", None)
    out["cutsoft_node"] = (soft * (p >= 0.5).float(), "node", None)
    for k in KAPPAS:
        out[f"trust{k}"] = (soft, "trust", k)
    out["cut_trust"] = ((p >= CUT_TRUST_TAU).float(), "trust", CUT_TRUST_KAPPA)
    return out


# ------------------------------------------------------------------ one graph
def run_job(k: int) -> tuple:
    ai, budget = JOBS[k]
    ds, split, a = ms.ATTACKS[ai]
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)] if budget else []
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    tag = 100 * ai + int(round(100 * budget))  # D3's seeds
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + tag, 44_000_000 + tag, npr.N_POST_SEED + tag)
    best = ms.best_settings(ds, split)
    cfg = best["cosB"]
    acc = lambda model: fx.acc(model(x, graph), y, cell["te"])
    rows, kept = {}, {}
    for base in BASES:
        p = scores[base]
        soft = tw.edge_weight(p, cfg["floor"], cfg["power"])
        model, val = train(cell, soft, cfg, cfg["norm"])
        rows[f"{base}_tuned"] = {"val": val, "acc": acc(model)}
        for name, (w, mass, kappa) in variant_weights(p, soft).items():
            if float(w.sum()) <= 0:
                raise SystemExit(f"{base} {name}: every edge cut")
            model, val = train(cell, w, cfg, mass, kappa)
            rows[f"{base}_{name}"] = {"val": val, "acc": acc(model)}
        real, fake = original[mask], ~original[mask]
        pu = p[mask]
        kept[base] = {str(t): {"real": float((pu[real] >= t).float().mean()),
                               "inserted": float((pu[fake] >= t).float().mean()) if bool(fake.any()) else None} for t in TAUS}
    model, val = train(cell, original.float(), best["plain"], "trust", ORACLE_KAPPA)
    rows["oTrust"] = {"val": val, "acc": acc(model)}
    d3 = oc.read(oc.job_name(ai, budget))["rows"]
    repro = {"cosB": abs(rows["cosB_tuned"]["acc"] - d3[f"cosB_{cfg['norm']}"]["acc"]),
             "cosN": abs(rows["cosN_tuned"]["acc"] - d3[f"cosN_{cfg['norm']}"]["acc"])}
    plain = ms.read(oc.job_name(ai, budget).replace("job_", "victim_"))["rows"]["plain"]["acc"]
    return oc.job_name(ai, budget), {"budget": budget, "rows": rows, "kept": kept, "plain": plain, "repro_vs_d3": repro,
                                     "oracles": {k: d3[k]["acc"] for k in ("oDeg", "oNode")}}


# ------------------------------------------------------------------ analysis
def analyze() -> None:
    cells = lambda ds: [ai for ai in npr.ATTACKS if ms.ATTACKS[ai][0] == ds]
    get = lambda ai, b: read(oc.job_name(ai, b))
    arr = lambda xs: np.array(xs, dtype=float)
    acc = lambda ds, b, key: arr([get(ai, b)["rows"][key]["acc"] for ai in cells(ds)])
    print(f"## Diagnostic D5: hard cut and trust mass (points; paired over 15 graphs; unadjusted, exploratory). hash {own_hash()}")
    print(f"promising = 20% diff >= +{PROMISING_POINTS:.0f} with lower CI > 0, and clean diff mean >= {CLEAN_MEAN:+.0f} with lower CI > {CLEAN_LO:+.0f}")
    for ds in npr.META:
        m = lambda b, key: 100 * acc(ds, b, key).mean()
        ref = lambda key, b: 100 * arr([get(ai, b)["oracles"][key] for ai in cells(ds)]).mean()
        plain20 = 100 * arr([get(ai, ms.PRIMARY)["plain"] for ai in cells(ds)]).mean()
        print(f"\n{ds}: plain 20% {plain20:.2f}  oracle oDeg {ref('oDeg', ms.PRIMARY):.2f}  oNode {ref('oNode', ms.PRIMARY):.2f}  "
              f"oTrust {m(ms.PRIMARY, 'oTrust'):.2f}  (clean oTrust {m(0.0, 'oTrust'):.2f})")
        for base in BASES:
            print(f"  {base}: tuned clean {m(0.0, f'{base}_tuned'):.2f}  20% {m(ms.PRIMARY, f'{base}_tuned'):.2f}")
            for v in VARIANTS:
                key, tuned = f"{base}_{v}", f"{base}_tuned"
                r = an.paired(acc(ds, ms.PRIMARY, key) - acc(ds, ms.PRIMARY, tuned))
                c = an.paired(acc(ds, 0.0, key) - acc(ds, 0.0, tuned))
                ok = r["mean"] >= PROMISING_POINTS and r["lo"] > 0 and c["mean"] >= CLEAN_MEAN and c["lo"] > CLEAN_LO
                print(f"    {v:13s} 20% {m(ms.PRIMARY, key):.2f}  vs tuned {an.fmt(r)}   clean {m(0.0, key):.2f} ({c['mean']:+.2f}, lo {c['lo']:+.2f})"
                      + ("   PROMISING" if ok else ""))
        for base in BASES:
            for t in TAUS:
                kr = np.mean([get(ai, ms.PRIMARY)["kept"][base][str(t)]["real"] for ai in cells(ds)])
                kf = np.mean([get(ai, ms.PRIMARY)["kept"][base][str(t)]["inserted"] for ai in cells(ds)])
                k0 = np.mean([get(ai, 0.0)["kept"][base][str(t)]["real"] for ai in cells(ds)])
                print(f"  kept at P >= {t}: {base} real {kr:.3f} inserted {kf:.3f} (clean graph real {k0:.3f})")
    gaps = {b: max(get(ai, bud)["repro_vs_d3"][b] for ds in npr.META for ai in cells(ds) for bud in BUDGETS) for b in BASES}
    print(f"\n## Check: largest |tuned - D3| test accuracy: {gaps}\nhash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    ei = torch.tensor([[1, 2, 3, 0, 0, 0], [0, 0, 0, 1, 2, 3]])
    w = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    m = TrustSAGE(4, 3, 2, w, ei, 4, 1.0).mass
    check("trust mass = S / (S + kappa)", torch.allclose(m, torch.tensor([2 / 3, 0.5, 0.5, 0.0])), f"{m.tolist()}")
    p = torch.tensor([0.2, 0.5, 0.95, 0.89])
    v = variant_weights(p, torch.tensor([0.1, 0.4, 0.9, 0.8]))
    check("cutoffs: 0.5 keeps P >= 0.5, 0.9 keeps P >= 0.9", v["cut0.5_node"][0].tolist() == [0, 1, 1, 1] and v["cut0.9_deg"][0].tolist() == [0, 0, 1, 0])
    check("cutsoft keeps the soft weight above the cut", torch.allclose(v["cutsoft_node"][0], torch.tensor([0.0, 0.4, 0.9, 0.8])))
    check("variant list", set(v) == set(VARIANTS) and len(VARIANTS) == 9)
    t0 = time.time()
    name, blob = run_job(JOBS.index((npr.ATTACKS[0], ms.PRIMARY)))
    check(f"{name}: tuned cosB and cosN reproduce D3 exactly", all(g <= oc.EXACT for g in blob["repro_vs_d3"].values()),
          f"{blob['repro_vs_d3']} " + json.dumps({k: round(r["acc"], 4) for k, r in blob["rows"].items()})
          + f" kept {json.dumps(blob['kept'])} plain {blob['plain']:.4f} {time.time() - t0:.0f}s")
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
