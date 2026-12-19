"""Amendment 19 (family W): the Amendment 18 tuned cosine weights under Amendment 16's weight-aware evasion attack.

Per (dataset, split, training seed) of Amendment 16 Part A on Cora and Citeseer (30 jobs):
  plain, cos, cosB   trained on the clean graph exactly as in Amendment 16 (same seeds and settings); validation and
                     clean test accuracy must reproduce the saved Amendment 16 run, or the job stops.
  cosT_optuna,       raw cosine weight with the floor, power and normalisation Amendment 18 chose for that split
  cosT_hyperopt      (SAGE settings: Amendment 13's for cos), trained on the clean graph with the same seed.
Every arm is wrapped as Amendment 16's EvasionSAGE, so its weights are recomputed for every candidate edge (the attack
sees the defence). Amendment 16's four attacks (PRBCD lr 1, PRBCD lr 10, PRBCD tanh margin, GRBCD) target each arm
with 20% of the edges as budget. Worst-node accuracy = share of test nodes right on the clean graph and on every
attack graph in the union of all five arms' attacks.
All weighted arms read node text: a labelled text reference (Amendment 19). Test labels are read only for scoring
and by the attacks, as in Amendment 16.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/weight_attack.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/weight_attack.py --job 0       # 0..29 = dataset x split x training seed
  python STEM-GNN/scripts/vgae_weighting/weight_attack.py --analyze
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tl = _load("tune_loop", "tune_loop.py")
ms = tl.ms
tw, be, an, fu = ms.tw, ms.be, ms.an, ms.fu

OUT = os.path.join(fu.OUT, "weight_attack")
META = tl.META  # cora, citeseer: the datasets Amendment 18 tuned
LIBS = tl.LIBS
JOBS = [job for job in ms.ADAPT if job[0] in META]
TUNED = tuple(f"cosT_{lib}" for lib in LIBS)
ARMS = ms.ADAPT_ARMS + TUNED
TESTS = (("W1", "cosT_optuna", "cos"), ("W2", "cosT_hyperopt", "cos"))
REPRO_TOL = 1e-9


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + tl.own_hash().encode() + ms.own_hash().encode()).hexdigest()[:16]


def save(name, blob, t0):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    seconds = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": seconds, **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name} {seconds}s", flush=True)


def read(name):
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


def tuned_cfg(ds, split, lib):
    """Amendment 18's best cosT settings for this split (tl.read stops if tune_loop.py changed)."""
    params = tl.read(f"study_{lib}_{ds}_s{split}_cosT.json")["best"]["params"]
    return tl.sage_cfg(ds, split, "cosT", params)


def tuned_model(x, ei, cell, cfg):
    """Train weighted SAGE on the clean graph as tune_weights.train, then wrap it as EvasionSAGE
    (the same steps as metattack_sage.adaptive_models, with the tuned mapping)."""
    normalise = cfg["norm"] == "node"
    w = tw.edge_weight(ms.cos_score(x, ei), cfg["floor"], cfg["power"])
    fixed, val = tw.train(cell, w, cfg, normalise)
    model = ms.EvasionSAGE(x.size(1), cfg["hidden"], cell["n_cls"], ms.cos_score, cfg["floor"], cfg["power"], w.mean().item(), normalise)
    model.load_state_dict({k: v for k, v in fixed.state_dict().items() if k not in ("weight", "mass")})
    model.dropout = cfg["dropout"]
    model.eval()
    with torch.no_grad():
        gap = (model(x, ei) - fixed(x, ei)).abs().max().item()
    if gap > 1e-4:
        raise RuntimeError(f"EvasionSAGE cosT differs from the trained model by {gap}")
    return model, val


def build_models(ds, split, seed_i):
    """All five arms for one job; plain, cos and cosB must reproduce the saved Amendment 16 run."""
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    seed = ms.seed_of("adapt", ds, split, seed_i)
    models, vals, cell, _ = ms.adaptive_models(x, ei, y, trm, vam, tem, split, seed, ms.best_settings(ds, split),
                                               45_000_000 + seed, 46_000_000 + seed)
    saved = ms.read(f"adaptive_{ds}_s{split}_{seed_i}.json")["rows"]
    te = cell["te"].nonzero().view(-1)
    for arm in ms.ADAPT_ARMS:
        with torch.no_grad():
            clean = (models[arm](x, ei).argmax(-1) == y)[te].float().mean().item()
        if abs(clean - saved[arm]["clean"]) > REPRO_TOL or abs(vals[arm] - saved[arm]["val"]) > REPRO_TOL:
            raise RuntimeError(f"{arm} does not reproduce Amendment 16: clean {clean} vs {saved[arm]['clean']}, "
                               f"val {vals[arm]} vs {saved[arm]['val']}")
    for lib, arm in zip(LIBS, TUNED):
        models[arm], vals[arm] = tuned_model(x, ei, cell, tuned_cfg(ds, split, lib))
    return (x, ei, y, te, seed), models, vals, saved


def edit_count(pert, ei):
    as_set = lambda e: set(map(tuple, e[:, e[0] < e[1]].t().tolist()))
    return len(as_set(pert) ^ as_set(ei))


def run_job(index):
    ds, split, seed_i = JOBS[index]
    t0 = time.time()
    (x, ei, y, te, seed), models, vals, saved = build_models(ds, split, seed_i)
    budget = ms.n_flips(ei, ms.PRIMARY)
    graphs = {"clean": ei}
    for arm in ARMS:
        for name, off, mode, loss, lr in ms.OWN_ATTACKS:  # the same seeds as Amendment 16 for every arm
            pert = fu.prbcd_strong(models[arm], x, ei, y, te, budget, seed + off, mode, loss, lr)
            changed = edit_count(pert, ei)
            if changed > budget:
                raise RuntimeError(f"{arm}/{name}: {changed} edits > budget {budget}")
            graphs[f"{arm}/{name}"] = pert
    a16 = ["clean"] + [g for g in graphs if g.split("/")[0] in ms.ADAPT_ARMS]
    rows = {}
    for arm, model in models.items():
        with torch.no_grad():
            right = {g: (model(x, e).argmax(-1) == y)[te] for g, e in graphs.items()}
        own = [g for g in graphs if g.startswith(arm + "/")]
        rows[arm] = {"val": vals[arm], "clean": right["clean"].float().mean().item(),
                     "worst": torch.stack(list(right.values())).all(0).float().mean().item(),
                     "worst_own": torch.stack([right["clean"]] + [right[g] for g in own]).all(0).float().mean().item(),
                     "worst_a16": torch.stack([right[g] for g in a16]).all(0).float().mean().item(),
                     "per_graph": {g: r.float().mean().item() for g, r in right.items()}}
    repro = {arm: max(abs(rows[arm]["per_graph"][g] - saved[arm]["per_graph"][g]) for g in a16) for arm in ms.ADAPT_ARMS}
    save(f"wattack_{ds}_s{split}_{seed_i}.json", {"budget": budget, "rows": rows, "repro_attack_gap": repro}, t0)


# ------------------------------------------------------------------ analysis
def useful(r, v):
    return ms.useful(r, v)


def analyze():
    cells = {ds: [read(f"wattack_{d}_s{s}_{a}.json") for d, s, a in JOBS if d == ds] for ds in META}
    col = lambda ds, arm, key: np.array([c["rows"][arm][key] for c in cells[ds]], dtype=float)
    tests = {(t, ds): an.paired(col(ds, a, "worst") - col(ds, b, "worst")) for t, a, b in TESTS for ds in META}
    guards = {(t, ds): an.paired(col(ds, a, "clean") - col(ds, b, "clean")) for t, a, b in TESTS for ds in META}
    ph = an.holm({k: r["p"] for k, r in tests.items()})
    v = {k: tw.verdict(r, ph[k], be.guardrail(guards[k])) for k, r in tests.items()}
    names = {t: (a, b) for t, a, b in TESTS}
    print(f"## Family W (Amendment 19): {len(tests)} tests, one Holm adjustment (points). Tuned cosine minus Amendment 13 cosine, "
          f"weight-aware evasion at {ms.PRIMARY:.0%}, worst-node accuracy over the union of all five arms' attacks. hash {own_hash()}")
    for (t, ds), r in tests.items():
        g = guards[t, ds]
        print(f"{t} {ds:9s} {' - '.join(names[t]):20s} {an.fmt(r)} holm={ph[t, ds]:.4f} -> {v[t, ds]}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print("\n## Pre-registered readings")
    for t, a, _ in TESTS:
        n = sum(useful(tests[t, ds], v[t, ds]) for ds in META)
        print(f"Tuned cosine's gain survives the weight-aware attack ({a}):", "SURVIVES" if n == len(META) else "NOT ESTABLISHED")
    print("Learner's prediction (recorded before the run): on Cora tuned cosine stays >= +1 point ahead of cos (worst-node mean): "
          + ", ".join(f"{a} {'HELD' if tests[t, 'cora']['mean'] >= 1 else 'DID NOT HOLD'} ({tests[t, 'cora']['mean']:+.2f})" for t, a, _ in TESTS))
    print("\n## Descriptive: mean (%) clean / worst-node over the union / worst-node over own attacks / worst-node over Amendment 16's union")
    for ds in META:
        print(f"{ds:9s} " + "  ".join(f"{arm} {100 * col(ds, arm, 'clean').mean():.2f}/{100 * col(ds, arm, 'worst').mean():.2f}/"
                                      f"{100 * col(ds, arm, 'worst_own').mean():.2f}/{100 * col(ds, arm, 'worst_a16').mean():.2f}" for arm in ARMS))
    print("\n## Descriptive: other differences (points, unadjusted)")
    for a, b, key in [(t, "plain", "worst") for t in TUNED] + [(t, "cos", "worst_own") for t in TUNED] + \
                     [(t, "cosB", "worst") for t in TUNED] + [("cosT_optuna", "cosT_hyperopt", "worst")]:
        for ds in META:
            print(f"{a + ' - ' + b:28s} {key:9s} {ds:9s} {an.fmt(an.paired(col(ds, a, key) - col(ds, b, key)))}")
    print("\n## Descriptive: W differences by split (mean points per split; seeds share splits)")
    for t, a, b in TESTS:
        for ds in META:
            keys = np.array([s for d, s, _ in JOBS if d == ds])
            diff = col(ds, a, "worst") - col(ds, b, "worst")
            print(f"{t} {ds:9s} " + "  ".join(f"s{s} {100 * diff[keys == s].mean():+.2f}" for s in ms.SPLITS))
    print("\n## Descriptive: mean accuracy (%) of each arm on its own attack graphs")
    for ds in META:
        for arm in ARMS:
            pg = [c["rows"][arm]["per_graph"] for c in cells[ds]]
            print(f"{ds:9s} {arm:14s} " + "  ".join(f"{name} {100 * np.mean([p[f'{arm}/{name}'] for p in pg]):.2f}" for name, *_ in ms.OWN_ATTACKS))
    gaps = [g for ds in META for c in cells[ds] for g in c["repro_attack_gap"].values()]
    print(f"\n## Reproduction: clean and validation accuracy of plain/cos/cosB equal Amendment 16 in every job (checked in the job); "
          f"largest gap on Amendment 16's own attack graphs {100 * max(gaps):.2f} points (jobs with any gap: "
          f"{sum(any(x > REPRO_TOL for x in c['repro_attack_gap'].values()) for ds in META for c in cells[ds])}/{len(JOBS)})")


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    ms.check("design: 30 jobs on Cora and Citeseer, 5 arms", len(JOBS) == 30 and set(d for d, _, _ in JOBS) == set(META) and len(ARMS) == 5)
    for ds in META:
        for split in ms.SPLITS:
            for lib in LIBS:
                cfg = tuned_cfg(ds, split, lib)
                ms.check(f"tuned settings readable {lib} {ds} s{split}", 0 <= cfg["floor"] <= 1 and cfg["norm"] in tl.NORMS, json.dumps(cfg))
    t0 = time.time()
    (x, ei, y, te, seed), models, vals, saved = build_models(*JOBS[0])
    ms.check("plain/cos/cosB reproduce Amendment 16 and cosT wraps exactly (asserted inside)", True,
             f"val {json.dumps({k: round(v, 4) for k, v in vals.items()})}, {time.time() - t0:.0f}s")
    for arm in TUNED:
        mask_w = torch.ones(ei.size(1), requires_grad=True)
        out = models[arm](x, ei, mask_w)
        torch.nn.functional.cross_entropy(out[te], y[te]).backward()
        share = mask_w.grad.abs().gt(0).float().mean().item()
        ms.check(f"{arm}: the attack gets a gradient through the edge masks", share > 0.5, f"share nonzero {share:.2f}")
        pert = fu.prbcd_strong(models[arm], x, ei, y, te, 50, 3, "ste", "prob_margin", 1.0, epochs=20)
        with torch.no_grad():
            before = (models[arm](x, ei).argmax(-1) == y)[te].float().mean().item()
            after = (models[arm](x, pert).argmax(-1) == y)[te].float().mean().item()
        ms.check(f"{arm}: short PRBCD stays within budget and lowers accuracy", edit_count(pert, ei) <= 50 and after <= before,
                 f"{edit_count(pert, ei)} edits, {before:.3f} -> {after:.3f}")
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t0:.0f}s")


def main():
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
        run_job(args.job)


if __name__ == "__main__":
    main()
