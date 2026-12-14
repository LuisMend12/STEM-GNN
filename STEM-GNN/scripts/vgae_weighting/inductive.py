"""Inductive adaptive test of learned structural edge weights (experiments/vgae-followup/protocol.md, Amendment 10).

Question: does SAGE with VGAE neighbour weights still beat SAGE with structural-Jaccard weights under adaptive
attack when nothing in the defence has seen the test nodes' clean edges?

Inductive setting: every model is trained on G_tr = the clean graph minus all edges touching a test node (test
nodes are isolated during training). At test time the full graph arrives and is attacked (budget 20% of edges,
same weight-aware suite as Part A: 5 standard + 8 strong + 3 weight-aware PRBCD/GRBCD attacks per weighted arm).

Arms (all SAGE recipe, fit seed base + 700; VGAE recipe unchanged, seed base + 900; tau 0.3, eps 0.2):
  SAGE       no weights
  SAGE-SJ    structural Jaccard weights (parameter-free, differentiable)
  SAGE-VGi   VGAE fitted on G_tr: never sees a test node's edge (inductive)
  SAGE-VGt   VGAE fitted on the full clean graph (transductive reference: can memorise test-node edges);
             its classifier is still trained on G_tr
  MLP        features only (reference; not attacked)
Edge scores never read text. Scorer parameters are fixed at test time (no refit), so the true-gradient attacks
differentiate through the exact frozen scorer; bpda_flat, detach and twin are the specified gradient/transfer controls.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/inductive.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/inductive.py --dataset cora --split 0 --seed 0
  python STEM-GNN/scripts/vgae_weighting/inductive.py --analyze
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("vgae_followup_cs", os.path.join(HERE, "followup_cs.py"))
cs = importlib.util.module_from_spec(_spec)
sys.modules["vgae_followup_cs"] = cs
_spec.loader.exec_module(cs)  # registers Citeseer; imports jaccard_arms -> followup
ja, fu = cs.ja, cs.fu
vw, cr, ls, fx, arm_models, s2 = fu.vw, fu.cr, fu.ls, fu.fx, fu.arm_models, fu.s2
_an = importlib.util.spec_from_file_location("cap_an", os.path.join(HERE, "..", "capped", "analyze.py"))
an = importlib.util.module_from_spec(_an)
_an.loader.exec_module(an)

log = logging.getLogger("vgae_inductive")
OUT = os.path.join(fu.OUT, "inductive")
DATASETS = ("cora", "pubmed", "citeseer")
RATE = 0.2
ATTACKED = ("SAGE", "SAGE-SJ", "SAGE-VGi", "SAGE-VGt")
WEIGHTED = ("SAGE-SJ", "SAGE-VGi", "SAGE-VGt")
ARMS = ATTACKED + ("MLP",)
TESTS = (("I1", "SAGE-VGi", "SAGE-SJ"), ("I2", "SAGE-VGi", "SAGE"), ("I3", "SAGE-VGt", "SAGE-VGi"))
GUARDED = ("I1", "I2")
ALPHA = 0.05
SHORT = 10


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def train_graph(ei, te):
    """The clean graph without any edge touching a test node."""
    return ei[:, ~(te[ei[0]] | te[ei[1]])]


# ------------------------------------------------------------------ training
def fit_arms(x, ei, y, tr, va, te, base):
    n, n_cls = x.size(0), int(y.max()) + 1
    g_tr = train_graph(ei, te)
    vg_i = vw.train_vgae(n, g_tr, base + 900)
    vg_t = vw.train_vgae(n, ei, base + 900)
    scorers = {"SAGE-SJ": ja.SparseJaccard(n), "SAGE-VGi": vg_i, "SAGE-VGt": vg_t}
    models, meta = {}, {}
    models["SAGE"], v = vw.fit_plain(lambda: arm_models.SAGE(x.size(1), vw.BASE_HID, n_cls), x, g_tr, y, tr, va, base + 700)
    meta["SAGE"] = {"val": v}
    for arm, sc in scorers.items():
        models[arm], v = vw.fit_plain(lambda: vw.WeightedSAGE(x.size(1), vw.BASE_HID, n_cls, sc, fu.TAU, fu.EPS),
                                      x, g_tr, y, tr, va, base + 700)
        meta[arm] = {"val": v, "tau": fu.TAU, "eps": fu.EPS}
    models["SAGE-SJ"].scorer.clear()
    models["MLP"] = s2.fit_mlp(x, y, tr, va, base)
    with torch.no_grad():
        meta["MLP"] = {"val": fx.acc(models["MLP"](x), y, va)}
    return models, meta


def jobs(models):
    out = [(arm, name, "std", (models[arm], off, mode, loss)) for arm in ATTACKED for name, off, mode, loss in ls.ATTACKS]
    out += [(arm, name, "strong", (models[arm], off, mode, loss, lr))
            for arm in ATTACKED for name, off, mode, loss, lr in fu.STRONG]
    out += [(arm, name, "weight", (models[arm], off)) for arm in WEIGHTED for name, off in fu.WEIGHT_ATTACKS]
    return out


# ------------------------------------------------------------------ one cell
def cell_name(ds, split, seed):
    return f"{ds}_s{split}_e{seed}"


def summarise(arm, clean, corr, kinds, te):
    """clean: per-node correctness on the clean graph; corr: graph key -> per-node correctness. Pure function."""
    worst = lambda keys: torch.stack([clean] + [corr[k] for k in keys]).all(0)[te].float().mean().item()
    own = [k for k in corr if k[0] == arm]
    return {"arm": arm, "clean": clean[te].float().mean().item(),
            "worst_node": worst(list(corr)),
            "worst_node_std": worst([k for k in corr if kinds[k] == "std"]),
            "own_all": worst(own) if own else None,
            "acc_by_graph": {fu.key_name(k): v[te].float().mean().item() for k, v in corr.items()}}


def score(arm, model, graphs, kinds, x, ei, y, te):
    model.eval()
    fwd = (lambda g: model(x)) if arm == "MLP" else (lambda g: model(x, g))
    with torch.no_grad():
        clean = fwd(ei).argmax(-1) == y
        corr = {k: fwd(g).argmax(-1) == y for k, g in graphs.items()}
    return summarise(arm, clean, corr, kinds, te)


def run_cell(ds, split, seed, threads):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    base = 1000 * seed + split
    tr, va, te = trm[split], vam[split], tem[split]
    test_idx = te.nonzero().view(-1)
    n = x.size(0)
    budget = int(RATE * len(cr.undirected(ei)))
    config = {"own_hash": own_hash(), "dataset": ds, "split": split, "seed": seed, "threads": threads,
              "torch": torch.__version__}
    os.makedirs(OUT, exist_ok=True)
    name = cell_name(ds, split, seed)
    ckpt = os.path.join(OUT, f"{name}_ckpt.pt")
    gdir = os.path.join(OUT, f"{name}_graphs")
    gpath = lambda k: os.path.join(gdir, fu.key_name(k).replace("|", "__") + ".pt")
    state = torch.load(ckpt, weights_only=False) if os.path.exists(ckpt) else None
    if state is not None and state["config"] != config:
        raise RuntimeError(f"{ckpt} was made with a different configuration; refusing to resume")
    if state is None:
        t0 = time.time()
        models, meta = fit_arms(x, ei, y, tr, va, te, base)
        os.makedirs(gdir, exist_ok=True)
        if any(f.endswith(".pt") for f in os.listdir(gdir)):
            raise RuntimeError(f"{gdir} has graph files but no checkpoint; refusing to reuse them")
        state = {"config": config, "models": models, "meta": meta, "train_seconds": round(time.time() - t0, 1),
                 "checkpoint_id": f"{time.time_ns()}-{os.getpid()}"}
        fu.save_atomic(ckpt, state)
        log.info(json.dumps({"trained": sorted(models), "seconds": state["train_seconds"]}))
    models, meta = state["models"], state["meta"]
    planned = {os.path.basename(gpath((tgt, attack, RATE))) for tgt, attack, _, _ in jobs(models)}
    unexpected = {f for f in os.listdir(gdir) if f.endswith(".pt")} - planned
    if unexpected:
        raise RuntimeError(f"unexpected graph files in {gdir}: {sorted(unexpected)[:3]}")
    graphs, kinds, secs = {}, {}, {}
    for tgt, attack, kind, spec in jobs(models):
        k = (tgt, attack, RATE)
        if os.path.exists(gpath(k)):
            d = torch.load(gpath(k), weights_only=False)
            if not (d.get("key") == k and d.get("config") == config and d.get("checkpoint_id") == state["checkpoint_id"]
                    and cr.validate(ei, d["g"], n, budget) == d["edits"]):
                raise RuntimeError(f"{gpath(k)} does not belong to this checkpoint or fails validation")
        else:
            t0 = time.time()
            g = fu.run_one(kind, attack, spec, x, ei, y, test_idx, budget, base + int(100 * RATE))
            d = {"key": k, "config": config, "checkpoint_id": state["checkpoint_id"], "g": g,
                 "edits": cr.validate(ei, g, n, budget), "seconds": round(time.time() - t0, 1)}
            fu.save_atomic(gpath(k), d)
            log.info(json.dumps({"attack": [tgt, attack], "kind": kind, "seconds": d["seconds"]}))
        graphs[k], kinds[k], secs[fu.key_name(k)] = d["g"], kind, d["seconds"]
    if "SAGE-SJ" in models:
        models["SAGE-SJ"].scorer.clear()
    rows = [{**score(arm, models[arm], graphs, kinds, x, ei, y, te), **meta[arm]} for arm in ARMS]
    out = {"dataset": ds, "split": split, "seed": seed, "config": config, "rows": rows, "attack_seconds": secs,
           "n_graphs": len(graphs), "train_edges": int(train_graph(ei, te).size(1)), "edges": int(ei.size(1))}
    path = os.path.join(OUT, f"{name}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
    log.info(json.dumps({"done": name, **{r["arm"]: round(r["worst_node"], 4) for r in rows}}))


# ------------------------------------------------------------------ analysis
def load_all():
    data = {}
    for ds in DATASETS:
        splits, seeds = fu.A_CELLS[ds]
        cells = []
        for s in range(splits):
            for e in range(seeds):
                with open(os.path.join(OUT, f"{cell_name(ds, s, e)}.json")) as f:
                    c = json.load(f)
                assert c["config"]["own_hash"] == own_hash(), f"{ds} s{s} e{e}: other script version"
                assert [r["arm"] for r in c["rows"]] == list(ARMS)
                cells.append({r["arm"]: r for r in c["rows"]})
        data[ds] = cells
    return data


def diff(cells, a, b, m):
    return an.paired(np.array([c[a][m] - c[b][m] for c in cells]))


def verdict(r, p_holm, guard_ok=True):
    """Support needs effect, Holm p and (for guarded tests) the clean guardrail; against = upper CI < +1."""
    if r["mean"] >= 2 and p_holm < ALPHA and guard_ok:
        return "SUPPORTED"
    return "AGAINST" if r["hi"] < 1 else "INCONCLUSIVE"


def guardrail(g):
    return g["mean"] >= -1 and g["lo"] > -2


def decide(v1_by_ds):
    """Pre-registered decision rule over the guarded I1 verdicts."""
    vals = list(v1_by_ds.values())
    if vals.count("SUPPORTED") >= 2:
        return "METHOD PAPER (I1 supported on >= 2 of 3 datasets)"
    if vals.count("AGAINST") >= 2:
        return "ANALYSIS PAPER (I1 against on >= 2 of 3 datasets)"
    return "MIXED (reported as such; no rescue arms)"


def analyze():
    data = load_all()
    pairs = {t: (a, b) for t, a, b in TESTS}
    tests = {(t, ds): diff(cells, a, b, "worst_node") for t, a, b in TESTS for ds, cells in data.items()}
    guards = {(t, ds): diff(data[ds], *pairs[t], "clean") for t, ds in tests if t in GUARDED}
    ph = an.holm({k: v["p"] for k, v in tests.items()})
    verdicts = {k: verdict(r, ph[k], guardrail(guards[k]) if k in guards else True) for k, r in tests.items()}
    print("## Family I (Amendment 10): inductive adaptive test, 9 tests, one Holm adjustment")
    print("worst-node accuracy at the 20% budget over all attacks in the cell (points); support = mean >= +2 and"
          " Holm p < .05 (and, for I1/I2, guardrail met); against = upper CI < +1;"
          " guardrail = clean mean >= -1 and lower CI > -2")
    for (t, ds), r in tests.items():
        line = f"{t} {ds:9s} {' - '.join(pairs[t]):20s} {an.fmt(r)} holm={ph[(t, ds)]:.4f} -> {verdicts[(t, ds)]}"
        if (t, ds) in guards:
            g = guards[(t, ds)]
            line += f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if guardrail(g) else 'NOT MET'}]"
        print(line)
    print("\n## Reading (fixed in advance), per dataset")
    for ds in DATASETS:
        v1, v3 = verdicts[("I1", ds)], verdicts[("I3", ds)]
        r1 = {"SUPPORTED": "the advantage over Jaccard survives without test-edge memory",
              "AGAINST": "no material advantage over Jaccard without test-edge memory"}.get(v1, "unresolved")
        r3 = {"SUPPORTED": "test-edge memory adds >= 2 points", "AGAINST": "test-edge memory adds < 1 point"}.get(v3, "unresolved")
        print(f"{ds:9s} I1 {v1:12s} I3 {v3:12s} -> {r1}; {r3}")
    print(f"\nDecision rule: {decide({ds: verdicts[('I1', ds)] for ds in DATASETS})}")
    print("\n## Descriptive: per-arm means (%), clean / worst-node / worst-node over standard attacks / own attacks")
    for ds, cells in data.items():
        for arm in ARMS:
            m = lambda k: 100 * np.mean([c[arm][k] for c in cells]) if cells[0][arm][k] is not None else float("nan")
            print(f"{ds:9s} {arm:9s} clean {m('clean'):.2f}  worst-node {m('worst_node'):.2f}  std {m('worst_node_std'):.2f}"
                  f"  own {m('own_all'):.2f}")
    print("\n## Descriptive: other pairs (worst-node, points)")
    for a, b in (("SAGE-VGt", "SAGE-SJ"), ("SAGE-SJ", "SAGE"), ("SAGE-VGt", "SAGE")):
        for ds, cells in data.items():
            print(f"{ds:9s} {a} - {b}: {an.fmt(diff(cells, a, b, 'worst_node'))}")


# ------------------------------------------------------------------ selfcheck
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    assert ok, name


def selfcheck():
    x, ei, y, trm, vam, tem = fu.load_data("cora")
    n, te, tr, va = x.size(0), tem[0], trm[0], vam[0]
    g_tr = train_graph(ei, te)
    check("training graph has no edge touching a test node", not bool((te[g_tr[0]] | te[g_tr[1]]).any()))
    check("training graph keeps every other edge", g_tr.size(1) == int((~(te[ei[0]] | te[ei[1]])).sum()))
    check("training graph is symmetric", set(map(tuple, g_tr.t().tolist())) == set(map(tuple, g_tr.flip(0).t().tolist())))
    models, meta = fit_arms(x, ei, y, tr, va, te, 0)
    with torch.no_grad():
        for arm, m in models.items():
            acc = ((m(x) if arm == "MLP" else m(x, ei)).argmax(-1) == y)[te].float().mean().item()
            check(f"{arm} trains inductively (clean test acc {acc:.3f}, val {meta[arm]['val']:.3f})", acc > 0.4)
    for arm in WEIGHTED:
        sc = models[arm].scorer
        check(f"{arm} scorer has no parameter sized to the text features",
              not any(x.size(1) in tuple(p.shape) for p in sc.parameters()))
        w1 = models[arm]._coeff_mass(x, ei, None)[0]
        w2 = models[arm]._coeff_mass(torch.randn_like(x), ei, None)[0]
        check(f"{arm} edge weights unchanged when the text features change", torch.equal(w1, w2))
    vi, vt = models["SAGE-VGi"].scorer, models["SAGE-VGt"].scorer
    check("inductive and transductive VGAEs differ", not torch.equal(vi.emb, vt.emb))
    again = vw.train_vgae(n, g_tr, 900)
    check("inductive VGAE is the fit on the training graph (reproducible within 1e-4)",
          max((a - b).abs().max().item() for a, b in zip(again.state_dict().values(), vi.state_dict().values())) <= 1e-4)
    js = jobs(models)
    check("attack plan: 13 per unweighted arm, 16 per weighted arm", len(js) == 13 + 16 * len(WEIGHTED), len(js))
    test_idx = te.nonzero().view(-1)
    budget = int(0.05 * len(cr.undirected(ei)))
    for arm in ATTACKED:
        m = models[arm]
        pert = fu.prbcd_strong(m, x, ei, y, test_idx, budget, 5, "ste", "prob_margin", 1.0, epochs=SHORT)
        check(f"short strong attack on {arm} returns a valid graph", cr.validate(ei, pert, n, budget) is not None)
        if arm in WEIGHTED:
            for attack, _ in fu.WEIGHT_ATTACKS:
                pert = fu.weight_attack(attack, m, x, ei, y, test_idx, budget, 5, epochs=SHORT)
                check(f"short {attack} attack on {arm} returns a valid graph", cr.validate(ei, pert, n, budget) is not None)
    name, off, mode, loss = ls.ATTACKS[0]
    pert = fu.run_one("std", name, (models["SAGE-VGi"], off, mode, loss), x, ei, y, test_idx, budget, 5)
    check("standard attack via run_one on SAGE-VGi returns a valid graph", cr.validate(ei, pert, n, budget) is not None)
    check("weight function restored", vw.neighbor_weights is fu.ORIG_NW)
    check_union()
    check_rules()
    print("SELFCHECK PASSED", flush=True)


def check_union():
    """summarise() on hand-built correctness vectors with a known answer (6 nodes, test = nodes 0-3)."""
    t = lambda *v: torch.tensor(v, dtype=torch.bool)
    te = t(1, 1, 1, 1, 0, 0)
    clean = t(1, 1, 1, 0, 1, 1)
    corr = {("A", "s1", RATE): t(1, 1, 0, 1, 0, 1),   # std, own attack of A
            ("B", "s1", RATE): t(1, 0, 1, 1, 1, 1),   # std, B's attack
            ("A", "w1", RATE): t(0, 1, 1, 1, 1, 1)}   # weight, own attack of A
    kinds = {("A", "s1", RATE): "std", ("B", "s1", RATE): "std", ("A", "w1", RATE): "weight"}
    r = summarise("A", clean, corr, kinds, te)
    check("union: clean = 3/4", r["clean"] == 0.75)
    check("union: worst over all graphs = 0/4", r["worst_node"] == 0.0)
    check("union: worst over standard attacks = 1/4 (node 0)", r["worst_node_std"] == 0.25)
    check("union: worst over own attacks = 1/4 (node 1)", r["own_all"] == 0.25)
    check("union: arm with no own attacks gets None", summarise("C", clean, corr, kinds, te)["own_all"] is None)


def check_rules():
    sup = {"mean": 3.0, "lo": 1.0, "hi": 5.0}
    check("verdict: support needs guardrail", verdict(sup, 0.01, guard_ok=False) == "INCONCLUSIVE")
    check("verdict: support", verdict(sup, 0.01) == "SUPPORTED")
    check("verdict: Holm p gate", verdict(sup, 0.2) == "INCONCLUSIVE")
    check("verdict: against", verdict({"mean": 0.2, "lo": -0.5, "hi": 0.9}, 0.5) == "AGAINST")
    check("guardrail", guardrail({"mean": -0.5, "lo": -1.5}) and not guardrail({"mean": -1.5, "lo": -1.8})
          and not guardrail({"mean": 0.0, "lo": -2.5}))
    check("decision rule", decide({"a": "SUPPORTED", "b": "SUPPORTED", "c": "AGAINST"}).startswith("METHOD")
          and decide({"a": "AGAINST", "b": "AGAINST", "c": "SUPPORTED"}).startswith("ANALYSIS")
          and decide({"a": "AGAINST", "b": "SUPPORTED", "c": "INCONCLUSIVE"}).startswith("MIXED"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--split", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        return selfcheck()
    if args.analyze:
        return analyze()
    if args.dataset is None or args.split is None or args.seed is None:
        raise SystemExit("give --selfcheck, --analyze, or --dataset/--split/--seed")
    splits, seeds = fu.A_CELLS[args.dataset]
    if not (0 <= args.split < splits and 0 <= args.seed < seeds):
        raise SystemExit(f"{args.dataset}: split in [0, {splits}), seed in [0, {seeds})")
    run_cell(args.dataset, args.split, args.seed, args.threads)


if __name__ == "__main__":
    main()
