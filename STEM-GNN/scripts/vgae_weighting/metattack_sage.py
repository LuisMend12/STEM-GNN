"""Amendment 16 (family T): the edge weights of Amendments 13 and 15 under Metattack and under an adaptive attack.

Part M (poisoning). Metattack (Meta-Self; the approximate A-Meta-Self on Pubmed) perturbs the clean graph once per
(dataset, split, attack seed), greedily, up to the largest budget; each budget's graph is the first round(b * E)
flips of that run. Every arm is then trained on the poisoned graph with the settings Optuna chose in Amendments 13
and 15 (never tuned on attacked graphs) and tested on the split's test nodes.
Part A (evasion). plain, cos and cosB are trained on the clean graph; PRBCD/GRBCD attacks aimed at each of them
(the weights are recomputed for every candidate edge, so the attack sees the defence) plus the other arms' attack
graphs form a union; worst-node accuracy = share of test nodes still right on the clean graph and on every graph.
Weights read node text (cos, cosB, joint); wide is structure only. Text arms are labelled references.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/metattack_sage.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/metattack_sage.py --gate            # GPU: Pubmed timing, writes gate.json
  python STEM-GNN/scripts/vgae_weighting/metattack_sage.py --attack 0        # GPU: 0..38 = dataset x split x attack seed
  python STEM-GNN/scripts/vgae_weighting/metattack_sage.py --victim 0        # CPU: 0..233 = attack x budget
  python STEM-GNN/scripts/vgae_weighting/metattack_sage.py --adaptive 0      # CPU: 0..38 = dataset x split x seed
  python STEM-GNN/scripts/vgae_weighting/metattack_sage.py --analyze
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
from torch_geometric.utils import scatter

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


js = _load("joint_sage", "joint_sage.py")
vm = _load("vendor_meta", "vendor_meta.py")
jc, tw, ps, be, an, fu, fx = js.jc, js.tw, js.ps, js.be, js.an, js.fu, js.fx
vw, arm_models, s2 = fu.vw, fu.arm_models, fu.s2

OUT = os.path.join(fu.OUT, "metattack")
DATASETS = be.DATASETS  # cora, pubmed, citeseer
SPLITS = range(3)
N_SEEDS = {"cora": 5, "pubmed": 3, "citeseer": 5}
EXACT = {"cora": True, "pubmed": False, "citeseer": True}  # Metattack, or MetaApprox where n x n meta-gradients do not fit
BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25)
PRIMARY = 0.20
ATTACKS = [(ds, split, a) for ds in DATASETS for split in SPLITS for a in range(N_SEEDS[ds])]
VICTIM = list(itertools.product(range(len(ATTACKS)), (0.0,) + BUDGETS))
ADAPT = ATTACKS  # (dataset, split, training seed)
ARMS = ("plain", "cos", "cosB", "joint", "wide")
ADAPT_ARMS = ("plain", "cos", "cosB")
OWN_ATTACKS = (("prbcd_lr1", 61, "ste", "prob_margin", 1.0), ("prbcd_lr10", 64, "ste", "prob_margin", 10.0),
               ("prbcd_tanh", 71, "ste", "tanh_margin", 1.0), ("greedy", 89, "ste", "prob_margin", None))
TESTS_M = (("T1", "cosB", "plain"), ("T2", "cosB", "cos"), ("T3", "joint", "cos"), ("T4", "wide", "plain"))
TESTS_A = (("T5", "cosB", "plain"), ("T6", "cosB", "cos"))
CHUNK = 100  # flips between checkpoints
GATE_FLIPS, GATE_HOURS = 200, 10.0
SURROGATE_HID, SURROGATE_PATIENCE = 16, 30


def own_hash():
    files = ("metattack_sage.py", "vendor_meta.py", "joint_sage.py", "joint_check.py", "tune_weights.py", "wide_sage.py",
             "path_scores.py", "bayes_edges.py")
    return hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in files)).hexdigest()[:16]


def seed_of(kind, ds, split, a):
    return {"attack": 40_000_000, "victim": 41_000_000, "adapt": 42_000_000}[kind] + 1000 * DATASETS.index(ds) + 10 * split + a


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


# ------------------------------------------------------------------ graphs
def undirected_count(ei):
    return int((ei[0] < ei[1]).sum())


def dense_adj(ei, n, device="cpu", dtype=torch.float32):
    adj = torch.zeros(n, n, device=device, dtype=dtype)
    adj[ei[0], ei[1]] = 1
    return adj


def apply_flips(ei, n, flips):
    """Clean edge list plus the first flips; each flip must add an absent edge or remove a present one."""
    present = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    for r, c, sign in flips:
        key = (min(r, c), max(r, c))
        if r == c or (sign == 1) == (key in present):
            raise ValueError(f"flip {r, c, sign} does not match the graph")
        (present.add if sign == 1 else present.discard)(key)
    und = torch.tensor(sorted(present), dtype=torch.long).t()
    return torch.cat([und, und.flip(0)], 1)


def n_flips(ei, budget):
    return int(round(budget * undirected_count(ei)))


# ------------------------------------------------------------------ part M: the attack (GPU)
def gate_plan():
    with open(os.path.join(OUT, "gate.json")) as f:
        return json.load(f)["plan"]


def max_budget(ds):
    if ds != "pubmed":
        return max(BUDGETS)
    plan = gate_plan()
    if plan == "none":
        raise SystemExit("gate: no Metattack on Pubmed")
    return max(BUDGETS) if plan == "full" else PRIMARY


def build_attack(ds, split, a, device):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    n, n_cls = x.size(0), int(y.max()) + 1
    fx.seed_all(seed_of("attack", ds, split, a))
    xd, yd, adj = x.to(device), y.to(device), dense_adj(ei, n, device)
    tr, va = trm[split].nonzero().view(-1).to(device), vam[split].nonzero().view(-1).to(device)
    unlabeled = (~trm[split]).nonzero().view(-1).to(device)
    surrogate = vm.GCN(x.size(1), SURROGATE_HID, n_cls, dropout=0, with_relu=False, with_bias=False).to(device)
    surrogate.fit(xd, adj, yd, tr, va, patience=SURROGATE_PATIENCE)
    atk = (vm.Metattack if EXACT[ds] else vm.MetaApprox)(surrogate, n, device=device, lambda_=0).to(device)
    with torch.no_grad():
        sur_acc = fx.acc(surrogate.output, yd, tem[split].to(device))
    return atk, (xd, adj, yd, tr, unlabeled), ei, sur_acc


def rng_state():
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def resume(atk, ckpt):
    """Replay saved flips into adj_changes and restore the random state: the run continues as if never stopped."""
    for r, c, sign in ckpt["flips"]:
        atk.adj_changes.data[r][c] += sign
        atk.adj_changes.data[c][r] += sign
    atk.flips = [tuple(f) for f in ckpt["flips"]]
    set_rng_state(ckpt["rng"])


def run_flips(atk, data, total, ckpt_path=None, chunk=CHUNK):
    """Flips until `total`, in chunks; one attack() call per chunk equals one long call (state lives in adj_changes
    and the random generators). Checkpoints after each chunk."""
    xd, adj, yd, tr, unlabeled = data
    while len(atk.flips) < total:
        atk.attack(xd, adj, yd, tr, unlabeled, min(chunk, total - len(atk.flips)))
        if ckpt_path:
            torch.save({"flips": atk.flips, "rng": rng_state()}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
    return atk.flips


def run_attack(index):
    ds, split, a = ATTACKS[index]
    device = "cuda"
    t0 = time.time()
    atk, data, ei, sur_acc = build_attack(ds, split, a, device)
    total = n_flips(ei, max_budget(ds))
    ckpt = os.path.join(OUT, f"attack_{ds}_s{split}_a{a}.ckpt")
    if os.path.exists(ckpt):
        resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    flips = run_flips(atk, data, total, ckpt)
    apply_flips(ei, data[0].size(0), flips)  # validates every flip against the graph
    save(f"attack_{ds}_s{split}_a{a}.json", {"flips": flips, "undirected": undirected_count(ei), "surrogate_test_acc": sur_acc,
                                             "gpu": torch.cuda.get_device_name()}, t0)
    os.remove(ckpt)


def run_gate():
    """Pubmed timing on one A-Meta-Self run; the plan follows the pre-registered rule."""
    t0 = time.time()
    atk, data, ei, _ = build_attack("pubmed", 0, 0, "cuda")
    setup = time.time() - t0
    t1 = time.time()
    run_flips(atk, data, GATE_FLIPS)
    per_flip = (time.time() - t1) / GATE_FLIPS
    hours = {b: (setup + per_flip * n_flips(ei, b)) / 3600 for b in (max(BUDGETS), PRIMARY)}
    plan = "full" if hours[max(BUDGETS)] <= GATE_HOURS else "primary" if hours[PRIMARY] <= GATE_HOURS else "none"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "gate.json"), "w") as f:
        json.dump({"hash": own_hash(), "per_flip_s": per_flip, "setup_s": setup, "projected_hours": hours, "plan": plan,
                   "gpu": torch.cuda.get_device_name(), "peak_gb": torch.cuda.max_memory_allocated() / 1e9}, f, indent=1)
    print(json.dumps({"per_flip_s": round(per_flip, 3), "projected_hours": hours, "plan": plan}), flush=True)


# ------------------------------------------------------------------ edge scores on any graph (the recipes of Amendments 13 and 15)
def edge_scores(x, ei, n, pair_seed, post_seed):
    """Score per directed edge on [0, 1] for every weighted arm, and the inferred real shares.
    Same code paths as tune_weights.base_score and joint_sage.base_score; never reads labels or flip records."""
    mask, back = be.undirected_view(ei, n)
    adj = ps.adjacency(ei, n)
    u, v = ps.random_pairs(adj, tw.N_PAIRS, pair_seed)
    cos = be.text_score(x, ei)
    s, null = cos[mask].numpy(), be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy()
    p_b, share_b = tw.anchored_posterior(s, null, post_seed)
    wide = ps.pair_scores(adj, *ei[:, mask].numpy())["wide"]
    bins, null_bins = jc.bin_scores(wide, ps.pair_scores(adj, u, v)["wide"])
    p_j, share_j = jc.mixture_posterior(bins, null_bins, post_seed, s, null)
    w = torch.from_numpy(wide).float()[back]
    scores = {"cos": cos.clamp(0, 1), "cosB": torch.from_numpy(p_b).float()[back], "joint": torch.from_numpy(p_j).float()[back],
              "wide": (w / w[mask].quantile(tw.TOP_QUANTILE).clamp_min(1e-9)).clamp_max(1)}
    return scores, {"cosB": share_b, "joint": share_j}


def best_settings(ds, split):
    return {**js.best_settings(ds, split), "wide": tw.read(f"study_{ds}_s{split}_wide.json")["best"]}


def fit_arm(cell, arm, cfg, scores):
    if arm == "plain":
        return tw.train(cell, torch.ones(cell["ei"].size(1)), cfg, False)
    return tw.train(cell, tw.edge_weight(scores[arm], cfg["floor"], cfg["power"]), cfg, cfg["norm"] == "node")


def make_cell(x, ei, y, trm, vam, tem, split, seed):
    return {"x": x, "ei": ei, "y": y, "tr": trm[split], "va": vam[split], "te": tem[split], "n": x.size(0),
            "n_cls": int(y.max()) + 1, "seed": seed}


def detection(scores, shares, original, mask):
    """How well each score separates original (real) from inserted edges, on undirected edges."""
    real, fake = original[mask], ~original[mask]
    out = {"true_share": real.float().mean().item(), "inserted": int(fake.sum())}
    for arm, b in scores.items():
        bb = b[mask].numpy()
        out[arm] = {"auc": float(ps.auc(bb[real.numpy()], bb[fake.numpy()])) if fake.any() else None,
                    "mean_real": float(bb[real.numpy()].mean()), "mean_fake": float(bb[fake.numpy()].mean()) if fake.any() else None}
        if arm in shares:
            p = np.clip(bb, jc.CLIP, 1 - jc.CLIP)
            t = real.numpy()
            out[arm].update(share=shares[arm], logloss=float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean()))
    return out


def run_victim(index):
    ai, budget = VICTIM[index]
    ds, split, a = ATTACKS[ai]
    t0 = time.time()
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    n = x.size(0)
    if budget > max_budget(ds):
        return
    flips = read(f"attack_{ds}_s{split}_a{a}.json")["flips"] if budget else []
    graph = apply_flips(ei, n, flips[: n_flips(ei, budget)])
    cell = make_cell(x, graph, y, trm, vam, tem, split, seed_of("victim", ds, split, a))
    mask, _ = be.undirected_view(graph, n)
    key = graph[0] * n + graph[1]
    original = torch.isin(key, ei[0] * n + ei[1])
    best = best_settings(ds, split)
    tag = 100 * ai + int(round(100 * budget))
    scores, shares = edge_scores(x, graph, n, 43_000_000 + tag, 44_000_000 + tag)
    rows = {}
    for arm in ARMS:
        model, val = fit_arm(cell, arm, best[arm], scores)
        rows[arm] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"])}
    model, val = tw.train(cell, original.float(), best["plain"], False)  # oracle: inserted edges get weight 0
    rows["oracle"] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"])}
    model, val = vw.fit_plain(lambda: arm_models.GCN(x.size(1), vw.BASE_HID, cell["n_cls"]), x, graph, y, cell["tr"], cell["va"], cell["seed"])
    rows["gcn"] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"])}
    if not budget:
        mlp = s2.fit_mlp(x, y, cell["tr"], cell["va"], cell["seed"])
        rows["mlp"] = {"acc": fx.acc(mlp(x), y, cell["te"])}
    removed = sum(1 for f in flips[: n_flips(ei, budget)] if f[2] == -1)
    save(f"victim_{ds}_s{split}_a{a}_b{int(round(100 * budget))}.json",
         {"budget": budget, "flips": n_flips(ei, budget), "removed": removed, "rows": rows,
          "detection": detection(scores, shares, original, mask) if budget else None}, t0)


# ------------------------------------------------------------------ part A: adaptive evasion
class EvasionSAGE(arm_models.SAGE):
    """The trained weighted SAGE of tune_weights.train, with weights recomputed for any edge list.
    Candidate edges from the attack carry a mask m in (0, 1]; the coefficient is w(edge) * m and, for degree
    normalisation, the mass is sum(w m) / sum(m). With m = 1 it equals FixedWeightSAGE exactly."""

    def __init__(self, in_dim, hid, out_dim, score_fn, floor, power, scale, normalise):
        super().__init__(in_dim, hid, out_dim)
        self.score_fn, self.floor, self.power, self.scale, self.normalise = score_fn, floor, power, scale, normalise

    def _coeff_mass(self, x, edge_index, edge_weight):
        m = torch.ones(edge_index.size(1)) if edge_weight is None else edge_weight
        with torch.no_grad():
            w = tw.edge_weight(self.score_fn(x, edge_index), self.floor, self.power) / self.scale
        coeff = w * m
        if self.normalise:
            return coeff, None
        n = x.size(0)
        total = scatter(coeff, edge_index[1], dim=0, dim_size=n, reduce="sum")
        return coeff, total / scatter(m, edge_index[1], dim=0, dim_size=n, reduce="sum").clamp_min(1)


def cos_score(x, ei):
    return be.text_score(x, ei).clamp(0, 1)


class CosLookup:
    """cosB as a function of the cosine: the monotone P(real) fitted on the clean training graph, interpolated
    between observed cosines (ties averaged) and held flat outside them. Picklable."""

    def __init__(self, s, p):
        self.xs, inverse = np.unique(np.asarray(s, dtype=np.float64), return_inverse=True)
        self.ys = np.bincount(inverse, weights=p) / np.bincount(inverse)

    def __call__(self, x, ei):
        c = be.text_score(x, ei).double().numpy()
        return torch.from_numpy(np.interp(c, self.xs, self.ys)).float()


def adaptive_models(x, ei, y, trm, vam, tem, split, seed, best, pair_seed, post_seed):
    """Train plain, cos and cosB on the clean graph exactly as tune_weights.train, then wrap each as EvasionSAGE."""
    n = x.size(0)
    cell = make_cell(x, ei, y, trm, vam, tem, split, seed)
    mask, _ = be.undirected_view(ei, n)
    u, v = ps.random_pairs(ps.adjacency(ei, n), tw.N_PAIRS, pair_seed)
    s = be.text_score(x, ei)[mask].numpy()
    p, share = tw.anchored_posterior(s, be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy(), post_seed)
    fns = {"plain": lambda xx, e: torch.ones(e.size(1)), "cos": cos_score, "cosB": CosLookup(s, p)}
    models, vals = {}, {}
    for arm in ADAPT_ARMS:
        cfg = best[arm]
        floor, power, normalise = (1.0, 1.0, False) if arm == "plain" else (cfg["floor"], cfg["power"], cfg["norm"] == "node")
        w = tw.edge_weight(fns[arm](x, ei), floor, power)
        fixed, vals[arm] = tw.train(cell, w, cfg, normalise)
        model = EvasionSAGE(x.size(1), cfg["hidden"], cell["n_cls"], fns[arm], floor, power, w.mean().item(), normalise)
        model.load_state_dict({k: v for k, v in fixed.state_dict().items() if k not in ("weight", "mass")})
        model.dropout = cfg["dropout"]
        model.eval()
        with torch.no_grad():
            gap = (model(x, ei) - fixed(x, ei)).abs().max().item()
        if gap > 1e-4:
            raise RuntimeError(f"EvasionSAGE {arm} differs from the trained model by {gap}")
        models[arm] = model
    return models, vals, cell, share


def run_adaptive(index):
    ds, split, seed_i = ADAPT[index]
    t0 = time.time()
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    seed = seed_of("adapt", ds, split, seed_i)
    models, vals, cell, share = adaptive_models(x, ei, y, trm, vam, tem, split, seed, best_settings(ds, split), 45_000_000 + seed, 46_000_000 + seed)
    te = cell["te"].nonzero().view(-1)
    budget = n_flips(ei, PRIMARY)
    graphs = {"clean": ei}
    for arm, model in models.items():
        for name, off, mode, loss, lr in OWN_ATTACKS:
            pert = fu.prbcd_strong(model, x, ei, y, te, budget, seed + off, mode, loss, lr)
            edits = undirected_count(pert) - undirected_count(ei)
            changed = len(set(map(tuple, pert[:, pert[0] < pert[1]].t().tolist())) ^ set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist())))
            if changed > budget:
                raise RuntimeError(f"{arm}/{name}: {changed} edits > budget {budget} (net {edits})")
            graphs[f"{arm}/{name}"] = pert
    rows = {}
    for arm, model in models.items():
        with torch.no_grad():
            right = {g: (model(x, e).argmax(-1) == y)[te] for g, e in graphs.items()}
        own = [g for g in graphs if g.startswith(arm + "/")]
        rows[arm] = {"val": vals[arm], "clean": right["clean"].float().mean().item(),
                     "worst": torch.stack(list(right.values())).all(0).float().mean().item(),
                     "worst_own": torch.stack([right["clean"]] + [right[g] for g in own]).all(0).float().mean().item(),
                     "per_graph": {g: r.float().mean().item() for g, r in right.items()}}
    save(f"adaptive_{ds}_s{split}_{seed_i}.json", {"budget": budget, "share": share, "rows": rows}, t0)


# ------------------------------------------------------------------ analysis
def verdict(r, p_holm, guard_ok):
    return tw.verdict(r, p_holm, guard_ok)


def has_advantage(v):
    return v in ("SUPPORTED", "SMALL ADVANTAGE")


def useful(r, v):
    """The learner's minimum (recorded before Amendment 15's results): an advantage with mean >= +1 point."""
    return has_advantage(v) and r["mean"] >= 1


def analyze():
    meta_ds = [ds for ds in DATASETS if ds != "pubmed" or gate_plan() != "none"]
    need = 2 if len(meta_ds) == 3 else len(meta_ds)
    vic = lambda ds, b: [read(f"victim_{ds}_s{s}_a{a}_b{int(round(100 * b))}.json") for d, s, a in ATTACKS if d == ds]
    acc = lambda cells, arm: np.array([c["rows"][arm]["acc"] for c in cells], dtype=float)
    ada = {ds: [read(f"adaptive_{d}_s{s}_{a}.json") for d, s, a in ADAPT if d == ds] for ds in DATASETS}
    col = lambda ds, arm, key: np.array([c["rows"][arm][key] for c in ada[ds]], dtype=float)
    tests, guards = {}, {}
    for t, a, b in TESTS_M:
        for ds in meta_ds:
            tests[t, ds] = an.paired(acc(vic(ds, PRIMARY), a) - acc(vic(ds, PRIMARY), b))
            guards[t, ds] = an.paired(acc(vic(ds, 0.0), a) - acc(vic(ds, 0.0), b))
    for t, a, b in TESTS_A:
        for ds in DATASETS:
            tests[t, ds] = an.paired(col(ds, a, "worst") - col(ds, b, "worst"))
            guards[t, ds] = an.paired(col(ds, a, "clean") - col(ds, b, "clean"))
    ph = an.holm({k: v["p"] for k, v in tests.items()})
    names = {t: (a, b) for t, a, b in TESTS_M + TESTS_A}
    v = {k: verdict(r, ph[k], be.guardrail(guards[k])) for k, r in tests.items()}
    print(f"## Family T (Amendment 16): {len(tests)} tests, one Holm adjustment (points). T1-T4: Metattack at {PRIMARY:.0%}, test accuracy;"
          f" T5-T6: adaptive evasion at {PRIMARY:.0%}, worst-node accuracy. Metattack datasets: {', '.join(meta_ds)}")
    for (t, ds), r in tests.items():
        a, b = names[t]
        g = guards[t, ds]
        print(f"{t} {ds:9s} {a + ' - ' + b:12s} {an.fmt(r)} holm={ph[t, ds]:.4f} -> {v[t, ds]}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print("\n## Descriptive: family T differences by split (mean points per split; seeds share splits, so the tests are conditional on them)")
    m_tests = {x[0] for x in TESTS_M}
    for t, a, b in TESTS_M + TESTS_A:
        for ds in (meta_ds if t in m_tests else DATASETS):
            if t in m_tests:
                keys, diff = [s for d, s, _ in ATTACKS if d == ds], acc(vic(ds, PRIMARY), a) - acc(vic(ds, PRIMARY), b)
            else:
                keys, diff = [s for d, s, _ in ADAPT if d == ds], col(ds, a, "worst") - col(ds, b, "worst")
            print(f"{t} {ds:9s} " + "  ".join(f"s{s} {100 * diff[np.array(keys) == s].mean():+.2f}" for s in SPLITS))
    count = lambda t, dss, rule: sum(rule(tests[t, ds], v[t, ds]) for ds in dss)
    print("\n## Pre-registered readings")
    print("Bayesian step under Metattack (T2):", "MATTERS" if count("T2", meta_ds, useful) >= need else "NO USEFUL DIFFERENCE")
    print("Bayesian step under adaptive attack (T6):", "MATTERS" if count("T6", DATASETS, useful) >= 2 else "NO USEFUL DIFFERENCE")
    print("Bayesian weight under Metattack (T1):", "HELPS" if count("T1", meta_ds, lambda r, vv: vv == "SUPPORTED") >= need else "NOT ESTABLISHED")
    print("Bayesian weight under adaptive attack (T5):", "SURVIVES" if count("T5", DATASETS, useful) >= 2 else "NOT ESTABLISHED")
    print("\n## Descriptive: Metattack, mean test accuracy (%) by budget, and drop from the clean graph (points)")
    for ds in meta_ds:
        for b in (0.0,) + BUDGETS:
            if b > max_budget(ds):
                continue
            cells = vic(ds, b)
            line = "  ".join(f"{arm} {100 * acc(cells, arm).mean():.2f}" for arm in ARMS + ("oracle", "gcn"))
            drop = "  ".join(f"{arm} {100 * (acc(vic(ds, 0.0), arm) - acc(cells, arm)).mean():+.2f}" for arm in ARMS + ("gcn",)) if b else ""
            print(f"{ds:9s} {b:4.0%} {line}" + (f"   | drop {drop}" if drop else f"   mlp {100 * acc(cells, 'mlp').mean():.2f}"))
    print("\n## Descriptive: Metattack, other differences by budget (points, unadjusted)")
    for a, b in (("cos", "plain"), ("joint", "cosB"), ("joint", "plain"), ("oracle", "cosB")):
        for ds in meta_ds:
            for bud in BUDGETS:
                if bud <= max_budget(ds):
                    print(f"{a + ' - ' + b:14s} {ds:9s} {bud:4.0%} {an.fmt(an.paired(acc(vic(ds, bud), a) - acc(vic(ds, bud), b)))}")
    print("\n## Descriptive: how well each score separates original from inserted edges (AUC; P(real) log loss; inferred vs true share)")
    for ds in meta_ds:
        for b in BUDGETS:
            if b > max_budget(ds):
                continue
            d = [c["detection"] for c in vic(ds, b)]
            m = lambda arm, k: np.mean([x[arm][k] for x in d])
            print(f"{ds:9s} {b:4.0%} inserted {np.mean([x['inserted'] for x in d]):.0f} (removed {np.mean([c['removed'] for c in vic(ds, b)]):.0f})  "
                  + "  ".join(f"{arm} {m(arm, 'auc'):.3f}" for arm in ("cos", "cosB", "joint", "wide"))
                  + f"  | logloss cosB {m('cosB', 'logloss'):.3f} joint {m('joint', 'logloss'):.3f}"
                  + f"  | share cosB {m('cosB', 'share'):.2f} joint {m('joint', 'share'):.2f} (true {np.mean([x['true_share'] for x in d]):.2f})")
    print("\n## Descriptive: adaptive evasion (%): clean, worst-node over the union, worst-node over own attacks only")
    for ds in DATASETS:
        print(f"{ds:9s} " + "  ".join(f"{arm} {100 * col(ds, arm, 'clean').mean():.2f}/{100 * col(ds, arm, 'worst').mean():.2f}/{100 * col(ds, arm, 'worst_own').mean():.2f}" for arm in ADAPT_ARMS))
    print("\n## Pubmed gate:", json.dumps({k: v for k, v in json.load(open(os.path.join(OUT, "gate.json"))).items() if k != "hash"}))
    print("hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def toy(n=40, d=8, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, k, (n,), generator=g)
    x = torch.randn(n, d, generator=g) + torch.nn.functional.one_hot(y, k).repeat(1, d // k + 1)[:, :d].double()
    a = (torch.rand(n, n, generator=g) < 0.12).double()
    a = torch.triu(a, 1)
    a = a + a.t()
    a[torch.arange(n), (torch.arange(n) + 1) % n] = 1  # a ring keeps every degree >= 2
    a[(torch.arange(n) + 1) % n, torch.arange(n)] = 1
    return x, a, y, torch.arange(0, 12), torch.arange(12, 20), torch.arange(12, n)


def toy_flips(cls, exact_order, total, chunks=None, seed=5):
    x, a, y, tr, va, unl = toy()
    torch.manual_seed(seed)
    sur = vm.GCN(x.size(1), 4, 3, dropout=0, with_relu=False, with_bias=False)
    sur.fit(x, a, y, tr, va, patience=10, exact_order=exact_order)
    atk = cls(sur, x.size(0), lambda_=0, train_iters=15, exact_order=exact_order)
    if chunks is None:
        atk.attack(x, a, y, tr, unl, total)
        return atk.flips
    first = run_flips(atk, (x, a, y, tr, unl), chunks)
    state = {"flips": list(first), "rng": rng_state()}
    torch.manual_seed(999)  # scramble, then resume as a new job would
    sur2 = vm.GCN(x.size(1), 4, 3, dropout=0, with_relu=False, with_bias=False)
    sur2.load_state_dict(sur.state_dict())
    sur2.output = sur.output
    atk2 = cls(sur2, x.size(0), lambda_=0, train_iters=15, exact_order=exact_order)
    resume(atk2, state)
    return run_flips(atk2, (x, a, y, tr, unl), total)


def selfcheck():
    torch.set_num_threads(4)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    for cls in (vm.Metattack, vm.MetaApprox):
        src, ours = toy_flips(cls, True, 8), toy_flips(cls, False, 8)
        check(f"{cls.__name__}: reordered products give the source's flips", src == ours, f"{ours}")
        check(f"{cls.__name__}: 4 flips are the first 4 of 8 (budgets are prefixes)", toy_flips(cls, False, 4) == ours[:4])
        check(f"{cls.__name__}: stop after 3, resume, finish = one run", toy_flips(cls, False, 8, chunks=3) == ours)
    torch.set_default_dtype(default)

    x, ei, y, trm, vam, tem = fu.load_data("cora")
    n = x.size(0)
    rng = np.random.default_rng(0)
    fake = [(int(u), int(v), 1) for u, v in rng.integers(0, n, (40, 2)) if u != v]
    fake = list({(min(u, v), max(u, v)): (u, v, s) for u, v, s in fake if (min(u, v), max(u, v)) not in set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))}.values())[:20]
    drop = [(int(u), int(v), -1) for u, v in ei[:, ei[0] < ei[1]][:, :5].t().tolist()]
    g = apply_flips(ei, n, fake + drop)
    check("apply_flips: symmetric simple graph with the right count", undirected_count(g) == undirected_count(ei) + 20 - 5 and ps.adjacency(g, n) is not None)
    try:
        apply_flips(ei, n, [drop[0], drop[0]])
        check("apply_flips rejects removing an absent edge", False)
    except ValueError:
        check("apply_flips rejects removing an absent edge", True)

    t0 = time.time()
    atk, data, ei_c, sur_acc = build_attack("cora", 0, 0, "cpu")
    atk.train_iters = 100
    flips = run_flips(atk, data, 2)
    apply_flips(ei_c, n, flips)
    check("real Cora Metattack: 2 valid flips on CPU", len(flips) == 2, f"{flips}, surrogate test acc {sur_acc:.3f}, {time.time() - t0:.0f}s")

    cell = js.load_cell("cora", 50, "random", be.TOP, False)
    graph, li = 50, be.TOP
    mine, _ = edge_scores(cell["x"], cell["ei"], cell["n"], 30_000_000 + 10 * graph + li, 31_000_000 + 10 * graph + li)
    for arm in ("cos", "cosB", "joint"):
        ref = js.base_score("cora", graph, "random", li, False, arm)[0]
        check(f"edge_scores {arm} = Amendment 15's score on Cora graph 50", torch.allclose(mine[arm], ref, atol=1e-6))
    ref = tw.base_score("cora", 30, be.TOP, False, "wide")[0]
    c30 = tw.load_cell("cora", 30, be.TOP, False)
    w30, _ = edge_scores(c30["x"], c30["ei"], c30["n"], 1, 2)
    check("edge_scores wide = Amendment 13's score on Cora graph 30", torch.allclose(w30["wide"], ref, atol=1e-6))

    best = best_settings("cora", 0)
    models, vals, cell, share = adaptive_models(x, ei, y, trm, vam, tem, 0, 7, best, 11, 12)
    check("EvasionSAGE equals the trained models on the clean graph (asserted inside)", True, f"val {vals}, share {share:.2f}")
    for arm in ("cos", "cosB"):
        mask_w = torch.ones(ei.size(1), requires_grad=True)
        out = models[arm](x, ei, mask_w)
        torch.nn.functional.cross_entropy(out[cell["te"]], y[cell["te"]]).backward()
        check(f"{arm}: the attack gets a gradient through every edge mask", mask_w.grad.abs().gt(0).float().mean().item() > 0.5,
              f"share nonzero {mask_w.grad.abs().gt(0).float().mean().item():.2f}")
    te = cell["te"].nonzero().view(-1)
    pert = fu.prbcd_strong(models["cosB"], x, ei, y, te, 50, 3, "ste", "prob_margin", 1.0, epochs=20)
    changed = len(set(map(tuple, pert[:, pert[0] < pert[1]].t().tolist())) ^ set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist())))
    with torch.no_grad():
        before, after = fx.acc(models["cosB"](x, ei), y, cell["te"]), fx.acc(models["cosB"](x, pert), y, cell["te"])
    check("short PRBCD on cosB stays within budget and lowers accuracy", changed <= 50 and after <= before, f"{changed} edits, {before:.3f} -> {after:.3f}")
    check("design sizes", len(ATTACKS) == 39 and len(VICTIM) == 234 and len(ADAPT) == 39)
    print("SELFCHECK PASSED", own_hash())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--gate", action="store_true")
    p.add_argument("--attack", type=int)
    p.add_argument("--victim", type=int)
    p.add_argument("--adaptive", type=int)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.selfcheck:
        selfcheck()
    elif a.gate:
        run_gate()
    elif a.attack is not None:
        run_attack(a.attack)
    elif a.victim is not None:
        run_victim(a.victim)
    elif a.adaptive is not None:
        run_adaptive(a.adaptive)
    elif a.analyze:
        analyze()


if __name__ == "__main__":
    main()
