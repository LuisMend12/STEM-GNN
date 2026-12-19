"""Amendment 20 (family N): a per-node Bayesian weight with a training-node prior (cosN), and a Metattack barred from
training nodes.

cosN. The mixture of cosB (tune_weights.anchored_posterior): real cosines ~ Normal(m1, v1), fake cosines from the fixed
anchor KDE of random non-edge pairs. The change: each edge group g (number of training endpoints: 0, 1 or 2) has its
own real share pi_g with a Beta(1, 1) prior; m1 and v1 are shared. Gibbs as in cosB; P(real) is made monotone in the
cosine within each group. Fitted without labels (groups use training membership only). Weight mapping and SAGE settings
are cosB's (Amendment 13). With every edge in one group, cosN equals cosB exactly (same draws in the same order).
cosN reads node text through the cosine: a labelled text reference (Amendment 20).

Part M: cosN on every Amendment 16 Metattack graph of Cora and Citeseer at 20% and on its clean graph (budget 0).
Part B: Metattack (same surrogate, seeds and budget as Amendment 16) barred from flipping any pair that touches a
training node; plain, cos, cosB, cosN and the oracle are trained on each barred graph.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/node_prior.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/node_prior.py --attack 0     # GPU: 0..29 = Cora/Citeseer x split x attack seed
  python STEM-GNN/scripts/vgae_weighting/node_prior.py --partm 0      # CPU: 0..59 = attack x budget (0, 20%)
  python STEM-GNN/scripts/vgae_weighting/node_prior.py --victim 0     # CPU: 0..29, on the barred graphs
  python STEM-GNN/scripts/vgae_weighting/node_prior.py --analyze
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
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ms = _load("metattack_sage", "metattack_sage.py")
tw, be, ps, an, fx, vm = ms.tw, ms.be, ms.ps, ms.an, ms.fx, ms.vm

OUT = os.path.join(ms.fu.OUT, "node_prior")
META = ("cora", "citeseer")  # Pubmed has no Metattack graphs (Amendment 16 gate plan "none")
ATTACKS = [i for i, (ds, _, _) in enumerate(ms.ATTACKS) if ds in META]  # indices into ms.ATTACKS
PART_M = [(ai, b) for ai in ATTACKS for b in (0.0, ms.PRIMARY)]
N_GROUPS = 3
REPRO_TOL = 1e-9
RECALL = 0.95
B_PAIR_SEED, B_POST_SEED, N_POST_SEED = 49_000_000, 50_000_000, 51_000_000
B_ARMS = ("plain", "cos", "cosB", "cosN")
TESTS = (("N1", "cosN", "cos", "M"), ("N2", "cosN", "cosB", "M"), ("N3", "cosN", "cos", "B"))
DISARMED_POINTS = 2.0
USEFUL_POINTS = 1.0


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ms.own_hash().encode()).hexdigest()[:16]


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


# ------------------------------------------------------------------ the per-node Bayesian weight
def grouped_posterior(scores, null_scores, groups, seed, n_groups=N_GROUPS):
    """Monotone P(real) per edge (within each group) and the mean real share per group.
    Same sampler as tune_weights.anchored_posterior; only the share is per group. Empty groups take no random draws,
    so with one group the draws, and the result, equal anchored_posterior's exactly."""
    s = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1, 1, 2001)
    f0 = np.interp(s, grid, gaussian_kde(rng.choice(null_scores, 10_000))(grid)) + 1e-12
    pi, m1, v1 = np.full(n_groups, 0.5), np.quantile(s, 0.75), s.var() + 1e-6
    members = [groups == g for g in range(n_groups)]
    total, shares = np.zeros(len(s)), []
    for it in range(tw.B_ITER):
        pg = pi[groups]
        real = pg * np.exp(be.log_normal(s, m1, v1))
        p = real / (real + (1 - pg) * f0)
        r = rng.random(len(s)) < p
        for g, in_g in enumerate(members):
            if in_g.any():
                rg = r[in_g]
                pi[g] = np.clip(rng.beta(1 + rg.sum(), 1 + (~rg).sum()), 1e-9, 1 - 1e-9)
        if r.any():
            m1 = be.draw_mean(rng, s[r], v1)
            v1 = be.draw_var(rng, s[r], m1)
        if it >= tw.B_BURN:
            total += p
            shares.append(pi.copy())
    mean_p = total / (tw.B_ITER - tw.B_BURN)
    out = np.empty(len(s))
    for in_g in members:
        if in_g.any():
            idx = np.flatnonzero(in_g)
            out[idx] = tw.rising(mean_p[idx], np.argsort(s[idx], kind="stable"))
    share = np.mean(shares, 0)
    return out, [float(share[g]) if members[g].any() else None for g in range(n_groups)]


def edge_groups(edges, train_mask):
    u, v = edges
    return (train_mask[u].long() + train_mask[v].long()).numpy()


def scores_on(x, graph, n, train_mask, pair_seed, post_seed, prior_seed):
    """cos, cosB (Amendment 16's recipe) and cosN per directed edge, plus shares and per-edge data on undirected edges.
    Never reads labels or flip records. Checks on every graph that one-group cosN equals cosB exactly."""
    mask, back = be.undirected_view(graph, n)
    u, v = ps.random_pairs(ps.adjacency(graph, n), tw.N_PAIRS, pair_seed)
    cos = be.text_score(x, graph)
    s, null = cos[mask].numpy(), be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy()
    p_b, share_b = tw.anchored_posterior(s, null, post_seed)
    one, _ = grouped_posterior(s, null, np.zeros(len(s), dtype=np.int64), post_seed)
    if not np.array_equal(one, p_b):
        raise SystemExit(f"one-group cosN != cosB (max gap {np.abs(one - p_b).max()})")
    groups = edge_groups((graph[0][mask], graph[1][mask]), train_mask)
    p_n, share_n = grouped_posterior(s, null, groups, prior_seed)
    to_dir = lambda p: torch.from_numpy(p).float()[back]
    scores = {"cos": cos.clamp(0, 1), "cosB": to_dir(p_b), "cosN": to_dir(p_n)}
    return scores, {"cosB": share_b, "cosN": share_n}, mask, groups


def kept_fake(real, fake):
    """Share of inserted edges kept at the cutoff keeping >= RECALL of real edges (ties keep more), and the recall."""
    cut = np.quantile(real, 1 - RECALL, method="lower")
    return float((fake >= cut).mean()), float((real >= cut).mean())


def detection(scores, shares, original, mask, groups):
    real, fake = original[mask].numpy(), ~original[mask].numpy()
    out = {"inserted": int(fake.sum()), "true_share": float(real.mean()), "shares": shares,
           "group_edges": [int((groups == g).sum()) for g in range(N_GROUPS)],
           "group_inserted": [int((fake & (groups == g)).sum()) for g in range(N_GROUPS)]}
    for arm in ("cos", "cosB", "cosN"):
        b = scores[arm][mask].numpy()
        if fake.any():
            kept, recall = kept_fake(b[real], b[fake])
            out[arm] = {"auc": float(ps.auc(b[real], b[fake])), "kept": kept, "recall": recall}
    return out


# ------------------------------------------------------------------ the barred attack
class _Barred:
    """Mixin: pairs in BLOCKED (n x n bool) get score -1 after the source's filters, so argmax never picks one:
    eligible scores are min-shifted to >= 0, even in an all-zero tie."""
    BLOCKED = None

    def get_adj_score(self, adj_grad, modified_adj):
        score = super().get_adj_score(adj_grad, modified_adj)
        if self.BLOCKED is None:
            return score
        blocked = self.BLOCKED.to(score.device) | torch.eye(score.size(0), dtype=torch.bool, device=score.device)  # self-pairs are not edges
        score = score.masked_fill(blocked, -1.0)
        if not bool((score >= 0).any()):
            raise RuntimeError("barred attack: no eligible pair left")
        return score


def barred_class(base, blocked):
    return type(f"Barred{base.__name__}", (_Barred, base), {"BLOCKED": blocked})


def training_block(train_mask):
    t = train_mask.view(-1)
    return t[:, None] | t[None, :]


def build_barred(ds, split, a, device):
    """Amendment 16's build_attack (same surrogate and seed), then the attack object becomes its barred subclass."""
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, device)
    _, _, _, trm, _, _ = ms.fu.load_data(ds)
    atk.__class__ = barred_class(type(atk), training_block(trm[split]).to(device))
    return atk, data, ei, sur_acc, trm[split]


def touches_training(flips, train_mask):
    return sum(1 for r, c, _ in flips if bool(train_mask[r]) or bool(train_mask[c]))


def run_attack(i):
    ds, split, a = ms.ATTACKS[ATTACKS[i]]
    t0 = time.time()
    atk, data, ei, sur_acc, train_mask = build_barred(ds, split, a, "cuda")
    total = ms.n_flips(ei, ms.PRIMARY)
    os.makedirs(OUT, exist_ok=True)
    ckpt = os.path.join(OUT, f"barred_{ds}_s{split}_a{a}.ckpt")
    if os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        if touches_training(atk.flips, train_mask):
            raise SystemExit(f"{ckpt}: checkpoint holds flips at training nodes; not a barred run")
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)
    bad = touches_training(flips, train_mask)
    if bad:
        raise SystemExit(f"{bad} barred flips touch a training node")
    save(f"barred_{ds}_s{split}_a{a}.json", {"flips": flips, "undirected": ms.undirected_count(ei),
                                             "surrogate_test_acc": sur_acc, "gpu": torch.cuda.get_device_name()}, t0)
    os.remove(ckpt)


# ------------------------------------------------------------------ victims
def setup(ai, flips):
    ds, split, a = ms.ATTACKS[ai]
    x, ei, y, trm, vam, tem = ms.fu.load_data(ds)
    n = x.size(0)
    graph = ms.apply_flips(ei, n, flips)
    cell = ms.make_cell(x, graph, y, trm, vam, tem, split, ms.seed_of("victim", ds, split, a))
    original = torch.isin(graph[0] * n + graph[1], ei[0] * n + ei[1])
    return ds, split, a, x, y, n, graph, cell, original, trm[split]


def part_m(j):
    """cosN on one Amendment 16 victim graph; returns (name, blob). Stops unless the rebuilt scores match the saved run."""
    ai, budget = PART_M[j]
    ds, split, a = ms.ATTACKS[ai]
    vname = f"victim_{ds}_s{split}_a{a}_b{int(round(100 * budget))}.json"
    saved = ms.read(vname)
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], budget)] if budget else []
    ds, split, a, x, y, n, graph, cell, original, train_mask = setup(ai, flips)
    tag = 100 * ai + int(round(100 * budget))
    scores, shares, mask, groups = scores_on(x, graph, n, train_mask, 43_000_000 + tag, 44_000_000 + tag, N_POST_SEED + tag)
    det = detection(scores, shares, original, mask, groups) if budget else None
    if budget:
        gaps = (abs(det["cos"]["auc"] - saved["detection"]["cos"]["auc"]), abs(shares["cosB"] - saved["detection"]["cosB"]["share"]))
        if max(gaps) > REPRO_TOL:
            raise SystemExit(f"{vname}: rebuilt cos AUC / cosB share differ from Amendment 16 by {gaps}")
    cfg = ms.best_settings(ds, split)["cosB"]
    model, val = ms.fit_arm(cell, "cosN", cfg, scores)
    row = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"])}
    model_b, _ = ms.fit_arm(cell, "cosB", cfg, scores)
    repro = abs(fx.acc(model_b(x, graph), y, cell["te"]) - saved["rows"]["cosB"]["acc"])  # descriptive; training is not bit-stable
    return "m_" + vname, {"budget": budget, "cosN": row, "shares": shares, "detection": det, "cosB_acc_gap": repro}


def part_b(i, flips=None):
    """Every arm on one barred graph; returns (name, blob)."""
    ai = ATTACKS[i]
    ds, split, a = ms.ATTACKS[ai]
    name = f"barred_{ds}_s{split}_a{a}.json"
    if flips is None:
        flips = read(name)["flips"]
    ds, split, a, x, y, n, graph, cell, original, train_mask = setup(ai, flips)
    if touches_training(flips, train_mask):
        raise SystemExit(f"{name}: a barred flip touches a training node")
    tag = 100 * ai + int(round(100 * ms.PRIMARY))
    scores, shares, mask, groups = scores_on(x, graph, n, train_mask, B_PAIR_SEED + tag, B_POST_SEED + tag, N_POST_SEED + 50 + tag)
    best = ms.best_settings(ds, split)
    best = {**best, "cosN": best["cosB"]}
    rows = {}
    for arm in B_ARMS:
        model, val = ms.fit_arm(cell, arm, best[arm], scores)
        rows[arm] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"])}
    model, val = tw.train(cell, original.float(), best["plain"], False)  # oracle: inserted edges weighted 0
    rows["oracle"] = {"val": val, "acc": fx.acc(model(x, graph), y, cell["te"])}
    removed = sum(1 for f in flips if f[2] == -1)
    return "v_" + name, {"flips": len(flips), "removed": removed, "rows": rows,
                         "detection": detection(scores, shares, original, mask, groups)}


def run_job(fn, k):
    t0 = time.time()
    name, blob = fn(k)
    save(name, blob, t0)


# ------------------------------------------------------------------ analysis
def analyze():
    cells = lambda ds: [ai for ai in ATTACKS if ms.ATTACKS[ai][0] == ds]
    vname = lambda ai, b: "victim_{}_s{}_a{}_b{}.json".format(*ms.ATTACKS[ai], int(round(100 * b)))
    bname = lambda ai: "barred_{}_s{}_a{}.json".format(*ms.ATTACKS[ai])
    arr = lambda xs: np.array(xs, dtype=float)

    def acc(ds, part, arm, b=ms.PRIMARY):
        if part == "B":
            return arr([read("v_" + bname(ai))["rows"][arm]["acc"] for ai in cells(ds)])
        if arm == "cosN":
            return arr([read("m_" + vname(ai, b))["cosN"]["acc"] for ai in cells(ds)])
        return arr([ms.read(vname(ai, b))["rows"][arm]["acc"] for ai in cells(ds)])

    tests = {(t, ds): an.paired(acc(ds, part, a) - acc(ds, part, b)) for t, a, b, part in TESTS for ds in META}
    guards = {(t, ds): an.paired(acc(ds, "M", a, 0.0) - acc(ds, "M", b, 0.0)) for t, a, b, _ in TESTS for ds in META}
    ph = an.holm({k: r["p"] for k, r in tests.items()})
    v = {k: tw.verdict(r, ph[k], be.guardrail(guards[k])) for k, r in tests.items()}
    useful = lambda t, ds: v[t, ds] in ("SUPPORTED", "SMALL ADVANTAGE") and tests[t, ds]["mean"] >= USEFUL_POINTS
    drop = {ds: 100 * (acc(ds, "M", "plain", 0.0) - acc(ds, "B", "plain")).mean() for ds in META}
    disarmed = {ds: drop[ds] <= DISARMED_POINTS for ds in META}
    names = {t: (a, b, part) for t, a, b, part in TESTS}
    print(f"## Family N (Amendment 20): {len(tests)} tests, one Holm adjustment (points), test accuracy at {ms.PRIMARY:.0%}. "
          f"M = original Metattack, B = barred from training nodes. hash {own_hash()}")
    for (t, ds), r in tests.items():
        a, b, part = names[t]
        g = guards[t, ds]
        shown = "NOT TESTED (barring disarms the attack)" if part == "B" and disarmed[ds] else v[t, ds]
        print(f"{t} {ds:9s} {a} - {b} [{part}] {an.fmt(r)} holm={ph[t, ds]:.4f} -> {shown}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print("\n## Pre-registered readings")
    both = lambda t: all(useful(t, ds) for ds in META)
    print("The prior helps against Metattack (N1):", "YES" if both("N1") else "NOT ESTABLISHED")
    print("The prior improves the Bayesian weight (N2):", "YES" if both("N2") else "NOT ESTABLISHED")
    n3_ok = all(useful("N3", ds) and not disarmed[ds] for ds in META)
    print("The prior survives the attacker who knows it (N3, this barred strategy only):", "YES" if n3_ok else "NOT ESTABLISHED")
    if both("N1") and not n3_ok:
        print("  -> N1 useful but N3 not: the gain is a counter to Metattack's habits, not a defence; the per-node prior stops here.")
    print("Attack disarmed (plain within 2 points of clean under the barred attack):",
          ", ".join(f"{ds} drop {drop[ds]:+.2f} -> {'DISARMED' if disarmed[ds] else 'not disarmed'}" for ds in META))
    cora = tests["N3", "cora"]["mean"]
    print(f"Learner's prediction (cosN >= +1 over cos on Cora under the barred attack): mean {cora:+.2f} -> "
          f"{'RIGHT' if cora >= USEFUL_POINTS else 'WRONG'}")
    print("\n## Descriptive: differences by split (mean points; seeds share 3 splits)")
    for t, a, b, part in TESTS:
        for ds in META:
            keys = np.array([ms.ATTACKS[ai][1] for ai in cells(ds)])
            diff = acc(ds, part, a) - acc(ds, part, b)
            print(f"{t} {ds:9s} " + "  ".join(f"s{s} {100 * diff[keys == s].mean():+.2f}" for s in ms.SPLITS))
    print("\n## Descriptive: mean test accuracy (%): clean / original Metattack 20% / barred 20%")
    for ds in META:
        line = []
        for arm in ("plain", "cos", "cosB", "cosN", "oracle"):
            clean = "  -  " if arm == "oracle" else f"{100 * acc(ds, 'M', arm, 0.0).mean():.2f}"
            line.append(f"{arm} {clean}/{100 * acc(ds, 'M', arm).mean():.2f}/{100 * acc(ds, 'B', arm).mean():.2f}")
        mlp = arr([ms.read(vname(ai, 0.0))["rows"]["mlp"]["acc"] for ai in cells(ds)])  # no graph: the same model under every attack
        print(f"{ds:9s} " + "  ".join(line) + f"  mlp {100 * mlp.mean():.2f}")
    print("\n## Descriptive: other differences (points, unadjusted)")
    for a, b, part in (("cosN", "plain", "M"), ("cosN", "plain", "B"), ("cosN", "cosB", "B"), ("cos", "plain", "B")):
        for ds in META:
            print(f"{a} - {b} [{part}] {ds:9s} {an.fmt(an.paired(acc(ds, part, a) - acc(ds, part, b)))}")
    print("\n## Descriptive: detection at 20% (mean over graphs). shares = fitted real share per group (0/1/2 training endpoints)")
    for ds in META:
        for part in ("M", "B"):
            d = [read(("m_" + vname(ai, ms.PRIMARY)) if part == "M" else ("v_" + bname(ai)))["detection"] for ai in cells(ds)]
            ins = np.mean([x["inserted"] for x in d])
            grp = np.mean([x["group_inserted"] for x in d], 0)
            edges = np.mean([x["group_edges"] for x in d], 0)
            sh = [np.mean([x["shares"]["cosN"][g] for x in d if x["shares"]["cosN"][g] is not None]) if any(x["shares"]["cosN"][g] is not None for x in d) else float("nan") for g in range(N_GROUPS)]
            arms = "  ".join(f"{arm} auc {np.mean([x[arm]['auc'] for x in d]):.3f} kept {np.mean([x[arm]['kept'] for x in d]):.3f}" for arm in ("cos", "cosB", "cosN") if arm in d[0])
            print(f"{ds:9s} [{part}] inserted {ins:.0f} by group {np.round(grp, 1).tolist()} of edges {np.round(edges, 0).tolist()}  "
                  f"cosN shares {[round(z, 3) for z in sh]} cosB share {np.mean([x['shares']['cosB'] for x in d]):.3f}  {arms}")
    gaps = [read("m_" + vname(ai, b))["cosB_acc_gap"] for ds in META for ai in cells(ds) for b in (0.0, ms.PRIMARY)]
    print(f"\n## Reproduction: largest |refit cosB - saved Amendment 16 cosB| test accuracy over Part M: {max(gaps):.5f}")
    print("hash", own_hash())


# ------------------------------------------------------------------ selfcheck
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck():
    t_all = time.time()
    rng = np.random.default_rng(3)
    s = np.concatenate([rng.normal(0.5, 0.1, 600), rng.uniform(-0.2, 0.3, 300)]).clip(-1, 1)
    null = rng.uniform(-0.3, 0.4, 5000)
    ref, share_ref = tw.anchored_posterior(s, null, 7)
    one, share_one = grouped_posterior(s, null, np.zeros(len(s), dtype=np.int64), 7)
    check("one-group cosN equals cosB exactly (synthetic)", np.array_equal(one, ref) and np.isclose(share_one[0], share_ref, rtol=0, atol=1e-12),
          f"shares {share_ref:.4f} {share_one[0]:.4f}")
    groups = np.concatenate([np.zeros(600, dtype=np.int64), np.ones(300, dtype=np.int64)])
    groups[:60] = 1  # group 1: 60 real, 300 fake-like
    p, sh = grouped_posterior(s, null, groups, 7)
    check("grouped shares follow the groups (group 1 holds most low-cosine edges)", sh[1] < sh[0] and sh[2] is None, f"{sh}")
    ok = all(np.all(np.diff(p[groups == g][np.argsort(s[groups == g], kind='stable')]) >= -1e-12) for g in (0, 1))
    check("P(real) rises with the cosine within each group", ok)

    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    x, a, y, tr, va, unl = ms.toy()
    n = x.size(0)
    none = torch.zeros(n, n, dtype=torch.bool)
    train_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[tr] = True
    block = training_block(train_mask)
    for base in (vm.Metattack, vm.MetaApprox):
        src = ms.toy_flips(base, False, 8)
        check(f"{base.__name__}: empty block list reproduces the unbarred flips", ms.toy_flips(barred_class(base, none), False, 8) == src, f"{src}")
        barred = ms.toy_flips(barred_class(base, block), False, 8)
        check(f"{base.__name__}: barred flips never touch a training node", touches_training(barred, train_mask) == 0, f"{barred}")
        check(f"{base.__name__}: barred stop, resume, finish = one run", ms.toy_flips(barred_class(base, block), False, 8, chunks=3) == barred)
        sur = vm.GCN(x.size(1), 4, 3, dropout=0, with_relu=False, with_bias=False)
        atk = barred_class(base, block)(sur, n, lambda_=0, train_iters=2)
        atk.flip(atk.get_adj_score(torch.zeros(n, n), a), a)
        r, c, _ = atk.flips[0]
        check(f"{base.__name__}: an all-zero score still picks an eligible pair", r != c and not (train_mask[r] or train_mask[c]), f"{atk.flips[0]}")
        try:
            full = barred_class(base, torch.ones(n, n, dtype=torch.bool))(sur, n, lambda_=0, train_iters=2)
            full.get_adj_score(torch.zeros(n, n), a)
            check(f"{base.__name__}: no eligible pair raises", False)
        except RuntimeError:
            check(f"{base.__name__}: no eligible pair raises", True)
    torch.set_default_dtype(default)

    t0 = time.time()
    atk, data, ei, sur_acc, tmask = build_barred("cora", 0, 0, "cpu")
    atk.train_iters = 100
    flips = ms.run_flips(atk, data, 2)
    ms.apply_flips(ei, data[0].size(0), flips)
    check("real Cora barred Metattack: 2 valid flips, none at a training node", len(flips) == 2 and touches_training(flips, tmask) == 0,
          f"{flips}, surrogate test acc {sur_acc:.3f}, {time.time() - t0:.0f}s")

    t0 = time.time()
    j = PART_M.index((ATTACKS[0], ms.PRIMARY))
    name, blob = part_m(j)  # stops unless cos AUC, cosB share and one-group cosN match Amendment 16
    check("Part M job reproduces Amendment 16's scores and trains cosN",
          0 <= blob["cosN"]["acc"] <= 1 and all(z is not None and 0 < z < 1 for z in blob["shares"]["cosN"]),
          f"{name} cosN acc {blob['cosN']['acc']:.4f} shares {blob['shares']} cosB refit gap {blob['cosB_acc_gap']:.4f} "
          f"det {json.dumps({k: blob['detection'][k] for k in ('cos', 'cosN', 'group_inserted')})} {time.time() - t0:.0f}s")
    t0 = time.time()
    name, blob = part_b(0, flips=flips)
    check("Part B victim runs on a barred graph", set(blob["rows"]) == set(B_ARMS) | {"oracle"},
          f"{json.dumps({k: round(r['acc'], 4) for k, r in blob['rows'].items()})} {time.time() - t0:.0f}s")
    check("design sizes", len(ATTACKS) == 30 and len(PART_M) == 60)
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--attack", type=int)
    p.add_argument("--partm", type=int)
    p.add_argument("--victim", type=int)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.analyze:
        analyze()
    elif args.attack is not None:
        run_attack(args.attack)
    elif args.partm is not None:
        run_job(part_m, args.partm)
    elif args.victim is not None:
        run_job(part_b, args.victim)


if __name__ == "__main__":
    main()
