"""Jaccard-weighted SAGE and RUNG-lite arms (experiments/vgae-followup/protocol.md, Amendment 4).

Asks whether the VGAE weights beat a simpler, parameter-free structural weight inside SAGE and RUNG-lite:
  SAGE-SJ  = vw.WeightedSAGE with Jaccard scores    (pairs with SAGE-VG, same seed base + 700)
  RUNG-SJ  = followup.WeightedRUNG with Jaccard scores (pairs with RUNG-VG, same seed base + 702)
Same tau, eps and neighbor-weight formula as the VGAE arms; only the edge score changes. The Jaccard score uses
graph structure (and attack edge weights) only, never node text.

followup.py and followup_extra.py are left unchanged (their hashes key the finished cells). This file only adds:
  Part A: the two arms are trained, attacked with the same own-attack suite as SAGE-VG and RUNG-VG (5 standard,
          8 strong, 3 weight-aware attacks per budget, same seed offsets), and every arm of the cell is scored on
          the stored attacked graphs plus the new ones. Stored scores must reproduce exactly.
  Part R: the two arms plus SAGE, SAGE-VG, RUNG-lite and RUNG-VG are trained on the same noisy graph and seeds.

Unlike the original S-SJ (dense, scored on others' attacks only), the Jaccard here is sparse with an exact
hand-written gradient in the edge weights, so attacks go through it on Pubmed and Wiki-CS too.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/jaccard_arms.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/jaccard_arms.py --dataset cora --part A --split 0 --seed 0
  python STEM-GNN/scripts/vgae_weighting/jaccard_arms.py --dataset wikics --part R --level_idx 4 --graph 3
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch_geometric.utils import scatter

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("vgae_followup_extra", os.path.join(HERE, "followup_extra.py"))
fe = importlib.util.module_from_spec(_spec)
sys.modules["vgae_followup_extra"] = fe
_spec.loader.exec_module(fe)  # registers Wiki-CS and sys.modules["vgae_followup"]
fu = fe.fu
vw, cr, ls, fx, arm_models = fu.vw, fu.cr, fu.ls, fu.fx, fu.arm_models
sys.modules.setdefault("vgae_jaccard_arms", sys.modules[__name__])

log = logging.getLogger("vgae_jaccard_arms")
NEW_ARMS = ("SAGE-SJ", "RUNG-SJ")
PAIRS = {"SAGE-SJ": "SAGE-VG", "RUNG-SJ": "RUNG-VG"}
EXTRA_DS = tuple(fe.EXTRA)
SHORT = 10  # attack epochs in the selfcheck only


# ------------------------------------------------------------------ sparse, differentiable Jaccard
def _csr(i, j, v, n):
    return sp.csr_matrix((v, (i, j)), shape=(n, n))  # duplicate positions are summed, as index_put(accumulate)


def _at(m, i, j):
    return np.asarray(m[i, j]).ravel()


class _Common(torch.autograd.Function):
    """common_e = (A A)[i_e, j_e] with A[a, b] = sum of w_f over edges f = (a, b).
    dL/dA = G A^T + A^T G, G[i_e, j_e] = dL/dcommon_e, read at each edge's position."""

    @staticmethod
    def forward(ctx, w, i, j, n):
        i, j = np.array(i, dtype=np.int64), np.array(j, dtype=np.int64)  # owned, writeable copies for scipy indexing
        a = _csr(i, j, w.detach().double().cpu().numpy(), n)
        ctx.i, ctx.j, ctx.n, ctx.a = i, j, n, a
        return torch.from_numpy(_at(a @ a, i, j)).float()

    @staticmethod
    def backward(ctx, g):
        i, j, a = ctx.i, ctx.j, ctx.a
        gm = _csr(i, j, g.detach().double().cpu().numpy(), ctx.n)
        grad = _at(gm @ a.T, i, j) + _at(a.T @ gm, i, j)
        return torch.from_numpy(grad).to(g.dtype), None, None, None


class SparseJaccard(nn.Module):
    """vw.JaccardScorer without n x n matrices. Unweighted calls equal followup.sparse_jaccard bit for bit and are
    memoised; weighted calls are differentiable in the weights (forward equals the unweighted one when w = 1)."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        self._key, self._val = None, None

    def scores(self, ei, w=None):
        if w is None:
            key = hashlib.sha1(ei.contiguous().cpu().numpy().tobytes()).hexdigest()
            if key != self._key:
                self._val, self._key = fu.sparse_jaccard(ei, self.n), key
            return self._val
        e = ei.detach().cpu().numpy()
        common = _Common.apply(w, e[0], e[1], self.n)
        deg = scatter(w, ei[0], dim=0, dim_size=self.n, reduce="sum")
        return common / (deg[ei[0]] + deg[ei[1]] - common).clamp_min(1e-6)

    def clear(self):
        self._key, self._val = None, None


SparseJaccard.__module__ = "vgae_jaccard_arms"


def fit_new(x, ei, y, tr, va, base):
    """SAGE-SJ and RUNG-SJ with the seeds of SAGE-VG (base + 700) and RUNG-VG (base + 702)."""
    n, n_cls = x.size(0), int(y.max()) + 1
    models, meta = {}, {}
    models["SAGE-SJ"], val = vw.fit_plain(
        lambda: vw.WeightedSAGE(x.size(1), vw.BASE_HID, n_cls, SparseJaccard(n), fu.TAU, fu.EPS), x, ei, y, tr, va, base + 700)
    meta["SAGE-SJ"] = {"val": val, "tau": fu.TAU, "eps": fu.EPS}
    models["RUNG-SJ"], val = vw.fit_plain(
        lambda: fu.WeightedRUNG(x.size(1), vw.BASE_HID, n_cls, SparseJaccard(n), fu.TAU, fu.EPS, **fu.RUNG_KW),
        x, ei, y, tr, va, base + 702)
    meta["RUNG-SJ"] = {"val": val, "tau": fu.TAU, "eps": fu.EPS}
    return models, meta


def same_params(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def reproduces(models, x, ei, y, tr, va, base):
    """Retrain the unweighted partners with their seeds; True if parameters match the stored models exactly."""
    n_cls = int(y.max()) + 1
    sage, _ = vw.fit_plain(lambda: arm_models.SAGE(x.size(1), vw.BASE_HID, n_cls), x, ei, y, tr, va, base + 700)
    rung, _ = vw.fit_plain(lambda: arm_models.RUNGLite(x.size(1), vw.BASE_HID, n_cls, **fu.RUNG_KW),
                           x, ei, y, tr, va, base + 702)
    return {"SAGE": same_params(sage, models["SAGE"]), "RUNG-lite": same_params(rung, models["RUNG-lite"])}


# ------------------------------------------------------------------ code identity
def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def parent_hash(ds):
    return fe.code_hash() if ds in EXTRA_DS else fe._base_hash()


def find_one(pattern):
    """Exactly one parent file; this script's own outputs (*_sj_ckpt.pt, *_sj.json) never count."""
    hits = sorted(h for h in glob.glob(pattern) if not os.path.basename(h).endswith(("_sj_ckpt.pt", "_sj.json")))
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one match for {pattern}, found {hits}")
    return hits[0]


# ------------------------------------------------------------------ part A
def new_jobs(models):
    jobs = [(arm, name, "std", (models[arm], off, mode, loss)) for arm in NEW_ARMS for name, off, mode, loss in ls.ATTACKS]
    jobs += [(arm, name, "strong", (models[arm], off, mode, loss, lr))
             for arm in NEW_ARMS for name, off, mode, loss, lr in fu.STRONG]
    jobs += [(arm, name, "weight", (models[arm], off)) for arm in NEW_ARMS for name, off in fu.WEIGHT_ATTACKS]
    return jobs


def load_parent(ds, split, seed, ei, n, budgets):
    """The finished follow-up cell: checkpoint, stored rows and every attacked graph, each validated."""
    ckpt = find_one(os.path.join(fu.OUT, f"{ds}_A_s{split}_e{seed}_*_ckpt.pt"))
    name = os.path.basename(ckpt)[:-len("_ckpt.pt")]
    with open(os.path.join(fu.OUT, name + ".json")) as f:
        stored = json.load(f)
    state = torch.load(ckpt, weights_only=False)
    if state["config"]["code_hash"] != parent_hash(ds):
        raise RuntimeError(f"{ckpt}: follow-up code changed since the cell ran")
    gdir = ckpt[:-3] + "_graphs"
    graphs, kinds = {}, {}
    for r, b in budgets.items():
        for tgt, attack, kind, _ in fu.jobs_for(state["models"], state["sur"]):
            k = (tgt, attack, r)
            d = torch.load(os.path.join(gdir, fu.key_name(k).replace("|", "__") + ".pt"), weights_only=False)
            if d["key"] != k or d["checkpoint_id"] != state["checkpoint_id"] or cr.validate(ei, d["g"], n, b) != d["edits"]:
                raise RuntimeError(f"{gdir}: graph {k} does not belong to the checkpoint or fails validation")
            graphs[k], kinds[k] = d["g"], kind
    extra = {f for f in os.listdir(gdir) if f.endswith(".pt")} - {fu.key_name(k).replace("|", "__") + ".pt" for k in graphs}
    if extra:
        raise RuntimeError(f"{gdir}: unexpected graph files {sorted(extra)[:3]}")
    return name, state, stored, graphs, kinds


def run_a(ds, split, seed, x, ei, y, trm, vam, tem, threads):
    base = 1000 * seed + split
    tr, va, te = trm[split], vam[split], tem[split]
    test_idx = te.nonzero().view(-1)
    n = x.size(0)
    budgets = {r: int(r * len(cr.undirected(ei))) for r in ls.RATES}
    name, parent, stored, graphs, kinds = load_parent(ds, split, seed, ei, n, budgets)
    config = {"own_hash": own_hash(), "parent_hash": parent_hash(ds), "parent": name,
              "parent_checkpoint_id": parent["checkpoint_id"], "threads": threads, "torch": torch.__version__}
    ckpt = os.path.join(fu.OUT, f"{name}_sj_ckpt.pt")
    gdir = ckpt[:-3] + "_graphs"
    gpath = lambda k: os.path.join(gdir, fu.key_name(k).replace("|", "__") + ".pt")
    state = torch.load(ckpt, weights_only=False) if os.path.exists(ckpt) else None
    if state is not None and state["config"] != config:
        raise RuntimeError(f"{ckpt} was made with a different configuration; refusing to resume")
    if state is None:
        t0 = time.time()
        models, meta = fit_new(x, ei, y, tr, va, base)
        for m in models.values():
            m.scorer.clear()
        repro = reproduces(parent["models"], x, ei, y, tr, va, base)
        os.makedirs(gdir, exist_ok=True)
        if any(f.endswith(".pt") for f in os.listdir(gdir)):
            raise RuntimeError(f"{gdir} has graph files but no checkpoint; refusing to reuse them")
        state = {"config": config, "models": models, "meta": meta, "repro": repro,
                 "train_seconds": round(time.time() - t0, 1), "checkpoint_id": f"{time.time_ns()}-{os.getpid()}"}
        fu.save_atomic(ckpt, state)
        log.info(json.dumps({"trained": sorted(models), "repro": repro, "seconds": state["train_seconds"]}))
    models, secs, edits = state["models"], {}, {}
    planned = {(tgt, attack, r) for r in budgets for tgt, attack, _, _ in new_jobs(models)}
    unexpected = {f for f in os.listdir(gdir) if f.endswith(".pt")} - {os.path.basename(gpath(k)) for k in planned}
    if unexpected:
        raise RuntimeError(f"unexpected graph files in {gdir}: {sorted(unexpected)[:3]}")
    new_graphs, new_kinds = {}, {}
    for r, b in budgets.items():
        for tgt, attack, kind, spec in new_jobs(models):
            k = (tgt, attack, r)
            if os.path.exists(gpath(k)):
                d = torch.load(gpath(k), weights_only=False)
                if not (d.get("key") == k and d.get("config") == config and d.get("checkpoint_id") == state["checkpoint_id"]
                        and cr.validate(ei, d["g"], n, b) == d["edits"]):
                    raise RuntimeError(f"{gpath(k)} does not belong to this checkpoint or fails validation")
            else:
                t0 = time.time()
                g = fu.run_one(kind, attack, spec, x, ei, y, test_idx, b, base + int(100 * r))
                d = {"key": k, "config": config, "checkpoint_id": state["checkpoint_id"], "g": g,
                     "edits": cr.validate(ei, g, n, b), "seconds": round(time.time() - t0, 1)}
                fu.save_atomic(gpath(k), d)
                log.info(json.dumps({"attack": [tgt, attack, r], "kind": kind, "seconds": d["seconds"]}))
            new_graphs[k], new_kinds[k] = d["g"], kind
            secs[fu.key_name(k)], edits[fu.key_name(k)] = d["seconds"], d["edits"]
    all_models = {**parent["models"], **models}
    all_meta = {**parent["meta"], **state["meta"]}
    arms = fu.A_ARMS + NEW_ARMS
    old_keys = set(parent["old_keys"])
    score = lambda arm, g, kd: fu.score_arm(arm, all_models[arm], all_meta, g, kd, old_keys, x, ei, y, te, split, seed)
    rows_parent = [score(arm, graphs, kinds) for arm in arms]
    # the stored cell must reproduce exactly on its own graphs
    by_arm = {row["arm"]: row for row in stored["rows"]}
    for row in rows_parent[:len(fu.A_ARMS)]:
        old = by_arm[row["arm"]]
        for key in ("clean", "worst_node@0.1", "worst_node@0.2", "own_all@0.2"):
            if row[key] != old[key]:
                raise RuntimeError(f"stored {row['arm']} {key} {old[key]!r} not reproduced: {row[key]!r}")
    union, union_kinds = {**graphs, **new_graphs}, {**kinds, **new_kinds}
    rows_union = [score(arm, union, union_kinds) for arm in arms]
    total = state["train_seconds"] + sum(v for v in secs.values() if v is not None)
    return name, {"rows_parent_union": rows_parent, "rows_full_union": rows_union, "repro": state["repro"],
                  "edits": edits, "attack_seconds": secs, "seconds_total": round(total, 1), "config": config}


# ------------------------------------------------------------------ part R
def run_r(ds, li, graph, x, ei, y, trm, vam, tem):
    split = graph % 3
    level = fu.level_counts(ei)[li]
    base = 100_000 * (li + 1) + 1000 * graph + split
    tr, va, te = trm[split], vam[split], tem[split]
    n, n_cls = x.size(0), int(y.max()) + 1
    noisy, injected = vw.inject(ei, n, level, 50_000 + 1000 * graph + level)
    vg = vw.train_vgae(n, noisy, base + 900)
    models, meta = fit_new(x, noisy, y, tr, va, base)
    models["SAGE"], v1 = vw.fit_plain(lambda: arm_models.SAGE(x.size(1), vw.BASE_HID, n_cls), x, noisy, y, tr, va, base + 700)
    models["RUNG-lite"], v2 = vw.fit_plain(lambda: arm_models.RUNGLite(x.size(1), vw.BASE_HID, n_cls, **fu.RUNG_KW),
                                           x, noisy, y, tr, va, base + 702)
    models["SAGE-VG"], v3 = vw.fit_plain(lambda: vw.WeightedSAGE(x.size(1), vw.BASE_HID, n_cls, vg, fu.TAU, fu.EPS),
                                         x, noisy, y, tr, va, base + 700)
    models["RUNG-VG"], m4 = fu.fit_rung_vg(x, noisy, y, tr, va, base, vg)
    meta.update({"SAGE": {"val": v1}, "RUNG-lite": {"val": v2}, "SAGE-VG": {"val": v3, "tau": fu.TAU, "eps": fu.EPS},
                 "RUNG-VG": m4})
    stored_path = find_one(os.path.join(fu.OUT, f"{ds}_R_l{li}_g{graph}_*.json"))
    with open(stored_path) as f:
        stored = {row["arm"]: row for row in json.load(f)["rows"]}
    rows, n_orig = [], len(cr.undirected(ei))
    with torch.no_grad():
        for arm, model in models.items():
            pred = model(x, noisy).argmax(-1)
            acc = (pred == y)[te].float().mean().item()
            row = {"part": "R", "level_idx": li, "level": level, "graph": graph, "split": split, "arm": arm, **meta[arm],
                   "orig_undirected_edges": n_orig, "injected_pct": 100 * level / n_orig, "acc": acc,
                   "macro_f1": vw.macro_f1(pred, y, te, n_cls)}
            if arm in stored:
                row["stored_acc"] = stored[arm]["acc"]
                row["stored_macro_f1"] = stored[arm]["macro_f1"]
                row["reproduced"] = (acc == stored[arm]["acc"] and meta[arm]["val"] == stored[arm]["val"]
                                     and row["macro_f1"] == stored[arm]["macro_f1"])
            rows.append(row)
            log.info(json.dumps(row))
    return f"{os.path.basename(stored_path)[:-5]}_sj", {"rows": rows, "stored": os.path.basename(stored_path)}


# ------------------------------------------------------------------ selfcheck
def check(name, ok, detail=""):
    print(name, "OK" if ok else "FAILED", detail, flush=True)
    assert ok, name


def perturbed(ei, n, extra, seed):
    """ei plus `extra` random undirected candidate edges, all with random weights in (0, 1], symmetric."""
    gen = torch.Generator().manual_seed(seed)
    a, b = torch.randint(0, n, (2, extra), generator=gen)
    keep = a != b
    cand = torch.stack([a[keep], b[keep]])
    full = torch.cat([ei, cand, cand.flip(0)], 1)
    full = torch.unique(full, dim=1)
    full = full[:, full[0] != full[1]]
    upper = full[:, full[0] < full[1]]
    w_up = torch.rand(upper.size(1), generator=gen).clamp_min(1e-3)
    ei2 = torch.cat([upper, upper.flip(0)], 1)
    return ei2, torch.cat([w_up, w_up])


def selfcheck():
    x, ei, y, trm, vam, tem = fu.load_data("cora")
    n = x.size(0)
    sj, dense = SparseJaccard(n), vw.JaccardScorer(n)
    check("unweighted equals followup.sparse_jaccard (bitwise)", torch.equal(sj.scores(ei), fu.sparse_jaccard(ei, n)))
    check("w = 1 equals the unweighted scores (bitwise)", torch.equal(sj.scores(ei, torch.ones(ei.size(1))), sj.scores(ei)))
    ei2, w2 = perturbed(ei, n, 3000, 0)
    wa, wb = w2.clone().requires_grad_(True), w2.clone().requires_grad_(True)
    sa, sb = sj.scores(ei2, wa), dense.scores(ei2, wb)
    check("weighted forward matches the dense scorer", torch.allclose(sa, sb, atol=1e-5), (sa - sb).abs().max().item())
    v = torch.randn(sa.size(0), generator=torch.Generator().manual_seed(1))
    ga, = torch.autograd.grad((sa * v).sum(), wa)
    gb, = torch.autograd.grad((sb * v).sum(), wb)
    check("weighted gradient matches dense autograd", torch.allclose(ga, gb, atol=1e-4, rtol=1e-4),
          (ga - gb).abs().max().item())
    wd = w2.double().requires_grad_(True)
    common = lambda w: _Common.apply(w, ei2[0].numpy(), ei2[1].numpy(), n).double()
    gen = torch.Generator().manual_seed(3)
    vv, u = torch.randn(ei2.size(1), generator=gen).double(), torch.randn(ei2.size(1), generator=gen).double()
    g_hand, = torch.autograd.grad((common(wd) * vv).sum(), wd)
    h = 1e-3  # common is quadratic in w, so the central difference is exact up to float32 rounding
    fd = ((common(wd.detach() + h * u) - common(wd.detach() - h * u)) * vv).sum() / (2 * h)
    rel = abs((g_hand * u).sum().item() - fd.item()) / max(1.0, abs(fd.item()))
    check("hand gradient matches a directional finite difference", rel < 1e-3, rel)
    tr, va, te = trm[0], vam[0], tem[0]
    models, meta = fit_new(x, ei, y, tr, va, 0)
    with torch.no_grad():
        for arm, m in models.items():
            acc = (m(x, ei).argmax(-1) == y)[te].float().mean().item()
            check(f"{arm} trains (test acc {acc:.3f}, val {meta[arm]['val']:.3f})", acc > 0.5)
    ref = vw.WeightedSAGE(x.size(1), vw.BASE_HID, int(y.max()) + 1, dense, fu.TAU, fu.EPS)
    ref.load_state_dict(models["SAGE-SJ"].state_dict())
    ref.eval()
    with torch.no_grad():
        out_s, out_d = models["SAGE-SJ"](x, ei2, w2), ref(x, ei2, w2)
    check("SAGE-SJ output equals the dense-Jaccard model on a weighted graph", torch.allclose(out_s, out_d, atol=1e-4))
    for m in models.values():
        sc = m.scorer
        check("scorer sees no node features (structure only)", not any(p.numel() for p in sc.parameters()))
    test_idx = te.nonzero().view(-1)
    budget = int(0.05 * len(cr.undirected(ei)))
    jobs = {(tgt, attack): (kind, spec) for tgt, attack, kind, spec in new_jobs(models)}
    check("new_jobs: 16 attacks per arm", len(jobs) == 16 * len(NEW_ARMS), len(jobs))
    for arm, m in models.items():
        t0 = time.time()
        pert = fu.run_one("std", "ste", (m, 37, "ste", "prob_margin"), x, ei, y, test_idx, budget, 5)
        check(f"standard PRBCD (full length) on {arm}: valid, {time.time() - t0:.0f}s",
              cr.validate(ei, pert, n, budget) is not None)
        for mode, lr in (("ste", 10.0), ("soft", 1.0), ("ste", None)):
            pert = fu.prbcd_strong(m, x, ei, y, test_idx, budget, 5, mode, "prob_margin", lr, epochs=SHORT)
            check(f"short strong attack ({mode}, lr x{lr}) on {arm} returns a valid graph",
                  cr.validate(ei, pert, n, budget) is not None)
        for attack, _ in fu.WEIGHT_ATTACKS:
            pert = fu.weight_attack(attack, m, x, ei, y, test_idx, budget, 5, epochs=SHORT)
            check(f"short {attack} attack on {arm} returns a valid graph", cr.validate(ei, pert, n, budget) is not None)
    check("weight function restored", vw.neighbor_weights is fu.ORIG_NW)
    for ds in ("pubmed",) + EXTRA_DS:
        dx, dei, *_ = fu.load_data(ds)
        dn = dx.size(0)
        ds_sj = SparseJaccard(dn)
        check(f"{ds}: w = 1 equals the unweighted scores (bitwise)",
              torch.equal(ds_sj.scores(dei, torch.ones(dei.size(1))), ds_sj.scores(dei)))
        big, bw = perturbed(dei, dn, 200_000, 2)
        bw = bw.requires_grad_(True)
        t0 = time.time()
        s = SparseJaccard(dn).scores(big, bw)
        t1 = time.time()
        s.sum().backward()
        check(f"{ds}: forward {t1 - t0:.2f}s, backward {time.time() - t1:.2f}s on {big.size(1)} directed edges",
              bool(torch.isfinite(bw.grad).all()))
    print("SELFCHECK PASSED", flush=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=tuple(fu.DATA), default="cora")
    ap.add_argument("--part", choices=("R", "A"), default="A")
    ap.add_argument("--level_idx", type=int, default=0)
    ap.add_argument("--graph", type=int, default=0)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.selfcheck:
        return selfcheck()
    x, ei, y, trm, vam, tem = fu.load_data(args.dataset)
    t0 = time.time()
    if args.part == "A":
        splits, seeds = fu.A_CELLS[args.dataset]
        if not (0 <= args.split < splits and 0 <= args.seed < seeds):
            raise SystemExit(f"{args.dataset}: split in [0, {splits}), seed in [0, {seeds})")
        name, out = run_a(args.dataset, args.split, args.seed, x, ei, y, trm, vam, tem, args.threads)
        name += "_sj"
    else:
        if not 0 <= args.level_idx < len(vw.LEVELS) or not 0 <= args.graph < vw.GRAPHS:
            raise SystemExit(f"level_idx must be in [0, {len(vw.LEVELS)}) and graph in [0, {vw.GRAPHS})")
        name, out = run_r(args.dataset, args.level_idx, args.graph, x, ei, y, trm, vam, tem)
    out.update({"args": vars(args), "own_hash": own_hash(), "parent_hash": parent_hash(args.dataset),
                "seconds": round(time.time() - t0, 1)})
    tmp = os.path.join(fu.OUT, name + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, os.path.join(fu.OUT, name + ".json"))


if __name__ == "__main__":
    main()
