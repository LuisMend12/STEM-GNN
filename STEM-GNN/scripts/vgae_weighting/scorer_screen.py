"""Scorer screen (experiments/vgae-followup/protocol.md, Amendment 8). Descriptive, transfer-only.

Two questions, run side by side on the same stored attacked graphs:
  memorisation: does the VGAE's edge-ranking advantage survive when the scorer never saw the test nodes' edges?
  features:     does giving the VGAE structural node features (log degree + random-walk return probabilities,
                recomputed on whatever graph it is given) improve on the plain VGAE?

Per Part A cell, five SAGE arms are fitted on the clean graph with a fresh seed (base + 750, not the attacked
models' base + 700), so every arm is evaluated by transfer only. Scorers (all structure-only, never read text):
  VG-re    plain StructVGAE, fresh fit seed (control)
  VG-ind   plain StructVGAE fitted on the clean graph minus every edge touching a test node (same seed as VG-re)
  VGs      learned node embedding + structural features
  VGs-only structural features only (no per-node parameters)
  SJ       structural Jaccard (parameter-free)
Graph pool per cell: every stored 20%-budget attacked graph of the follow-up cell plus SAGE-SJ's own 16.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/scorer_screen.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/scorer_screen.py --dataset cora --split 0 --seed 0
  python STEM-GNN/scripts/vgae_weighting/scorer_screen.py --analyze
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
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling, scatter

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("vgae_mechanism_diag", os.path.join(HERE, "mechanism_diag.py"))
md = importlib.util.module_from_spec(_spec)
sys.modules["vgae_mechanism_diag"] = md
_spec.loader.exec_module(md)  # registers Citeseer; gives cs, ja, fu, vw, cr, ls, an and the graph loaders
ja, fu, vw, cr, ls, an = md.ja, md.fu, md.vw, md.cr, md.ls, md.an

OUT = os.path.join(HERE, "..", "..", "..", "experiments", "vgae-followup", "results_screen")
DATASETS = md.DATASETS
RATE = md.RATE
RW_STEPS = 16          # random-walk return probabilities for k = 1..16 (RWPE)
CHUNK = 2048           # columns per sparse power iteration
FIT_SHIFT = 750        # SAGE fit seed offset (attacked models used 700)
VG_SHIFT = 950         # VGAE fit seed offset (attacked models' scorer used 900)
ARMS = ("VG-re", "VG-ind", "VGs", "VGs-only", "SJ")  # VGs and VGs-only adjacent: they share the feature cache
DET_ATOL = 1e-4  # multithreaded CPU scatter gives ~1e-6 run-to-run noise (vw.train_vgae too); 1 thread is bit-exact


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ structural features
def struct_features(ei, n):
    """[log(1 + degree), diag(P^k) for k = 1..RW_STEPS], P = D^-1 A, computed from the given graph only."""
    w = torch.ones(ei.size(1))
    deg = scatter(w, ei[0], dim=0, dim_size=n, reduce="sum")
    p = torch.sparse_coo_tensor(ei, w / deg[ei[0]].clamp_min(1), (n, n)).coalesce()
    out = torch.zeros(n, RW_STEPS)
    for lo in range(0, n, CHUNK):
        idx = torch.arange(lo, min(lo + CHUNK, n))
        m = torch.zeros(n, idx.numel())
        m[idx, torch.arange(idx.numel())] = 1.0
        for k in range(RW_STEPS):
            m = torch.sparse.mm(p, m)
            out[idx, k] = m[idx, torch.arange(idx.numel())]
    return torch.cat([torch.log1p(deg).unsqueeze(1), out], dim=1)


_FEAT_CACHE = {}  # graph -> features; shared by every FeatVGAE (features depend only on the graph)


def cached_features(ei, n):
    """Structural features of ei, recomputed whenever the graph differs from the cached one."""
    hit = _FEAT_CACHE.get(n)
    if hit is None or hit[0].shape != ei.shape or not torch.equal(hit[0], ei):
        with torch.no_grad():
            _FEAT_CACHE[n] = (ei.clone(), struct_features(ei, n))
    return _FEAT_CACHE[n][1]


class FeatVGAE(nn.Module):
    """VGAE encoder whose input is structural features of the input graph, optionally plus a learned embedding."""

    def __init__(self, n, use_emb):
        super().__init__()
        self.n, self.use_emb = n, use_emb
        self.emb = nn.Parameter(torch.randn(n, vw.VGAE_EMB) * 0.1) if use_emb else None
        d = 1 + RW_STEPS + (vw.VGAE_EMB if use_emb else 0)
        self.c1 = GCNConv(d, vw.VGAE_HID)
        self.c_mu, self.c_ls = GCNConv(vw.VGAE_HID, vw.VGAE_LAT), GCNConv(vw.VGAE_HID, vw.VGAE_LAT)

    def feats(self, ei):
        f = cached_features(ei, self.n)
        return torch.cat([self.emb, f], dim=1) if self.use_emb else f

    def encode(self, ei, w=None):
        h = F.relu(self.c1(self.feats(ei), ei, w))
        return self.c_mu(h, ei, w), self.c_ls(h, ei, w).clamp(max=10)

    def scores(self, ei, w=None):
        if w is not None:
            raise ValueError("screen scorer expects an unweighted graph")
        mu, _ = self.encode(ei)
        return F.cosine_similarity(mu[ei[0]], mu[ei[1]], dim=-1)


def train_feat_vgae(n, ei, seed, use_emb, epochs=vw.VGAE_EPOCHS):
    """Same ELBO, optimizer, epochs and seeding as vw.train_vgae; only the encoder input differs."""
    fx = fu.fx
    fx.seed_all(seed)
    model = FeatVGAE(n, use_emb)
    opt = torch.optim.Adam(model.parameters(), lr=vw.VGAE_LR)
    for epoch in range(epochs):
        model.train()
        fx.seed_all(seed * 1_009 + epoch)
        mu, logstd = model.encode(ei)
        z = mu + torch.randn_like(mu) * logstd.exp()
        neg = negative_sampling(ei, n)
        pos_logit = (z[ei[0]] * z[ei[1]]).sum(-1)
        neg_logit = (z[neg[0]] * z[neg[1]]).sum(-1)
        recon = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit)) + \
            F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        kl = -0.5 / n * torch.mean(torch.sum(1 + 2 * logstd - mu ** 2 - logstd.exp() ** 2, dim=1))
        loss = recon + kl
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def drop_test_edges(ei, te):
    keep = ~(te[ei[0]] | te[ei[1]])
    return ei[:, keep]


def build_scorers(n, ei, te, base):
    s = base + VG_SHIFT
    return {"VG-re": vw.train_vgae(n, ei, s),
            "VG-ind": vw.train_vgae(n, drop_test_edges(ei, te), s),
            "VGs": train_feat_vgae(n, ei, s, use_emb=True),
            "VGs-only": train_feat_vgae(n, ei, s, use_emb=False),
            "SJ": ja.SparseJaccard(n)}


# ------------------------------------------------------------------ one cell
def pool(ds, split, seed, x, ei):
    """Every stored 20% attacked graph of the cell (follow-up parent + SAGE-SJ own), validated by the loaders."""
    n = x.size(0)
    budgets = {r: int(r * len(cr.undirected(ei))) for r in ls.RATES}
    name, parent, _, graphs, kinds = ja.load_parent(ds, split, seed, ei, n, budgets)
    out = {fu.key_name(k): (g, kinds[k], k[0]) for k, g in graphs.items() if k[2] == RATE}
    sj, _ = md.sj_graphs(name, ei, n, budgets)
    sj_keys = {fu.key_name(k) for k in sj}
    assert not (sj_keys & set(out)), "SAGE-SJ graph keys collide with parent keys"
    out.update({fu.key_name(k): (g, kind, k[0]) for k, (g, kind, _) in sj.items()})
    return name, parent["config"]["code_hash"], out


def run_cell(ds, split, seed):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    tr, va, te = trm[split], vam[split], tem[split]
    n, n_cls, base = x.size(0), int(y.max()) + 1, 1000 * seed + split
    parent, parent_hash, graphs = pool(ds, split, seed, x, ei)
    t0 = time.time()
    scorers = build_scorers(n, ei, te, base)
    models, val = {}, {}
    for arm in ARMS:
        models[arm], val[arm] = vw.fit_plain(
            lambda: vw.WeightedSAGE(x.size(1), vw.BASE_HID, n_cls, scorers[arm], fu.TAU, fu.EPS),
            x, ei, y, tr, va, base + FIT_SHIFT)
    train_s = time.time() - t0
    clean_keys = md.edge_keys(ei, n)
    corr = {arm: {} for arm in ARMS}
    rows = []
    with torch.no_grad():
        for arm in ARMS:
            corr[arm]["clean"] = (models[arm](x, ei).argmax(-1) == y)
        for key, (g, kind, attacked) in sorted(graphs.items()):
            ins = ~torch.isin(md.edge_keys(g, n), clean_keys)
            dst = g[1]
            nodes = te & (scatter(ins.float(), dst, dim=0, dim_size=n, reduce="sum") > 0)
            row = {"key": key, "kind": kind, "attacked": attacked, "inserted": int(ins.sum()), "nodes": int(nodes.sum())}
            for arm in ARMS:
                s = scorers[arm].scores(g)
                assert s.shape == (g.size(1),) and bool(torch.isfinite(s).all()), (arm, key)
                a = vw.neighbor_weights(s, g, None, fu.TAU, fu.EPS, tgt=1)
                row[f"auc_{arm}"] = vw.auc(s[~ins], s[ins]) if bool(ins.any()) else None
                row[f"share_{arm}"] = (scatter(a * ins.float(), dst, dim=0, dim_size=n, reduce="sum")[nodes].mean().item()
                                       if bool(nodes.any()) else None)
                c = models[arm](x, g).argmax(-1) == y
                corr[arm][key] = c
                row[f"acc_{arm}"] = c[te].float().mean().item()
            rows.append(row)
    summary = {}
    for arm in ARMS:
        stack = torch.stack([corr[arm][k] for k in ["clean"] + sorted(graphs)])
        summary[arm] = {"val": val[arm], "clean": corr[arm]["clean"][te].float().mean().item(),
                        "worst_node": stack[:, te].all(0).float().mean().item(),
                        "worst_graph": stack[:, te].float().mean(1).min().item()}
    import resource
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    return {"dataset": ds, "split": split, "seed": seed, "parent": parent, "parent_code_hash": parent_hash,
            "peak_rss_gb": round(peak_gb, 2),
            "own_hash": own_hash(), "n_graphs": len(graphs), "train_seconds": round(train_s, 1),
            "seconds": round(time.time() - t0, 1), "summary": summary, "graphs": rows}


def cell_path(ds, split, seed):
    return os.path.join(OUT, f"{ds}_s{split}_e{seed}.json")


def compute(ds, split, seed):
    splits, seeds = fu.A_CELLS[ds]
    if not (0 <= split < splits and 0 <= seed < seeds):
        raise SystemExit(f"{ds}: split in [0, {splits}), seed in [0, {seeds})")
    res = run_cell(ds, split, seed)
    os.makedirs(OUT, exist_ok=True)
    path = cell_path(ds, split, seed)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(path + ".tmp", path)
    print(json.dumps({k: res[k] for k in ("dataset", "split", "seed", "n_graphs", "seconds", "peak_rss_gb", "summary")}),
          flush=True)


# ------------------------------------------------------------------ analysis (descriptive; rules in Amendment 8)
def load_all():
    data = {}
    for ds in DATASETS:
        splits, seeds = fu.A_CELLS[ds]
        cells = []
        for s in range(splits):
            for e in range(seeds):
                with open(cell_path(ds, s, e)) as f:
                    c = json.load(f)
                assert c["own_hash"] == own_hash(), f"{ds} s{s} e{e}: computed with a different version of this script"
                cells.append(c)
        data[ds] = cells
    return data


def graph_mean(c, field):
    vals = [r[field] for r in c["graphs"] if r[field] is not None]
    return float(np.mean(vals)) if vals else None


def diff(cells, fa, fb):
    """Paired over cells, in points; fields are functions of a cell."""
    return an.paired(np.array([fa(c) - fb(c) for c in cells]))


def sm(arm, m):
    return lambda c: c["summary"][arm][m]


def gm(field):
    return lambda c: graph_mean(c, field)


def analyze():
    data = load_all()
    print("## Amendment 8 scorer screen (descriptive, transfer-only; no Holm). Differences in points, paired over cells.")
    print("\n## Per-arm means: clean, worst-node@0.2 over the pool, mean AUC, inserted-edge weight share")
    for ds, cells in data.items():
        for arm in ARMS:
            print(f"{ds:9s} {arm:9s} clean {100 * np.mean([sm(arm, 'clean')(c) for c in cells]):.2f}  "
                  f"worst-node {100 * np.mean([sm(arm, 'worst_node')(c) for c in cells]):.2f}  "
                  f"AUC {np.mean([gm('auc_' + arm)(c) for c in cells]):.3f}  "
                  f"share {100 * np.mean([gm('share_' + arm)(c) for c in cells]):.2f}%  (graphs/cell {cells[0]['n_graphs']})")
    # an.paired multiplies by 100: every mean/CI below is in points, matching the Amendment 8 thresholds
    print("\n## Memorisation (M-rules; VG-ind is an incident-edge ablation): VG-ind minus VG-re, and VG-ind minus SJ")
    for ds, cells in data.items():
        wn = diff(cells, sm("VG-ind", "worst_node"), sm("VG-re", "worst_node"))
        au = diff(cells, gm("auc_VG-ind"), gm("auc_VG-re"))
        vs = diff(cells, sm("VG-ind", "worst_node"), sm("SJ", "worst_node"))
        cl = diff(cells, sm("VG-ind", "clean"), sm("VG-re", "clean"))
        mem = "removing test-node edges from VGAE fitting lowers robustness" if wn["mean"] <= -2 and wn["hi"] < 0 else (
            "no sign that test-edge memory matters" if wn["lo"] > -1 else "unresolved")
        surv = "advantage over Jaccard survives" if vs["mean"] >= 2 and vs["lo"] > 0 else (
            "no material advantage over Jaccard (< +1)" if vs["hi"] < 1 else "unresolved")
        print(f"{ds:9s} VG-ind - VG-re worst-node {an.fmt(wn)} | AUC {an.fmt(au)} | clean {an.fmt(cl)} -> {mem}")
        print(f"{'':9s} VG-ind - SJ    worst-node {an.fmt(vs)} -> {surv}")
    print("\n## Features (F-rules): arm minus VG-re; go to an adaptive amendment if worst-node mean >= 0 on >= 2 of 3"
          " datasets and the clean mean >= -1 on all 3")
    for arm in ("VGs", "VGs-only"):
        ok, clean_ok = 0, True
        for ds, cells in data.items():
            wn = diff(cells, sm(arm, "worst_node"), sm("VG-re", "worst_node"))
            cl = diff(cells, sm(arm, "clean"), sm("VG-re", "clean"))
            au = diff(cells, gm("auc_" + arm), gm("auc_VG-re"))
            ok += wn["mean"] >= 0
            clean_ok &= cl["mean"] >= -1
            print(f"{arm:9s} {ds:9s} worst-node {an.fmt(wn)} | clean {an.fmt(cl)} | AUC {an.fmt(au)}")
        print(f"{arm:9s} -> {'GO' if ok >= 2 and clean_ok else 'NO-GO'} (worst-node >= 0 on {ok}/3; clean guard "
              f"{'met' if clean_ok else 'not met'})")
    print("\n## Descriptive: worst-node by graphs attacked against SAGE-VG vs SAGE-SJ is not defined (worst-node is"
          " over the pool); mean test accuracy by attacked arm instead")
    for ds, cells in data.items():
        for tgt in (md.VG_ARM, md.SJ_ARM):
            parts = []
            for arm in ARMS:
                v = np.mean([np.mean([r[f"acc_{arm}"] for r in c["graphs"] if r["attacked"] == tgt]) for c in cells])
                parts.append(f"{arm} {100 * v:.2f}")
            print(f"{ds:9s} on {tgt:8s} graphs: " + "  ".join(parts))


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

    torch.manual_seed(0)
    n = 300
    ei = torch.unique(torch.randint(0, n, (2, 1500)), dim=1)
    ei = ei[:, ei[0] != ei[1]]
    ei = torch.unique(torch.cat([ei, ei.flip(0)], 1), dim=1)
    f = struct_features(ei, n)
    deg = scatter(torch.ones(ei.size(1)), ei[0], dim=0, dim_size=n, reduce="sum")
    p = torch.zeros(n, n)
    p[ei[0], ei[1]] = 1.0 / deg[ei[0]]
    ref, m = [], torch.eye(n)
    for _ in range(RW_STEPS):
        m = p @ m
        ref.append(torch.diagonal(m))
    check("chunked RWPE equals dense matrix powers", torch.allclose(f[:, 1:], torch.stack(ref, 1), atol=1e-5))
    check("log-degree feature", torch.allclose(f[:, 0], torch.log1p(deg)))
    te = torch.zeros(n, dtype=torch.bool)
    te[:50] = True
    kept = drop_test_edges(ei, te)
    check("VG-ind graph has no edge touching a test node", not bool((te[kept[0]] | te[kept[1]]).any()))
    check("VG-ind graph keeps every other edge", kept.size(1) == int((~(te[ei[0]] | te[ei[1]])).sum()))
    for use_emb in (True, False):
        sc = train_feat_vgae(n, ei, 7, use_emb, epochs=5)
        names = {k for k, _ in sc.named_parameters()}
        check(f"FeatVGAE(use_emb={use_emb}) parameters", ("emb" in names) == use_emb, str(sorted(names)))
        g2 = torch.cat([ei, torch.tensor([[0, 1], [1, 0]])], 1)
        s1, s2 = sc.scores(ei), sc.scores(g2)
        check(f"features recomputed on a changed graph (use_emb={use_emb})",
              not torch.equal(cached_features(g2, n), struct_features(ei, n)) and s1.shape[0] == ei.size(1)
              and s2.shape[0] == g2.size(1) and torch.equal(cached_features(g2, n), struct_features(g2, n)))
        again = train_feat_vgae(n, ei, 7, use_emb, epochs=5)
        gap = max((a - b).abs().max().item() for a, b in zip(sc.state_dict().values(), again.state_dict().values()))
        check(f"FeatVGAE fit reproducible within {DET_ATOL} (use_emb={use_emb})", gap <= DET_ATOL, f"max diff {gap:.2e}")
    x, ei_c, y, trm, vam, tem = fu.load_data("cora")
    sc = train_feat_vgae(x.size(0), ei_c, 3, use_emb=False, epochs=2)
    check("scorer takes no text input (no parameter sized to x)",
          not any(x.size(1) in tuple(p.shape) for p in sc.parameters()))
    sage = vw.WeightedSAGE(x.size(1), vw.BASE_HID, int(y.max()) + 1, sc, fu.TAU, fu.EPS).eval()
    with torch.no_grad():
        w1 = sage._coeff_mass(x, ei_c, None)[0]
        w2 = sage._coeff_mass(torch.randn_like(x), ei_c, None)[0]
    check("edge weights identical when the text features change", torch.equal(w1, w2))
    print("SELFCHECK", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--split", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        return selfcheck()
    if args.analyze:
        return analyze()
    if args.dataset is None or args.split is None or args.seed is None:
        raise SystemExit("give --selfcheck, --analyze, or --dataset/--split/--seed")
    compute(args.dataset, args.split, args.seed)


if __name__ == "__main__":
    main()
