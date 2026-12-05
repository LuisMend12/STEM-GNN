"""STEM-GNN paper's evaluation protocols applied to structure-only edge weighting (protocol.md, Amendment 5).

The STEM-GNN paper (arXiv 2602.09258, Sec. 5) evaluates node classification under frozen deployment:
  std        clean accuracy, plus inference-time edge deletion on test nodes (p = .4/.5/.6, undirected) and
             Bernoulli feature masking on test nodes (alpha = .4/.5/.6)
  degree     train on the middle 70% by degree (class-stratified ID split), test on the bottom/top 15% buckets
  homophily  the same with buckets by mean one-hop feature cosine
  tri        Fit (ID test), OOD-worst over feature-alignment buckets (10/20/30%), Perturb-mean (masking .2-.8)
Each job trains every arm: the follow-up's 9 (S0, S-VG, S-SJ, SAGE, SAGE-VG, GCN, RUNG-lite, RUNG-VG, MLP-M)
plus SAGE-SJ and RUNG-SJ, all with the recipes and seed offsets of followup.train_ext / jaccard_arms.fit_new.

Bucket construction and ID splits are the repo's own functions, extracted from degree_shift_ood.py,
homophily_shift_ood.py and tri_objective.py with ast and executed unchanged. Edge deletion and feature masking
are ports of random_edge_drop._apply_random_edge_drops (per_undirected, perturb="test") and
_apply_missing_features (perturb="test", no relative noise); the originals need full PyG Data objects.
Feature cosine is used only to define the shift buckets; the edge weights never see node features.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/paper_rqs.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/paper_rqs.py --dataset cora --protocol degree --seed 0
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import logging
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, degree, remove_self_loops, to_undirected

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("vgae_jaccard_arms", os.path.join(HERE, "jaccard_arms.py"))
ja = importlib.util.module_from_spec(_spec)
sys.modules["vgae_jaccard_arms"] = ja
_spec.loader.exec_module(ja)
fu, fe, vw, fx = ja.fu, ja.fe, ja.vw, ja.fx

log = logging.getLogger("vgae_paper_rqs")
SCRIPTS = os.path.dirname(HERE)
SINGLE = os.path.join(os.path.dirname(fx.CORA), "..")
PAPER_DATA = {"citeseer": os.path.join(SINGLE, "citeseer", "citeseer.pt"),
              "arxiv": os.path.join(SINGLE, "arxiv", "arxiv.pt")}
for _name, _path in PAPER_DATA.items():
    fu.DATA.setdefault(_name, _path)
DATASETS = ("cora", "pubmed", "wikics", "arxiv", "citeseer")
SEEDS = {"wikics": 20}  # paper: k = 10 by default, k = 20 on WikiCS
DEFAULT_SEEDS = 10
PROTOCOLS = ("std", "degree", "homophily", "tri")
ARMS = fu.A_ARMS + ja.NEW_ARMS
EDGE_P = (0.4, 0.5, 0.6)
MASK_P = (0.4, 0.5, 0.6)
TRI_MASK_P = (0.2, 0.4, 0.6, 0.8)
OUT = os.path.join(fu.OUT, "paper")


# ------------------------------------------------------------------ the repo's own protocol code, unchanged
def _extract(path: str, names: Tuple[str, ...], consts: Tuple[str, ...] = ()) -> Dict[str, object]:
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)

    def wanted(node: ast.AST) -> bool:
        if isinstance(node, ast.FunctionDef):
            return node.name in names
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            return node.target.id in consts
        if isinstance(node, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id in consts for t in node.targets)
        return False

    body = [n for n in tree.body if wanted(n)]
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    if found != set(names):
        raise RuntimeError(f"{path}: missing {set(names) - found}")
    ns = {"math": math, "torch": torch, "to_undirected": to_undirected, "degree": degree,
          "remove_self_loops": remove_self_loops, "Tuple": Tuple, "Dict": Dict, "List": List}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns


SPLIT_FNS = ("determine_split_counts", "stratified_split")
RATIOS = ("PRIMARY_RATIOS", "SECONDARY_RATIOS")
DEG = _extract(os.path.join(SCRIPTS, "degree_shift_ood.py"), ("compute_degree_buckets",) + SPLIT_FNS, RATIOS)
HOM = _extract(os.path.join(SCRIPTS, "homophily_shift_ood.py"), ("compute_homophily_buckets",) + SPLIT_FNS, RATIOS)
TRI = _extract(os.path.join(SCRIPTS, "tri_objective.py"),
               ("compute_alignment_buckets", "_select_feature_field") + SPLIT_FNS, RATIOS)
PROTOCOL_SOURCES = ("degree_shift_ood.py", "homophily_shift_ood.py", "tri_objective.py", "random_edge_drop.py")


# ------------------------------------------------------------------ perturbations (ports)
def edge_drop(ei: torch.Tensor, n: int, scope: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """random_edge_drop._apply_random_edge_drops, drop_mode per_undirected, perturb test: each undirected edge
    touching a scoped node is dropped (both directions) with probability p; one pair is kept if all would go."""
    ei = coalesce(to_undirected(ei, num_nodes=n), None, n, n)[0]
    src, dst = ei
    cand = scope[src] | scope[dst]
    cand_idx = cand.nonzero(as_tuple=False).view(-1)
    if p <= 0.0 or cand_idx.numel() == 0:
        return ei
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    key = torch.minimum(src, dst).long() * n + torch.maximum(src, dst).long()
    unique_keys, inverse = torch.unique(key[cand_idx], return_inverse=True)
    pair_rand = torch.rand(unique_keys.size(0), generator=gen)
    drop_pairs = pair_rand < min(float(p), 1.0)
    if drop_pairs.all():
        drop_pairs[torch.argmax(pair_rand)] = False
    drop = torch.zeros(ei.size(1), dtype=torch.bool)
    drop[cand_idx] = drop_pairs[inverse]
    return ei[:, ~drop].contiguous()


def feature_mask(x: torch.Tensor, scope: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """_apply_missing_features, perturb test, no relative noise: entries of scoped rows zeroed w.p. p."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    drop = (torch.rand(x.shape, generator=gen) < float(p)) & scope.unsqueeze(1)
    return x.clone().masked_fill(drop, 0.0)


# ------------------------------------------------------------------ training and evaluation
def train_arms(x, ei, y, tr, va, base):
    models, meta, _ = fu.train_ext(x, ei, y, tr, va, base, fu.A_ARMS)
    new, new_meta = ja.fit_new(x, ei, y, tr, va, base)
    return {**models, **new}, {**meta, **new_meta}


@torch.no_grad()
def predict(models, x, ei):
    return {arm: (m(x) if arm == "MLP-M" else m(x, ei)).argmax(-1) for arm, m in models.items()}


def accuracy(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    return (pred == y)[mask].float().mean().item()


def to_mask(idx: torch.Tensor, n: int) -> torch.Tensor:
    m = torch.zeros(n, dtype=torch.bool)
    m[idx] = True
    return m


def base_seed(protocol: str, seed: int) -> int:
    """Distinct per (protocol, seed); train_ext offsets stay below 1000. run.finetune seeds NumPy with
    base * 7919, so base must stay below 2**32 / 7919 (about 542k): the maximum here is 79,007."""
    return 1000 * (20 * PROTOCOLS.index(protocol) + seed) + 7


def run_std(x, ei, y, trm, vam, tem, seed):
    split = seed % len(trm)
    tr, va, te = trm[split], vam[split], tem[split]
    models, meta = train_arms(x, ei, y, tr, va, base_seed("std", seed))
    n = x.size(0)
    metrics = {arm: {"val": meta[arm]["val"]} for arm in models}
    for arm, pred in predict(models, x, ei).items():
        metrics[arm]["clean"] = accuracy(pred, y, te)
    for p in EDGE_P:  # repo: edge_drop_seed + split_idx * 1000, same for every p (higher p drops a superset)
        g = edge_drop(ei, n, te, p, 1 + 1000 * split)
        for arm, pred in predict(models, x, g).items():
            metrics[arm][f"edge@{p}"] = accuracy(pred, y, te)
    for k, p in enumerate(MASK_P):
        xm = feature_mask(x, te, p, 1 + k + 1000 * seed)
        for arm, pred in predict(models, xm, ei).items():
            metrics[arm][f"mask@{p}"] = accuracy(pred, y, te)
    return {"split": split, "sizes": [int(tr.sum()), int(va.sum()), int(te.sum())]}, metrics


def bucket_data(x, ei):
    return Data(x=x, node_text_feat=x, edge_index=ei, num_nodes=x.size(0))


def run_shift(protocol, x, ei, y, seed):
    n = x.size(0)
    data = bucket_data(x, ei)
    if protocol == "degree":
        _, bounds, buckets = DEG["compute_degree_buckets"](data)
        split_fn, ood_names = DEG["stratified_split"], ("OOD-low", "OOD-high")
    elif protocol == "homophily":
        _, bounds, buckets, _, _ = HOM["compute_homophily_buckets"](data)
        split_fn, ood_names = HOM["stratified_split"], ("OOD-low", "OOD-high")
    else:
        _, bounds, buckets, _, _ = TRI["compute_alignment_buckets"](data, "node_text_feat")
        split_fn, ood_names = TRI["stratified_split"], ("OOD1", "OOD2", "OOD3")
    tr_idx, va_idx, te_idx = split_fn(buckets["ID"], y, seed)
    tr, va, te = to_mask(tr_idx, n), to_mask(va_idx, n), to_mask(te_idx, n)
    oods = {name: to_mask(buckets[name], n) for name in ood_names}
    models, meta = train_arms(x, ei, y, tr, va, base_seed(protocol, seed))
    metrics = {arm: {"val": meta[arm]["val"]} for arm in models}
    for arm, pred in predict(models, x, ei).items():
        metrics[arm]["id"] = accuracy(pred, y, te)
        for name, m in oods.items():
            metrics[arm][name] = accuracy(pred, y, m)
        metrics[arm]["ood_worst"] = min(metrics[arm][name] for name in ood_names)
    if protocol == "tri":
        for k, p in enumerate(TRI_MASK_P):  # tri_objective: prob_seed = missing_seed + idx (+ 1000 * run)
            xm = feature_mask(x, te, p, 1 + k + 1000 * seed)
            for arm, pred in predict(models, xm, ei).items():
                metrics[arm][f"perturb@{p}"] = accuracy(pred, y, te)
        for arm, m in metrics.items():
            m["fit"] = m["id"]
            m["perturb_mean"] = sum(m[f"perturb@{p}"] for p in TRI_MASK_P) / len(TRI_MASK_P)
            m["avg"] = (m["fit"] + m["ood_worst"] + m["perturb_mean"]) / 3
    sizes = {"ID_train": int(tr.sum()), "ID_val": int(va.sum()), "ID_test": int(te.sum()),
             **{name: int(m.sum()) for name, m in oods.items()}}
    return {"bounds": list(bounds), "sizes": sizes}, metrics


# ------------------------------------------------------------------ identity
def code_hash():
    files = [os.path.abspath(__file__)] + [os.path.join(SCRIPTS, f) for f in PROTOCOL_SOURCES]
    h = hashlib.sha256(b"".join(open(f, "rb").read() for f in files)).hexdigest()
    return hashlib.sha256((h + ja.own_hash() + fe.code_hash()).encode()).hexdigest()


def data_sha(ds):
    path = fx.CORA if ds == "cora" else fu.DATA[ds]
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ selfcheck
def check(name, ok, detail=""):
    print(name, "OK" if ok else "FAILED", detail, flush=True)
    assert ok, name


def selfcheck():
    x, ei, y, trm, vam, tem = fu.load_data("cora")
    n = x.size(0)
    te = tem[0]
    und = lambda g: {(min(a, b), max(a, b)) for a, b in g.t().tolist()}
    full = und(ei)
    prev = full
    for p in EDGE_P:
        g = edge_drop(ei, n, te, p, 1 + 1000 * 0)
        kept = und(g)
        dropped = full - kept
        touching = {e for e in full if te[e[0]] or te[e[1]]}
        check(f"edge drop p={p}: symmetric, no new edges", g.size(1) == 2 * len(kept) and kept <= full)
        check(f"edge drop p={p}: only edges touching test nodes", dropped <= touching)
        frac = len(dropped) / len(touching)
        check(f"edge drop p={p}: dropped fraction {frac:.3f}", abs(frac - p) < 0.03)
        check(f"edge drop p={p}: nested in the lower rate", kept <= prev)
        prev = kept
    xm = feature_mask(x, te, 0.5, 1)
    changed = (xm != x).any(1)
    check("feature mask: only test rows change", not bool(changed[~te].any()))
    frac = ((xm == 0) & (x != 0))[te].float().sum() / (x != 0)[te].float().sum()
    check(f"feature mask: zeroed fraction {frac:.3f}", abs(frac.item() - 0.5) < 0.01)
    data = bucket_data(x, ei)
    for name, (fn, k) in {"degree": (DEG["compute_degree_buckets"], 3), "homophily": (HOM["compute_homophily_buckets"], 5),
                          "tri": (TRI["compute_alignment_buckets"], 5)}.items():
        out = fn(data) if name != "tri" else fn(data, "node_text_feat")
        buckets = out[2]
        sizes = {b: v.numel() for b, v in buckets.items()}
        allidx = torch.cat(list(buckets.values()))
        check(f"{name} buckets disjoint {sizes}", allidx.unique().numel() == allidx.numel())
    tr_idx, va_idx, te_idx = DEG["stratified_split"](DEG["compute_degree_buckets"](data)[2]["ID"], y, 0)
    check("ID split disjoint and stratified", len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0
          and len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0)
    t0 = time.time()
    info, metrics = run_std(x, ei, y, trm, vam, tem, 0)
    check(f"std job on Cora ran in {time.time() - t0:.0f}s with {len(metrics)} arms", set(metrics) == set(ARMS))
    for arm in ("S0", "S-VG", "SAGE", "SAGE-VG", "SAGE-SJ", "RUNG-SJ"):
        m = metrics[arm]
        print(arm, {k: round(v, 3) for k, v in m.items()}, flush=True)
    t0 = time.time()
    info, metrics = run_shift("tri", x, ei, y, 0)
    check(f"tri job on Cora ran in {time.time() - t0:.0f}s, sizes {info['sizes']}", set(metrics) == set(ARMS))
    print("code hash", code_hash())
    print("SELFCHECK PASSED", flush=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default="cora")
    ap.add_argument("--protocol", choices=PROTOCOLS, default="std")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.selfcheck:
        return selfcheck()
    if not 0 <= args.seed < SEEDS.get(args.dataset, DEFAULT_SEEDS):
        raise SystemExit(f"{args.dataset}: seed in [0, {SEEDS.get(args.dataset, DEFAULT_SEEDS)})")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.dataset}_{args.protocol}_s{args.seed}.json")
    tag = code_hash()
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f)["code_hash"] == tag:
                log.info(f"{path} already done with this code")
                return
        raise SystemExit(f"{path} exists from different code; refusing to overwrite")
    x, ei, y, trm, vam, tem = fu.load_data(args.dataset)
    t0 = time.time()
    if args.protocol == "std":
        info, metrics = run_std(x, ei, y, trm, vam, tem, args.seed)
    else:
        info, metrics = run_shift(args.protocol, x, ei, y, args.seed)
    out = {"dataset": args.dataset, "protocol": args.protocol, "seed": args.seed, "info": info, "metrics": metrics,
           "code_hash": tag, "data_sha": data_sha(args.dataset), "threads": args.threads,
           "torch": torch.__version__, "seconds": round(time.time() - t0, 1)}
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
