"""Wider structural edge scores: 2- and 3-hop paths with the scored edge removed (development code).

For a pair (u, v), with N'(.) the neighbours and d'(.) the degree once the edge u-v itself is removed:
  P2 = sum over paths u-a-v of 1 / d(a)                    (resource allocation)
  P3 = sum over paths u-a-b-v of 1 / sqrt(d(a) d(b))       (degree-normalised 3-hop paths)
  wide = (P2 + P3) / sqrt(d'(u) d'(v)), and 0 if either end has no other neighbour
The edge can never vouch for itself. Edges only: no text, labels or injected-edge flags enter a score.

The check asks, without training any GNN: how many real edges still look exactly like fake ones (score 0), and how
well does each score rank real above fake? On the clean graph, random non-adjacent pairs stand in for fake edges.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/path_scores.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/path_scores.py --check cora
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("bayes_edges", os.path.join(HERE, "bayes_edges.py"))
be = importlib.util.module_from_spec(_spec)
sys.modules["bayes_edges"] = be
_spec.loader.exec_module(be)
fu, vw = be.fu, be.vw

SCORES = ("jaccard", "P2", "P3", "wide")
DRAWS = 3
CHUNK = 10_000
N_RANDOM = 50_000


def adjacency(ei, n):
    src, dst = ei.numpy()
    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    if adj.nnz != len(src) or adj.diagonal().any() or (adj != adj.T).nnz:
        raise ValueError("needs a simple undirected graph")
    return adj


def pair_scores(adj, u, v):
    """Scores for node pairs, as if the edge u-v were absent (so joined and unjoined pairs are comparable)."""
    deg = np.asarray(adj.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    half = np.sqrt(inv)
    scaled = adj @ sp.diags(half)  # column x divided by sqrt(d(x))
    star = np.asarray(scaled.sum(1)).ravel() * half  # sum over x in N(i) of 1 / sqrt(d(i) d(x))
    joined = np.asarray(adj[u, v]).ravel() > 0
    common, p2, p3 = (np.empty(len(u)) for _ in range(3))
    for i in range(0, len(u), CHUNK):
        j = slice(i, i + CHUNK)
        from_u, from_v = adj[u[j]], adj[v[j]]
        common[j] = np.asarray(from_u.multiply(from_v).sum(1)).ravel()
        p2[j] = np.asarray((from_u @ sp.diags(inv)).multiply(from_v).sum(1)).ravel()
        p3[j] = np.asarray((scaled[u[j]] @ adj).multiply(scaled[v[j]]).sum(1)).ravel()
    # for joined pairs, drop the 3-step walks that use the edge itself: u-v-b-v, u-a-u-v, and u-v-u-v counted twice
    p3 = np.where(joined, p3 - star[u] - star[v] + half[u] * half[v], p3)
    p3 = np.where(p3 < 1e-9, 0.0, p3)
    du, dv = deg[u] - joined, deg[v] - joined
    base = np.sqrt(du * dv)
    wide = np.divide(p2 + p3, base, out=np.zeros(len(u)), where=base > 0)
    return {"jaccard": common / (du + dv + 2 - common), "P2": p2, "P3": p3, "wide": wide, "dead_end": base == 0}


def auc(real, fake):
    """P(real scores above fake), ties count half."""
    r = rankdata(np.concatenate([real, fake]))[: len(real)].sum()
    return (r - len(real) * (len(real) + 1) / 2) / (len(real) * len(fake))


def recall_at_5pct(real, fake):
    """Share of real edges above a threshold that at most 5% of fake edges exceed."""
    return (real > np.quantile(fake, 0.95, method="higher")).mean()


def random_pairs(adj, count, seed):
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    u, v = rng.integers(0, n, count), rng.integers(0, n, count)
    keep = (u != v) & (np.asarray(adj[u, v]).ravel() == 0)
    return u[keep], v[keep]


def measure(ei, n, level, graph):
    noisy, injected = vw.inject(ei, n, level, 50_000 + 1000 * graph + level)
    adj = adjacency(noisy, n)
    mask = (noisy[0] < noisy[1]).numpy()
    u, v = noisy.numpy()[:, mask]
    is_fake = injected.numpy()[mask]
    s = pair_scores(adj, u, v)
    real = {k: a[~is_fake] for k, a in s.items()}
    fake = {k: a[is_fake] for k, a in s.items()} if level else pair_scores(adj, *random_pairs(adj, N_RANDOM, graph))
    out = {"dead_end": real["dead_end"].mean()}
    for k in SCORES:
        out[k] = ((real[k] == 0).mean(), (fake[k] == 0).mean(), auc(real[k], fake[k]), recall_at_5pct(real[k], fake[k]))
    return out


def run_check(ds):
    x, ei = fu.load_data(ds)[:2]
    t0 = time.time()
    print(f"## {ds}: mean over {DRAWS} fake-edge draws (clean row: random pairs as fakes)")
    for level in fu.level_counts(ei):
        draws = [measure(ei, x.size(0), level, g) for g in range(DRAWS)]
        print(f"+{level:<6d} real edges with a dead end {np.mean([d['dead_end'] for d in draws]):.2f}")
        for k in SCORES:
            vals = np.array([d[k] for d in draws])
            m = vals.mean(0)
            print(f"    {k:8s} score 0: real {m[0]:.2f} fake {m[1]:.2f} | AUC {m[2]:.3f} (range {np.ptp(vals[:, 2]):.3f})"
                  f" | real kept at 5% fake {m[3]:.2f}", flush=True)
    print(f"seconds {time.time() - t0:.0f}")


def brute_force(adj, u, v):
    """Direct enumeration on a dense copy with the edge removed."""
    a = adj.toarray().copy()
    deg = a.sum(1)  # middle nodes keep their degree: they are never u or v
    a[u, v] = a[v, u] = 0
    n = len(a)
    p2 = sum(1 / deg[i] for i in range(n) if a[u, i] and a[i, v])
    p3 = sum(1 / np.sqrt(deg[i] * deg[j]) for i in range(n) if a[u, i] for j in range(n) if a[i, j] and a[j, v] and i != v and j != u)
    base = np.sqrt(a[u].sum() * a[v].sum())
    return p2, p3, (p2 + p3) / base if base else 0.0


def selfcheck():
    rng = np.random.default_rng(0)
    worst = 0.0
    for p in (0.04, 0.1, 0.25):
        dense = np.triu(rng.random((30, 30)) < p, 1)
        adj = sp.csr_matrix((dense | dense.T).astype(float))
        u, v = np.triu_indices(30, 1)  # every pair, joined or not
        got = pair_scores(adj, u, v)
        want = np.array([brute_force(adj, a, b) for a, b in zip(u, v)])
        worst = max(worst, *(np.abs(got[k] - want[:, i]).max() for i, k in enumerate(("P2", "P3", "wide"))))
    be.check("scores equal direct path counting on every pair of 3 small graphs", worst < 1e-9, f"largest gap {worst:.1e}")
    x, ei = fu.load_data("cora")[:2]
    adj = adjacency(ei, x.size(0))
    mask = (ei[0] < ei[1]).numpy()
    u, v = ei.numpy()[:, mask]
    s = pair_scores(adj, u, v)
    be.check("jaccard equals the project's own", np.allclose(s["jaccard"], fu.sparse_jaccard(ei, x.size(0)).numpy()[mask], atol=1e-6))
    cut = adj.tolil()
    cut[u[0], v[0]] = cut[v[0], u[0]] = 0
    after = pair_scores(cut.tocsr(), u[:1], v[:1])
    be.check("an edge gets the same score whether or not it is present", all(np.isclose(after[k][0], s[k][0]) for k in SCORES))
    be.check("score symmetric in its two ends", np.allclose(pair_scores(adj, v, u)["wide"], s["wide"]))
    be.check("AUC on a known case", auc(np.array([1., 2, 2]), np.array([0., 2])) == 4 / 6)
    print("SELFCHECK PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--check", choices=be.DATASETS)
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if args.check:
        return run_check(args.check)
    raise SystemExit("give --selfcheck or --check DATASET")


if __name__ == "__main__":
    main()
