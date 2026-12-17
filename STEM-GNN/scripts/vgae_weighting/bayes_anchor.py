"""Anchored hurdle mixture for structure-only edge weights (development code; builds on bayes_edges.py).

Each observed edge is real with probability pi. Its structural Jaccard score s is exactly 0 or positive ("hurdle"):
  fake: P(s = 0) = q0, positive scores ~ Beta(a0, b0). Fixed in advance from random non-adjacent node pairs of the
        observed graph, scored as if the pair were joined: that is what a random fake edge looks like.
  real: P(s = 0) = q1, positive scores ~ Beta(a1, b1). Inferred together with pi.
The zero counts only determine pi * q1 + (1 - pi) * q0, so pi and q1 trade off along a ridge and a prior has to
settle it. Two variants:
  A  pi ~ Beta(840, 160) (the paper's prior), q1 ~ Beta(1, 1)
  B  pi ~ Beta(1, 1), q1 ~ Beta with mean = zero share of the OTHER two clean datasets, worth Q1_STRENGTH edges
Sampler: Gibbs for the flags, pi and q1; Metropolis steps for (a1, b1) and along the ridge. Four dispersed chains.
No text, injected-edge labels or noise level are read by the model.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/bayes_anchor.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/bayes_anchor.py --diagnose cora      # share recovery only, no GNN training
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats
from scipy.special import betaln

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("bayes_edges", os.path.join(HERE, "bayes_edges.py"))
be = importlib.util.module_from_spec(_spec)
sys.modules["bayes_edges"] = be
_spec.loader.exec_module(be)
fu, vw = be.fu, be.vw

N_PAIRS = 200_000
N_CHAINS, N_ITER, BURN = 4, 2000, 500
RIDGE_MOVES, RIDGE_STEP, SHAPE_STEP = 3, 0.1, 0.08
Q1_STRENGTH = 20.0
SHAPE_SD = 2.0  # log a1, log b1 ~ N(0, SHAPE_SD^2)
TINY = 1e-9


# ------------------------------------------------------------------ the fake component, from random pairs
def null_scores(ei, n, seed, count=N_PAIRS):
    """Jaccard of random non-adjacent pairs, computed as if each pair were joined by an edge."""
    rng = np.random.default_rng(seed)
    src, dst = ei.numpy()
    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    u, v = rng.integers(0, n, count), rng.integers(0, n, count)
    keep = (u != v) & (np.asarray(adj[u, v]).ravel() == 0)
    u, v = u[keep], v[keep]
    common = np.asarray(adj[u].multiply(adj[v]).sum(1)).ravel()
    deg = np.asarray(adj.sum(1)).ravel()
    return common / (deg[u] + deg[v] + 2 - common)  # joining the pair adds one neighbour to each side


def fit_null(scores):
    positive = scores[scores > 0]
    if len(positive) < 50:
        raise ValueError(f"only {len(positive)} random pairs share a neighbour; sample more pairs")
    a0, b0, _, _ = stats.beta.fit(positive, floc=0, fscale=1)
    return {"q0": float((scores == 0).mean()), "a0": float(a0), "b0": float(b0), "n_pos": len(positive)}


# ------------------------------------------------------------------ sampler
def log_beta_pdf(stat, a, b):
    """Summed log Beta(a, b) density from stat = (count, sum log s, sum log(1 - s))."""
    return (a - 1) * stat[1] + (b - 1) * stat[2] - stat[0] * betaln(a, b)


def run_chain(scores, null, pi_prior, q1_prior, seed, start_pi):
    rng = np.random.default_rng(seed)
    pos = scores[scores > 0]
    n_zero, q0 = len(scores) - len(pos), null["q0"]
    ls, l1s = np.log(pos), np.log1p(-pos)
    fake_pos = (1 - q0) * np.exp((null["a0"] - 1) * ls + (null["b0"] - 1) * l1s - betaln(null["a0"], null["b0"]))
    pi, q1 = start_pi, 0.5
    shape = np.log([max(null["a0"], 0.1), max(null["b0"], 0.1)]) + rng.normal(0, 0.5, 2)
    prior = lambda p, q: stats_logbeta(p, pi_prior) + stats_logbeta(q, q1_prior)
    total_pos, total_zero, trace = np.zeros(len(pos)), 0.0, np.zeros((N_ITER, 4))
    for it in range(N_ITER):
        dens = np.exp((np.exp(shape[0]) - 1) * ls + (np.exp(shape[1]) - 1) * l1s - betaln(*np.exp(shape)))
        # ridge move, flags integrated out: pi changes and q1 compensates, so the total zero probability is unchanged
        now = prior(pi, q1) + np.log(pi * (1 - q1) * dens + (1 - pi) * fake_pos + 1e-300).sum()
        for _ in range(RIDGE_MOVES):
            p = pi + rng.normal(0, RIDGE_STEP)
            if not TINY < p < 1 - TINY:
                continue
            q = (pi * q1 + (p - pi) * q0) / p
            if not TINY < q < 1 - TINY:
                continue
            new = prior(p, q) + np.log(p * (1 - q) * dens + (1 - p) * fake_pos + 1e-300).sum()
            if np.log(rng.random()) < new - now + np.log(pi / p):  # last term: Jacobian of q1 -> q
                pi, q1, now = p, q, new
        # flags given everything else
        p_zero = pi * q1 / (pi * q1 + (1 - pi) * q0)
        real = pi * (1 - q1) * dens
        p_pos = real / (real + (1 - pi) * fake_pos + 1e-300)
        r = rng.random(len(pos)) < p_pos
        z1, n1 = rng.binomial(n_zero, p_zero), r.sum()
        # pi and q1 given the flags
        pi = np.clip(rng.beta(pi_prior[0] + z1 + n1, pi_prior[1] + len(scores) - z1 - n1), TINY, 1 - TINY)
        q1 = np.clip(rng.beta(q1_prior[0] + z1, q1_prior[1] + n1), TINY, 1 - TINY)
        # shape of the real component's positive scores
        stat = (n1, ls[r].sum(), l1s[r].sum())
        target = lambda t: log_beta_pdf(stat, *np.exp(t)) - 0.5 * (t ** 2).sum() / SHAPE_SD ** 2
        for _ in range(5):
            prop = shape + rng.normal(0, SHAPE_STEP, 2) + rng.normal(0, SHAPE_STEP)  # shared part: a1 and b1 correlate
            if np.log(rng.random()) < target(prop) - target(shape):
                shape = prop
        trace[it] = pi, q1, *shape
        if it >= BURN:
            total_pos += p_pos
            total_zero += p_zero
    kept = N_ITER - BURN
    return total_pos / kept, total_zero / kept, trace[BURN:]


def stats_logbeta(x, ab):
    return (ab[0] - 1) * np.log(x) + (ab[1] - 1) * np.log1p(-x)


def split_rhat(traces):
    """Split R-hat per parameter; traces: chains x draws x parameters."""
    half = traces.shape[1] // 2
    c = np.concatenate([traces[:, :half], traces[:, half:2 * half]])
    within = c.var(1, ddof=1).mean(0)
    between = half * c.mean(1).var(0, ddof=1)
    return np.sqrt(((half - 1) / half * within + between / half) / within)


def posterior(scores, null, pi_prior, q1_prior, seed):
    """P(real) per edge averaged over chains, and diagnostics. scores: one Jaccard value per undirected edge."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or not np.isfinite(s).all() or s.min() < 0 or s.max() >= 1 or (s > 0).sum() < 10:
        raise ValueError("scores must be finite, in [0, 1), with at least 10 positive values")
    runs = [run_chain(s, null, pi_prior, q1_prior, seed + 10_007 * c, start)
            for c, start in zip(range(N_CHAINS), np.linspace(0.2, 0.95, N_CHAINS))]
    w = np.empty(len(s))
    w[s > 0] = np.mean([r[0] for r in runs], 0)
    w[s == 0] = np.mean([r[1] for r in runs])
    traces = np.stack([r[2] for r in runs])
    flat = traces.reshape(-1, traces.shape[-1])
    return w, {"pi": flat[:, 0].mean(), "pi_lo": np.quantile(flat[:, 0], .025), "pi_hi": np.quantile(flat[:, 0], .975),
               "q1": flat[:, 1].mean(), "w_zero": float(np.mean([r[1] for r in runs])), "rhat": float(split_rhat(traces).max())}


def transferred_prior(ds):
    """Beta prior on q1 centred on the zero share of the other datasets' clean graphs; never reads ds itself."""
    shares = []
    for other in be.DATASETS:
        if other != ds:
            x, ei = fu.load_data(other)[:2]
            shares.append((fu.sparse_jaccard(ei, x.size(0)) == 0).float().mean().item())
    m = float(np.mean(shares))
    return Q1_STRENGTH * m, Q1_STRENGTH * (1 - m)


# ------------------------------------------------------------------ share-recovery diagnostic
def diagnose(ds, graph=0):
    x, ei = fu.load_data(ds)[:2]
    n = x.size(0)
    variants = {"A": ((be.PI_A, be.PI_B), (1.0, 1.0)), "B": ((1.0, 1.0), transferred_prior(ds))}
    print(f"## {ds}: transferred q1 prior mean {variants['B'][1][0] / Q1_STRENGTH:.3f}", flush=True)
    for li, level in enumerate(fu.level_counts(ei)):
        noisy, injected = vw.inject(ei, n, level, 50_000 + 1000 * graph + level)
        mask = noisy[0] < noisy[1]
        s, fake = fu.sparse_jaccard(noisy, n)[mask].double().numpy(), injected[mask].numpy()
        null = fit_null(null_scores(noisy, n, 900_000 + li))
        true_pi, true_q1 = 1 - fake.mean(), (s[~fake] == 0).mean()
        ideal = true_pi * true_q1 / (true_pi * true_q1 + (1 - true_pi) * null["q0"])
        check_q0 = f"{(s[fake] == 0).mean():.3f}" if level else "--"
        print(f"L{li} +{level:<6d} true real share {true_pi:.2f}, q1 {true_q1:.2f}, ideal weight at s=0 {ideal:.2f}"
              f" | null q0 {null['q0']:.3f} (injected edges {check_q0})", flush=True)
        for name, (pi_prior, q1_prior) in variants.items():
            t0 = time.time()
            w, d = posterior(s, null, pi_prior, q1_prior, 910_000 + li)
            w_fake = f"{w[fake].mean():.2f}" if level else "--"
            print(f"   {name}: real share {d['pi']:.2f} [{d['pi_lo']:.2f}, {d['pi_hi']:.2f}], q1 {d['q1']:.2f}, weight at s=0"
                  f" {d['w_zero']:.2f}, mean weight real {w[~fake].mean():.2f} fake {w_fake}, Rhat {d['rhat']:.3f},"
                  f" {time.time() - t0:.0f}s", flush=True)
        old, _ = be.gibbs(s, 920_000 + li)
        w_fake = f"{old[fake].mean():.2f}" if level else "--"
        print(f"   Gaussian: weight at s=0 {old[s == 0].mean():.2f}, mean weight real {old[~fake].mean():.2f} fake {w_fake}", flush=True)


# ------------------------------------------------------------------ selfcheck
def simulate(rng, size, pi, q1, shape1, null):
    real = rng.random(size) < pi
    zero = rng.random(size) < np.where(real, q1, null["q0"])
    s = np.where(real, rng.beta(*shape1, size), rng.beta(null["a0"], null["b0"], size))
    return np.where(zero, 0.0, np.clip(s, 1e-6, 1 - 1e-6)), real


def selfcheck():
    rng = np.random.default_rng(0)
    # 1. positive scores that differ clearly and a frequent non-zero null: the model is identified, so it must recover it
    null = {"q0": 0.3, "a0": 2.0, "b0": 20.0}
    s, real = simulate(rng, 6000, 0.6, 0.5, (6.0, 6.0), null)
    w, d = posterior(s, null, (1.0, 1.0), (1.0, 1.0), 1)
    be.check("recovers an identified mixture", abs(d["pi"] - 0.6) < 0.04 and abs(d["q1"] - 0.5) < 0.05 and d["rhat"] < 1.05,
             f"pi {d['pi']:.3f} q1 {d['q1']:.3f} Rhat {d['rhat']:.3f}")
    bins = [(w > lo) & (w <= lo + 0.2) for lo in (0, .2, .4, .6, .8)]
    gaps = [abs(w[b].mean() - real[b].mean()) for b in bins if b.sum() >= 100]
    be.check("weights are calibrated", max(gaps) < 0.08, f"largest gap {max(gaps):.3f}")
    # 2. a null that is almost always 0: the share is set by the prior (the ridge), and an informative q1 prior fixes it
    null = {"q0": 0.98, "a0": 2.0, "b0": 20.0}
    s, _ = simulate(rng, 6000, 0.5, 0.5, (2.0, 10.0), null)
    flat = posterior(s, null, (1.0, 1.0), (1.0, 1.0), 2)[1]
    told = posterior(s, null, (1.0, 1.0), (5000.0, 5000.0), 2)[1]
    be.check("flat priors leave the share undetermined", flat["pi_hi"] - flat["pi_lo"] > 0.3, f"[{flat['pi_lo']:.2f}, {flat['pi_hi']:.2f}]")
    be.check("knowing q1 identifies the share", abs(told["pi"] - 0.5) < 0.05 and told["rhat"] < 1.05, f"pi {told['pi']:.3f}")
    # 3. the random-pair null on a real graph, against the project's own Jaccard on injected edges
    x, ei = fu.load_data("cora")[:2]
    n = x.size(0)
    noisy, injected = vw.inject(ei, n, 5000, 7)
    null = fit_null(null_scores(noisy, n, 3))
    s_fake = fu.sparse_jaccard(noisy, n)[injected].numpy()
    be.check("random pairs match injected edges in zero share", abs(null["q0"] - (s_fake == 0).mean()) < 0.02,
             f"{null['q0']:.3f} vs {(s_fake == 0).mean():.3f}")
    be.check("same seed gives the same null", np.array_equal(null_scores(noisy, n, 3), null_scores(noisy, n, 3)))
    print("SELFCHECK PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--diagnose", choices=be.DATASETS)
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if args.diagnose:
        return diagnose(args.diagnose)
    raise SystemExit("give --selfcheck or --diagnose DATASET")


if __name__ == "__main__":
    main()
