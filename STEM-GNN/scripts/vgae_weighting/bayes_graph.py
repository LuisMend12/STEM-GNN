"""Bayesian noisy-graph model (development, Phase 1; see experiments/vgae-followup/protocol.md once registered).

The observed graph is a noisy copy of a latent true graph:
  z_v      = g_theta(phi_v)                 phi_v = structural + spectral position features of the OBSERVED graph
  A*_uv    ~ Bernoulli(pi_uv),  logit pi_uv = z_u . z_v + b
  A_uv | A*_uv = 1 ~ Bernoulli(1 - rho)     (true edge observed unless missing, rate rho)
  A_uv | A*_uv = 0 ~ Bernoulli(eta)         (spurious edge, rate eta)
rho ~ Beta(a_rho, b_rho); the spurious share s = eta * N_nonedge / |E_obs| ~ Beta(a_s, b_s).
theta, b, rho, eta are fitted by MAP on the observed graph only (non-edges subsampled and reweighted).

Posterior per pair (Bayes rule):
  observed edge:   w_uv = pi (1 - rho) / (pi (1 - rho) + (1 - pi) eta)      -> edge weight
  unobserved pair: q_uv = pi rho / (pi rho + (1 - pi) (1 - eta))            -> missing-edge probability
Expected graph = observed edges weighted by w, plus unobserved pairs at evaluated nodes with q > 0.5 (Bayes
decision rule), weighted by q.

No node-identity parameters (g_theta is shared across nodes) and no text: nothing can memorise a clean graph.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/bayes_graph.py --synthetic     # parameter-recovery check
"""
import argparse
import json
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling, scatter

RW_STEPS = 16
SPEC_K = 32
LAT = 8
HID = 64
EPOCHS = 300
LR = 0.01
NEG_PER_POS = 5
PRIOR_RHO = (1.0, 4.0)   # mean 0.2
PRIOR_S = (1.0, 9.0)     # spurious share of observed edges, mean 0.1
CHUNK = 2048
EPS = 1e-7


# ------------------------------------------------------------------ features of the observed graph
def struct_features(ei, n):
    """log(1 + degree) and random-walk return probabilities diag(P^k), k = 1..RW_STEPS."""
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


def spectral_features(ei, n, k=SPEC_K, seed=0):
    """Top-k eigenvectors of D^-1/2 (A + I) D^-1/2, each scaled by its eigenvalue (sign-invariant in z_u . z_v
    only through the learned map; signs are fixed by making each vector's largest-magnitude entry positive)."""
    a = sp.coo_matrix((np.ones(ei.size(1)), (ei[0].numpy(), ei[1].numpy())), shape=(n, n)).tocsr()
    a = a + sp.identity(n, format="csr")
    d = np.asarray(a.sum(1)).ravel()
    dm = sp.diags(1.0 / np.sqrt(d))
    m = dm @ a @ dm
    rng = np.random.default_rng(seed)
    vals, vecs = sla.eigsh(m, k=min(k, n - 2), which="LA", v0=rng.standard_normal(n), tol=1e-6)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    flip = np.sign(vecs[np.abs(vecs).argmax(0), np.arange(vecs.shape[1])])
    return torch.tensor(vecs * flip * vals, dtype=torch.float32)


def node_features(ei, n, seed=0):
    f = torch.cat([struct_features(ei, n), spectral_features(ei, n, seed=seed)], dim=1)
    return (f - f.mean(0)) / f.std(0).clamp_min(1e-6)


# ------------------------------------------------------------------ model
class NoisyGraphModel(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(d_in, HID), nn.ReLU(), nn.Linear(HID, LAT))
        self.b = nn.Parameter(torch.tensor(-4.0))
        self.a = nn.Parameter(torch.tensor(1.0))  # degree term: logit += a (log d_u + log d_v)
        self.logdeg = None
        self.rho_logit = nn.Parameter(torch.logit(torch.tensor(0.2)))
        self.s_logit = nn.Parameter(torch.logit(torch.tensor(0.1)))

    def rates(self, n_edges, n_nonedges):
        rho = torch.sigmoid(self.rho_logit)
        s = torch.sigmoid(self.s_logit)
        eta = (s * n_edges / n_nonedges).clamp(EPS, 1 - EPS)
        return rho, s, eta

    def prior(self, z, u, v):
        dt = self.a * (self.logdeg[u] + self.logdeg[v]) if self.logdeg is not None else 0.0
        return torch.sigmoid((z[u] * z[v]).sum(-1) + dt + self.b).clamp(EPS, 1 - EPS)


def beta_logpdf(x, a, b):
    return (a - 1) * torch.log(x.clamp_min(EPS)) + (b - 1) * torch.log((1 - x).clamp_min(EPS))


def fit(ei, n, seed=0, epochs=EPOCHS, feats=None):
    """MAP fit on the observed graph ei (directed, symmetric). Returns the model, its node latents and rates."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    feats = node_features(ei, n, seed) if feats is None else feats
    model = NoisyGraphModel(feats.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    und = ei[:, ei[0] < ei[1]]
    n_e = und.size(1)
    n_non = n * (n - 1) / 2 - n_e
    for _ in range(epochs):
        z = model.g(feats)
        rho, s, eta = model.rates(n_e, n_non)
        pi_e = model.prior(z, und[0], und[1])
        neg = negative_sampling(ei, n, num_neg_samples=NEG_PER_POS * ei.size(1))
        neg = neg[:, neg[0] < neg[1]]
        pi_n = model.prior(z, neg[0], neg[1])
        ll_e = torch.log(pi_e * (1 - rho) + (1 - pi_e) * eta).sum()
        ll_n = torch.log(pi_n * rho + (1 - pi_n) * (1 - eta)).mean() * n_non
        lp = beta_logpdf(rho, *PRIOR_RHO) + beta_logpdf(s, *PRIOR_S)
        loss = -(ll_e + ll_n + lp) / n_e
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model.g(feats)
        rho, s, eta = model.rates(n_e, n_non)
    return model, z, {"rho": rho.item(), "s": s.item(), "eta": eta.item()}


@torch.no_grad()
def edge_posterior(model, z, rates, u, v, observed):
    pi = model.prior(z, u, v)
    rho, eta = rates["rho"], rates["eta"]
    if observed:
        return pi * (1 - rho) / (pi * (1 - rho) + (1 - pi) * eta)
    return pi * rho / (pi * rho + (1 - pi) * (1 - eta))


EM_ROUNDS = 10
M_STEPS = 30


def fit_em(ei, n, rho, s_fixed=None, seed=0, feats=None):
    """EM on the observed graph. rho is an assumption (not identifiable from one graph). The spurious share s is
    learned (s_fixed=None) or fixed. E-step: posterior of each observed edge being real (r) and of each sampled
    non-edge being a missing true edge (q). M-step: weighted BCE for the structured prior; closed-form s."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    feats = node_features(ei, n, seed) if feats is None else feats
    model = NoisyGraphModel(feats.size(1))
    deg = scatter(torch.ones(ei.size(1)), ei[0], dim=0, dim_size=n, reduce="sum")
    model.logdeg = torch.log1p(deg)
    params = [p for name, p in model.named_parameters() if name not in ("rho_logit", "s_logit")]
    opt = torch.optim.Adam(params, lr=LR)
    und = ei[:, ei[0] < ei[1]]
    n_e = und.size(1)
    n_non = n * (n - 1) / 2 - n_e
    s = 0.1 if s_fixed is None else s_fixed
    for _ in range(EM_ROUNDS):
        eta = min(max(s * n_e / n_non, EPS), 1 - EPS)
        with torch.no_grad():
            z = model.g(feats)
            pi_e = model.prior(z, und[0], und[1])
            r = pi_e * (1 - rho) / (pi_e * (1 - rho) + (1 - pi_e) * eta)
        for _ in range(M_STEPS):
            z = model.g(feats)
            pi_e = model.prior(z, und[0], und[1])
            neg = negative_sampling(ei, n, num_neg_samples=NEG_PER_POS * ei.size(1))
            neg = neg[:, neg[0] < neg[1]]
            pi_n = model.prior(z, neg[0], neg[1])
            with torch.no_grad():
                q = pi_n * rho / (pi_n * rho + (1 - pi_n) * (1 - eta))
            ll_e = (r * torch.log(pi_e) + (1 - r) * torch.log(1 - pi_e)).sum()
            ll_n = (q * torch.log(pi_n) + (1 - q) * torch.log(1 - pi_n)).mean() * n_non
            loss = -(ll_e + ll_n) / n_e
            opt.zero_grad()
            loss.backward()
            opt.step()
        if s_fixed is None:
            with torch.no_grad():
                z = model.g(feats)
                pi_e = model.prior(z, und[0], und[1])
                r = pi_e * (1 - rho) / (pi_e * (1 - rho) + (1 - pi_e) * eta)
            s = float((1 - r).mean())
    model.eval()
    with torch.no_grad():
        z = model.g(feats)
    eta = min(max(s * n_e / n_non, EPS), 1 - EPS)
    return model, z, {"rho": rho, "s": s, "eta": eta}


def jaccard_pairs(ei, n, u, v):
    a = sp.coo_matrix((np.ones(ei.size(1)), (ei[0].numpy(), ei[1].numpy())), shape=(n, n)).tocsr()
    deg = np.asarray(a.sum(1)).ravel()
    common = np.asarray(a[u].multiply(a[v]).sum(1)).ravel()
    return common / np.maximum(deg[u] + deg[v] - common, 1)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ------------------------------------------------------------------ synthetic parameter recovery
def sbm(n, blocks, p_in, p_out, seed):
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, blocks, n)
    iu, ju = np.triu_indices(n, 1)
    p = np.where(lab[iu] == lab[ju], p_in, p_out)
    keep = rng.random(len(iu)) < p
    return lab, np.stack([iu[keep], ju[keep]])


def sym(und):
    t = torch.tensor(und, dtype=torch.long)
    return torch.cat([t, t.flip(0)], 1)


def synthetic(n=2000, blocks=5, p_in=0.02, p_out=0.001, rho_true=0.3, s_true=0.15, seed=0, s_fixed=None):
    rng = np.random.default_rng(seed + 1)
    lab, true = sbm(n, blocks, p_in, p_out, seed)
    m = true.shape[1]
    miss = rng.random(m) < rho_true
    kept = true[:, ~miss]
    n_sp = int(round(s_true * kept.shape[1] / (1 - s_true)))
    true_set = {(a, b) for a, b in true.T.tolist()}
    sp_edges = set()
    while len(sp_edges) < n_sp:
        a, b = sorted(rng.integers(0, n, 2).tolist())
        if a != b and (a, b) not in true_set:
            sp_edges.add((a, b))
    spur = np.array(sorted(sp_edges), dtype=np.int64).reshape(-1, 2).T
    obs = np.concatenate([kept, spur], 1)
    ei = sym(obs)
    model, z, rates = fit_em(ei, n, rho_true, s_fixed=s_fixed, seed=seed)
    u = torch.tensor(obs[0]); v = torch.tensor(obs[1])
    w = edge_posterior(model, z, rates, u, v, observed=True).numpy()
    is_real = np.r_[np.ones(kept.shape[1], bool), np.zeros(spur.shape[1], bool)]
    deleted = true[:, miss]
    nonsample = []
    while len(nonsample) < deleted.shape[1]:
        a, b = sorted(rng.integers(0, n, 2).tolist())
        if a != b and (a, b) not in true_set and (a, b) not in sp_edges:
            nonsample.append((a, b))
    nonsample = np.array(nonsample, dtype=np.int64).reshape(-1, 2).T
    q_del = edge_posterior(model, z, rates, torch.tensor(deleted[0]), torch.tensor(deleted[1]), False).numpy()
    q_non = edge_posterior(model, z, rates, torch.tensor(nonsample[0]), torch.tensor(nonsample[1]), False).numpy()
    obs_share_spur = spur.shape[1] / obs.shape[1]
    jac = jaccard_pairs(ei, n, obs[0], obs[1])
    same = (lab[obs[0]] == lab[obs[1]]).astype(float)
    jac_del = jaccard_pairs(ei, n, deleted[0], deleted[1]) if deleted.shape[1] else np.array([])
    jac_non = jaccard_pairs(ei, n, nonsample[0], nonsample[1]) if nonsample.shape[1] else np.array([])
    return {"true": {"rho": rho_true, "s": round(obs_share_spur, 4)}, "fit": {k: round(v, 4) for k, v in rates.items()},
            "auc_real_vs_spurious": auc(w[is_real], w[~is_real]),
            "jaccard_auc_real_vs_spurious": auc(jac[is_real], jac[~is_real]),
            "oracle_auc_real_vs_spurious": auc(same[is_real], same[~is_real]),
            "auc_deleted_vs_nonedge": auc(q_del, q_non),
            "jaccard_auc_deleted_vs_nonedge": auc(jac_del, jac_non),
            "mean_w_real": float(w[is_real].mean()),
            "mean_w_spurious": float(w[~is_real].mean()) if (~is_real).any() else None,
            "frac_deleted_q_gt_half": float((q_del > 0.5).mean()) if len(q_del) else None,
            "frac_nonedge_q_gt_half": float((q_non > 0.5).mean()) if len(q_non) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.synthetic:
        for rho, s in ((0.3, 0.15), (0.1, 0.3), (0.5, 0.05), (0.0, 0.0)):
            for mode in ("learn_s", "fix_s_0.1"):
                for seed in (0, 1):
                    res = synthetic(rho_true=rho, s_true=s, seed=seed, s_fixed=None if mode == "learn_s" else 0.1)
                    print(json.dumps({"rho_true": rho, "s_true": s, "mode": mode, "seed": seed, **res}), flush=True)


if __name__ == "__main__":
    main()
