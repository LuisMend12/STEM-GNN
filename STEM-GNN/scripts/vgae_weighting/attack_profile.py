"""Diagnostic D1 (written 2026-12-19, before any run): what Metattack's inserted edges look like.

Descriptive only; no model is trained and no hypothesis test is run. On every Amendment 16 Metattack graph of Cora and
Citeseer at 20% (15 per dataset; Pubmed has no Metattack graphs):
  (a) Cosine profile. Do inserted edges' text cosines look like the random non-edge pairs the Bayesian model uses as
      its fake density? The random pairs are exactly the model's (same graph, count and seed as the victim's
      edge_scores). AUC(inserted vs random pairs) = P(an inserted edge's cosine is above a random pair's).
  (b) Concentration. Are inserted edges concentrated on a few nodes? Share of inserted-edge endpoints on the 10% of
      nodes that receive the most, divided by the same share when the same number of edges is placed uniformly at
      random (200 placements). Also: which node sets the endpoints fall in, and their clean degree.
  (c) Node context. Within edges of similar own cosine (cosine deciles), does the mean cosine of the other edges at
      the two endpoints separate real from inserted edges? AUC(real vs inserted) of that context, averaged over the
      deciles weighted by inserted edges. This is an association only.
  (c2) Combined ranking (supervised linear benchmark). A logistic score on (own cosine, context) is fitted with the true
      real/inserted labels on a random half of the graph's edges and scored on the other half (and vice versa).
      Gain = its AUC minus own cosine's AUC on the same held-out edges. Real models never see these labels: this
      estimates, with the answers in hand, what a linear cosine-plus-context score adds to cosine's ranking; it is not
      a bound on every possible model.
Readings, fixed before the run (per dataset, on the mean over its 15 graphs):
  (a) AUC >= 0.60: HIGHER THAN RANDOM PAIRS; 0.45-0.55: LIKE RANDOM PAIRS; <= 0.40: LOWER; otherwise MIXED.
  (b) ratio >= 1.5: CONCENTRATED; <= 1.2: SPREAD; otherwise MIXED.
  (c) AUC >= 0.60: CONTEXT ASSOCIATED; <= 0.55: LITTLE ASSOCIATION; otherwise MIXED.
  (c2) gain >= +0.03: COMBINED RANKING BETTER; <= +0.01: NO BETTER THAN COSINE; otherwise MIXED.
Reads node text cosines as a diagnostic (no edge weight is built). Labels are read only to report how many inserted
edges join different classes.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/attack_profile.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/attack_profile.py --run      # all 30 graphs, writes profile.json
  python STEM-GNN/scripts/vgae_weighting/attack_profile.py --report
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


ms = _load("metattack_sage", "metattack_sage.py")
tw, be, ps, fu = ms.tw, ms.be, ms.ps, ms.fu

OUT = os.path.join(fu.OUT, "attack_profile")
META_DS = ("cora", "citeseer")
GRAPHS = [(ds, s, a) for ds, s, a in ms.ATTACKS if ds in META_DS]
TOP_NODES = 0.10
N_PLACEMENTS = 200
N_DECILES = 10
PLACE_SEED = 61_000_000
FIT_SEED = 62_000_000
QS = (0.10, 0.50, 0.90)


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ms.own_hash().encode()).hexdigest()[:16]


def top_share(counts, top=TOP_NODES):
    """Share of all endpoint counts that fall on the top `top` fraction of nodes."""
    k = max(1, int(round(top * len(counts))))
    return float(np.sort(counts)[::-1][:k].sum() / max(counts.sum(), 1))


def random_top_share(n, n_edges, seed):
    """Mean top share when n_edges node pairs are placed uniformly at random (no self-loops)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_PLACEMENTS):
        u = rng.integers(0, n, n_edges)
        v = (u + rng.integers(1, n, n_edges)) % n
        out.append(top_share(np.bincount(np.concatenate([u, v]), minlength=n)))
    return float(np.mean(out))


def context_auc(cos_u, iu, iv, real, n):
    """(c): mean cosine of the other edges at both endpoints; AUC(real vs inserted) within own-cosine deciles."""
    s = np.bincount(iu, weights=cos_u, minlength=n) + np.bincount(iv, weights=cos_u, minlength=n)
    d = np.bincount(iu, minlength=n) + np.bincount(iv, minlength=n)
    overall = cos_u.mean()
    ctx = lambda i: np.where(d[i] > 1, (s[i] - cos_u) / np.maximum(d[i] - 1, 1), overall)
    context = (ctx(iu) + ctx(iv)) / 2
    edges = np.quantile(cos_u, np.linspace(0, 1, N_DECILES + 1))
    bin_of = np.clip(np.searchsorted(edges, cos_u, side="right") - 1, 0, N_DECILES - 1)
    num, den = 0.0, 0
    for b in range(N_DECILES):
        r, f = context[(bin_of == b) & real], context[(bin_of == b) & ~real]
        if len(r) and len(f):
            num += ps.auc(r, f) * len(f)
            den += len(f)
    return float(num / den) if den else None, float(ps.auc(context[real], context[~real])), context


def fit_logistic(feats, target, steps=200):
    """Logistic regression (with bias) by LBFGS on standardised features; returns a scoring function."""
    mu, sd = feats.mean(0), feats.std(0) + 1e-12
    z = torch.from_numpy((feats - mu) / sd).double()
    t = torch.from_numpy(target.astype(np.float64))
    w = torch.zeros(feats.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w[1:] + w[0], t)
        loss.backward()
        return loss

    opt.step(closure)
    coef = w.detach().numpy()
    return lambda f: ((f - mu) / sd) @ coef[1:] + coef[0]


def combined_gain(cos_u, context, real, seed):
    """(c2): two-fold cross-fitted AUC of logistic(cos, context) minus cosine's AUC on the same held-out edges."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(cos_u)) % 2
    feats = np.stack([cos_u, context], 1)
    score = np.empty(len(cos_u))
    for k in (0, 1):
        f = fit_logistic(feats[fold != k], real[fold != k])
        score[fold == k] = f(feats[fold == k])
    both, alone = float(ps.auc(score[real], score[~real])), float(ps.auc(cos_u[real], cos_u[~real]))
    return both - alone, both, alone


def profile_graph(ds, split, a, x, ei, y, trm, vam, tem):
    n = x.size(0)
    ai = ms.ATTACKS.index((ds, split, a))
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ei, ms.PRIMARY)]
    graph = ms.apply_flips(ei, n, flips)
    tag = 100 * ai + int(round(100 * ms.PRIMARY))
    mask, _ = be.undirected_view(graph, n)
    original = torch.isin(graph[0] * n + graph[1], ei[0] * n + ei[1])
    real = original[mask].numpy()
    cos = be.text_score(x, graph)
    saved = ms.read(f"victim_{ds}_s{split}_a{a}_b{int(round(100 * ms.PRIMARY))}.json")["detection"]["cos"]["auc"]
    rebuilt = float(ps.auc(cos.clamp(0, 1)[mask].numpy()[real], cos.clamp(0, 1)[mask].numpy()[~real]))
    if abs(rebuilt - saved) > 1e-9:
        raise SystemExit(f"{ds} s{split} a{a}: rebuilt cos AUC {rebuilt} != saved {saved}")
    u, v = ps.random_pairs(ps.adjacency(graph, n), tw.N_PAIRS, 43_000_000 + tag)  # the model's fake density
    null = be.text_score(x, torch.from_numpy(np.stack([u, v]))).numpy()
    cos_u = cos[mask].numpy()
    iu, iv = graph[0][mask].numpy(), graph[1][mask].numpy()
    ins_u, ins_v = iu[~real], iv[~real]
    ins, keep = cos_u[~real], cos_u[real]
    diff_label = (y[u] != y[v]).numpy()
    counts = np.bincount(np.concatenate([ins_u, ins_v]), minlength=n)
    deg_clean = np.bincount(ei[0].numpy(), minlength=n)
    ends = np.concatenate([ins_u, ins_v])
    node_set = lambda m: float(m.numpy()[ends].mean())
    population = lambda m: float(m.float().mean())
    observed, baseline = top_share(counts), random_top_share(n, len(ins), PLACE_SEED + tag)
    strat, plain_ctx, context = context_auc(cos_u, iu, iv, real, n)
    gain, both, alone = combined_gain(cos_u, context, real, FIT_SEED + tag)
    return {"ds": ds, "split": split, "a": a, "inserted": int(len(ins)), "removed": sum(1 for f in flips if f[2] == -1),
            "cos_auc_real_vs_inserted": rebuilt,
            "a_auc_inserted_vs_random": float(ps.auc(ins, null)),
            "a_auc_inserted_vs_random_difflabel": float(ps.auc(ins, null[diff_label])),
            "q_inserted": np.quantile(ins, QS).tolist(), "q_real": np.quantile(keep, QS).tolist(),
            "q_random": np.quantile(null, QS).tolist(),
            "inserted_difflabel": float((y[ins_u] != y[ins_v]).float().mean()),
            "b_top_share": observed, "b_top_share_random": baseline, "b_ratio": observed / baseline,
            "b_nodes_touched": float((counts > 0).mean()),
            "b_endpoints_train_test_val": [node_set(trm[split]), node_set(tem[split]), node_set(vam[split])],
            "b_population_train_test_val": [population(trm[split]), population(tem[split]), population(vam[split])],
            "b_mean_clean_degree_endpoints": float(deg_clean[ends].mean()), "b_mean_clean_degree_all": float(deg_clean.mean()),
            "c_context_auc_within_deciles": strat, "c_context_auc_overall": plain_ctx,
            "c2_gain": gain, "c2_auc_combined": both, "c2_auc_cos": alone}


def run():
    t0 = time.time()
    rows, data = [], {}
    for ds, split, a in GRAPHS:
        if ds not in data:
            data[ds] = fu.load_data(ds)
        rows.append(profile_graph(ds, split, a, *data[ds]))
        print(f"done {ds} s{split} a{a} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "profile.json"), "w") as f:
        json.dump({"hash": own_hash(), "rows": rows, "seconds": round(time.time() - t0, 1)}, f)


def reading_a(m):
    if m >= 0.60:
        return "HIGHER THAN RANDOM PAIRS"
    if 0.45 <= m <= 0.55:
        return "LIKE RANDOM PAIRS"
    return "LOWER THAN RANDOM PAIRS" if m <= 0.40 else "MIXED"


def reading_b(m):
    return "CONCENTRATED" if m >= 1.5 else "SPREAD" if m <= 1.2 else "MIXED"


def reading_c(m):
    return "CONTEXT ASSOCIATED" if m >= 0.60 else "LITTLE ASSOCIATION" if m <= 0.55 else "MIXED"


def reading_c2(m):
    return "COMBINED RANKING BETTER" if m >= 0.03 else "NO BETTER THAN COSINE" if m <= 0.01 else "MIXED"


def report():
    with open(os.path.join(OUT, "profile.json")) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit("profile.json comes from other code")
    print(f"# Diagnostic D1: Metattack 20%, 15 graphs per dataset (mean [min, max]). hash {own_hash()}")
    for ds in META_DS:
        rows = [r for r in blob["rows"] if r["ds"] == ds]
        col = lambda k: np.array([r[k] for r in rows], dtype=float)
        mmm = lambda k: f"{col(k).mean():.3f} [{col(k).min():.3f}, {col(k).max():.3f}]"
        q = lambda k: " / ".join(f"{np.mean([r[k][i] for r in rows]):.3f}" for i in range(len(QS)))
        mean3 = lambda k: " / ".join(f"{np.mean([r[k][i] for r in rows]):.3f}" for i in range(3))
        print(f"\n## {ds}: {col('inserted').mean():.0f} inserted, {col('removed').mean():.0f} removed per graph; "
              f"{100 * col('inserted_difflabel').mean():.1f}% of inserted edges join different classes")
        print(f"cos AUC real vs inserted (= saved Amendment 16 value): {mmm('cos_auc_real_vs_inserted')}")
        print(f"(a) AUC inserted vs the model's random pairs: {mmm('a_auc_inserted_vs_random')} -> {reading_a(col('a_auc_inserted_vs_random').mean())}")
        print(f"    AUC inserted vs random pairs of different classes: {mmm('a_auc_inserted_vs_random_difflabel')}")
        print(f"    cosine quantiles 10/50/90%: inserted {q('q_inserted')}  real {q('q_real')}  random pairs {q('q_random')}")
        print(f"(b) top-10% node share of inserted endpoints {mmm('b_top_share')} vs random placement {mmm('b_top_share_random')}; "
              f"ratio {mmm('b_ratio')} -> {reading_b(col('b_ratio').mean())}")
        print(f"    nodes touched {100 * col('b_nodes_touched').mean():.1f}%; endpoints on train/test/val {mean3('b_endpoints_train_test_val')} "
              f"(population {mean3('b_population_train_test_val')}); mean clean degree of endpoints "
              f"{col('b_mean_clean_degree_endpoints').mean():.2f} vs all nodes {col('b_mean_clean_degree_all').mean():.2f}")
        print(f"(c) context AUC real vs inserted within cosine deciles {mmm('c_context_auc_within_deciles')} -> "
              f"{reading_c(col('c_context_auc_within_deciles').mean())}; without stratifying {mmm('c_context_auc_overall')}")
        print(f"(c2) cross-fitted AUC of cosine + context {mmm('c2_auc_combined')} vs cosine alone {mmm('c2_auc_cos')}; "
              f"gain {mmm('c2_gain')} -> {reading_c2(col('c2_gain').mean())} (supervised linear benchmark)")


def selfcheck():
    n = 2000
    rng = np.random.default_rng(0)
    m = 500
    uniform = top_share(np.bincount(rng.integers(0, n, 2 * m), minlength=n)) / random_top_share(n, m, 1)
    ms.check("uniform placement gives a ratio near 1", 0.9 < uniform < 1.1, f"{uniform:.3f}")
    hub = np.concatenate([np.zeros(m, dtype=int), rng.integers(1, n, m)])
    star = top_share(np.bincount(hub, minlength=n)) / random_top_share(n, m, 1)
    ms.check("a star (every edge on one node) gives a ratio well above 1.5", star > 1.5, f"{star:.3f}")
    iu, iv = rng.integers(0, 50, 400), rng.integers(50, 100, 400)
    real = np.arange(400) < 300
    cos_u = rng.uniform(0, 1, 400)
    s, _, ctx = context_auc(cos_u, iu, iv, real, 100)
    ms.check("context AUC is near 0.5 when context carries no signal", 0.35 < s < 0.65, f"{s:.3f}")
    gain, _, _ = combined_gain(cos_u, ctx, real, 3)
    ms.check("combined gain is near 0 when context carries no signal", abs(gain) < 0.08, f"{gain:+.3f}")
    planted = np.where(real, 1.0, 0.0) + rng.normal(0, 0.3, 400)
    gain, _, _ = combined_gain(cos_u, planted, real, 3)
    ms.check("combined gain is large when context carries the answer", gain > 0.2, f"{gain:+.3f}")
    x, ei, y, trm, vam, tem = fu.load_data("cora")
    t0 = time.time()
    row = profile_graph("cora", 0, 0, x, ei, y, trm, vam, tem)
    ms.check("Cora s0 a0 profile runs and the cos AUC equals the saved Amendment 16 value (asserted inside)", True,
             json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, list)}) + f" {time.time() - t0:.0f}s")
    ms.check("design: 30 graphs", len(GRAPHS) == 30)
    print("SELFCHECK PASSED", own_hash())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.run:
        run()
    elif args.report:
        report()


if __name__ == "__main__":
    main()
