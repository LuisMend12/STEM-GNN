"""Bayesian edge weighting (Gaussian mixture + Gibbs) on GraphSAGE under random fake edges
(experiments/vgae-followup/protocol.md, Amendment 11).

Each observed edge has a hidden flag r ~ Bernoulli(pi). Its score s is N(m1, v1) if r = 1 (real) and N(m0, v0) if
r = 0 (fake). A Gibbs sampler gives P(real | all scores); that probability is the edge's weight in GraphSAGE.
The sampler sees only the observed (noisy) graph's scores, never which edges were injected.

Arms (one SAGE recipe and fit seed; they differ only in the fixed edge weights w):
  SAGE       w = 1
  SAGE-Bsj   w = Gibbs posterior on structural Jaccard       (structure only)
  SAGE-sj    w = structural Jaccard                          (structure only; does the mixture add anything?)
  SAGE-Bcos  w = Gibbs posterior on feature cosine           (TEXT reference; the paper's method)
  SAGE-cos   w = max(feature cosine, 0)                      (TEXT reference; does the mixture add anything?)
  SAGE-BcosN as SAGE-Bcos, but each node's weights are normalised to sum to 1 (TEXT, descriptive)
  SAGE-orc   w = 1 on original and 0 on injected edges       (oracle reference, descriptive)
  MLP        features only (reference)
Message rule, except BcosN: neighbour term = W_nb * sum_j w_ij x_j / degree_i, i.e. w scales each message in the mean.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/bayes_edges.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/bayes_edges.py --dataset cora --graph 0     # all five noise levels
  python STEM-GNN/scripts/vgae_weighting/bayes_edges.py --analyze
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
import torch.nn.functional as F
from torch_geometric.utils import scatter

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cs = _load("vgae_followup_cs", os.path.join(HERE, "followup_cs.py"))  # registers Citeseer
fu = cs.fu
vw, cr, fx, arm_models, s2 = fu.vw, fu.cr, fu.fx, fu.arm_models, fu.s2
an = _load("cap_an", os.path.join(HERE, "..", "capped", "analyze.py"))

log = logging.getLogger("bayes_edges")
OUT = os.path.join(fu.OUT, "bayes_edges")
DATASETS = ("cora", "pubmed", "citeseer")
N_LEVELS = len(vw.LEVELS)
TOP = N_LEVELS - 1
# Sampler settings and priors from the paper; the Beta prior is the same everywhere (it never sees the noise level).
N_ITER, BURN = 2000, 500
PI_A, PI_B = 840.0, 160.0
MU0, T2 = 0.0, 10.0
IG_A, IG_B = 2.0, 0.1

WEIGHT_ARMS = ("SAGE", "SAGE-Bsj", "SAGE-sj", "SAGE-Bcos", "SAGE-cos", "SAGE-BcosN", "SAGE-orc")
ARMS = WEIGHT_ARMS + ("MLP",)
TESTS = (("B1", "SAGE-Bsj", "SAGE"), ("B2", "SAGE-Bsj", "SAGE-sj"),
         ("B3", "SAGE-Bcos", "SAGE"), ("B4", "SAGE-Bcos", "SAGE-cos"))
ALPHA = 0.05


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ the Bayesian model
def log_normal(s, mean, var):
    return -0.5 * np.log(2 * np.pi * var) - (s - mean) ** 2 / (2 * var)


def draw_mean(rng, values, var):
    prec = len(values) / var + 1 / T2
    return rng.normal((values.sum() / var + MU0 / T2) / prec, np.sqrt(1 / prec))


def draw_var(rng, values, mean):
    return 1 / rng.gamma(IG_A + len(values) / 2, 1 / (IG_B + 0.5 * ((values - mean) ** 2).sum()))


def gibbs(scores, seed, n_iter=N_ITER, burn=BURN):
    """P(real) per edge, plus sampler diagnostics. scores: 1-D numpy array, one entry per undirected edge."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or len(s) < 10 or not np.isfinite(s).all():
        raise ValueError("gibbs needs a 1-D array of at least 10 finite scores")
    rng = np.random.default_rng(seed)
    pi = PI_A / (PI_A + PI_B)
    m1, m0 = np.quantile(s, 0.75), np.quantile(s, 0.25)
    v1 = v0 = s.var() + 1e-6
    total, trace, swaps = np.zeros(len(s)), np.zeros((n_iter, 5)), 0
    for it in range(n_iter):
        gap = (np.log1p(-pi) + log_normal(s, m0, v0)) - (np.log(pi) + log_normal(s, m1, v1))
        r = rng.random(len(s)) < 1 / (1 + np.exp(np.clip(gap, -700, 700)))
        pi = np.clip(rng.beta(PI_A + r.sum(), PI_B + (~r).sum()), 1e-12, 1 - 1e-12)
        m1, m0 = draw_mean(rng, s[r], v1), draw_mean(rng, s[~r], v0)
        v1, v0 = draw_var(rng, s[r], m1), draw_var(rng, s[~r], m0)
        if m1 <= m0:  # relabel every component-specific quantity together, so the state stays consistent
            m1, m0, v1, v0, pi, r = m0, m1, v0, v1, 1 - pi, ~r
            swaps += it >= burn
        trace[it] = pi, m1, m0, v1, v0
        if it >= burn:
            total += r
    kept = trace[burn:]
    half = len(kept) // 2
    sd = kept.std(0) + 1e-12
    names = ("pi", "m1", "m0", "v1", "v0")
    diag = {**dict(zip(names, kept.mean(0).tolist())), "swaps": int(swaps),
            "half_gap_sd": dict(zip(names, (np.abs(kept[:half].mean(0) - kept[half:].mean(0)) / sd).tolist()))}
    return total / (n_iter - burn), diag


# ------------------------------------------------------------------ edge scores -> directed weights
def undirected_view(ei, n):
    """Mask of the u < v copies, and for every directed edge the position of its undirected edge."""
    lo, hi = torch.minimum(ei[0], ei[1]), torch.maximum(ei[0], ei[1])
    key = lo * n + hi
    mask = ei[0] < ei[1]
    sorted_keys, order = key[mask].sort()
    pos = torch.searchsorted(sorted_keys, key)
    if not torch.equal(sorted_keys[pos], key):
        raise ValueError("edge list is not symmetric")
    return mask, order[pos]


def structure_score(ei, n):
    return fu.sparse_jaccard(ei, n)


def text_score(x, ei):
    return F.cosine_similarity(x[ei[0]], x[ei[1]], dim=-1)


def posterior_weight(score, ei, n, seed):
    mask, back = undirected_view(ei, n)
    p, diag = gibbs(score[mask].numpy(), seed)
    return torch.from_numpy(p).float()[back], diag


def edge_weights(x, ei, injected, base):
    """Fixed weights per arm. `injected` is used by the oracle arm only."""
    n = x.size(0)
    sj, cos = structure_score(ei, n), text_score(x, ei)
    w_sj, d_sj = posterior_weight(sj, ei, n, base + 970)
    w_cos, d_cos = posterior_weight(cos, ei, n, base + 971)
    weights = {"SAGE": torch.ones(ei.size(1)), "SAGE-Bsj": w_sj, "SAGE-sj": sj.float(), "SAGE-Bcos": w_cos,
               "SAGE-cos": cos.clamp_min(0), "SAGE-BcosN": w_cos, "SAGE-orc": (~injected).float()}
    return weights, {"SAGE-Bsj": d_sj, "SAGE-Bcos": d_cos}


class FixedWeightSAGE(arm_models.SAGE):
    """SAGE with one fixed weight per edge of the graph it is trained and tested on."""

    def __init__(self, in_dim, hid, out_dim, weight, ei, n, normalise):
        super().__init__(in_dim, hid, out_dim)
        deg = scatter(torch.ones_like(weight), ei[1], dim=0, dim_size=n, reduce="sum")
        total = scatter(weight, ei[1], dim=0, dim_size=n, reduce="sum")
        self.register_buffer("weight", weight)
        self.register_buffer("mass", None if normalise else total / deg.clamp_min(1))

    def _coeff_mass(self, x, edge_index, edge_weight):
        return self.weight, self.mass


# ------------------------------------------------------------------ one job: a dataset and graph index, all levels
def run_level(li, graph, x, ei, y, trm, vam, tem):
    split = graph % 3
    level = fu.level_counts(ei)[li]
    base = 100_000 * (li + 1) + 1000 * graph + split  # same seeds and fake edges as followup.run_r
    tr, va, te = trm[split], vam[split], tem[split]
    n, n_cls = x.size(0), int(y.max()) + 1
    noisy, injected = vw.inject(ei, n, level, 50_000 + 1000 * graph + level)
    t0 = time.time()
    weights, diag = edge_weights(x, noisy, injected, base)
    gibbs_seconds = round(time.time() - t0, 1)
    rows = []
    for arm in WEIGHT_ARMS:
        w = weights[arm]
        model, val = vw.fit_plain(lambda: FixedWeightSAGE(x.size(1), vw.BASE_HID, n_cls, w, noisy, n, arm == "SAGE-BcosN"),
                                  x, noisy, y, tr, va, base + 700)
        with torch.no_grad():
            acc = fx.acc(model(x, noisy), y, te)
        rows.append({"arm": arm, "val": val, "acc": acc, "w_real": w[~injected].mean().item(),
                     "w_fake": w[injected].mean().item() if level else None,
                     "auc": vw.auc(w[~injected], w[injected])})
    mlp = s2.fit_mlp(x, y, tr, va, base)
    with torch.no_grad():
        rows.append({"arm": "MLP", "acc": fx.acc(mlp(x), y, te)})
    log.info(json.dumps({"level": level, "gibbs_seconds": gibbs_seconds, **{r["arm"]: round(r["acc"], 4) for r in rows}}))
    return {"level_idx": li, "level": level, "split": split, "rows": rows, "gibbs": diag,
            "true_real_share": (~injected).float().mean().item()}


def run_job(ds, graph, threads):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    levels = [run_level(li, graph, x, ei, y, trm, vam, tem) for li in range(N_LEVELS)]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{ds}_g{graph}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"own_hash": own_hash(), "dataset": ds, "graph": graph, "threads": threads, "levels": levels}, f, indent=1)
    os.replace(path + ".tmp", path)
    log.info(json.dumps({"done": f"{ds}_g{graph}"}))


# ------------------------------------------------------------------ analysis
def load_all():
    data = {}
    for ds in DATASETS:
        jobs = []
        for g in range(vw.GRAPHS):
            with open(os.path.join(OUT, f"{ds}_g{g}.json")) as f:
                d = json.load(f)
            assert d["own_hash"] == own_hash(), f"{ds} g{g}: other script version"
            assert [lv["level_idx"] for lv in d["levels"]] == list(range(N_LEVELS))
            assert all([r["arm"] for r in lv["rows"]] == list(ARMS) for lv in d["levels"])
            jobs.append(d["levels"])
        data[ds] = jobs
    return data


def column(jobs, li, arm, key="acc"):
    k = ARMS.index(arm)
    return np.array([np.nan if j[li]["rows"][k].get(key) is None else j[li]["rows"][k][key] for j in jobs], dtype=float)


def verdict(r, p_holm, guard_ok):
    if r["mean"] >= 2 and p_holm < ALPHA and guard_ok:
        return "SUPPORTED"
    return "AGAINST" if r["hi"] < 1 else "INCONCLUSIVE"


def guardrail(g):
    return g["mean"] >= -1 and g["lo"] > -2


def analyze():
    data = load_all()
    diff = lambda ds, a, b, li: an.paired(column(data[ds], li, a) - column(data[ds], li, b))
    tests = {(t, ds): diff(ds, a, b, TOP) for t, a, b in TESTS for ds in DATASETS}
    guards = {(t, ds): diff(ds, a, b, 0) for t, a, b in TESTS for ds in DATASETS}
    ph = an.holm({k: v["p"] for k, v in tests.items()})
    names = {t: f"{a} - {b}" for t, a, b in TESTS}
    print("## Family B (Amendment 11): 12 tests, one Holm adjustment; test accuracy at the top noise level (points)")
    print("support = mean >= +2, Holm p < .05, guardrail met; against = upper CI < +1; guardrail = same difference with"
          " no fake edges: mean >= -1 and lower CI > -2")
    for (t, ds), r in tests.items():
        g = guards[(t, ds)]
        print(f"{t} {ds:9s} {names[t]:21s} {an.fmt(r)} holm={ph[(t, ds)]:.4f} -> {verdict(r, ph[(t, ds)], guardrail(g))}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if guardrail(g) else 'NOT MET'}]")
    print("\n## Descriptive: mean test accuracy (%) by level")
    for ds in DATASETS:
        for li in range(N_LEVELS):
            accs = "  ".join(f"{arm[5:] or 'SAGE' if arm != 'MLP' else 'MLP'} {100 * column(data[ds], li, arm).mean():.2f}" for arm in ARMS)
            print(f"{ds:9s} +{data[ds][0][li]['level']:<6d} {accs}")
    print("\n## Descriptive: difference by level (points, unadjusted)")
    for t, a, b in TESTS:
        for ds in DATASETS:
            for li in range(N_LEVELS):
                print(f"{names[t]:21s} {ds:9s} L{li} {an.fmt(diff(ds, a, b, li))}")
    print("\n## Descriptive: edge weights (real / fake), ranking AUC, sampler")
    for ds in DATASETS:
        for li in range(N_LEVELS):
            for arm in ("SAGE-Bsj", "SAGE-Bcos"):
                d = [j[li]["gibbs"][arm] for j in data[ds]]
                print(f"{ds:9s} L{li} {arm:9s} w {column(data[ds], li, arm, 'w_real').mean():.2f} / "
                      f"{column(data[ds], li, arm, 'w_fake').mean():.2f}  AUC {column(data[ds], li, arm, 'auc').mean():.3f}"
                      f"  pi {np.mean([v['pi'] for v in d]):.2f} (true {data[ds][0][li]['true_real_share']:.2f})"
                      f"  m1 {np.mean([v['m1'] for v in d]):.3f} m0 {np.mean([v['m0'] for v in d]):.3f}"
                      f"  swaps {sum(v['swaps'] for v in d)}"
                      f"  worst half-gap {max(max(v['half_gap_sd'].values()) for v in d):.2f} sd")


# ------------------------------------------------------------------ selfcheck
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    assert ok, name


def check_sampler():
    rng = np.random.default_rng(0)
    real = rng.random(6000) < 0.6
    s = np.where(real, rng.normal(0.5, 0.1, 6000), rng.normal(0.1, 0.05, 6000))
    p, d = gibbs(s, 1)
    check("sampler recovers a known mixture", abs(d["m1"] - 0.5) < 0.02 and abs(d["m0"] - 0.1) < 0.02
          and abs(d["v1"] ** 0.5 - 0.1) < 0.01 and abs(d["v0"] ** 0.5 - 0.05) < 0.01,
          f"m1 {d['m1']:.3f} m0 {d['m0']:.3f} pi {d['pi']:.3f}")
    expected_pi = (PI_A + real.sum()) / (PI_A + PI_B + len(s))
    check("posterior share matches its conjugate value", abs(d["pi"] - expected_pi) < 0.02, f"{d['pi']:.3f} vs {expected_pi:.3f}")
    check("flags separate real from fake", p[real].mean() > 0.95 and p[~real].mean() < 0.05)
    check("same seed gives the same weights", np.array_equal(p, gibbs(s, 1)[0]))
    p2, d2 = gibbs(s, 2)
    check("a second chain agrees", np.abs(p - p2).mean() < 0.01 and abs(d["m1"] - d2["m1"]) < 0.005)


def selfcheck():
    check_sampler()
    x, ei, y, trm, vam, tem = fu.load_data("cora")
    n = x.size(0)
    noisy, injected = vw.inject(ei, n, 2000, 7)
    mask, back = undirected_view(noisy, n)
    und = noisy[:, mask][:, back]
    check("each directed edge maps to its undirected edge", torch.equal(und[0], noisy.min(0).values)
          and torch.equal(und[1], noisy.max(0).values))
    w, _ = edge_weights(x, noisy, injected, 5)
    check("weights are finite and in [0, 1]", all(torch.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6 for v in w.values()))
    w_x, _ = edge_weights(torch.randn_like(x), noisy, injected, 5)
    check("structure arms ignore text", torch.equal(w["SAGE-Bsj"], w_x["SAGE-Bsj"]) and torch.equal(w["SAGE-sj"], w_x["SAGE-sj"]))
    check("text arms do use text", not torch.equal(w["SAGE-Bcos"], w_x["SAGE-Bcos"]))
    w_i, _ = edge_weights(x, noisy, torch.zeros_like(injected), 5)
    check("only the oracle sees which edges are fake", all(torch.equal(w[a], w_i[a]) for a in WEIGHT_ARMS if a != "SAGE-orc")
          and not torch.equal(w["SAGE-orc"], w_i["SAGE-orc"]))
    torch.manual_seed(0)
    plain = arm_models.SAGE(x.size(1), 8, 3).eval()
    ones = FixedWeightSAGE(x.size(1), 8, 3, w["SAGE"], noisy, n, False).eval()
    ones.load_state_dict({**plain.state_dict(), "weight": ones.weight, "mass": ones.mass})
    check("weight 1 everywhere is plain SAGE", torch.allclose(plain(x, noisy), ones(x, noisy), atol=1e-5))
    m = FixedWeightSAGE(x.size(1), 8, 3, w["SAGE-Bcos"], noisy, n, False).eval()
    v = int(noisy[1, 0])
    into = noisy[1] == v
    by_hand = m.l1.lin_self(x[v]) + m.l1.lin_nb((w["SAGE-Bcos"][into, None] * x[noisy[0, into]]).sum(0) / into.sum())
    check("layer equals W_self x + W_nb sum(w x_j) / degree", torch.allclose(m.l1(x, noisy, *m._coeff_mass(x, noisy, None))[v], by_hand, atol=1e-5))
    mn = FixedWeightSAGE(x.size(1), 8, 3, w["SAGE-BcosN"], noisy, n, True).eval()
    wn = w["SAGE-BcosN"][into]
    by_hand_n = mn.l1.lin_self(x[v]) + mn.l1.lin_nb(((wn / wn.sum())[:, None] * x[noisy[0, into]]).sum(0))
    check("normalised arm divides by the node's own weight total", torch.allclose(
        mn.l1(x, noisy, *mn._coeff_mass(x, noisy, None))[v], by_hand_n, atol=1e-5))
    sup = {"mean": 3.0, "hi": 5.0}
    check("verdict rules", verdict(sup, .01, True) == "SUPPORTED" and verdict(sup, .01, False) == "INCONCLUSIVE"
          and verdict(sup, .2, True) == "INCONCLUSIVE" and verdict({"mean": 0.1, "hi": 0.9}, .5, True) == "AGAINST")
    print("SELFCHECK PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--graph", type=int)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        return selfcheck()
    if args.analyze:
        return analyze()
    if args.dataset is None or args.graph is None or not 0 <= args.graph < vw.GRAPHS:
        raise SystemExit(f"give --selfcheck, --analyze, or --dataset and --graph in [0, {vw.GRAPHS})")
    run_job(args.dataset, args.graph, args.threads)


if __name__ == "__main__":
    main()
