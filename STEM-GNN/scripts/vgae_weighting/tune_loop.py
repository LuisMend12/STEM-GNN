"""Amendment 18 (family M): Optuna and Hyperopt tuning of the Bayesian label-loop weight and of raw cosine, on
held-out Metattack graphs.

Tuning. Per (library, dataset, split, arm): the Amendment 16 Metattack graph of attack seed 0 at 20%; objective =
validation accuracy averaged over 2 training seeds; N_TRIALS trials of TPE (Optuna TPESampler or Hyperopt tpe).
  cosT : raw cosine weight; tunes floor, power, normalisation (SAGE settings: Amendment 13's for cos).
  loopT: Bayesian label loop (Amendment 17); also tunes the real-share prior (mean, strength), the fake-density
         bandwidth factor, the number of agreement bins and the number of rounds (SAGE settings: Amendment 13's for cosB).
Evaluation. Attack seeds 1..4 (never seen in tuning) at 20% and their clean graphs (budget 0), with the training seed
of the Amendment 16 victims, so results pair with the saved plain/cos/cosB runs and Amendment 17's loop.
Both arms read node text: a labelled text reference (Amendment 18). Test labels are read only for scoring.
Hyperopt is loaded from a separate folder appended to sys.path, only when a Hyperopt study runs.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/tune_loop.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/tune_loop.py --study 0     # 0..23 = library x dataset x split x arm
  python STEM-GNN/scripts/vgae_weighting/tune_loop.py --eval 0      # 0..47 = dataset x split x test seed x budget
  python STEM-GNN/scripts/vgae_weighting/tune_loop.py --analyze
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ll = _load("label_loop", "label_loop.py")
ms = ll.ms
tw, be, ps, jc, an, fx = ms.tw, ms.be, ms.ps, ms.jc, ms.an, ms.fx

OUT = os.path.join(ms.fu.OUT, "tune_loop")
META = ll.META
LIBS = ("optuna", "hyperopt")
ARMS = ("cosT", "loopT")
BASE_ARM = {"cosT": "cos", "loopT": "cosB"}  # whose Amendment 13 SAGE settings each arm keeps
N_TRIALS = 60
TUNE_A = 0
STUDIES = list(itertools.product(LIBS, META, ms.SPLITS, ARMS))
EVALS = [(ds, s, a, b) for ds in META for s in ms.SPLITS for a in range(1, ms.N_SEEDS[ds]) for b in (0.0, ms.PRIMARY)]
TESTS = (("M1", "optuna"), ("M2", "hyperopt"))
# search space (shared by both libraries)
FLOOR, POWER, NORMS = (0.0, 1.0), (0.25, 4.0), ("degree", "node")
SHARE_MEAN, SHARE_STRENGTH, BANDWIDTH = (0.5, 0.99), (2.0, 2000.0), (0.5, 2.0)
BINS, ROUNDS = (4, 7, 10), (1, 2, 3)
HYPEROPT_DIR = os.path.expanduser("~/stem-llm/hyperopt_layer")  # Hyperopt 0.2.7 + future, cloudpickle, py4j, separate folder
DEFAULT = {"m": 0.5, "k": 2.0, "bw": 1.0, "n_pos": 7}  # = Beta(1, 1), default KDE, 7 bins: Amendments 13-17


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ll.own_hash().encode()).hexdigest()[:16]


# ------------------------------------------------------------------ the Bayesian model with tunable priors
def fake_density(rng, null, s, bw):
    kde = gaussian_kde(rng.choice(null, 10_000))
    if bw != 1.0:
        kde.set_bandwidth(kde.factor * bw)
    grid = np.linspace(-1, 1, 2001)
    return np.interp(s, grid, kde(grid)) + 1e-12


def share_prior(m, k):
    return m * k, (1 - m) * k


def anchored(scores, null_scores, seed, m, k, bw):
    """tune_weights.anchored_posterior with a Beta(m k, (1 - m) k) share prior and a bandwidth factor."""
    s = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    f0 = fake_density(rng, null_scores, s, bw)
    a, b = share_prior(m, k)
    pi, m1, v1 = 0.5, np.quantile(s, 0.75), s.var() + 1e-6
    total, shares = np.zeros(len(s)), []
    for it in range(tw.B_ITER):
        real = pi * np.exp(be.log_normal(s, m1, v1))
        p = real / (real + (1 - pi) * f0)
        r = rng.random(len(s)) < p
        pi = np.clip(rng.beta(a + r.sum(), b + (~r).sum()), 1e-9, 1 - 1e-9)
        if r.any():
            m1 = be.draw_mean(rng, s[r], v1)
            v1 = be.draw_var(rng, s[r], m1)
        if it >= tw.B_BURN:
            total += p
            shares.append(pi)
    return tw.rising(total / (tw.B_ITER - tw.B_BURN), np.argsort(s, kind="stable")), float(np.mean(shares))


def bin_scores(x, null_x, n_pos):
    cuts = np.quantile(x[x > 0], np.linspace(0, 1, n_pos + 1)[1:-1])
    place = lambda v: np.where(v > 0, 1 + np.searchsorted(cuts, v, side="right"), 0)
    return place(x), place(null_x)


def mixture(bins, null_bins, n_bins, seed, scores, null_scores, m, k, bw):
    """joint_check.mixture_posterior (with cosines) with n_bins bins, the share prior and the bandwidth factor."""
    rng = np.random.default_rng(seed)
    fake = (np.bincount(null_bins, minlength=n_bins) + 1) / (len(null_bins) + n_bins)
    s = np.asarray(scores, dtype=np.float64)
    f0 = fake[bins] * fake_density(rng, null_scores, s, bw)
    m1, v1 = np.quantile(s, 0.75), s.var() + 1e-6
    a, b = share_prior(m, k)
    pi, real_bins = 0.5, (np.bincount(bins, minlength=n_bins) + 1) / (len(bins) + n_bins)
    total, shares = np.zeros(len(bins)), []
    for it in range(tw.B_ITER):
        f1 = real_bins[bins] * np.exp(be.log_normal(s, m1, v1))
        p = pi * f1 / (pi * f1 + (1 - pi) * f0)
        r = rng.random(len(bins)) < p
        pi = np.clip(rng.beta(a + r.sum(), b + (~r).sum()), 1e-9, 1 - 1e-9)
        real_bins = rng.dirichlet(1 + np.bincount(bins[r], minlength=n_bins))
        if r.any():
            m1 = be.draw_mean(rng, s[r], v1)
            v1 = be.draw_var(rng, s[r], m1)
        if it >= tw.B_BURN:
            total += p
            shares.append(pi)
    return total / (tw.B_ITER - tw.B_BURN), float(np.mean(shares))


# ------------------------------------------------------------------ graphs and arms
def graph_setup(ds, split, a, budget):
    """The Amendment 16 victim graph and everything the arms need (as label_loop.job_setup)."""
    vi = ms.VICTIM.index((ms.ATTACKS.index((ds, split, a)), budget))
    return ll.job_setup(vi)


def with_seed(G, seed):
    return {**G, "cell": {**G["cell"], "seed": seed}}


def sage_cfg(ds, split, arm, params):
    base = ms.best_settings(ds, split)[BASE_ARM[arm]]
    return {k: base[k] for k in ("hidden", "lr", "wd", "dropout")} | {"floor": params["floor"], "power": params["power"], "norm": params["norm"]}


def run_arm(G, arm, params, cfg, post_seed):
    """Train the arm on graph G; returns (model, validation accuracy)."""
    fit = lambda w: tw.train(G["cell"], tw.edge_weight(w, cfg["floor"], cfg["power"]), cfg, cfg["norm"] == "node")
    if arm == "cosT":
        return fit(ms.cos_score(G["x"], G["graph"]))
    x, y, graph, back, cell = G["x"], G["y"], G["graph"], G["back"], G["cell"]
    m, k, bw, n_pos = params["m"], params["k"], params["bw"], params["n_pos"]
    p, _ = anchored(*G["cos_pair"], post_seed, m, k, bw)
    model, val = fit(torch.from_numpy(p).float()[back])
    for t in range(1, params["rounds"] + 1):
        q = ll.label_probs(model, x, graph, y, cell["tr"])
        bins, null_bins = bin_scores(ll.agreement(q, *G["edges"]), ll.agreement(q, *G["pairs"]), n_pos)
        p, _ = mixture(bins, null_bins, n_pos + 1, post_seed + t, *G["cos_pair"], m, k, bw)
        model, val = fit(torch.from_numpy(p).float()[back])
    return model, val


# ------------------------------------------------------------------ tuning
def tune_seed(ds, split, k):
    return 51_000_000 + 1000 * ms.DATASETS.index(ds) + 10 * split + k


def objective_fn(ds, split, arm, graphs):
    def score(params):
        cfg = sage_cfg(ds, split, arm, params)
        vals = [run_arm(G, arm, params, cfg, 53_000_000 + 100 * i)[1] for i, G in enumerate(graphs)]
        return float(np.mean(vals))
    return score


def run_optuna(score, arm, n_trials, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {"floor": trial.suggest_float("floor", *FLOOR), "power": trial.suggest_float("power", *POWER, log=True),
                  "norm": trial.suggest_categorical("norm", NORMS)}
        if arm == "loopT":
            params |= {"m": trial.suggest_float("m", *SHARE_MEAN), "k": trial.suggest_float("k", *SHARE_STRENGTH, log=True),
                       "bw": trial.suggest_float("bw", *BANDWIDTH, log=True), "n_pos": trial.suggest_categorical("n_pos", BINS),
                       "rounds": trial.suggest_categorical("rounds", ROUNDS)}
        trial.set_user_attr("params", params)
        return score(params)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return [{"params": t.user_attrs["params"], "val": t.value} for t in study.trials]


def run_hyperopt(score, arm, n_trials, seed):
    if HYPEROPT_DIR not in sys.path:
        sys.path.append(HYPEROPT_DIR)  # appended: never shadows the standard library or the shared environment
    from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
    space = {"floor": hp.uniform("floor", *FLOOR), "power": hp.loguniform("power", math.log(POWER[0]), math.log(POWER[1])),
             "norm": hp.choice("norm", NORMS)}
    if arm == "loopT":
        space |= {"m": hp.uniform("m", *SHARE_MEAN), "k": hp.loguniform("k", math.log(SHARE_STRENGTH[0]), math.log(SHARE_STRENGTH[1])),
                  "bw": hp.loguniform("bw", math.log(BANDWIDTH[0]), math.log(BANDWIDTH[1])), "n_pos": hp.choice("n_pos", BINS),
                  "rounds": hp.choice("rounds", ROUNDS)}
    log = []

    def objective(params):
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        val = score(params)
        log.append({"params": params, "val": val})
        return {"loss": -val, "status": STATUS_OK}

    fmin(objective, space, algo=tpe.suggest, max_evals=n_trials, trials=Trials(), rstate=np.random.default_rng(seed),
         show_progressbar=False)
    return log


def best_of(trials):
    """Highest validation accuracy; the earliest trial wins ties (same rule for both libraries)."""
    return max(trials, key=lambda t: (t["val"], -trials.index(t)))


def run_study(index, n_trials=N_TRIALS):
    lib, ds, split, arm = STUDIES[index]
    t0 = time.time()
    G = graph_setup(ds, split, TUNE_A, ms.PRIMARY)
    graphs = [with_seed(G, tune_seed(ds, split, k)) for k in range(2)]
    seed = 54_000_000 + index
    runner = run_optuna if lib == "optuna" else run_hyperopt
    trials = runner(objective_fn(ds, split, arm, graphs), arm, n_trials, seed)
    blob = {"hash": own_hash(), "study": [lib, ds, split, arm], "trials": trials, "best": best_of(trials),
            "seconds": round(time.time() - t0, 1)}
    save(f"study_{lib}_{ds}_s{split}_{arm}.json", blob)
    return blob


# ------------------------------------------------------------------ evaluation on held-out graphs
def run_eval(index):
    ds, split, a, budget = EVALS[index]
    t0 = time.time()
    G = graph_setup(ds, split, a, budget)
    rows = {}
    for lib in LIBS:
        for arm in ARMS:
            params = read(f"study_{lib}_{ds}_s{split}_{arm}.json")["best"]["params"]
            model, val = run_arm(G, arm, params, sage_cfg(ds, split, arm, params), 52_000_000 + 10 * G["tag"])
            rows[f"{arm}_{lib}"] = {"val": val, "acc": fx.acc(model(G["x"], G["graph"]), G["y"], G["cell"]["te"])}
    save(f"eval_{ds}_s{split}_a{a}_b{int(round(100 * budget))}.json",
         {"hash": own_hash(), "rows": rows, "seconds": round(time.time() - t0, 1)})


def save(name, blob):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path + ".tmp", "w") as f:
        json.dump(blob, f)
    os.replace(path + ".tmp", path)
    print(f"done {name}", flush=True)


def read(name):
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


# ------------------------------------------------------------------ analysis
def analyze():
    graphs = lambda ds: [(s, a) for s in ms.SPLITS for a in range(1, ms.N_SEEDS[ds])]
    vname = lambda ds, s, a, b: f"victim_{ds}_s{s}_a{a}_b{int(round(100 * b))}.json"

    def acc(ds, b, arm):
        out = []
        for s, a in graphs(ds):
            if arm in ("plain", "cos", "cosB"):
                out.append(ms.read(vname(ds, s, a, b))["rows"][arm]["acc"])
            elif arm == "cosL":
                out.append(ll.read("loop_" + vname(ds, s, a, b))["rows"]["cosL"]["acc"])
            else:
                out.append(read(f"eval_{ds}_s{s}_a{a}_b{int(round(100 * b))}.json")["rows"][arm]["acc"])
        return np.array(out, dtype=float)

    tests = {(t, ds): an.paired(acc(ds, ms.PRIMARY, f"loopT_{lib}") - acc(ds, ms.PRIMARY, f"cosT_{lib}")) for t, lib in TESTS for ds in META}
    guards = {(t, ds): an.paired(acc(ds, 0.0, f"loopT_{lib}") - acc(ds, 0.0, f"cosT_{lib}")) for t, lib in TESTS for ds in META}
    ph = an.holm({k: r["p"] for k, r in tests.items()})
    v = {k: tw.verdict(r, ph[k], be.guardrail(guards[k])) for k, r in tests.items()}
    print(f"## Family M (Amendment 18): {len(tests)} tests, one Holm adjustment (points). Tuned loop minus tuned cosine, "
          f"Metattack {ms.PRIMARY:.0%}, attack seeds 1-{max(ms.N_SEEDS[d] for d in META) - 1} (held out from tuning). hash {own_hash()}")
    for (t, ds), r in tests.items():
        g = guards[t, ds]
        print(f"{t} {ds:9s} {dict(TESTS)[t]:8s} {an.fmt(r)} holm={ph[t, ds]:.4f} -> {v[t, ds]}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    print("\n## Pre-registered readings")
    for t, lib in TESTS:
        n = sum(v[t, ds] in ("SUPPORTED", "SMALL ADVANTAGE") and tests[t, ds]["mean"] >= 1 for ds in META)
        print(f"Tuned loop beats tuned cosine ({lib}):", "YES" if n == len(META) else "NOT ESTABLISHED")
    print("\n## Descriptive: mean test accuracy (%) on the held-out graphs")
    arms = ("plain", "cos", "cosB", "cosL") + tuple(f"{arm}_{lib}" for lib in LIBS for arm in ARMS)
    for ds in META:
        for b in (0.0, ms.PRIMARY):
            print(f"{ds:9s} {b:4.0%} " + "  ".join(f"{arm} {100 * acc(ds, b, arm).mean():.2f}" for arm in arms))
    print("\n## Descriptive: other differences at 20% (points, unadjusted)")
    pairs = [(f"cosT_{lib}", "cos") for lib in LIBS] + [(f"loopT_{lib}", "cosL") for lib in LIBS] + \
            [(f"loopT_{lib}", "cos") for lib in LIBS] + [("loopT_optuna", "loopT_hyperopt"), ("cosT_optuna", "cosT_hyperopt")]
    for a, b in pairs:
        for ds in META:
            print(f"{a + ' - ' + b:30s} {ds:9s} {an.fmt(an.paired(acc(ds, ms.PRIMARY, a) - acc(ds, ms.PRIMARY, b)))}")
    print("\n## Descriptive: tuned settings (best validation accuracy on the tuning graph)")
    for lib, ds, split, arm in STUDIES:
        b = read(f"study_{lib}_{ds}_s{split}_{arm}.json")["best"]
        p = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in b["params"].items())
        print(f"{lib:8s} {ds:9s} s{split} {arm:5s} val {100 * b['val']:.2f}  {p}")


# ------------------------------------------------------------------ checks
def selfcheck():
    rng = np.random.default_rng(0)
    s, null = rng.uniform(-0.2, 0.9, 3000), rng.uniform(-0.5, 0.6, 20000)
    p_new, sh_new = anchored(s, null, 7, **{k: DEFAULT[k] for k in ("m", "k", "bw")})
    p_old, sh_old = tw.anchored_posterior(s, null, 7)
    assert np.array_equal(p_new, p_old) and sh_new == sh_old, "anchored differs from tune_weights at the defaults"
    x, nx = rng.uniform(0, 1, 3000), rng.uniform(0, 1, 20000)
    bins, null_bins = bin_scores(x, nx, DEFAULT["n_pos"])
    b_old, nb_old = jc.bin_scores(x, nx)
    assert np.array_equal(bins, b_old) and np.array_equal(null_bins, nb_old), "bins differ from joint_check"
    q_new, qs_new = mixture(bins, null_bins, DEFAULT["n_pos"] + 1, 9, s, null, DEFAULT["m"], DEFAULT["k"], DEFAULT["bw"])
    q_old, qs_old = jc.mixture_posterior(bins, null_bins, 9, s, null)
    assert np.array_equal(q_new, q_old) and qs_new == qs_old, "mixture differs from joint_check at the defaults"
    p_tight, _ = anchored(s, null, 7, 0.6, 2000.0, 1.0)
    assert not np.array_equal(p_tight, p_old), "the share prior has no effect"
    t0 = time.time()
    for lib in LIBS:
        for arm in ARMS:
            ds, split = "cora", 0
            G = graph_setup(ds, split, TUNE_A, ms.PRIMARY)
            graphs = [with_seed(G, tune_seed(ds, split, k)) for k in range(2)]
            runner = run_optuna if lib == "optuna" else run_hyperopt
            trials = runner(objective_fn(ds, split, arm, graphs), arm, 2, 1)
            assert len(trials) == 2 and all(0 < t["val"] <= 1 for t in trials), (lib, arm, trials)
            print(lib, arm, json.dumps(best_of(trials)), flush=True)
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--study", type=int)
    p.add_argument("--eval", type=int)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.analyze:
        analyze()
    elif args.study is not None:
        run_study(args.study)
    elif args.eval is not None:
        run_eval(args.eval)


if __name__ == "__main__":
    main()
