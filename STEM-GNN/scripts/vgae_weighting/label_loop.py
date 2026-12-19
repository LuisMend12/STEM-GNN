"""Amendment 17 (family L): the Bayesian edge weight with a predicted-label loop, on the Metattack graphs of Amendment 16.

The loop. Round 0 weight = cosB (Amendment 13). Each round: train weighted SAGE with the current weights; predict class
probabilities q for every node (training nodes keep their known one-hot labels); agreement(u, v) = q_u . q_v, the
probability both ends share a class; refit P(real | cosine, agreement bin) with the mixture of Amendment 15 (fake side
from random node pairs, scored with the same q); the posterior is the next weight. cosL = the model trained after 3
rounds; cosL1 = after 1 round. Floor, power and normalisation are cosB's tuned settings (learner choice).
Reported, not tested: agree (agreement only, no cosine, one round) and ceiling (agreement from TRUE labels of every node,
test nodes included: a ceiling, never a defence). Test labels are otherwise read only for scoring.
Both new arms read node text (cosine; predictions from text features): a labelled text reference (Amendment 17).

Each job rebuilds one Amendment 16 victim (same graph, scores, seed) and stops unless its first model reproduces the
saved cosB accuracy exactly; cos and cosB results are then read from the saved victim files.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/label_loop.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/label_loop.py --job 0       # 0..179 = Cora and Citeseer victims x budgets
  python STEM-GNN/scripts/vgae_weighting/label_loop.py --analyze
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ms = _load("metattack_sage", "metattack_sage.py")
tw, be, ps, jc, an, fx = ms.tw, ms.be, ms.ps, ms.jc, ms.an, ms.fx

OUT = os.path.join(ms.fu.OUT, "label_loop")
META = ("cora", "citeseer")  # Pubmed has no Metattack graphs (gate plan "none")
JOBS = [i for i, (ai, _) in enumerate(ms.VICTIM) if ms.ATTACKS[ai][0] in META]
ROUNDS = 3
POST_SEED = 48_000_000
NEW_ARMS = ("cosL1", "cosL", "agree", "ceiling")
SAVED_ARMS = ("plain", "cos", "cosB", "oracle")
TESTS = (("L1", "cosL", "cos"), ("L2", "cosL", "cosB"))


def own_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ms.own_hash().encode()).hexdigest()[:16]


# ------------------------------------------------------------------ the loop
def label_probs(model, x, graph, y, tr):
    """Predicted class probabilities; known training labels replace the prediction on training nodes."""
    with torch.no_grad():
        q = torch.softmax(model(x, graph), -1)
    q[tr] = F.one_hot(y[tr], q.size(1)).float()
    return q


def agreement(q, u, v):
    return (q[u] * q[v]).sum(1).double().numpy()


def posterior(q, edges, pairs, cos_pair, seed):
    """Mean P(real) per undirected edge and the real share. cos_pair = (edge cosines, pair cosines) or None."""
    bins, null_bins = jc.bin_scores(agreement(q, *edges), agreement(q, *pairs))
    if cos_pair is None:
        return jc.mixture_posterior(bins, null_bins, seed)
    return jc.mixture_posterior(bins, null_bins, seed, *cos_pair)


def job_setup(vi):
    ai, budget = ms.VICTIM[vi]
    ds, split, a = ms.ATTACKS[ai]
    x, ei, y, trm, vam, tem = ms.fu.load_data(ds)
    n = x.size(0)
    flips = ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"] if budget else []
    graph = ms.apply_flips(ei, n, flips[: ms.n_flips(ei, budget)])
    cell = ms.make_cell(x, graph, y, trm, vam, tem, split, ms.seed_of("victim", ds, split, a))
    tag = 100 * ai + int(round(100 * budget))
    scores, _ = ms.edge_scores(x, graph, n, 43_000_000 + tag, 44_000_000 + tag)
    mask, back = be.undirected_view(graph, n)
    u, v = ps.random_pairs(ps.adjacency(graph, n), tw.N_PAIRS, 43_000_000 + tag)
    pairs = (torch.from_numpy(u), torch.from_numpy(v))
    cos_pair = (be.text_score(x, graph)[mask].numpy(), be.text_score(x, torch.stack(pairs)).numpy())
    original = torch.isin(graph[0] * n + graph[1], ei[0] * n + ei[1])[mask].numpy()
    name = f"victim_{ds}_s{split}_a{a}_b{int(round(100 * budget))}.json"
    return dict(ds=ds, split=split, a=a, budget=budget, x=x, y=y, graph=graph, cell=cell, tag=tag, scores=scores,
                back=back, edges=(graph[0][mask], graph[1][mask]), pairs=pairs, cos_pair=cos_pair, original=original,
                cfg=ms.best_settings(ds, split)["cosB"], saved=ms.read(name), name=name)


def run_loop(j):
    """All new arms for one victim; returns the result blob (not saved)."""
    S = job_setup(JOBS[j])
    x, y, graph, cell, cfg, back = S["x"], S["y"], S["graph"], S["cell"], S["cfg"], S["back"]
    fit = lambda p_dir: tw.train(cell, tw.edge_weight(p_dir, cfg["floor"], cfg["power"]), cfg, cfg["norm"] == "node")
    acc = lambda m: fx.acc(m(x, graph), y, cell["te"])
    seed = lambda k: POST_SEED + 10 * S["tag"] + k
    auc = lambda p: float(ps.auc(p[S["original"]], p[~S["original"]])) if (~S["original"]).any() else None
    model, val = fit(S["scores"]["cosB"])
    first = acc(model)
    if abs(first - S["saved"]["rows"]["cosB"]["acc"]) > 1e-9:
        raise SystemExit(f"{S['name']}: rebuilt cosB accuracy {first} != saved {S['saved']['rows']['cosB']['acc']}")
    rows, trace = {}, []
    q = label_probs(model, x, graph, y, cell["tr"])
    p_ag, _ = posterior(q, S["edges"], S["pairs"], None, seed(8))
    m_ag, v_ag = fit(torch.from_numpy(p_ag).float()[back])
    rows["agree"] = {"val": v_ag, "acc": acc(m_ag)}
    prev = q.argmax(1)
    for t in range(1, ROUNDS + 1):
        p, share = posterior(q, S["edges"], S["pairs"], S["cos_pair"], seed(t))
        model, val = fit(torch.from_numpy(p).float()[back])
        q = label_probs(model, x, graph, y, cell["tr"])
        pred = q.argmax(1)
        trace.append({"round": t, "share": share, "auc": auc(p), "acc": acc(model),
                      "label_acc_test": float((pred == y)[cell["te"]].float().mean()),
                      "labels_changed": float((pred != prev).float().mean())})
        prev = pred
        if t == 1:
            rows["cosL1"] = {"val": val, "acc": trace[-1]["acc"]}
    rows["cosL"] = {"val": val, "acc": trace[-1]["acc"]}
    q_true = F.one_hot(y, int(y.max()) + 1).float()
    p_c, _ = posterior(q_true, S["edges"], S["pairs"], S["cos_pair"], seed(9))
    m_c, v_c = fit(torch.from_numpy(p_c).float()[back])
    rows["ceiling"] = {"val": v_c, "acc": acc(m_c)}
    return S["name"], {"budget": S["budget"], "rows": rows, "trace": trace, "first_cosB_acc": first}


def run_job(j):
    t0 = time.time()
    name, blob = run_loop(j)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "loop_" + name)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": round(time.time() - t0, 1), **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ analysis
def read(name):
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


def analyze():
    cells = lambda ds, b: [(d, s, a) for d, s, a in ms.ATTACKS if d == ds]
    vname = lambda d, s, a, b: f"victim_{d}_s{s}_a{a}_b{int(round(100 * b))}.json"
    saved = lambda ds, b: [ms.read(vname(*c, b)) for c in cells(ds, b)]
    new = lambda ds, b: [read("loop_" + vname(*c, b)) for c in cells(ds, b)]

    def acc(ds, b, arm):
        src = saved(ds, b) if arm in SAVED_ARMS else new(ds, b)
        return np.array([c["rows"][arm]["acc"] for c in src], dtype=float)

    tests = {(t, ds): an.paired(acc(ds, ms.PRIMARY, a) - acc(ds, ms.PRIMARY, b)) for t, a, b in TESTS for ds in META}
    guards = {(t, ds): an.paired(acc(ds, 0.0, a) - acc(ds, 0.0, b)) for t, a, b in TESTS for ds in META}
    ph = an.holm({k: r["p"] for k, r in tests.items()})
    v = {k: tw.verdict(r, ph[k], be.guardrail(guards[k])) for k, r in tests.items()}
    names = {t: (a, b) for t, a, b in TESTS}
    print(f"## Family L (Amendment 17): {len(tests)} tests, one Holm adjustment (points). Metattack at {ms.PRIMARY:.0%}, test accuracy. hash {own_hash()}")
    for (t, ds), r in tests.items():
        g = guards[t, ds]
        print(f"{t} {ds:9s} {' - '.join(names[t]):12s} {an.fmt(r)} holm={ph[t, ds]:.4f} -> {v[t, ds]}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: {'MET' if be.guardrail(g) else 'NOT MET'}]")
    useful = lambda t: sum(v[t, ds] in ("SUPPORTED", "SMALL ADVANTAGE") and tests[t, ds]["mean"] >= 1 for ds in META)
    print("\n## Pre-registered readings")
    print("Loop beats raw cosine (L1):", "YES" if useful("L1") == len(META) else "NOT ESTABLISHED")
    print("Loop improves the Bayesian weight (L2):", "YES" if useful("L2") == len(META) else "NOT ESTABLISHED")
    print("\n## Descriptive: L differences by split (mean points; tests are conditional on the 3 splits)")
    for t, a, b in TESTS:
        for ds in META:
            keys = np.array([s for _, s, _ in cells(ds, ms.PRIMARY)])
            diff = acc(ds, ms.PRIMARY, a) - acc(ds, ms.PRIMARY, b)
            print(f"{t} {ds:9s} " + "  ".join(f"s{s} {100 * diff[keys == s].mean():+.2f}" for s in ms.SPLITS))
    print("\n## Descriptive: mean test accuracy (%) by budget (ceiling uses true test labels: never a defence)")
    arms = ("plain", "cos", "cosB", "cosL1", "cosL", "agree", "ceiling", "oracle")
    for ds in META:
        for b in (0.0,) + ms.BUDGETS:
            print(f"{ds:9s} {b:4.0%} " + "  ".join(f"{arm} {100 * acc(ds, b, arm).mean():.2f}" for arm in arms))
    print("\n## Descriptive: other differences at 20% (points, unadjusted)")
    for a, b in (("cosL1", "cos"), ("cosL", "cosL1"), ("agree", "cos"), ("ceiling", "cos")):
        for ds in META:
            print(f"{a + ' - ' + b:15s} {ds:9s} {an.fmt(an.paired(acc(ds, ms.PRIMARY, a) - acc(ds, ms.PRIMARY, b)))}")
    print("\n## Descriptive: the loop by round (mean over graphs): real share, AUC original vs inserted, accuracy, test-label accuracy of the predictions, labels changed")
    for ds in META:
        for b in (0.0, ms.PRIMARY):
            tr = [c["trace"] for c in new(ds, b)]
            for k in range(ROUNDS):
                m = lambda key: np.mean([t[k][key] for t in tr if t[k][key] is not None]) if any(t[k][key] is not None for t in tr) else float("nan")
                print(f"{ds:9s} {b:4.0%} round {k + 1}: share {m('share'):.3f} auc {m('auc'):.3f} acc {100 * m('acc'):.2f} "
                      f"label acc {100 * m('label_acc_test'):.2f} changed {100 * m('labels_changed'):.2f}%")


# ------------------------------------------------------------------ checks
def selfcheck():
    q = F.one_hot(torch.tensor([0, 1, 0, 2]), 3).float()
    a = agreement(q, torch.tensor([0, 0, 1]), torch.tensor([2, 1, 3]))
    assert np.array_equal(a, [1.0, 0.0, 0.0]), a
    j = next(k for k, vi in enumerate(JOBS) if ms.VICTIM[vi][1] == ms.PRIMARY)
    t0 = time.time()
    name, blob = run_loop(j)  # stops unless the first model reproduces the saved cosB accuracy
    for arm in NEW_ARMS:
        assert 0 <= blob["rows"][arm]["acc"] <= 1, arm
    assert len(blob["trace"]) == ROUNDS and all(0 < t["share"] <= 1 for t in blob["trace"])
    print("SELFCHECK PASSED", own_hash(), name, f"{time.time() - t0:.0f}s",
          json.dumps({k: round(r["acc"], 4) for k, r in blob["rows"].items()}), json.dumps(blob["trace"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--job", type=int)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.analyze:
        analyze()
    elif args.job is not None:
        run_job(args.job)


if __name__ == "__main__":
    main()
