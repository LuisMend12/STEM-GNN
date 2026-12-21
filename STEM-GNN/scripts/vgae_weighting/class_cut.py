"""Diagnostic D10: class-agreement evidence from a text-only MLP (descriptive).

Evidence: a text-only MLP (stage2.fit_mlp) predicts class probabilities q; training nodes keep one-hot labels;
agreement s(u, v) = q_u . q_v. It never reads the graph, so structure poisoning cannot change it.
Arms (0/1 weights, node normalisation, cosB's settings, D3's seeds):
  agN_cut  s inside the per-node Bayesian model (node_prior.grouped_posterior), keep P(real) >= 0.5
  ag_cut   keep s >= 0.5 (no fitted share)
  plain, oNode, cosN_cut (D7), match_agN, match_ag (same count cut by lowest cosine)
Attacks: D7's ordinary Metattack graphs at 0-25% (180 CPU jobs); a cut-aware Metattack against each new arm at 20%
(60 GPU jobs, D8's restriction); every arm on both cut-aware graphs (30 CPU jobs).
Text references; labels are read only by the MLP (training labels, validation for early stopping) and, after the
weights are fixed, for descriptive cross-class shares.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/class_cut.py --selfcheck        # GPU node
  python STEM-GNN/scripts/vgae_weighting/class_cut.py --ordinary 0       # CPU: 0..179
  python STEM-GNN/scripts/vgae_weighting/class_cut.py --attack 0         # GPU: 0..59
  python STEM-GNN/scripts/vgae_weighting/class_cut.py --victim 0         # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/class_cut.py --analyze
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


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ca = _load("cut_attack", "cut_attack.py")
cs, cc, mf, oc, npr, ms, tw, be, an, fx, ps = ca.cs, ca.cc, ca.mf, ca.oc, ca.npr, ca.ms, ca.tw, ca.be, ca.an, ca.fx, ca.ps
s2 = ms.fu.s2

OUT = os.path.join(ms.fu.OUT, "class_cut")
GRAPHS = list(npr.ATTACKS)  # 15 Cora + 15 Citeseer
BUDGETS = oc.BUDGETS  # 0, 5, 10, 15, 20, 25%
ORDINARY = [(ai, b) for ai in GRAPHS for b in BUDGETS]
NEW = ("agN", "ag")  # arm A (Bayesian on agreement), arm B (direct cut)
ATTACKS = [(ai, arm) for ai in GRAPHS for arm in NEW]
BUDGET = ms.PRIMARY
REFIT = ca.REFIT
CUT = 0.5
ARMS = ("plain", "oNode", "cosN_cut", "agN_cut", "ag_cut", "match_agN", "match_ag")
CUT_ARMS = ("cosN_cut", "agN_cut", "ag_cut", "match_agN", "match_ag")
HOLD, COLLAPSE = ca.HOLD, ca.COLLAPSE
P_TOL = ca.P_TOL


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + ca.own_hash().encode()).hexdigest()[:16]


def save(name: str, blob: dict, t0: float) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    seconds = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": seconds, **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name} {seconds}s", flush=True)


def read(name: str) -> dict:
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


def bname(b: float) -> str:
    return f"b{int(round(100 * b)):02d}"


# ------------------------------------------------------------------ evidence
def class_probs(ai: int) -> torch.Tensor:
    """Text-only MLP probabilities; training nodes get their one-hot labels. Same for every budget of a graph."""
    ds, split, _ = ms.ATTACKS[ai]
    x, _, y, trm, vam, _ = ms.fu.load_data(ds)
    model = s2.fit_mlp(x, y, trm[split], vam[split], 52_000_000 + ai)
    with torch.no_grad():
        q = F.softmax(model(x), dim=-1).double()
    tr = trm[split]
    q[tr] = F.one_hot(y[tr], q.size(1)).double()
    return q


def agreement(q: torch.Tensor, ei: torch.Tensor) -> np.ndarray:
    return (q[ei[0]] * q[ei[1]]).sum(1).numpy()


def agn_posterior(q, graph, n, train_mask, pair_seed, post_seed) -> tuple:
    """Arm A: the per-node Bayesian model with agreement in place of cosine, on undirected edges."""
    mask, _ = be.undirected_view(graph, n)
    u, v = ps.random_pairs(ps.adjacency(graph, n), tw.N_PAIRS, pair_seed)
    s = agreement(q, graph)[mask]
    null = agreement(q, torch.from_numpy(np.stack([u, v])))
    groups = npr.edge_groups((graph[0][mask], graph[1][mask]), train_mask)
    p, share = npr.grouped_posterior(s, null, groups, post_seed)
    return s, p, groups, share


# ------------------------------------------------------------------ victims (CPU)
def arms_on(ai: int, flips: list, b: float, q: torch.Tensor) -> dict:
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    k = 100 * ai + int(round(100 * b))  # D3's seeds
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + k, 44_000_000 + k, npr.N_POST_SEED + k)
    s, p_ag, _, share = agn_posterior(q, graph, n, train_mask, 53_000_000 + k, 54_000_000 + k)
    _, back = be.undirected_view(graph, n)
    best = ms.best_settings(ds, split)
    cfg = best["cosB"]
    acc = lambda model: fx.acc(model(x, graph), y, cell["te"])
    rows = {}
    model, _ = tw.train(cell, torch.ones(graph.size(1)), best["plain"], False)
    rows["plain"] = acc(model)
    model, _ = tw.train(cell, original.float(), best["plain"], True)
    rows["oNode"] = acc(model)
    cos_u = be.text_score(x, graph)[mask].numpy()
    sets = {"cosN_cut": scores["cosN"][mask].numpy() >= CUT, "agN_cut": p_ag >= CUT, "ag_cut": s >= CUT}
    sets["match_agN"] = cc.lowest(cos_u, int((~sets["agN_cut"]).sum()))
    sets["match_ag"] = cc.lowest(cos_u, int((~sets["ag_cut"]).sum()))
    for arm in CUT_ARMS:
        model, _ = mf.train(cell, torch.from_numpy(sets[arm].astype(np.float32))[back], cfg, "node")
        rows[arm] = acc(model)
    fake = ~original[mask].numpy()
    u, v = graph[0][mask], graph[1][mask]
    cross = (y[u] != y[v]).numpy()  # descriptive only, after every weight is fixed
    real_cross = ~fake & cross
    det = {}
    for arm in CUT_ARMS:
        keep = sets[arm]
        det[arm] = {"cut": int((~keep).sum()), "inserted_surviving": float(keep[fake].mean()) if fake.any() else None,
                    "real_kept": float(keep[~fake].mean()),
                    "real_cross_removed": float((~keep[real_cross]).mean()) if real_cross.any() else None}
    return {"acc": rows, "det": det, "inserted": int(fake.sum()), "deleted": sum(1 for f in flips if f[2] == -1),
            "inserted_cross": float(cross[fake].mean()) if fake.any() else None, "agN_share": share}


def ordinary_flips(ai: int, b: float) -> list:
    ds, split, a = ms.ATTACKS[ai]
    if b == 0:
        return []
    return ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], b)]


def run_ordinary(j: int, write: bool = True) -> dict:
    ai, b = ORDINARY[j]
    t0 = time.time()
    q = class_probs(ai)
    out = arms_on(ai, ordinary_flips(ai, b), b, q)
    ds, split, _ = ms.ATTACKS[ai]
    _, _, y, _, _, tem = ms.fu.load_data(ds)
    out["mlp_test_acc"] = float((q.argmax(1)[tem[split]] == y[tem[split]]).float().mean())
    d7 = cs.read(oc.job_name(ai, b))["rows"]
    victim = ms.read(oc.job_name(ai, b).replace("job_", "victim_"))["rows"]
    out["repro"] = {"cosN_cut_vs_d7": abs(out["acc"]["cosN_cut"] - d7["cosN_cut"]["acc"]),
                    "plain_vs_a16": abs(out["acc"]["plain"] - victim["plain"]["acc"])}
    if write:
        save(f"ordinary_{ca.tag(ai)}_{bname(b)}.json", out, t0)
    return out


# ------------------------------------------------------------------ the cut-aware attack (GPU)
def attacker_scores(arm, q, s_dense, graph, n, train_mask, ai, chunk) -> tuple:
    """The attacker's per-pair score under its current graph, and the fitted shares (agN only)."""
    if arm == "ag":
        return s_dense, None
    s, p, groups, share = agn_posterior(q, graph, n, train_mask, 55_000_000 + 1000 * ai + chunk, 56_000_000 + 1000 * ai + chunk)
    return ca.pair_p(s_dense, train_mask, s, p, groups), share


def run_attack(i: int, limit: int = None) -> dict:
    ai, arm = ATTACKS[i]
    ds, split, a = ms.ATTACKS[ai]
    t0 = time.time()
    q = class_probs(ai)  # on CPU, before the attack touches the GPU
    s_dense = (q @ q.t()).numpy()
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, "cuda")
    atk.__class__ = npr.barred_class(type(atk), None)
    x, _, _, trm, _, _ = ms.fu.load_data(ds)
    n, train_mask = x.size(0), trm[split]
    total = ms.n_flips(ei, BUDGET) if limit is None else limit
    clean = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    log, insert_score, reinserted = [], [], 0
    while len(atk.flips) < total:
        chunk = len(log)
        graph = ms.apply_flips(ei, n, atk.flips)
        score, share = attacker_scores(arm, q, s_dense, graph, n, train_mask, ai, chunk)
        adj = atk.get_modified_adj(data[1]).detach()
        atk.BLOCKED = ca.blocked_from(score, adj).to("cuda")
        start = len(atk.flips)
        atk.attack(*data, min(REFIT, total - start))
        new = atk.flips[start:]
        reinserted += sum(1 for r, c, sign in new if sign == 1 and (min(r, c), max(r, c)) in clean)
        insert_score += [float(score[r, c]) for r, c, sign in new if sign == 1 and (min(r, c), max(r, c)) not in clean]
        fakes = [(r, c) for r, c in map(tuple, graph[:, graph[0] < graph[1]].t().tolist()) if (r, c) not in clean]
        still = float(np.mean([score[r, c] >= CUT for r, c in fakes])) if fakes else None
        log.append({"at": start, "share": share, "eligible_share": float((score >= CUT).mean()), "fakes_still_passing": still})
    graph = ms.apply_flips(ei, n, atk.flips)  # validates every flip
    changed = len(set(map(tuple, graph[:, graph[0] < graph[1]].t().tolist())) ^ clean)
    blob = {"arm": arm, "flips": atk.flips, "changed": changed, "insert_score": insert_score, "reinserted_original": reinserted,
            "refits": log, "surrogate_test_acc": sur_acc, "touch_train": npr.touches_training(atk.flips, train_mask),
            "gpu": torch.cuda.get_device_name()}
    if limit is None:
        save(f"aware_{arm}_{ca.tag(ai)}.json", blob, t0)
    return blob


def run_victim(i: int) -> dict:
    ai = GRAPHS[i]
    t0 = time.time()
    q = class_probs(ai)
    out = {arm: arms_on(ai, read(f"aware_{arm}_{ca.tag(ai)}.json")["flips"], BUDGET, q) for arm in NEW}
    save(f"victim_{ca.tag(ai)}.json", out, t0)
    return out


# ------------------------------------------------------------------ analysis
def analyze() -> None:
    arr = lambda xs: np.array(xs, dtype=float)
    cells = lambda ds: [ai for ai in GRAPHS if ms.ATTACKS[ai][0] == ds]
    ordn = lambda ai, b: read(f"ordinary_{ca.tag(ai)}_{bname(b)}.json")
    vic = lambda ai: read(f"victim_{ca.tag(ai)}.json")
    att = lambda ai, arm: read(f"aware_{arm}_{ca.tag(ai)}.json")
    print(f"## Diagnostic D10: class-agreement evidence from a text-only MLP (points, paired over 15 graphs). hash {own_hash()}")
    not_exact = sum(1 for ai, b in ORDINARY for g in ordn(ai, b)["repro"].values() if g > oc.EXACT)
    worst = max(g for ai, b in ORDINARY for g in ordn(ai, b)["repro"].values())
    print(f"Reproduction: {not_exact} of {2 * len(ORDINARY)} checks not exact (largest gap {worst:.4f})"
          + ("  INSPECT BEFORE READING" if not_exact else ""))
    for ai, b in ORDINARY:
        for key, g in ordn(ai, b)["repro"].items():
            if g > oc.EXACT:
                print(f"  not exact: {ca.tag(ai)} {bname(b)} {key} gap {g:.4f}")
    verdicts = {}
    for ds in npr.META:
        print(f"\n# {ds}   MLP test accuracy {100 * np.mean([ordn(ai, 0.0)['mlp_test_acc'] for ai in cells(ds)]):.2f}%")
        print("Ordinary Metattack: mean test accuracy (%) by budget")
        print("  arm        " + "".join(f"{bname(b):>8s}" for b in BUDGETS))
        acc = lambda arm, b: arr([ordn(ai, b)["acc"][arm] for ai in cells(ds)])
        for arm in ARMS:
            print(f"  {arm:10s} " + "".join(f"{100 * acc(arm, b).mean():8.2f}" for b in BUDGETS))
        for arm in ("agN_cut", "ag_cut"):
            for ref in ("plain", "cosN_cut"):
                print(f"  {arm} - {ref:8s} " + "  ".join(f"{bname(b)} {an.fmt(an.paired(acc(arm, b) - acc(ref, b)))}" for b in BUDGETS))
            g = an.paired(acc(arm, 0.0) - acc("plain", 0.0))
            print(f"  clean guardrail {arm} - plain {an.fmt(g)} -> {'MET' if be.guardrail(g) else 'NOT MET'}")
        print("  detection on ordinary 20% graphs (cut edges, inserted surviving, real kept, real cross-class removed):")
        for arm in CUT_ARMS:
            m = lambda key: np.mean([ordn(ai, BUDGET)["det"][arm][key] for ai in cells(ds) if ordn(ai, BUDGET)["det"][arm][key] is not None])
            print(f"    {arm:10s} {m('cut'):7.0f} {m('inserted_surviving'):7.3f} {m('real_kept'):7.3f} {m('real_cross_removed'):7.3f}")
        print(f"  inserted edges joining different classes: {np.mean([ordn(ai, BUDGET)['inserted_cross'] for ai in cells(ds) if ordn(ai, BUDGET)['inserted_cross'] is not None]):.3f}")
        print("Cut-aware attacks (20%): mean test accuracy (%) on the graph attacked against agN_cut / ag_cut")
        for arm in ARMS:
            w = [arr([vic(ai)[t]["acc"][arm] for ai in cells(ds)]) for t in NEW]
            print(f"  {arm:10s} {100 * w[0].mean():8.2f} {100 * w[1].mean():8.2f}")
        for t in NEW:
            arm = f"{t}_cut"
            w = lambda a: arr([vic(ai)[t]["acc"][a] for ai in cells(ds)])
            d = an.paired(acc(arm, BUDGET) - w(arm))
            verdicts[(ds, arm)] = ca.reading(d)
            dm = lambda key: np.mean([vic(ai)[t]["det"][arm][key] for ai in cells(ds) if vic(ai)[t]["det"][arm][key] is not None])
            blobs = [att(ai, t) for ai in cells(ds)]
            print(f"  {arm}: Delta = ordinary - own cut-aware {an.fmt(d)} -> {verdicts[(ds, arm)]}")
            print(f"    gain over plain on own cut-aware graph {an.fmt(an.paired(w(arm) - w('plain')))};"
                  f" plain ordinary - cut-aware {an.fmt(an.paired(acc('plain', BUDGET) - w('plain')))}")
            print(f"    inserted {np.mean([vic(ai)[t]['inserted'] for ai in cells(ds)]):.0f}; surviving the cut {dm('inserted_surviving'):.3f};"
                  f" real kept {dm('real_kept'):.3f}; cut {dm('cut'):.0f}; inserted cross-class"
                  f" {np.mean([vic(ai)[t]['inserted_cross'] for ai in cells(ds) if vic(ai)[t]['inserted_cross'] is not None]):.3f}")
            print(f"    attacker: min score at insertion {min(min(bl['insert_score'], default=1.0) for bl in blobs):.3f};"
                  f" eligible pair share (first refit) {np.mean([bl['refits'][0]['eligible_share'] for bl in blobs]):.3f};"
                  f" flips at training nodes {np.mean([bl['touch_train'] for bl in blobs]):.0f}")
    print("\n## Pre-set reading (holds: upper CI < +2; collapses: mean > +10; drops: 2..10 with lower CI > 0)")
    for (ds, arm), v in verdicts.items():
        print(f"{ds:9s} {arm:8s} {v}")
    for arm in ("agN_cut", "ag_cut"):
        print(f"Learner's prediction (Cora holds), {arm}: {'RIGHT' if verdicts[('cora', arm)] == 'HOLDS' else 'WRONG'}")
    print(f"hash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    check("design size", len(ORDINARY) == 180 and len(ATTACKS) == 60 and len(GRAPHS) == 30)
    q = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=torch.double)
    s = agreement(q, torch.tensor([[0, 0, 1], [1, 2, 1]]))
    check("agreement = q_u . q_v", np.allclose(s, [0.5, 0.0, 0.5]), str(s))
    ai = GRAPHS[0]
    q1, q2 = class_probs(ai), class_probs(ai)
    ds, split, _ = ms.ATTACKS[ai]
    _, _, y, trm, _, _ = ms.fu.load_data(ds)
    check("MLP is deterministic and training nodes are one-hot", torch.equal(q1, q2)
          and torch.equal(q1[trm[split]].argmax(1), y[trm[split]]) and bool((q1[trm[split]].max(1).values == 1).all()))
    check("probabilities sum to one", torch.allclose(q1.sum(1), torch.ones(q1.size(0), dtype=torch.double)))
    t0 = time.time()
    j = ORDINARY.index((ai, BUDGET))
    o = run_ordinary(j, write=False)
    check(f"{ca.tag(ai)} 20%: cosN_cut reproduces D7 and plain reproduces A16 exactly",
          all(g <= oc.EXACT for g in o["repro"].values()),
          json.dumps(o["repro"]) + f" acc {json.dumps(o['acc'])} mlp {o['mlp_test_acc']:.3f} {time.time() - t0:.0f}s")
    graph = ms.apply_flips(ms.fu.load_data(ds)[1], q1.size(0), ordinary_flips(ai, BUDGET))
    dense = (q1 @ q1.t()).numpy()[graph[0].numpy(), graph[1].numpy()]
    edge = agreement(q1, graph)
    check("dense agreement (attacker) matches per-edge agreement (defence) on the 20% graph",
          np.abs(dense - edge).max() < 1e-12 and np.array_equal(dense >= CUT, edge >= CUT), f"max gap {np.abs(dense - edge).max():.2e}")
    for i in (ATTACKS.index((ai, "agN")), ATTACKS.index((ai, "ag"))):
        t0 = time.time()
        blob = run_attack(i, limit=2 * REFIT)
        ok = (len(blob["flips"]) == 2 * REFIT and blob["changed"] <= 2 * REFIT and len(blob["insert_score"]) > 0
              and all(v >= CUT - P_TOL for v in blob["insert_score"]))
        check(f"short cut-aware attack vs {blob['arm']}: 200 flips, at least one new insertion, each scored >= 0.5", ok,
              f"inserted {len(blob['insert_score'])} min {min(blob['insert_score'], default=None)} refits {json.dumps(blob['refits'])} {time.time() - t0:.0f}s")
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--ordinary", type=int)
    parser.add_argument("--attack", type=int)
    parser.add_argument("--victim", type=int)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.analyze:
        analyze()
    elif args.ordinary is not None:
        run_ordinary(args.ordinary)
    elif args.attack is not None:
        run_attack(args.attack)
    elif args.victim is not None:
        run_victim(args.victim)


if __name__ == "__main__":
    main()
