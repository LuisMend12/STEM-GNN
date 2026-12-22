"""Diagnostic D12: a fake-edge model learned from the attacked graph (descriptive, text references).

f_real: cosines of each training node to its k most similar same-label training nodes (amendment A; text and
training labels only, so no edge flip can change it). k in (1, 2, 3, 5) is calibrated on Pubmed's clean graphs
(smallest mean KS statistic against real-edge cosines), never on the test datasets.
Per training-endpoint group g, pool the group's edge cosines (label 1, weight 1/|E_g|) with the reference pairs
(label 0, weight 1/|R|) and fit c(s) = P(edge | s), non-increasing in s (the direction rule), by weighted PAVA.
h = (1 - c) / c estimates f_real / g_g; P(real | s) = min(1, h / h_95), h_95 = h at the group's 95th edge percentile.
Deterministic: no seeds, no random pairs, so the attacker simulates the defence exactly.
Arms (0/1 weights, node normalisation, cosB's settings, D3's seeds):
  lpN_cut  keep P >= 0.5
  lpN_cap  the same, but no node loses more than floor(deg/2) edges (it keeps its highest-P ones)
  plain, oNode, cosN_cut (references)
Graphs: clean, D7's ordinary 20%, D8's cut-aware graph, and a cut-aware Metattack against each new arm (D8's loop).

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/leftover_cut.py --selfcheck     # GPU node
  python STEM-GNN/scripts/vgae_weighting/leftover_cut.py --attack 0      # GPU: 0..59
  python STEM-GNN/scripts/vgae_weighting/leftover_cut.py --victim 0      # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/leftover_cut.py --analyze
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
from scipy.stats import ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ca = _load("cut_attack", "cut_attack.py")
cs, cc, mf, oc, npr, ms, tw, be, an, fx = ca.cs, ca.cc, ca.mf, ca.oc, ca.npr, ca.ms, ca.tw, ca.be, ca.an, ca.fx

OUT = os.path.join(ms.fu.OUT, "leftover_cut")
GRAPHS = list(npr.ATTACKS)  # 15 Cora + 15 Citeseer
NEW = ("lpN", "cap")
ATTACKS = [(ai, arm) for ai in GRAPHS for arm in NEW]
KINDS = ("clean", "meta", "d8aware", "aware_lpN", "aware_cap")
ARMS = ("plain", "oNode", "cosN_cut", "lpN_cut", "lpN_cap")
CUT_ARMS = ("cosN_cut", "lpN_cut", "lpN_cap")
BUDGET = ms.PRIMARY
REFIT = ca.REFIT
CUT = 0.5
Q_TOP = 0.95
MIN_GROUP = 20
C_CLIP = 1e-6
MOST, SOME = 10.0, 3.0
K_CHOICES = (1, 2, 3, 5)
CAL_DS = "pubmed"  # not in D12's test
_CAL = {}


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


# ------------------------------------------------------------------ the model
def decreasing_fit(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple:
    """Weighted least-squares non-increasing fit of y on s (PAVA); ties pooled first. Returns unique s and fitted values."""
    xs, inv = np.unique(np.asarray(s, dtype=np.float64), return_inverse=True)
    weight = np.bincount(inv, weights=w)
    mean = np.bincount(inv, weights=w * y) / weight
    means, weights, sizes = [], [], []
    for m, wt in zip(mean[::-1], weight[::-1]):  # non-decreasing along descending s
        means.append(float(m))
        weights.append(float(wt))
        sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            total = weights[-2] + weights[-1]
            means[-2:] = [(means[-2] * weights[-2] + means[-1] * weights[-1]) / total]
            weights[-2:] = [total]
            sizes[-2:] = [sizes[-2] + sizes[-1]]
    return xs, np.repeat(means, sizes)[::-1]


def leftover_curve(edges: np.ndarray, ref: np.ndarray) -> tuple:
    """(knots, P(real) at knots) for one group: f_real pinned by ref, f_fake the leftover, fake share non-increasing."""
    s = np.concatenate([edges, ref])
    y = np.concatenate([np.ones(len(edges)), np.zeros(len(ref))])
    w = np.concatenate([np.full(len(edges), 1.0 / len(edges)), np.full(len(ref), 1.0 / len(ref))])
    xs, c = decreasing_fit(s, y, w)
    c = np.clip(c, C_CLIP, 1 - C_CLIP)
    h = (1 - c) / c
    top = np.quantile(np.interp(edges, xs, h), Q_TOP)
    return xs, np.minimum(1.0, h / top)


def reference(x: torch.Tensor, y: torch.Tensor, train_mask: torch.Tensor, k: int) -> np.ndarray:
    """Cosines of each training node to its k most similar same-label training nodes; pairs deduplicated,
    ties broken by node index."""
    idx = torch.nonzero(train_mask).view(-1)
    xn = F.normalize(x[idx].double(), dim=1)
    c = (xn @ xn.t()).numpy()
    lab = y[idx].numpy()
    pos = np.arange(len(idx))
    pairs = set()
    for a in pos:
        same = pos[(lab == lab[a]) & (pos != a)]
        for b in same[np.argsort(-c[a, same], kind="stable")][:k]:
            pairs.add((min(a, b), max(a, b)))
    pr = np.array(sorted(pairs))
    return c[pr[:, 0], pr[:, 1]]


def calibrate() -> dict:
    """k chosen on Pubmed's clean graphs: smallest mean KS statistic between anchor and real-edge cosines (ties: smaller k)."""
    if not _CAL:
        x, ei, y, trm, _, _ = ms.fu.load_data(CAL_DS)
        und = ei[:, ei[0] < ei[1]]
        xd = x.double()
        real = F.cosine_similarity(xd[und[0]], xd[und[1]], dim=-1).numpy()
        splits = sorted({sp for ds, sp, _ in ms.ADAPT if ds == CAL_DS})
        ks = {k: float(np.mean([ks_2samp(reference(x, y, trm[sp], k), real).statistic for sp in splits])) for k in K_CHOICES}
        _CAL.update({"k": min(K_CHOICES, key=lambda k: (ks[k], k)), "ks": ks, "splits": splits})
    return _CAL


def fit_model(cos: np.ndarray, ref: np.ndarray, graph: torch.Tensor, n: int, train_mask: torch.Tensor) -> dict:
    """Per-group curves on the received graph; P and the group for each undirected edge (mask order)."""
    mask, back = be.undirected_view(graph, n)
    u, v = graph[0][mask].numpy(), graph[1][mask].numpy()
    s = cos[u, v]
    groups = npr.edge_groups((graph[0][mask], graph[1][mask]), train_mask)
    pooled = leftover_curve(s, ref)
    curves = [leftover_curve(s[groups == g], ref) if (groups == g).sum() >= MIN_GROUP else pooled for g in range(npr.N_GROUPS)]
    p = np.empty(len(s))
    for g, (xs, ys) in enumerate(curves):
        in_g = groups == g
        p[in_g] = np.interp(s[in_g], xs, ys)
    share = [float(np.mean(1 - p[groups == g])) if (groups == g).any() else None for g in range(npr.N_GROUPS)]
    return {"curves": curves, "p": p, "u": u, "v": v, "s": s, "groups": groups, "mask": mask, "back": back, "share": share}


def dense_p(model: dict, cos: np.ndarray, train_mask: torch.Tensor) -> np.ndarray:
    t = train_mask.numpy().astype(np.int64)
    pair_group = t[:, None] + t[None, :]
    out = np.empty(cos.shape)
    for g, (xs, ys) in enumerate(model["curves"]):
        sel = pair_group == g
        out[sel] = np.interp(cos[sel], xs, ys)
    return out


def cap_keep(p: np.ndarray, s: np.ndarray, u: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """No node loses more than floor(deg/2) edges: an edge with P < 0.5 is cut only if both endpoints allow it;
    each node allows its first candidates in the total order (P, cosine, pair id) up to its limit."""
    keep = p >= CUT
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    lim = deg // 2
    cand = np.flatnonzero(~keep)
    pid = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)
    order = cand[np.lexsort((pid[cand], s[cand], p[cand]))]
    count = np.zeros(n, dtype=np.int64)
    out = keep.copy()
    for e in order:
        a, b = u[e], v[e]
        if not (count[a] < lim[a] and count[b] < lim[b]):
            out[e] = True
        count[a] += 1
        count[b] += 1
    return out


def cap_restored(model: dict, pd: np.ndarray, cos: np.ndarray, n: int) -> np.ndarray:
    """For every node pair, whether inserting it alone would be restored by the cap at its row endpoint."""
    p, s, u, v = model["p"], model["s"], model["u"], model["v"]
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    lim_after = (deg + 1) // 2
    restored = np.zeros((n, n), dtype=bool)
    restored[lim_after == 0, :] = True
    cand = np.flatnonzero(p < CUT)
    ends = np.concatenate([u[cand], v[cand]])
    who = np.concatenate([cand, cand])
    pid = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)
    cols = np.arange(n, dtype=np.int64)
    for node in np.unique(ends):
        mine = who[ends == node]
        pu, su, iu = p[mine][:, None], s[mine][:, None], pid[mine][:, None]
        pr, sr = pd[node][None, :], cos[node][None, :]
        ir = (np.minimum(node, cols) * n + np.maximum(node, cols))[None, :]
        before = (pu < pr) | ((pu == pr) & ((su < sr) | ((su == sr) & (iu < ir))))  # same total order as cap_keep
        restored[node] = before.sum(0) >= lim_after[node]
    return restored


def keep_sets(model: dict, n: int) -> dict:
    return {"lpN_cut": model["p"] >= CUT, "lpN_cap": cap_keep(model["p"], model["s"], model["u"], model["v"], n)}


# ------------------------------------------------------------------ victims (CPU)
def arms_on(ai: int, flips: list, k: int, cos: np.ndarray, ref: np.ndarray) -> dict:
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    scores, _, mask, _ = npr.scores_on(x, graph, n, train_mask, 43_000_000 + k, 44_000_000 + k, npr.N_POST_SEED + k)
    model = fit_model(cos, ref, graph, n, train_mask)
    if not torch.equal(model["mask"], mask):
        raise SystemExit("edge order differs between the cosN and the leftover model")
    best = ms.best_settings(ds, split)
    cfg = best["cosB"]
    acc = lambda m: fx.acc(m(x, graph), y, cell["te"])
    rows = {}
    m, _ = tw.train(cell, torch.ones(graph.size(1)), best["plain"], False)
    rows["plain"] = acc(m)
    m, _ = tw.train(cell, original.float(), best["plain"], True)
    rows["oNode"] = acc(m)
    sets = {"cosN_cut": scores["cosN"][mask].numpy() >= CUT, **keep_sets(model, n)}
    for arm in CUT_ARMS:
        m, _ = mf.train(cell, torch.from_numpy(sets[arm].astype(np.float32))[model["back"]], cfg, "node")
        rows[arm] = acc(m)
    fake = ~original[mask].numpy()
    det = {arm: {"cut": int((~sets[arm]).sum()), "inserted_surviving": float(sets[arm][fake].mean()) if fake.any() else None,
                 "real_kept": float(sets[arm][~fake].mean())} for arm in CUT_ARMS}
    return {"acc": rows, "det": det, "inserted": int(fake.sum()), "share": model["share"]}


def flips_of(ai: int, kind: str) -> list:
    ds, split, a = ms.ATTACKS[ai]
    if kind == "clean":
        return []
    if kind == "meta":
        return ms.read(f"attack_{ds}_s{split}_a{a}.json")["flips"][: ms.n_flips(ms.fu.load_data(ds)[1], BUDGET)]
    if kind == "d8aware":
        return ca.read(f"aware_{ca.tag(ai)}.json")["flips"]
    return read(f"attack_{kind.split('_')[1]}_{ca.tag(ai)}.json")["flips"]


def run_victim(i: int, kinds: tuple = KINDS, write: bool = True) -> dict:
    ai = GRAPHS[i]
    ds, split, _ = ms.ATTACKS[ai]
    t0 = time.time()
    x, _, y, trm, _, _ = ms.fu.load_data(ds)
    cos = ca.dense_cos(x)
    ref = reference(x, y, trm[split], calibrate()["k"])
    out = {}
    for kind in kinds:
        k = 100 * ai + (0 if kind == "clean" else int(round(100 * BUDGET)))  # D3's seeds
        out[kind] = arms_on(ai, flips_of(ai, kind), k, cos, ref)
    repro = {}
    for kind, b in (("clean", 0.0), ("meta", BUDGET)):
        if kind in out:
            d7 = cs.read(oc.job_name(ai, b))["rows"]
            a16 = ms.read(oc.job_name(ai, b).replace("job_", "victim_"))["rows"]
            repro[f"{kind}:cosN_cut_vs_d7"] = abs(out[kind]["acc"]["cosN_cut"] - d7["cosN_cut"]["acc"])
            repro[f"{kind}:plain_vs_a16"] = abs(out[kind]["acc"]["plain"] - a16["plain"]["acc"])
    if "d8aware" in out:
        repro["d8aware:cosN_cut_vs_d8"] = abs(out["d8aware"]["acc"]["cosN_cut"] - ca.read(f"victim_{ca.tag(ai)}.json")["aware"]["acc"]["cosN_cut"])
    out["repro"] = repro
    out["n_ref"] = int(len(ref))
    out["calibration"] = calibrate()
    if write:
        save(f"victim_{ca.tag(ai)}.json", out, t0)
    return out


# ------------------------------------------------------------------ the cut-aware attack (GPU)
def attacker_view(arm: str, cos, ref, graph, n, train_mask) -> tuple:
    """Dense P, which pairs an insertion would survive, the model, and the current keep set."""
    model = fit_model(cos, ref, graph, n, train_mask)
    pd = dense_p(model, cos, train_mask)
    eligible = pd >= CUT
    if arm == "cap":
        restored = cap_restored(model, pd, cos, n)
        eligible = eligible | restored | restored.T
    return pd, eligible, model, keep_sets(model, n)["lpN_cut" if arm == "lpN" else "lpN_cap"]


def run_attack(i: int, limit: int = None) -> dict:
    ai, arm = ATTACKS[i]
    ds, split, a = ms.ATTACKS[ai]
    t0 = time.time()
    x, _, y, trm, _, _ = ms.fu.load_data(ds)
    n, train_mask = x.size(0), trm[split]
    cos = ca.dense_cos(x)
    ref = reference(x, y, train_mask, calibrate()["k"])
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, "cuda")
    atk.__class__ = npr.barred_class(type(atk), None)  # restricted only by the survival mask, as D8
    total = ms.n_flips(ei, BUDGET) if limit is None else limit
    clean = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    log, insert_p, insert_ok, reinserted = [], [], [], 0
    while len(atk.flips) < total:
        graph = ms.apply_flips(ei, n, atk.flips)
        pd, eligible, model, keep = attacker_view(arm, cos, ref, graph, n, train_mask)
        adj = atk.get_modified_adj(data[1]).detach()
        atk.BLOCKED = (torch.from_numpy(~eligible) & ~(adj.cpu() > 0)).to("cuda")
        start = len(atk.flips)
        atk.attack(*data, min(REFIT, total - start))
        new = [(r, c) for r, c, sign in atk.flips[start:] if sign == 1]
        reinserted += sum(1 for r, c in new if (min(r, c), max(r, c)) in clean)
        fresh = [(r, c) for r, c in new if (min(r, c), max(r, c)) not in clean]
        insert_p += [float(pd[r, c]) for r, c in fresh]
        insert_ok += [bool(eligible[r, c]) for r, c in fresh]
        fake = np.array([(min(r, c), max(r, c)) not in clean for r, c in zip(model["u"], model["v"])])
        still = float(keep[fake].mean()) if fake.any() else None  # defence's survival on this chunk's start graph
        log.append({"at": start, "share": model["share"], "eligible_share": float(eligible.mean()), "fakes_surviving": still})
    graph = ms.apply_flips(ei, n, atk.flips)  # validates every flip
    changed = len(set(map(tuple, graph[:, graph[0] < graph[1]].t().tolist())) ^ clean)
    blob = {"arm": arm, "flips": atk.flips, "changed": changed, "insert_p": insert_p, "insert_ok": insert_ok,
            "reinserted_original": reinserted, "refits": log, "surrogate_test_acc": sur_acc,
            "touch_train": npr.touches_training(atk.flips, train_mask), "gpu": torch.cuda.get_device_name(), "calibration": calibrate()}
    if limit is None:
        save(f"attack_{arm}_{ca.tag(ai)}.json", blob, t0)
    return blob


# ------------------------------------------------------------------ analysis
def win_reading(r: dict) -> str:
    if r["mean"] > MOST and r["lo"] > 0:
        return "MOST"
    if SOME <= r["mean"] <= MOST and r["lo"] > 0:
        return "SOME"
    if r["hi"] < SOME:
        return "LITTLE"
    return "UNCLEAR"


def analyze() -> None:
    arr = lambda xs: np.array(xs, dtype=float)
    cells = lambda ds: [ai for ai in GRAPHS if ms.ATTACKS[ai][0] == ds]
    vic = lambda ai: read(f"victim_{ca.tag(ai)}.json")
    att = lambda ai, arm: read(f"attack_{arm}_{ca.tag(ai)}.json")
    print(f"## Diagnostic D12: a fake-edge model learned from the attacked graph (points, paired over 15 graphs). hash {own_hash()}")
    gaps = [(ai, key, g) for ai in GRAPHS for key, g in vic(ai)["repro"].items()]
    bad = [t for t in gaps if t[2] > oc.EXACT]
    cal = {json.dumps(vic(ai)["calibration"], sort_keys=True) for ai in GRAPHS}
    print(f"Anchor calibration on {CAL_DS} (same in every job: {len(cal) == 1}): {cal.pop()}")
    print(f"Reproduction: {len(bad)} of {len(gaps)} checks not exact" + ("  INSPECT BEFORE READING" if bad else ""))
    for ai, key, g in bad:
        print(f"  not exact: {ca.tag(ai)} {key} gap {g:.4f}")
    verdicts = {}
    for ds in npr.META:
        c = cells(ds)
        acc = lambda kind, arm: arr([vic(ai)[kind]["acc"][arm] for ai in c])
        print(f"\n# {ds}   anchor pairs {np.mean([vic(ai)['n_ref'] for ai in c]):.0f}")
        print("mean test accuracy (%)\n  arm        " + "".join(f"{k:>11s}" for k in KINDS))
        for arm in ARMS:
            print(f"  {arm:10s} " + "".join(f"{100 * acc(k, arm).mean():11.2f}" for k in KINDS))
        print("detection (cut edges / inserted surviving / real kept):")
        for kind in KINDS:
            for arm in CUT_ARMS:
                dm = lambda key: np.mean([vic(ai)[kind]["det"][arm][key] for ai in c if vic(ai)[kind]["det"][arm][key] is not None] or [np.nan])
                print(f"  {kind:10s} {arm:9s} {dm('cut'):7.0f} {dm('inserted_surviving'):7.3f} {dm('real_kept'):7.3f}")
        print("fitted fake share per group (0/1/2 training endpoints), mean over graphs:")
        for kind in KINDS:
            sh = [[x if x is not None else np.nan for x in vic(ai)[kind]["share"]] for ai in c]
            print(f"  {kind:10s} " + " ".join(f"{v:.3f}" for v in np.nanmean(arr(sh), 0)))
        for t in NEW:
            arm = "lpN_cut" if t == "lpN" else "lpN_cap"
            own = acc(f"aware_{t}", arm)
            w = an.paired(own - acc("d8aware", "cosN_cut"))
            verdicts[(ds, arm)] = win_reading(w)
            blobs = [att(ai, t) for ai in c]
            print(f"  {arm}: win-back = own cut-aware - cosN_cut on D8's cut-aware {an.fmt(w)} -> {verdicts[(ds, arm)]}")
            print(f"    ordinary - own cut-aware {an.fmt(an.paired(acc('meta', arm) - own))} -> {ca.reading(an.paired(acc('meta', arm) - own))}")
            print(f"    own cut-aware - plain {an.fmt(an.paired(own - acc(f'aware_{t}', 'plain')))};"
                  f" ordinary - cosN_cut {an.fmt(an.paired(acc('meta', arm) - acc('meta', 'cosN_cut')))}")
            g = an.paired(acc("clean", arm) - acc("clean", "plain"))
            print(f"    clean guardrail vs plain {an.fmt(g)} -> {'MET' if be.guardrail(g) else 'NOT MET'}")
            print(f"    attacker: insertions eligible when made {np.mean([np.mean(bl['insert_ok']) if bl['insert_ok'] else np.nan for bl in blobs]):.3f};"
                  f" eligible pair share (first refit) {np.mean([bl['refits'][0]['eligible_share'] for bl in blobs]):.3f};"
                  f" flips at training nodes {np.mean([bl['touch_train'] for bl in blobs]):.0f}")
    print("\n## Pre-set reading: win-back (MOST: > +10, lower CI > 0; SOME: +3..+10, lower CI > 0; LITTLE: upper CI < +3)")
    for (ds, arm), v in verdicts.items():
        print(f"{ds:9s} {arm:8s} {v}")
    for arm in ("lpN_cut", "lpN_cap"):
        print(f"Learner's prediction (Cora wins back most), {arm}: {'RIGHT' if verdicts[('cora', arm)] == 'MOST' else 'WRONG'}")
    print(f"hash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck_synthetic() -> None:
    s = np.array([0.1, 0.2, 0.2, 0.3, 0.4])
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    w = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    xs, c = decreasing_fit(s, y, w)
    check("PAVA: non-increasing, ties pooled, weighted mean kept", np.all(np.diff(c) <= 1e-12) and len(xs) == 4
          and abs(np.sum(np.bincount(np.searchsorted(xs, s), weights=w) * c) - np.sum(w * y)) < 1e-12, str(c))
    _, c2 = decreasing_fit(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 1.0, 1.0, 0.0]), np.array([1.0, 2.0, 1.0, 1.0]))
    check("PAVA: multi-merge block means by hand", np.allclose(c2, [0.75, 0.75, 0.75, 0.0], atol=1e-12), str(c2))
    rng = np.random.default_rng(0)
    ref = rng.normal(0.6, 0.1, 2000)
    edges = np.concatenate([rng.normal(0.6, 0.1, 4000), rng.normal(0.2, 0.1, 1000)])
    xs, ys = leftover_curve(edges, ref)
    p = np.interp(edges, xs, ys)
    share = float(np.mean(1 - p))
    phi = lambda z, m: np.exp(-0.5 * ((z - m) / 0.1) ** 2)
    truth = 0.8 * phi(edges, 0.6) / (0.8 * phi(edges, 0.6) + 0.2 * phi(edges, 0.2))
    err = float(np.mean(np.abs(p - truth)))
    ang = np.radians([0.0, 10.0, 30.0, 90.0, -10.0, 5.0])  # node 5 is another class, closest to node 0
    xs_ = torch.tensor(np.stack([np.cos(ang), np.sin(ang)], 1))
    got = reference(xs_, torch.tensor([0, 0, 0, 0, 0, 1]), torch.ones(6, dtype=torch.bool), 1)
    want = np.cos(np.radians([10.0, 10.0, 20.0, 60.0]))  # pairs (0,1) tie beats (0,4) by index, (0,4), (1,2), (2,3)
    check("k-NN anchor by hand: top-1, self and other classes excluded, ties by index, pairs deduplicated",
          len(got) == 4 and np.allclose(got, want, atol=1e-12), str(np.round(got, 4)))
    check("synthetic: P non-decreasing, max 1, fake share within 0.1 of 0.2, mean |P - true posterior| < 0.05",
          np.all(np.diff(ys) >= -1e-12) and abs(ys.max() - 1) < 1e-12 and abs(share - 0.2) < 0.1 and err < 0.05,
          f"share {share:.3f} err {err:.3f}")


def selfcheck() -> None:
    t_all = time.time()
    check("design size", len(ATTACKS) == 60 and len(GRAPHS) == 30)
    selfcheck_synthetic()
    ai = GRAPHS[0]
    ds, split, _ = ms.ATTACKS[ai]
    x, ei, y, trm, _, _ = ms.fu.load_data(ds)
    n, train_mask = x.size(0), trm[split]
    cos = ca.dense_cos(x)
    cal = calibrate()
    check("anchor calibration on Pubmed splits 0, 1, 2 picks a k from the grid", cal["k"] in K_CHOICES and cal["splits"] == [0, 1, 2], json.dumps(cal))
    ref = reference(x, y, train_mask, cal["k"])
    full = reference(x, y, train_mask, 10 ** 6)
    check("k-NN anchor is a subset of all same-label pairs and sits higher", len(ref) <= len(full) and np.median(ref) >= np.median(full),
          f"pairs {len(ref)} of {len(full)}; median {np.median(ref):.3f} vs {np.median(full):.3f}")
    graph = ms.apply_flips(ei, n, flips_of(ai, "meta"))
    model = fit_model(cos, ref, graph, n, train_mask)
    pd = dense_p(model, cos, train_mask)
    check("attacker's dense P equals the defence's per-edge P", np.array_equal(pd[model["u"], model["v"]], model["p"]),
          f"n_ref {len(ref)} share {model['share']}")
    again = fit_model(cos, ref, graph, n, train_mask)
    check("the fit is deterministic", np.array_equal(again["p"], model["p"]))
    sets = keep_sets(model, n)
    deg = np.bincount(model["u"], minlength=n) + np.bincount(model["v"], minlength=n)
    lost = np.bincount(model["u"][~sets["lpN_cap"]], minlength=n) + np.bincount(model["v"][~sets["lpN_cap"]], minlength=n)
    check("cap: no node loses more than half its edges; keeps a superset of lpN_cut",
          bool(np.all(lost <= deg // 2)) and bool(np.all(sets["lpN_cap"] >= sets["lpN_cut"])),
          f"cut lpN {int((~sets['lpN_cut']).sum())} cap {int((~sets['lpN_cap']).sum())}")
    restored = cap_restored(model, pd, cos, n)
    elig = (pd < CUT) & (restored | restored.T)
    np.fill_diagonal(elig, False)
    adj = np.zeros((n, n), dtype=bool)
    adj[model["u"], model["v"]] = True
    rr, cc_ = np.nonzero(np.triu(elig & ~adj, 1))
    pick = np.random.default_rng(1).choice(len(rr), min(100, len(rr)), replace=False) if len(rr) else []
    held = 0
    for j in pick:
        r, c = int(rr[j]), int(cc_[j])
        u2, v2 = np.append(model["u"], r), np.append(model["v"], c)
        k2 = cap_keep(np.append(model["p"], pd[r, c]), np.append(model["s"], cos[r, c]), u2, v2, n)  # curves fixed
        held += bool(k2[-1])
    check("cap-aware rule: single insertions it passes survive the cap (curves fixed)", len(pick) > 0 and held == len(pick),
          f"{held}/{len(pick)} of {len(rr)} cap-only eligible pairs")
    t0 = time.time()
    o = run_victim(0, kinds=("clean", "meta", "d8aware"), write=False)
    check("reproduction: cosN_cut matches D7 and D8, plain matches A16", all(g <= oc.EXACT for g in o["repro"].values()),
          json.dumps(o["repro"]) + " " + json.dumps({k: o[k]["acc"] for k in ("clean", "meta", "d8aware")}) + f" {time.time() - t0:.0f}s")
    for k in ("clean", "meta", "d8aware"):
        print(f"  {k}: det {json.dumps(o[k]['det'])} share {o[k]['share']}", flush=True)
    for i in (ATTACKS.index((ai, "lpN")), ATTACKS.index((ai, "cap"))):
        t0 = time.time()
        blob = run_attack(i, limit=2 * REFIT)
        ok = len(blob["flips"]) == 2 * REFIT and blob["changed"] <= 2 * REFIT and len(blob["insert_ok"]) > 0 and all(blob["insert_ok"])
        check(f"short cut-aware attack vs {blob['arm']}: 200 flips, at least one insertion, each eligible when made", ok,
              f"inserted {len(blob['insert_ok'])} min P {min(blob['insert_p'], default=None)} refits {json.dumps(blob['refits'])} {time.time() - t0:.0f}s")
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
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
    elif args.attack is not None:
        run_attack(args.attack)
    elif args.victim is not None:
        run_victim(args.victim)


if __name__ == "__main__":
    main()
