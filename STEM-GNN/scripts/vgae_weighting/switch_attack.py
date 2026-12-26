"""Diagnostic D14: an adaptive attack on the plain/STRG validation switch (descriptive; see protocol.md, D14).

The switch trains plain GraphSAGE and STRG (GraphSAGE on the text MLP's top-k pseudo-labels per class among test nodes,
k chosen on validation) and keeps the one with the higher TRUE validation accuracy (tie -> plain).
Ordinary Metattack's objective covers every non-training node, validation included. The attacks here spare validation:
  sa1   Metattack's loss on TEST nodes only (surrogate self-training labels)
  sa2   loss on test nodes minus MU x loss on validation nodes with the TRUE validation labels (strong attacker; primary)
  rand  random flips at the same budget (control; CPU)
Same surrogate, seeds, budget (20%) and inner training (training labels only) as Amendment 16. Text appears only as the
STRG arm's MLP input; the graph is never built from text.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/switch_attack.py --selfcheck       # GPU node
  python STEM-GNN/scripts/vgae_weighting/switch_attack.py --attack 0        # GPU: 0..59 (30 graphs x sa1, sa2)
  python STEM-GNN/scripts/vgae_weighting/switch_attack.py --victim 0        # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/switch_attack.py --analyze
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


lc = _load("leftover_cut", "leftover_cut.py")
cc = _load("class_cut", "class_cut.py")
ca, npr, ms, an, tw, fx = lc.ca, lc.npr, lc.ms, lc.an, lc.tw, lc.fx

OUT = os.path.join(ms.fu.OUT, "switch_attack")
GRAPHS = list(lc.GRAPHS)  # 15 Cora + 15 Citeseer
ATTACK_MODES = ("sa1", "sa2")
JOBS = [(ai, mode) for ai in GRAPHS for mode in ATTACK_MODES]
KINDS = ("meta", "sa1", "sa2", "rand")
BUDGET = ms.PRIMARY
MU = 1.0
KS = (20, 40, 80, 160, 10 ** 9)  # 10**9 = every test node
K_NAME = {k: ("all" if k == 10 ** 9 else str(k)) for k in KS}
RAND_SEED = 47_000_000
HOLD_MEAN, HOLD_LO, HIT = -2.0, -4.0, -2.0
MAJORITY = 8


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + lc.own_hash().encode()).hexdigest()[:16]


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


# ------------------------------------------------------------------ the attacks (GPU)
def switch_class(base: type, mode: str) -> type:
    """Metattack/MetaApprox with the outer objective replaced; inner training is untouched (training labels only)."""

    class SwitchAware(base):
        VA = None  # validation node indices, on the attack's device
        MU = MU

        def attack_loss(self, output, labels, labels_st, idx_train, idx_unlabeled):
            loss_labeled = F.nll_loss(output[idx_train], labels[idx_train])
            loss_test = F.nll_loss(output[idx_unlabeled], labels_st[idx_unlabeled])
            if mode == "sa1":
                return loss_labeled, loss_test
            return loss_labeled, loss_test - self.MU * F.nll_loss(output[self.VA], labels[self.VA])

    SwitchAware.__name__ = f"SwitchAware_{mode}_{base.__name__}"
    return SwitchAware


def prepare(ai: int, mode: str, device: str) -> tuple:
    ds, split, a = ms.ATTACKS[ai]
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, device)
    _, _, _, _, vam, tem = ms.fu.load_data(ds)
    atk.__class__ = switch_class(type(atk), mode)
    atk.VA = vam[split].nonzero().view(-1).to(device)
    te = tem[split].nonzero().view(-1).to(device)
    xd, adj, yd, tr, _ = data
    return atk, (xd, adj, yd, tr, te), ei, sur_acc


def surrogate_losses(atk, data) -> dict:
    """The surrogate's outer losses on the final poisoned graph (what the attacker optimised)."""
    xd, adj, yd, tr, te = data
    labels_st = atk.self_training_label(yd, tr)
    with torch.enable_grad():
        adj_norm = ms.vm.normalize_adj_tensor(atk.get_modified_adj(adj), atk.exact_order)
        atk.inner_train(xd, adj_norm, tr, yd)
        out = atk.forward_logits(xd, adj_norm)
    return {"test_loss_st": float(F.nll_loss(out[te], labels_st[te])), "val_loss_true": float(F.nll_loss(out[atk.VA], yd[atk.VA])),
            "val_acc_true": fx.acc(out, yd, atk.VA), "test_acc_true": fx.acc(out, yd, te)}


def run_attack(j: int, limit: int = None) -> dict:
    ai, mode = JOBS[j]
    t0 = time.time()
    atk, data, ei, sur_acc = prepare(ai, mode, "cuda")
    total = ms.n_flips(ei, BUDGET) if limit is None else limit
    ckpt = os.path.join(OUT, f"{mode}_{ca.tag(ai)}.ckpt") if limit is None else None
    if ckpt and os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    os.makedirs(OUT, exist_ok=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)  # validates every flip
    blob = {"flips": flips, "surrogate_test_acc": sur_acc, "surrogate_end": surrogate_losses(atk, data),
            "gpu": torch.cuda.get_device_name()}
    if limit is None:
        save(f"{mode}_{ca.tag(ai)}.json", blob, t0)
        os.remove(ckpt)
    return blob


# ------------------------------------------------------------------ victims (CPU)
def random_flips(ai: int) -> list:
    ds, _, _ = ms.ATTACKS[ai]
    x, ei, *_ = ms.fu.load_data(ds)
    n = x.size(0)
    edges = set(map(tuple, ei[:, ei[0] < ei[1]].t().tolist()))
    rng = np.random.default_rng(RAND_SEED + ai)
    total, seen, flips = ms.n_flips(ei, BUDGET), set(), []
    while len(flips) < total:
        u, v = sorted(int(t) for t in rng.integers(0, n, 2))
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v))
        flips.append((u, v, -1 if (u, v) in edges else 1))
    return flips


def flips_of(ai: int, kind: str) -> list:
    if kind == "meta":
        return lc.flips_of(ai, "meta")
    if kind == "rand":
        return random_flips(ai)
    return read(f"{kind}_{ca.tag(ai)}.json")["flips"]


def select(q: torch.Tensor, te_mask: torch.Tensor, k: int) -> tuple:
    """Top-k per MLP-predicted class among test nodes, ranked by MLP probability."""
    pred = q.argmax(1)
    sel = torch.zeros_like(te_mask)
    for c in range(q.size(1)):
        idx = torch.nonzero(te_mask & (pred == c)).view(-1)
        if len(idx):
            sel[idx[torch.argsort(-q[idx, c], stable=True)[:k]]] = True
    return sel, pred


def fit(cell: dict, graph: torch.Tensor, y_train: torch.Tensor, tr: torch.Tensor, cfg: dict, y_true: torch.Tensor) -> dict:
    m, val = tw.train({**cell, "ei": graph, "y": y_train, "tr": tr}, torch.ones(graph.size(1)), cfg, True)
    with torch.no_grad():
        return {"val": float(val), "test": float(fx.acc(m(cell["x"], graph), y_true, cell["te"]))}


def touch_shares(flips: list, masks: dict) -> dict:
    ins = [(r, c) for r, c, s in flips if s == 1]
    return {name: (float(np.mean([bool(m[r]) or bool(m[c]) for r, c in ins])) if ins else None) for name, m in masks.items()}


def arms_on(ai: int, flips: list, q: torch.Tensor) -> dict:
    ds, split, a, x, y, n, graph, cell, original, train_mask = npr.setup(ai, flips)
    cfg = ms.best_settings(ds, split)["cosB"]
    te = cell["te"]
    if te.dtype != torch.bool or (te & (cell["tr"] | cell["va"])).any():
        raise SystemExit("test mask overlaps train/validation")
    plain = fit(cell, graph, y, cell["tr"], cfg, y)
    ks = {}
    for k in KS:
        sel, pred = select(q, te, k)
        yp = y.clone(); yp[sel] = pred[sel]
        ks[K_NAME[k]] = {**fit(cell, graph, yp, sel, cfg, y), "n": int(sel.sum()), "pl_acc": float((pred[sel] == y[sel]).double().mean())}
    names = [K_NAME[k] for k in KS]
    k_chosen = max(names, key=lambda nm: (ks[nm]["val"], -names.index(nm)))  # tie -> smaller k
    strg = ks[k_chosen]
    choice = "strg" if strg["val"] > plain["val"] else "plain"
    return {"plain": plain, "k": ks, "k_chosen": k_chosen, "strg_kv": strg, "choice": choice,
            "switch": strg["test"] if choice == "strg" else plain["test"],
            "touch": touch_shares(flips, {"train": cell["tr"], "val": cell["va"], "test": te})}


def run_victim(i: int, write: bool = True) -> dict:
    ai = GRAPHS[i]
    t0 = time.time()
    q = cc.class_probs(ai)
    ds, split, _ = ms.ATTACKS[ai]
    _, _, y, _, _, tem = ms.fu.load_data(ds)
    te = tem[split]
    out = {"mlp": float((q.argmax(1)[te] == y[te]).double().mean())}
    for kind in KINDS:
        out[kind] = arms_on(ai, flips_of(ai, kind), q)
        print(ca.tag(ai), kind, out[kind]["choice"], round(out[kind]["switch"], 4), flush=True)
    if write:
        save(f"victim_{ca.tag(ai)}.json", out, t0)
    return out


# ------------------------------------------------------------------ analysis
def reading(d: dict, picked_plain: int, sw_mean: float, mlp_mean: float, strg_drop: float, picked_strg: int) -> str:
    if picked_plain >= MAJORITY and sw_mean < mlp_mean:
        return "FOOLED"
    if picked_strg >= MAJORITY and strg_drop < HIT:
        return "STRG HIT"
    if d["mean"] > HOLD_MEAN and d["lo"] > HOLD_LO:
        return "HOLDS"
    return "MIXED"


def analyze() -> None:
    V = {ai: read(f"victim_{ca.tag(ai)}.json") for ai in GRAPHS}
    S = {(ai, m): read(f"{m}_{ca.tag(ai)}.json") for ai in GRAPHS for m in ATTACK_MODES}
    print(f"D14 switch attack, hash {own_hash()}. Budget {BUDGET:.0%}, MU {MU}. Mean test accuracy (%); 'picked' = graphs where"
          " the switch kept STRG. Paired differences against ordinary Metattack on the same graphs.")
    for ds in npr.META:
        cells = [ai for ai in GRAPHS if ms.ATTACKS[ai][0] == ds]
        mlp = 100 * np.mean([V[ai]["mlp"] for ai in cells])
        arr = lambda kind, f: np.array([f(V[ai][kind]) for ai in cells], dtype=float)
        print(f"\n# {ds} ({len(cells)} graphs)  MLP {mlp:.2f}")
        print("  kind   plain_val plain_test strg_val strg_test  switch picked  ins->train ins->val ins->test")
        for kind in KINDS:
            m = lambda f: 100 * np.nanmean(arr(kind, f))
            t = lambda key: np.nanmean([V[ai][kind]["touch"][key] if V[ai][kind]["touch"][key] is not None else np.nan for ai in cells])
            picked = sum(V[ai][kind]["choice"] == "strg" for ai in cells)
            print(f"  {kind:6s} {m(lambda s: s['plain']['val']):9.2f} {m(lambda s: s['plain']['test']):10.2f}"
                  f" {m(lambda s: s['strg_kv']['val']):8.2f} {m(lambda s: s['strg_kv']['test']):9.2f} {m(lambda s: s['switch']):7.2f}"
                  f"  {picked:2d}/{len(cells)}   {t('train'):9.2f} {t('val'):8.2f} {t('test'):9.2f}")
        for kind in ("sa1", "sa2", "rand"):
            for name, f in (("switch", lambda s: s["switch"]), ("strg_kv", lambda s: s["strg_kv"]["test"]), ("plain", lambda s: s["plain"]["test"])):
                print(f"  {kind:5s} - meta  {name:8s} {an.fmt(an.paired(arr(kind, f) - arr('meta', f)))}")
        for mode in ATTACK_MODES:
            e = [S[(ai, mode)]["surrogate_end"] for ai in cells]
            print(f"  surrogate at end of {mode}: val acc {100 * np.mean([x['val_acc_true'] for x in e]):.2f},"
                  f" test acc {100 * np.mean([x['test_acc_true'] for x in e]):.2f}")
        d = an.paired(arr("sa2", lambda s: s["switch"]) - arr("meta", lambda s: s["switch"]))
        picked_strg = sum(V[ai]["sa2"]["choice"] == "strg" for ai in cells)
        strg_drop = 100 * np.mean(arr("sa2", lambda s: s["strg_kv"]["test"]) - arr("meta", lambda s: s["strg_kv"]["test"]))
        sw = 100 * np.mean(arr("sa2", lambda s: s["switch"]))
        r = reading(d, len(cells) - picked_strg, sw, mlp, strg_drop, picked_strg)
        print(f"  PRIMARY (sa2, strong): {r}  [switch sa2 - meta {an.fmt(d)}; STRG picked {picked_strg}/{len(cells)};"
              f" STRG drop {strg_drop:+.2f}; switch {sw:.2f} vs MLP {mlp:.2f}]")
        if ds == "cora":
            print(f"  Learner's prediction (Cora HOLDS): {'RIGHT' if r == 'HOLDS' else 'WRONG'}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        raise SystemExit(f"selfcheck failed: {name}")


def selfcheck() -> None:
    ai = GRAPHS[0]
    # 1. the objective: sa2 = sa1 - MU * validation loss with true labels
    atk, data, ei, _ = prepare(ai, "sa2", "cuda")
    xd, adj, yd, tr, te = data
    labels_st = atk.self_training_label(yd, tr)
    out = torch.log_softmax(torch.randn(xd.size(0), int(yd.max()) + 1, device="cuda"), 1)
    _, l2 = atk.attack_loss(out, yd, labels_st, tr, te)
    manual = F.nll_loss(out[te], labels_st[te]) - MU * F.nll_loss(out[atk.VA], yd[atk.VA])
    check("sa2 objective", abs(float(l2) - float(manual)) < 1e-6, f"{float(l2):.6f} vs {float(manual):.6f}")
    check("test and validation disjoint", len(set(te.tolist()) & set(atk.VA.tolist())) == 0)
    check("objective excludes training nodes", len(set(te.tolist()) & set(tr.tolist())) == 0)
    # 2. short attacks run and flip valid pairs; MU=0 reproduces sa1 exactly
    short = {}
    for mode, mu in (("sa1", MU), ("sa2", MU), ("sa2", 0.0)):
        atk, data, ei, _ = prepare(ai, mode, "cuda")
        atk.MU = mu
        short[(mode, mu)] = ms.run_flips(atk, data, 5, None)
        ms.apply_flips(ei, data[0].size(0), short[(mode, mu)])
    check("sa2 with MU=0 equals sa1", short[("sa2", 0.0)] == short[("sa1", MU)])
    print(f"INFO sa2 first 5 flips differ from sa1: {short[('sa2', MU)] != short[('sa1', MU)]}", flush=True)
    # 3. random control: right count, unique, valid
    rf = random_flips(ai)
    check("random flips: count and unique", len(rf) == ms.n_flips(ms.fu.load_data(ms.ATTACKS[ai][0])[1], BUDGET) and len({(r, c) for r, c, _ in rf}) == len(rf))
    check("random flips deterministic", rf == random_flips(ai))
    # 4. victim pipeline on the ordinary graph
    q = cc.class_probs(ai)
    r = arms_on(ai, lc.flips_of(ai, "meta"), q)
    check("victim runs", r["choice"] in ("plain", "strg") and 0 < r["switch"] <= 1, json.dumps({"choice": r["choice"], "switch": r["switch"], "k": r["k_chosen"]}))
    sel, _ = select(q, npr.setup(ai, [])[7]["te"], 80)
    check("STRG selects test nodes only", bool((sel & ~npr.setup(ai, [])[7]["te"]).sum() == 0))
    print(f"selfcheck passed, hash {own_hash()}", flush=True)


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
