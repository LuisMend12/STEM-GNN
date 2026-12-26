"""Diagnostic D15: a Metattack aimed directly at STRG (descriptive; see protocol.md, D15).

STRG trains GraphSAGE only on the text MLP's top-k pseudo-labels per predicted class among test nodes. The attacker
here knows that and recomputes the exact pseudo-labelled set:
  inner training  the linear surrogate trains on STRG's set (selected test nodes, MLP labels), no training labels
  outer loss      nll on all test nodes against the clean surrogate's predictions (Metattack's self-training label)
  st80            k = 80 per class
  stall           k = all (every test node pseudo-labelled; primary)
No true test or validation label enters the attack. Victims, seeds and arms are D14's (switch_attack.py).
Text appears only as the MLP input; the graph is never built from text.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/strg_attack.py --selfcheck       # GPU node
  python STEM-GNN/scripts/vgae_weighting/strg_attack.py --attack 0        # GPU: 0..59 (30 graphs x st80, stall)
  python STEM-GNN/scripts/vgae_weighting/strg_attack.py --victim 0        # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/strg_attack.py --analyze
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


sa = _load("switch_attack", "switch_attack.py")
lc, cc, ca, npr, ms, an, fx = sa.lc, sa.cc, sa.ca, sa.npr, sa.ms, sa.an, sa.fx

OUT = os.path.join(ms.fu.OUT, "strg_attack")
GRAPHS = list(sa.GRAPHS)
ATTACK_K = {"st80": 80, "stall": 10 ** 9}
JOBS = [(ai, mode) for ai in GRAPHS for mode in ATTACK_K]
KINDS = ("meta", "st80", "stall")
PRIMARY_MODE = "stall"
BUDGET = sa.BUDGET
HOLD_MEAN, HOLD_LO, HIT = -2.0, -4.0, -2.0


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + sa.own_hash().encode()).hexdigest()[:16]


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
def strg_class(base: type) -> type:
    """Outer loss on test nodes against the clean surrogate's labels (LS); inner training uses idx_train/labels as passed."""

    class StrgAware(base):
        LS = None  # clean surrogate predictions, all nodes
        TE = None  # test node indices

        def attack_loss(self, output, labels, labels_st, idx_train, idx_unlabeled):
            loss_labeled = F.nll_loss(output[idx_train], labels[idx_train])
            return loss_labeled, F.nll_loss(output[self.TE], self.LS[self.TE])

    StrgAware.__name__ = f"StrgAware_{base.__name__}"
    return StrgAware


def attack_labels(sur_pred: torch.Tensor, y: torch.Tensor, tr: torch.Tensor, sel: torch.Tensor, mlp_pred: torch.Tensor) -> torch.Tensor:
    """Surrogate predictions everywhere, true labels on training nodes, MLP labels on STRG's selected nodes."""
    lab = sur_pred.clone()
    lab[tr] = y[tr]
    lab[sel] = mlp_pred[sel]
    return lab


def prepare(ai: int, mode: str, device: str) -> tuple:
    ds, split, a = ms.ATTACKS[ai]
    atk, data, ei, sur_acc = ms.build_attack(ds, split, a, device)
    _, _, _, trm, _, tem = ms.fu.load_data(ds)
    atk.__class__ = strg_class(type(atk))
    xd, adj, yd, tr, _ = data
    te_mask = tem[split]
    q = cc.class_probs(ai)
    sel_mask, mlp_pred = sa.select(q, te_mask, ATTACK_K[mode])
    sur_pred = atk.surrogate.output.argmax(1).detach()
    sel = sel_mask.nonzero().view(-1).to(device)
    lab = attack_labels(sur_pred, yd, tr, sel, mlp_pred.to(device))
    atk.LS = sur_pred
    atk.TE = te_mask.nonzero().view(-1).to(device)
    return atk, (xd, adj, lab, sel, atk.TE), ei, sur_acc, yd


def surrogate_end(atk, data, yd: torch.Tensor) -> dict:
    xd, adj, lab, sel, te = data
    if not isinstance(atk, ms.vm.Metattack):
        raise SystemExit("surrogate_end needs exact Metattack (Cora, Citeseer)")
    with torch.enable_grad():
        adj_norm = ms.vm.normalize_adj_tensor(atk.get_modified_adj(adj), atk.exact_order)
        atk.inner_train(xd, adj_norm, sel, lab)
        out = atk.forward_logits(xd, adj_norm)
    return {"test_loss_ls": float(F.nll_loss(out[te], atk.LS[te])), "test_acc_true": fx.acc(out, yd, te),
            "agree_pseudo": float((out[sel].argmax(1) == lab[sel]).double().mean())}


def run_attack(j: int, limit: int = None) -> dict:
    ai, mode = JOBS[j]
    t0 = time.time()
    atk, data, ei, sur_acc, yd = prepare(ai, mode, "cuda")
    total = ms.n_flips(ei, BUDGET) if limit is None else limit
    ckpt = os.path.join(OUT, f"{mode}_{ca.tag(ai)}.ckpt") if limit is None else None
    if ckpt and os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    os.makedirs(OUT, exist_ok=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)  # validates every flip
    blob = {"flips": flips, "surrogate_test_acc": sur_acc, "n_selected": int(data[3].numel()),
            "surrogate_end": surrogate_end(atk, data, yd), "gpu": torch.cuda.get_device_name()}
    if limit is None:
        save(f"{mode}_{ca.tag(ai)}.json", blob, t0)
        os.remove(ckpt)
    return blob


# ------------------------------------------------------------------ victims (CPU)
def flips_of(ai: int, kind: str) -> list:
    if kind == "meta":
        return lc.flips_of(ai, "meta")
    return read(f"{kind}_{ca.tag(ai)}.json")["flips"]


def run_victim(i: int, write: bool = True) -> dict:
    ai = GRAPHS[i]
    t0 = time.time()
    q = cc.class_probs(ai)
    ds, split, _ = ms.ATTACKS[ai]
    _, _, y, _, _, tem = ms.fu.load_data(ds)
    te = tem[split]
    out = {"mlp": float((q.argmax(1)[te] == y[te]).double().mean())}
    for kind in KINDS:
        flips = flips_of(ai, kind)
        out[kind] = sa.arms_on(ai, flips, q)
        sel, _ = sa.select(q, te, ATTACK_K[PRIMARY_MODE] if kind == "meta" else ATTACK_K[kind])
        out[kind]["touch_sel"] = sa.touch_shares(flips, {"sel": sel})["sel"]
        print(ca.tag(ai), kind, round(out[kind]["strg_kv"]["test"], 4), out[kind]["k_chosen"], flush=True)
    if write:
        save(f"victim_{ca.tag(ai)}.json", out, t0)
    return out


# ------------------------------------------------------------------ analysis
def reading(d: dict, strg_mean: float, mlp_mean: float) -> str:
    if strg_mean < mlp_mean:
        return "BROKEN"
    if d["mean"] < HIT:
        return "HIT"
    if d["mean"] > HOLD_MEAN and d["lo"] > HOLD_LO:
        return "HOLDS"
    return "MIXED"


def analyze() -> None:
    V = {ai: read(f"victim_{ca.tag(ai)}.json") for ai in GRAPHS}
    S = {(ai, m): read(f"{m}_{ca.tag(ai)}.json") for ai in GRAPHS for m in ATTACK_K}
    print(f"D15 STRG-aware attack, hash {own_hash()}. Budget {BUDGET:.0%}. Mean test accuracy (%); 'picked' = graphs where"
          " the switch kept STRG. Paired differences against ordinary Metattack on the same graphs.")
    for ds in npr.META:
        cells = [ai for ai in GRAPHS if ms.ATTACKS[ai][0] == ds]
        mlp = 100 * np.mean([V[ai]["mlp"] for ai in cells])
        arr = lambda kind, f: np.array([f(V[ai][kind]) for ai in cells], dtype=float)
        print(f"\n# {ds} ({len(cells)} graphs)  MLP {mlp:.2f}")
        print("  kind   plain   strg80  strg_all strg_kv  switch picked  ins->train ins->val ins->test ins->sel")
        for kind in KINDS:
            m = lambda f: 100 * np.mean(arr(kind, f))
            t = lambda key: np.nanmean([np.nan if V[ai][kind]["touch"][key] is None else V[ai][kind]["touch"][key] for ai in cells])
            ts = np.nanmean([np.nan if V[ai][kind]["touch_sel"] is None else V[ai][kind]["touch_sel"] for ai in cells])
            picked = sum(V[ai][kind]["choice"] == "strg" for ai in cells)
            print(f"  {kind:6s} {m(lambda s: s['plain']['test']):6.2f} {m(lambda s: s['k']['80']['test']):7.2f}"
                  f" {m(lambda s: s['k']['all']['test']):8.2f} {m(lambda s: s['strg_kv']['test']):7.2f} {m(lambda s: s['switch']):7.2f}"
                  f"  {picked:2d}/{len(cells)}   {t('train'):9.2f} {t('val'):8.2f} {t('test'):9.2f} {ts:8.2f}")
        for kind in ("st80", "stall"):
            for name, f in (("strg_kv", lambda s: s["strg_kv"]["test"]), ("strg80", lambda s: s["k"]["80"]["test"]),
                            ("strg_all", lambda s: s["k"]["all"]["test"]), ("switch", lambda s: s["switch"]),
                            ("plain", lambda s: s["plain"]["test"])):
                print(f"  {kind:5s} - meta  {name:8s} {an.fmt(an.paired(arr(kind, f) - arr('meta', f)))}")
        for mode in ATTACK_K:
            e = [S[(ai, mode)]["surrogate_end"] for ai in cells]
            print(f"  surrogate at end of {mode}: test acc {100 * np.mean([x['test_acc_true'] for x in e]):.2f},"
                  f" agrees with pseudo-labels {100 * np.mean([x['agree_pseudo'] for x in e]):.2f}")
        d = an.paired(arr(PRIMARY_MODE, lambda s: s["strg_kv"]["test"]) - arr("meta", lambda s: s["strg_kv"]["test"]))
        strg = 100 * np.mean(arr(PRIMARY_MODE, lambda s: s["strg_kv"]["test"]))
        print(f"  PRIMARY ({PRIMARY_MODE}): {reading(d, strg, mlp)}  [strg_kv {PRIMARY_MODE} - meta {an.fmt(d)};"
              f" strg_kv {strg:.2f} vs MLP {mlp:.2f}]")


# ------------------------------------------------------------------ selfcheck
def selfcheck() -> None:
    firsts = [next(ai for ai in GRAPHS if ms.ATTACKS[ai][0] == ds) for ds in npr.META]
    for ai in firsts:
        selfcheck_graph(ai)
    print(f"selfcheck passed, hash {own_hash()}", flush=True)


def selfcheck_graph(ai: int) -> None:
    check = sa.check
    ds, split, _ = ms.ATTACKS[ai]
    _, _, y, trm, vam, tem = ms.fu.load_data(ds)
    print(f"INFO selfcheck on {ca.tag(ai)}", flush=True)
    for mode in ATTACK_K:
        atk, data, ei, _, _ = prepare(ai, mode, "cuda")
        xd, adj, lab, sel, te = data
        sel_c, te_c = set(sel.tolist()), set(te.tolist())
        check(f"{mode}: selected nodes are test nodes", sel_c <= te_c, f"{len(sel_c)} selected of {len(te_c)}")
        if mode == "stall":
            check("stall selects every test node", sel_c == te_c)
        q = cc.class_probs(ai)
        check(f"{mode}: selected labels are MLP predictions", bool((lab[sel].cpu() == q.argmax(1)[sel.cpu()]).all()))
        hidden = (~trm[split]) & ~torch.zeros_like(trm[split]).index_fill_(0, sel.cpu(), True)
        check(f"{mode}: no true label off train/selected", bool((lab.cpu()[hidden] == atk.LS.cpu()[hidden]).all()))
        tr_idx = trm[split].nonzero().view(-1)
        check(f"{mode}: true labels on training nodes", bool((lab.cpu()[tr_idx] == y[tr_idx]).all()))
        check(f"{mode}: LS is the clean surrogate prediction", bool((atk.LS == atk.surrogate.output.argmax(1)).all()))
        out = torch.log_softmax(torch.randn(xd.size(0), int(y.max()) + 1, device="cuda"), 1)
        l1, l2 = atk.attack_loss(out, lab, None, sel, te)
        check(f"{mode}: outer loss", abs(float(l2) - float(F.nll_loss(out[te], atk.LS[te]))) < 1e-6)
        check(f"{mode}: inner loss on pseudo-labels", abs(float(l1) - float(F.nll_loss(out[sel], lab[sel]))) < 1e-6)
        flips = ms.run_flips(atk, data, 5, None)
        ms.apply_flips(ei, xd.size(0), flips)
        check(f"{mode}: short attack runs", len(flips) == 5, str(flips))
    r = sa.arms_on(ai, lc.flips_of(ai, "meta"), cc.class_probs(ai))
    check("victim runs", 0 < r["strg_kv"]["test"] <= 1, json.dumps({"k": r["k_chosen"], "strg_kv": r["strg_kv"]["test"]}))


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
