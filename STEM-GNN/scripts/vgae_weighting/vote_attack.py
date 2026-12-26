"""Diagnostic D16: a Metattack aimed at the 3-way vote (plain, STRG, text MLP); see protocol.md, D16.

The attacker knows the vote and the MLP's exact predictions (M). Inner training is D15's stall (every test node carries
its MLP label). Outer loss, maximised, summed over test nodes and divided by their number:
  R = test nodes with M == LS:  + nll(out, LS)   (push STRG off the likely truth)
  W = test nodes with M != LS:  - nll(out, M)    (pull STRG onto the MLP's likely-wrong label)
LS = clean surrogate predictions (Metattack's self-training label). No true test or validation label enters the attack.
Victims are scored by the read-only check scratch_checks/abc_check.py (kind "vatk").
Text appears only as the MLP input; the graph is never built from text.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/vote_attack.py --selfcheck     # GPU node
  python STEM-GNN/scripts/vgae_weighting/vote_attack.py --attack 0      # GPU: 0..29
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


st = _load("strg_attack", "strg_attack.py")
sa = st.sa
cc, ca, ms, npr, fx = sa.cc, sa.ca, sa.ms, sa.npr, sa.fx

OUT = os.path.join(ms.fu.OUT, "vote_attack")
GRAPHS = list(sa.GRAPHS)
KIND = "vatk"
INNER_MODE = "stall"


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + st.own_hash().encode()).hexdigest()[:16]


def vote_class(base: type) -> type:
    """Outer loss: +nll vs LS on R, -nll vs M on W, divided by |TE|. Inner training as passed (D15 stall)."""

    class VoteAware(base):
        M = None  # MLP predictions, all nodes
        R = None  # test nodes where M == LS
        W = None  # test nodes where M != LS

        def attack_loss(self, output, labels, labels_st, idx_train, idx_unlabeled):
            loss_labeled = F.nll_loss(output[idx_train], labels[idx_train])
            n_te = self.R.numel() + self.W.numel()
            push = F.nll_loss(output[self.R], self.LS[self.R], reduction="sum")
            pull = F.nll_loss(output[self.W], self.M[self.W], reduction="sum") if self.W.numel() else output.sum() * 0
            return loss_labeled, (push - pull) / n_te

    VoteAware.__name__ = f"VoteAware_{base.__name__}"
    return VoteAware


def prepare(ai: int, device: str) -> tuple:
    atk, data, ei, sur_acc, yd = st.prepare(ai, INNER_MODE, device)
    atk.__class__ = vote_class(type(atk))
    q = cc.class_probs(ai)
    m = q.argmax(1).to(device)
    te = atk.TE
    agree = m[te] == atk.LS[te]
    atk.M, atk.R, atk.W = m, te[agree], te[~agree]
    return atk, data, ei, sur_acc, yd


def save(name: str, blob: dict, t0: float) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    seconds = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": seconds, **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name} {seconds}s", flush=True)


def flips_of(ai: int) -> list:
    with open(os.path.join(OUT, f"{KIND}_{ca.tag(ai)}.json")) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{KIND}_{ca.tag(ai)}.json comes from other code")
    return blob["flips"]


def run_attack(j: int) -> None:
    ai = GRAPHS[j]
    t0 = time.time()
    atk, data, ei, sur_acc, yd = prepare(ai, "cuda")
    total = ms.n_flips(ei, st.BUDGET)
    ckpt = os.path.join(OUT, f"{KIND}_{ca.tag(ai)}.ckpt")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)  # validates every flip
    blob = {"flips": flips, "surrogate_test_acc": sur_acc, "n_R": int(atk.R.numel()), "n_W": int(atk.W.numel()),
            "surrogate_end": st.surrogate_end(atk, data, yd), "gpu": torch.cuda.get_device_name()}
    save(f"{KIND}_{ca.tag(ai)}.json", blob, t0)
    os.remove(ckpt)


def selfcheck() -> None:
    check = sa.check
    for ds in npr.META:
        ai = next(a for a in GRAPHS if ms.ATTACKS[a][0] == ds)
        print(f"INFO selfcheck on {ca.tag(ai)}", flush=True)
        atk, data, ei, _, _ = prepare(ai, "cuda")
        xd, adj, lab, sel, te = data
        r, w, t = set(atk.R.tolist()), set(atk.W.tolist()), set(te.tolist())
        check("R and W split the test nodes", r | w == t and not (r & w), f"R {len(r)} W {len(w)} TE {len(t)}")
        check("W is non-empty", len(w) > 0)
        check("M is the MLP prediction", bool((atk.M.cpu() == cc.class_probs(ai).argmax(1)).all()))
        check("inner set is every test node (stall)", set(sel.tolist()) == t)
        out = torch.log_softmax(torch.randn(xd.size(0), int(lab.max()) + 1, device="cuda"), 1)
        _, l2 = atk.attack_loss(out, lab, None, sel, te)
        ref = (-(out[atk.R].gather(1, atk.LS[atk.R].view(-1, 1))).sum()
               + out[atk.W].gather(1, atk.M[atk.W].view(-1, 1)).sum()) / len(t)
        check("outer loss formula", abs(float(l2) - float(ref)) < 1e-4, f"{float(l2):.6f} vs {float(ref):.6f}")
        flips = ms.run_flips(atk, data, 5, None)
        ms.apply_flips(ei, xd.size(0), flips)
        check("short attack runs", len(flips) == 5, str(flips))
    print(f"selfcheck passed, hash {own_hash()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--attack", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.attack is not None:
        run_attack(args.attack)
    else:
        parser.error("pass --selfcheck or --attack")


if __name__ == "__main__":
    main()
