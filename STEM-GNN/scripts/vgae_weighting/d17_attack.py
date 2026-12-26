"""Diagnostic D17: D16's vote-aware Metattack with the 5-seed text MLP (mlpD) in place of the single MLP; see protocol.md, D17.

Identical to vote_attack.py except: inner training labels on every test node = mlpD predictions; M = mlpD predictions;
R / W split by mlpD against LS. mlpD = mean softmax of stage2.fit_mlp over seeds 52_000_000 + ai + 1_000_003 s (s = 0..4),
training nodes one-hot (as scratch_checks/def_check.mlp_ensemble). No true test or validation label enters the attack.
Victims are scored by scratch_checks/d17_check.py (kind "datk"). Text appears only as MLP input.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/d17_attack.py --selfcheck     # GPU node
  python STEM-GNN/scripts/vgae_weighting/d17_attack.py --attack 0      # GPU: 0..29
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


va = _load("vote_attack", "vote_attack.py")
st, sa = va.st, va.sa
cc, ca, ms, npr = va.cc, va.ca, va.ms, va.npr

OUT = os.path.join(ms.fu.OUT, "d17_attack")
GRAPHS = list(va.GRAPHS)
KIND = "datk"
MLP_SEEDS, MLP_SEED_STEP = 5, 1_000_003


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + va.own_hash().encode()).hexdigest()[:16]


def mlp_ensemble(ai: int) -> torch.Tensor:
    ds, split, _ = ms.ATTACKS[ai]
    x, _, y, trm, vam, _ = ms.fu.load_data(ds)
    qs = []
    for s in range(MLP_SEEDS):
        with torch.enable_grad():
            model = cc.s2.fit_mlp(x, y, trm[split], vam[split], 52_000_000 + ai + MLP_SEED_STEP * s)
        with torch.no_grad():
            qs.append(F.softmax(model(x), dim=-1).double())
    q = torch.stack(qs).mean(0)
    tr = trm[split]
    q[tr] = F.one_hot(y[tr], q.size(1)).double()
    return q


def prepare(ai: int, device: str) -> tuple:
    atk, data, ei, sur_acc, yd = st.prepare(ai, "stall", device)
    atk.__class__ = va.vote_class(type(atk))
    xd, adj, lab, sel, te = data
    md = mlp_ensemble(ai).argmax(1).to(device)
    lab = lab.clone()
    lab[sel] = md[sel]  # stall: sel is every test node
    agree = md[te] == atk.LS[te]
    atk.M, atk.R, atk.W = md, te[agree], te[~agree]
    return atk, (xd, adj, lab, sel, te), ei, sur_acc, yd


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
        q0 = cc.class_probs(ai)
        md = mlp_ensemble(ai)
        x, _, y, trm, vam, _ = ms.fu.load_data(ds)
        split = ms.ATTACKS[ai][1]
        with torch.enable_grad():
            single_model = cc.s2.fit_mlp(x, y, trm[split], vam[split], 52_000_000 + ai)
        with torch.no_grad():
            single = F.softmax(single_model(x), -1).double()
        te_c = te.cpu()
        check("seed 0 alone reproduces class_probs (labels)", bool((single[te_c].argmax(1) == q0[te_c].argmax(1)).all()),
              f"max prob diff {float((single[te_c] - q0[te_c]).abs().max()):.2e}")
        r, w, t = set(atk.R.tolist()), set(atk.W.tolist()), set(te.tolist())
        check("R and W split the test nodes", r | w == t and not (r & w), f"R {len(r)} W {len(w)} TE {len(t)}")
        check("M is mlpD's prediction", bool((atk.M.cpu() == md.argmax(1)).all()))
        check("inner labels on test nodes are mlpD's", set(sel.tolist()) == t and bool((lab[sel].cpu() == md.argmax(1)[sel.cpu()]).all()))
        tr_idx = trm[split].nonzero().view(-1)
        check("true labels on training nodes", bool((lab.cpu()[tr_idx] == y[tr_idx]).all()))
        n_diff = int((md.argmax(1)[te.cpu()] != q0.argmax(1)[te.cpu()]).sum())
        print(f"INFO mlpD differs from the single MLP on {n_diff} test nodes", flush=True)
        out = torch.log_softmax(torch.randn(xd.size(0), int(lab.max()) + 1, device="cuda"), 1)
        _, l2 = atk.attack_loss(out, lab, None, sel, te)
        ref = (-(out[atk.R].gather(1, atk.LS[atk.R].view(-1, 1))).sum()
               + out[atk.W].gather(1, atk.M[atk.W].view(-1, 1)).sum()) / len(t)
        check("outer loss formula", abs(float(l2) - float(ref)) < 1e-4, f"{float(l2):.6f} vs {float(ref):.6f}")
        flips = ms.run_flips(atk, (xd, adj, lab, sel, te), 5, None)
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
