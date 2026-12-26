"""Diagnostic D18: D16's vote-aware Metattack aimed at voteQ, the vote whose text member is the Qwen-augmented MLP
(mlpQ); see protocol.md, D18.

Identical to d17_attack.py except that mlpQ replaces mlpD: inner training labels on every test node = mlpQ
predictions; M = mlpQ predictions; R / W split by mlpQ against LS. mlpQ = stage2.fit_mlp on [text features,
L2-normalised Qwen2.5-1.5B features], seed 52_000_000 + ai, training nodes one-hot (as scratch_checks/abst_check
qwen_probs on Cora). No true test or validation label enters the attack. The surrogate and the graph are unchanged;
Qwen features enter only through mlpQ. Text is model input only; the graph is never built from text.
Graphs whose dataset has no Qwen feature file are refused. Victims: scratch_checks/d18_check.py (kind "qatk").

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/d18_attack.py --selfcheck     # GPU node
  python STEM-GNN/scripts/vgae_weighting/d18_attack.py --attack 0      # GPU: index into GRAPHS (0..29)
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

OUT = os.path.join(ms.fu.OUT, "d18_attack")
GRAPHS = list(va.GRAPHS)
KIND = "qatk"
RESULTS = os.path.join(HERE, "..", "..", "..", "experiments", "llm-robustness", "results")
QWEN = {"cora": os.path.join(RESULTS, "qwen_features_Qwen2.5-1.5B-Instruct.pt"),
        "citeseer": os.path.join(RESULTS, "qwen_features_citeseer_Qwen2.5-1.5B-Instruct.pt")}
TEXTS = {"cora": ms.fu.fx.CORA, "citeseer": ms.fu.DATA.get("citeseer")}


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + va.own_hash().encode()).hexdigest()[:16]


def qwen_features(ds: str, n: int) -> torch.Tensor:
    if ds not in QWEN or not os.path.exists(QWEN[ds]):
        raise SystemExit(f"no Qwen feature file for {ds}")
    blob = torch.load(QWEN[ds], weights_only=False)
    texts = list(torch.load(TEXTS[ds], weights_only=False).raw_texts)
    if blob["meta"]["text_hash"] != hashlib.sha256("\x00".join(texts).encode()).hexdigest():
        raise SystemExit(f"Qwen node order for {ds} does not match the dataset texts")
    if blob["features"].size(0) != n:
        raise SystemExit(f"Qwen features for {ds}: {blob['features'].size(0)} rows, graph has {n} nodes")
    return F.normalize(blob["features"].float(), dim=-1)


def qwen_probs(ai: int) -> torch.Tensor:
    """mlpQ probabilities; training nodes get their one-hot labels."""
    ds, split, _ = ms.ATTACKS[ai]
    x, _, y, trm, vam, _ = ms.fu.load_data(ds)
    feats = torch.cat([x.float(), qwen_features(ds, x.size(0))], 1)
    with torch.enable_grad():
        model = cc.s2.fit_mlp(feats, y, trm[split], vam[split], 52_000_000 + ai)
    with torch.no_grad():
        q = F.softmax(model(feats), dim=-1).double()
    q[trm[split]] = F.one_hot(y[trm[split]], q.size(1)).double()
    return q


def prepare(ai: int, device: str) -> tuple:
    atk, data, ei, sur_acc, yd = st.prepare(ai, "stall", device)
    atk.__class__ = va.vote_class(type(atk))
    xd, adj, lab, sel, te = data
    mq = qwen_probs(ai).argmax(1).to(device)
    lab = lab.clone()
    lab[sel] = mq[sel]  # stall: sel is every test node
    agree = mq[te] == atk.LS[te]
    atk.M, atk.R, atk.W = mq, te[agree], te[~agree]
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


def selfcheck(datasets: list) -> None:
    check = sa.check
    for ds in datasets:
        ai = next(a for a in GRAPHS if ms.ATTACKS[a][0] == ds)
        print(f"INFO selfcheck on {ca.tag(ai)}", flush=True)
        atk, data, ei, _, _ = prepare(ai, "cuda")
        xd, adj, lab, sel, te = data
        mq = qwen_probs(ai)
        x, _, y, trm, vam, _ = ms.fu.load_data(ds)
        split = ms.ATTACKS[ai][1]
        te_c = te.cpu()
        abst = os.path.expanduser(f"~/stem-llm/scratch_checks/abst_out/{ca.tag(ai)}_clean.json")
        if ds == "cora" and os.path.exists(abst):
            with open(abst) as f:
                saved = json.load(f)["pred"]["mlpQ"]
            check("mlpQ matches abst_check's mlpQ (test labels)", mq.argmax(1)[te_c].tolist() == saved)
        r, w, t = set(atk.R.tolist()), set(atk.W.tolist()), set(te.tolist())
        check("R and W split the test nodes", r | w == t and not (r & w), f"R {len(r)} W {len(w)} TE {len(t)}")
        check("M is mlpQ's prediction", bool((atk.M.cpu() == mq.argmax(1)).all()))
        check("inner labels on test nodes are mlpQ's", set(sel.tolist()) == t and bool((lab[sel].cpu() == mq.argmax(1)[sel.cpu()]).all()))
        tr_idx = trm[split].nonzero().view(-1)
        check("true labels on training nodes", bool((lab.cpu()[tr_idx] == y[tr_idx]).all()))
        n_diff = int((mq.argmax(1)[te_c] != cc.class_probs(ai).argmax(1)[te_c]).sum())
        print(f"INFO mlpQ differs from the plain MLP on {n_diff} test nodes", flush=True)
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
    parser.add_argument("--datasets", default="cora", help="comma-separated, for --selfcheck")
    parser.add_argument("--attack", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck(args.datasets.split(","))
    elif args.attack is not None:
        run_attack(args.attack)
    else:
        parser.error("pass --selfcheck or --attack")


if __name__ == "__main__":
    main()
