"""Diagnostics D20 and D19s; see protocol.md, "D20 and stronger D19".

fatk (D20): the attack aimed at the edge-drop + Qwen-7B vote (voteQ7d). D18's vote-aware Metattack with mlpQ7 in place
      of mlpQ (inner labels on test nodes, M, and the R / W split all from the Qwen2.5-7B MLP), plus D19's outer loss on
      the mean softmax over 8 random keep-0.5 subgraphs. d18_attack.py and drop_attack.py are loaded unchanged; only
      d18_attack's QWEN paths are pointed at the 7B feature files (model name checked).
e32 (D19s): D19 unchanged except 32 random subgraphs per flip instead of 8 (strength check of D19).
No true test or validation label enters either attack. Text appears only as MLP input; the graph is never built from text.
Victims are scored by scratch_checks/d20_check.py.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/d20_attack.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/d20_attack.py --kind fatk --attack 0      # GPU: 0..29
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


da = _load("drop_attack", "drop_attack.py")
q7 = _load("d18_attack_q7", "d18_attack.py")
MODEL7 = "Qwen2.5-7B-Instruct"
q7.QWEN = {"cora": os.path.join(q7.RESULTS, f"qwen_features_{MODEL7}.pt"),
           "citeseer": os.path.join(q7.RESULTS, f"qwen_features_citeseer_{MODEL7}.pt")}
va, st, sa = da.va, da.st, da.sa
cc, ca, ms, npr, vm = da.cc, da.ca, da.ms, da.npr, da.vm

OUT = os.path.join(ms.fu.OUT, "d20_attack")
GRAPHS = list(da.GRAPHS)
KINDS = {"fatk": 8, "e32": 32}  # kind -> EOT samples
# d18_attack re-executes its own copies of the attack modules, so its Metattack class is a different object from
# drop_attack's. Each kind therefore uses the module stack that built its attack: drop_attack's vm (only its class
# check and normalize_adj_tensor, identical code) is pointed at that stack, and surrogate_end comes from the same stack.
STACK = {"fatk": q7, "e32": va}
_DA_VM = da.vm


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + (da.own_hash() + q7.own_hash()).encode()).hexdigest()[:16]


def feature_check() -> dict:
    """Model name recorded in each 7B feature file, and the files' sha256 prefixes."""
    out = {}
    for ds, path in q7.QWEN.items():
        model = torch.load(path, weights_only=False)["meta"]["model"]
        if not model.endswith(MODEL7):
            raise SystemExit(f"{path} records model {model}, expected {MODEL7}")
        with open(path, "rb") as f:
            out[ds] = hashlib.sha256(f.read()).hexdigest()[:16]
    return out


def prepare(ai: int, kind: str, device: str) -> tuple:
    da.EOT_SAMPLES = KINDS[kind]
    da.vm = q7.ms.vm if kind == "fatk" else _DA_VM
    if kind == "fatk":
        atk, data, ei, sur_acc, yd = q7.prepare(ai, device)  # vote class, M / R / W / inner labels from mlpQ7
    else:
        atk, data, ei, sur_acc, yd = va.prepare(ai, device)  # as D19
    atk.__class__ = da.drop_class(type(atk))
    return atk, data, ei, sur_acc, yd


def save(name: str, blob: dict, t0: float) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    seconds = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": seconds, **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name} {seconds}s", flush=True)


def flips_of(ai: int, kind: str) -> list:
    with open(os.path.join(OUT, f"{kind}_{ca.tag(ai)}.json")) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{kind}_{ca.tag(ai)}.json comes from other code")
    return blob["flips"]


def run_attack(kind: str, j: int) -> None:
    ai = GRAPHS[j]
    t0 = time.time()
    feats = feature_check()
    atk, data, ei, sur_acc, yd = prepare(ai, kind, "cuda")
    total = ms.n_flips(ei, st.BUDGET)
    ckpt = os.path.join(OUT, f"{kind}_{ca.tag(ai)}.ckpt")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)  # validates every flip
    blob = {"flips": flips, "kind": kind, "eot_samples": KINDS[kind], "features": feats, "surrogate_test_acc": sur_acc,
            "n_R": int(atk.R.numel()), "n_W": int(atk.W.numel()), "surrogate_end": STACK[kind].st.surrogate_end(atk, data, yd),
            "gpu": torch.cuda.get_device_name()}
    save(f"{kind}_{ca.tag(ai)}.json", blob, t0)
    os.remove(ckpt)


def selfcheck() -> None:
    check = sa.check
    print(f"INFO 7B feature files {feature_check()}", flush=True)
    for ds in npr.META:
        ai = next(a for a in GRAPHS if ms.ATTACKS[a][0] == ds)
        print(f"INFO selfcheck on {ca.tag(ai)}", flush=True)
        for kind in KINDS:
            atk, data, ei, _, _ = prepare(ai, kind, "cuda")
            xd, adj, lab, sel, te = data
            check(f"{kind}: EOT samples", da.EOT_SAMPLES == KINDS[kind])
            check(f"{kind}: drop-aware class", type(atk).__name__.startswith("DropAware"))
            if kind == "fatk":
                m7 = q7.qwen_probs(ai).argmax(1)
                check("fatk: M is mlpQ7's prediction", bool((atk.M.cpu() == m7).all()))
                check("fatk: inner labels on test nodes are mlpQ7's", bool((lab[sel].cpu() == m7[sel.cpu()]).all()))
                n_diff = int((m7[te.cpu()] != cc.class_probs(ai).argmax(1)[te.cpu()]).sum())
                print(f"INFO mlpQ7 differs from the plain MLP on {n_diff} test nodes", flush=True)
            else:
                ref, _, _, _, _ = va.prepare(ai, "cuda")
                check("e32: same M / R / W as D16", bool((atk.M == ref.M).all()) and torch.equal(atk.R, ref.R))
            r, w, t = set(atk.R.tolist()), set(atk.W.tolist()), set(te.tolist())
            check(f"{kind}: R and W split the test nodes", r | w == t and not (r & w))
            flips = ms.run_flips(atk, data, 3, None)
            ms.apply_flips(ei, xd.size(0), flips)
            check(f"{kind}: short attack runs", len(flips) == 3, str(flips))
    print(f"selfcheck passed, hash {own_hash()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--kind", choices=sorted(KINDS))
    parser.add_argument("--attack", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.selfcheck:
        selfcheck()
    elif args.attack is not None and args.kind:
        run_attack(args.kind, args.attack)
    else:
        parser.error("pass --selfcheck, or --kind and --attack")


if __name__ == "__main__":
    main()
