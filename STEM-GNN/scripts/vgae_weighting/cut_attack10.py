"""Diagnostic D8b: D8's cut-aware Metattack with the attacker refitting every 10 flips instead of every 100.

Everything else is D8's code (cut_attack.py), loaded unchanged; this wrapper only sets REFIT = 10, its own output
folder and its own code hash. Run only if D8 reads HOLDS on at least one dataset (pre-registered, D8b section).

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/cut_attack10.py --selfcheck        # GPU node
  python STEM-GNN/scripts/vgae_weighting/cut_attack10.py --attack 0          # GPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/cut_attack10.py --victim 0          # CPU: 0..29
  python STEM-GNN/scripts/vgae_weighting/cut_attack10.py --analyze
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

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ca = _load("cut_attack", "cut_attack.py")
D8_HASH = ca.own_hash()
D8_OUT = ca.OUT
ms, an, oc = ca.ms, ca.an, ca.oc

REFIT = 10


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + D8_HASH.encode()).hexdigest()[:16]


# D8's functions read these module globals at call time, so they now save, read and refit as D8b.
ca.REFIT = REFIT
ca.OUT = os.path.join(ms.fu.OUT, "cut_attack10")
ca.own_hash = own_hash


def read_d8(name: str) -> dict:
    with open(os.path.join(D8_OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != D8_HASH:
        raise SystemExit(f"D8 {name} comes from other code")
    return blob


def compare() -> None:
    """D8b's own reading (ca.analyze, run first, prints the D8-style table for D8b), then refit-100 vs refit-10."""
    cells = lambda ds: [ai for ai in ca.JOBS if ms.ATTACKS[ai][0] == ds]
    arr = lambda xs: np.array(xs, dtype=float)
    print(f"\n## D8b vs D8: the same cut-aware attack refitting every 10 vs every 100 flips. hash {own_hash()}")
    for ds in ca.npr.META:
        cut = lambda read, kind: arr([read(f"victim_{ca.tag(ai)}.json")[kind]["acc"]["cosN_cut"] for ai in cells(ds)])
        plain = lambda read: arr([read(f"victim_{ca.tag(ai)}.json")["aware"]["acc"]["plain"] for ai in cells(ds)])
        surv = lambda read: np.mean([read(f"victim_{ca.tag(ai)}.json")["aware"]["inserted_surviving_cut"] for ai in cells(ds)])
        still = lambda read: np.mean([b["refits"][-1]["fakes_still_passing"] for b in (read(f"aware_{ca.tag(ai)}.json") for ai in cells(ds))
                                      if b["refits"][-1]["fakes_still_passing"] is not None])
        print(f"{ds}: cosN cut refit-100 {100 * cut(read_d8, 'aware').mean():.2f}  refit-10 {100 * cut(ca.read, 'aware').mean():.2f}"
              f"  (refit-100 - refit-10 {an.fmt(an.paired(cut(read_d8, 'aware') - cut(ca.read, 'aware')))})")
        print(f"  plain SAGE refit-100 {100 * plain(read_d8).mean():.2f}  refit-10 {100 * plain(ca.read).mean():.2f}")
        print(f"  inserted surviving the defence's cut: refit-100 {surv(read_d8):.3f}  refit-10 {surv(ca.read):.3f}")
        print(f"  earlier insertions still passing at the last refit: refit-100 {still(read_d8):.3f}  refit-10 {still(ca.read):.3f}")


def selfcheck() -> None:
    t_all = time.time()
    ca.check("wrapper settings", ca.REFIT == 10 and ca.OUT.endswith("cut_attack10") and ca.own_hash() == own_hash())
    v = ca.run_victim(0, kinds=("meta",))
    ca.check("ordinary graph reproduces D7 and A16 exactly", all(g <= oc.EXACT for g in v["repro"].values()), json.dumps(v["repro"]))
    t0 = time.time()
    blob = ca.run_attack(0, limit=200)
    ok = len(blob["flips"]) == 200 and blob["changed"] <= 200 and len(blob["refits"]) == 20 \
        and all(q >= ca.CUT - ca.P_TOL for q in blob["insert_p"])
    stills = [r["fakes_still_passing"] for r in blob["refits"] if r["fakes_still_passing"] is not None]
    ca.check("short attack: 200 flips in 20 refits, every new insertion had attacker P >= 0.5", ok,
             f"inserted {len(blob['insert_p'])} min P {min(blob['insert_p'], default=None)} still passing per refit "
             f"{[round(s, 2) for s in stills]} {time.time() - t0:.0f}s")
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
        ca.analyze()
        compare()
    elif args.attack is not None:
        ca.run_attack(args.attack)
    elif args.victim is not None:
        ca.run_victim(args.victim)


if __name__ == "__main__":
    main()
