"""WikiCS second round; see protocol.md, "WikiCS second round".

wikics_attack.py is loaded unchanged (hash-checked through its own_hash) and used for data, tuning results, the MLP and
the attack builder (build). This wrapper only adds graphs and budgets:
  10% budget on the first round's 6 graphs (splits 0-2 x attack seeds 0-1), kinds meta and vatk;
  5% budget on 9 new graphs (splits 0-2 x attack seeds 2-4), kinds meta and vatk, so 15 graphs exist at 5%.
Seeds, surrogate, MLP and D16 construction are exactly wikics_attack.build's. No true test or validation label enters.
Text is MLP input only; the graph is never built or weighted from text.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/wikics2_attack.py --attack 0     # GPU: 0..29
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("wikics_attack", os.path.join(HERE, "wikics_attack.py"))
wk = importlib.util.module_from_spec(_spec)
sys.modules["wikics_attack"] = wk
_spec.loader.exec_module(wk)
ms = wk.ms

OUT = os.path.join(wk.OUT, "round2")
OLD = list(wk.GRAPHS)  # (split, a), a in 0-1
NEW = [(s, a) for s in wk.SPLITS for a in (2, 3, 4)]
wk.GRAPHS[:] = OLD + NEW  # build() and tag() look graphs up by index; the first 6 indices are unchanged
JOBS = [(kind, g, 0.10) for kind in wk.KINDS for g in range(len(OLD))] + \
       [(kind, g, 0.05) for kind in wk.KINDS for g in range(len(OLD), len(OLD) + len(NEW))]


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + wk.own_hash().encode()).hexdigest()[:16]


def name(kind: str, g: int, budget: float) -> str:
    return f"{kind}_b{int(round(100 * budget)):02d}_{wk.tag(g)}.json"


def flips_of(kind: str, g: int, budget: float) -> list:
    """Round-1 file for the first 6 graphs at 5%, else this round's file."""
    if budget == wk.BUDGET and g < len(OLD):
        return wk.flips_of(g, kind)
    with open(os.path.join(OUT, name(kind, g, budget))) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name(kind, g, budget)} comes from other code")
    return blob["flips"]


def run_attack(j: int, threads: int) -> None:
    torch.set_num_threads(threads)
    kind, g, budget = JOBS[j]
    t0 = time.time()
    atk, data, ei, sur_acc = wk.build(g, kind, "cuda")
    total = ms.n_flips(ei, budget)
    os.makedirs(OUT, exist_ok=True)
    ckpt = os.path.join(OUT, name(kind, g, budget) + ".ckpt")
    if os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)
    blob = {"hash": own_hash(), "seconds": round(time.time() - t0, 1), "flips": flips, "kind": kind, "budget": budget,
            "graph": wk.tag(g), "surrogate_test_acc": sur_acc, "gpu": torch.cuda.get_device_name()}
    if budget == 0.10 and g < len(OLD):  # the 5% run should be this run's prefix (greedy, budget-independent)
        old = [tuple(f) for f in wk.flips_of(g, kind)]
        blob["prefix_matches_round1"] = [tuple(f) for f in flips[: len(old)]] == old
    path = os.path.join(OUT, name(kind, g, budget))
    with open(path + ".tmp", "w") as f:
        json.dump(blob, f)
    os.replace(path + ".tmp", path)
    os.remove(ckpt)
    print(f"done {name(kind, g, budget)} prefix_match={blob.get('prefix_matches_round1')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", type=int, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run_attack(args.attack, args.threads)


if __name__ == "__main__":
    main()
