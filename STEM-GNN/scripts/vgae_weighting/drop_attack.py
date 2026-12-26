"""Diagnostic D19: D16's vote-aware Metattack made aware of random edge-drop at inference; see protocol.md, D19.

The defence under test (robust_check "drop") trains its members on the full graph and predicts with the mean softmax
over random subgraphs that keep each undirected edge with probability 0.5. D19 is vote_attack.py (same M, R, W, LS,
stall inner training, budget, surrogate) with ONE change: the outer loss is computed on the mean softmax over
EOT_SAMPLES random subgraphs of the modified graph (expectation over transformations, Athalye et al. 2018), drawn fresh
for every flip. Each subgraph multiplies the dense adjacency by a symmetric Bernoulli(KEEP) mask over all node pairs,
so an inserted edge is kept with the same probability as a real one, and its meta-gradient is weighted accordingly.
Inner training stays on the full modified graph, as the defence's training does.
No true test or validation label enters the attack. Text appears only as the MLP input; the graph is never built from text.
Victims are scored by scratch_checks/drop_check.py (kind "eatk").

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/drop_attack.py --selfcheck     # GPU node
  python STEM-GNN/scripts/vgae_weighting/drop_attack.py --attack 0      # GPU: 0..29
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
vm = ms.vm

OUT = os.path.join(ms.fu.OUT, "drop_attack")
GRAPHS = list(va.GRAPHS)
KIND = "eatk"
KEEP, EOT_SAMPLES = 0.5, 8  # KEEP matches robust_check DROP_KEEP


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + va.own_hash().encode()).hexdigest()[:16]


def drop_mask(n: int, device) -> torch.Tensor:
    """Symmetric 0/1 mask over node pairs, each undirected pair kept with probability KEEP."""
    upper = torch.triu((torch.rand(n, n, device=device) < KEEP).float(), diagonal=1)
    return upper + upper.t()


def eot_log_probs(atk, features, modified_adj) -> torch.Tensor:
    """log of the mean softmax over EOT_SAMPLES random subgraphs, with the inner-trained weights."""
    probs = 0
    for _ in range(EOT_SAMPLES):
        adj_norm = vm.normalize_adj_tensor(modified_adj * drop_mask(modified_adj.size(0), modified_adj.device), atk.exact_order)
        probs = probs + atk.forward_logits(features, adj_norm).exp()
    return (probs / EOT_SAMPLES).clamp_min(1e-12).log()


def drop_class(base: type) -> type:
    """Metattack.attack with the outer loss on the EOT mean softmax; inner training on the full modified graph."""
    if not issubclass(base, vm.Metattack):
        raise SystemExit("D19 needs exact Metattack (Cora, Citeseer)")

    class DropAware(base):
        def attack(self, features, ori_adj, labels, idx_train, idx_unlabeled, n_perturbations):
            for _ in range(n_perturbations):
                modified_adj = self.get_modified_adj(ori_adj)
                adj_norm = vm.normalize_adj_tensor(modified_adj, self.exact_order)
                self.inner_train(features, adj_norm, idx_train, labels)
                output = eot_log_probs(self, features, modified_adj)
                _, loss = self.attack_loss(output, labels, None, idx_train, idx_unlabeled)
                adj_grad = torch.autograd.grad(loss, self.adj_changes)[0]
                self.flip(self.get_adj_score(adj_grad, modified_adj), modified_adj)
            return self.get_modified_adj(ori_adj).detach()

    DropAware.__name__ = f"DropAware_{base.__name__}"
    return DropAware


def prepare(ai: int, device: str) -> tuple:
    atk, data, ei, sur_acc, yd = va.prepare(ai, device)
    atk.__class__ = drop_class(type(atk))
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
        ref_atk, _, _, _, _ = va.prepare(ai, "cuda")
        check("same M / R / W as D16", bool((atk.M == ref_atk.M).all()) and torch.equal(atk.R, ref_atk.R) and torch.equal(atk.W, ref_atk.W))
        m = drop_mask(xd.size(0), xd.device)
        check("mask symmetric, zero diagonal", bool((m == m.t()).all()) and float(m.diag().abs().sum()) == 0)
        pairs = m.size(0) * (m.size(0) - 1)
        rate = float(m.sum()) / pairs
        check("mask keep rate near KEEP", abs(rate - KEEP) < 0.01, f"{rate:.4f}")
        edges = adj > 0
        kept = float((m[edges]).mean())
        check("real edges kept near KEEP", abs(kept - KEEP) < 0.05, f"{kept:.4f}")
        with torch.enable_grad():
            modified = atk.get_modified_adj(adj)
            atk.inner_train(xd, vm.normalize_adj_tensor(modified, atk.exact_order), sel, lab)
            out = eot_log_probs(atk, xd, modified)
            check("EOT output is log-probabilities", bool(torch.allclose(out.exp().sum(1), torch.ones_like(out[:, 0]), atol=1e-4)))
            _, loss = atk.attack_loss(out, lab, None, sel, te)
            grad = torch.autograd.grad(loss, atk.adj_changes)[0]
        check("meta-gradient is finite and non-zero", bool(torch.isfinite(grad).all()) and float(grad.abs().sum()) > 0)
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
