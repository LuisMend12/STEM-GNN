"""WikiCS, first round: tuning, Metattack and D16 at a 5% budget; see protocol.md, "WikiCS first round".

Graphs: WikiCS splits 0-2 (the dataset's train/val/test masks 0-2) x attack seeds 0-1 = 6 graphs, all evaluation.
Tuning (CPU): Optuna, 60 trials per split, plain GraphSAGE (uniform edge weights, no text-based weights), the same
  search space, training and sampler settings as tune_weights.py's "plain" arm, validation accuracy on the clean
  graph only (tune_weights averaged over graphs with injected fake edges; WikiCS has none of those yet).
  (Cora / Citeseer members used the cosB study's settings; WikiCS uses the plain study: disclosed.)
Attacks (GPU, exact Metattack with the study's linearised GCN surrogate, 5% of undirected edges):
  meta  ordinary Meta-Self (metattack_sage.build_attack's settings).
  vatk  D16: vote_attack.vote_class outer loss (R / W split of test nodes by the text MLP M vs the clean surrogate LS),
        D15 stall inner training (every test node carries M's label). No true test or validation label enters.
Text (the dataset's 384-dim node features) is the MLP input only; the graph is never built or weighted from text.
Victims are scored by scratch_checks/wikics_check.py.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/wikics_attack.py --tune 0          # CPU: splits 0..2
  python STEM-GNN/scripts/vgae_weighting/wikics_attack.py --selfcheck       # GPU
  python STEM-GNN/scripts/vgae_weighting/wikics_attack.py --attack 0        # GPU: 0..11 = kind x graph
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
import torch.nn.functional as F
from torch_geometric.utils import coalesce, to_undirected

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


va = _load("vote_attack", "vote_attack.py")
st, sa = va.st, va.sa
cc, ms = va.cc, va.ms
vm, fu, fx = ms.vm, ms.fu, ms.fx
tw = _load("tune_weights", "tune_weights.py")

DATA = os.path.join(HERE, "..", "..", "dataset", "data", "single_graph", "wikics", "wikics.pt")
OUT = os.path.join(fu.OUT, "wikics")
SPLITS, ATTACK_SEEDS = (0, 1, 2), (0, 1)
GRAPHS = list(itertools.product(SPLITS, ATTACK_SEEDS))  # (split, a)
KINDS = ("meta", "vatk")
JOBS = list(itertools.product(KINDS, range(len(GRAPHS))))
BUDGET = 0.05
N_TRIALS = 60
SEED = {"attack": 50_000_000, "victim": 51_000_000, "mlp": 52_500_000, "tune": 53_000_000}


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + (va.own_hash() + tw.own_hash()).encode()).hexdigest()[:16]


def seed_of(kind: str, split: int, a: int = 0) -> int:
    return SEED[kind] + 10 * split + a


def tag(g: int) -> str:
    split, a = GRAPHS[g]
    return f"wikics_s{split}_a{a}"


def load_data() -> tuple:
    """x, undirected edge index without self-loops, y, and the train / val / test masks of splits 0-2 (stacked)."""
    d = torch.load(DATA, weights_only=False)
    ei = coalesce(to_undirected(d.edge_index))
    ei = ei[:, ei[0] != ei[1]]
    masks = [torch.stack([torch.as_tensor(m).bool().view(-1) for m in d[k][: len(SPLITS)]]) for k in ("train_masks", "val_masks", "test_masks")]
    return (d.x.float(), ei, d.y.long().view(-1), *masks)


def make_cell(g: int, graph: torch.Tensor = None) -> tuple:
    x, ei, y, trm, vam, tem = load_data()
    split, a = GRAPHS[g]
    graph = ei if graph is None else graph
    return x, ei, y, ms.make_cell(x, graph, y, trm, vam, tem, split, seed_of("victim", split, a))


def mlp_probs(g: int) -> torch.Tensor:
    """class_cut.class_probs for WikiCS: text-only MLP softmax, training nodes one-hot."""
    x, _, y, trm, vam, _ = load_data()
    split, a = GRAPHS[g]
    with torch.enable_grad():
        model = cc.s2.fit_mlp(x, y, trm[split], vam[split], seed_of("mlp", split, a))
    with torch.no_grad():
        q = F.softmax(model(x), dim=-1).double()
    q[trm[split]] = F.one_hot(y[trm[split]], q.size(1)).double()
    return q


def save(name: str, blob: dict, t0: float) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path + ".tmp", "w") as f:
        json.dump({"hash": own_hash(), "seconds": round(time.time() - t0, 1), **blob}, f)
    os.replace(path + ".tmp", path)
    print(f"done {name}", flush=True)


def read(name: str) -> dict:
    with open(os.path.join(OUT, name)) as f:
        blob = json.load(f)
    if blob["hash"] != own_hash():
        raise SystemExit(f"{name} comes from other code")
    return blob


# ------------------------------------------------------------------ tuning (CPU)
def run_tune(split: int, threads: int) -> None:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(threads)
    t0 = time.time()
    x, ei, y, trm, vam, tem = load_data()
    cell = ms.make_cell(x, ei, y, trm, vam, tem, split, seed_of("tune", split))
    cell = {**cell, "te": torch.zeros_like(cell["te"])}  # the search never sees test nodes

    def objective(trial):
        return tw.train(cell, torch.ones(ei.size(1)), tw.suggest(trial, "plain"), False)[1]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed_of("tune", split), n_startup_trials=15,
                                                                                         multivariate=True))
    study.enqueue_trial(dict(tw.DEFAULTS))
    study.optimize(objective, n_trials=N_TRIALS)
    save(f"study_wikics_s{split}.json", {"best": study.best_params, "best_val": study.best_value, "n_trials": N_TRIALS,
                                         "trials": [{"params": t.params, "value": t.value} for t in study.trials]}, t0)


def best_cfg(split: int) -> dict:
    return read(f"study_wikics_s{split}.json")["best"]


# ------------------------------------------------------------------ attacks (GPU)
def build(g: int, kind: str, device: str) -> tuple:
    """metattack_sage.build_attack for WikiCS; for vatk also D16's vote class, M / R / W and stall inner labels."""
    x, ei, y, trm, vam, tem = load_data()
    split, a = GRAPHS[g]
    n, n_cls = x.size(0), int(y.max()) + 1
    fx.seed_all(seed_of("attack", split, a))
    xd, yd, adj = x.to(device), y.to(device), ms.dense_adj(ei, n, device)
    tr, vl = trm[split].nonzero().view(-1).to(device), vam[split].nonzero().view(-1).to(device)
    unlabeled = (~trm[split]).nonzero().view(-1).to(device)
    surrogate = vm.GCN(x.size(1), ms.SURROGATE_HID, n_cls, dropout=0, with_relu=False, with_bias=False).to(device)
    surrogate.fit(xd, adj, yd, tr, vl, patience=ms.SURROGATE_PATIENCE)
    atk = vm.Metattack(surrogate, n, device=device, lambda_=0).to(device)
    with torch.no_grad():
        sur_acc = fx.acc(surrogate.output, yd, tem[split].to(device))
    if kind == "meta":
        return atk, (xd, adj, yd, tr, unlabeled), ei, sur_acc
    te = tem[split].nonzero().view(-1).to(device)
    m = mlp_probs(g).argmax(1).to(device)
    ls = surrogate.output.argmax(1).detach()
    lab = st.attack_labels(ls, yd, tr, te, m)  # surrogate labels, true labels on training nodes, M on every test node
    atk.__class__ = va.vote_class(type(atk))
    agree = m[te] == ls[te]
    atk.LS, atk.TE, atk.M, atk.R, atk.W = ls, te, m, te[agree], te[~agree]
    return atk, (xd, adj, lab, te, te), ei, sur_acc


def flips_of(g: int, kind: str) -> list:
    return read(f"{kind}_{tag(g)}.json")["flips"]


def run_attack(j: int, threads: int) -> None:
    torch.set_num_threads(threads)
    kind, g = JOBS[j]
    t0 = time.time()
    atk, data, ei, sur_acc = build(g, kind, "cuda")
    total = ms.n_flips(ei, BUDGET)
    ckpt = os.path.join(OUT, f"{kind}_{tag(g)}.ckpt")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(ckpt):
        ms.resume(atk, torch.load(ckpt, weights_only=False))
        print(f"resumed at {len(atk.flips)} flips", flush=True)
    flips = ms.run_flips(atk, data, total, ckpt)
    ms.apply_flips(ei, data[0].size(0), flips)  # validates every flip
    blob = {"flips": flips, "kind": kind, "budget": BUDGET, "surrogate_test_acc": sur_acc, "gpu": torch.cuda.get_device_name()}
    if kind == "vatk":
        blob.update(n_R=int(atk.R.numel()), n_W=int(atk.W.numel()))
    save(f"{kind}_{tag(g)}.json", blob, t0)
    os.remove(ckpt)


def selfcheck() -> None:
    check = sa.check
    x, ei, y, trm, vam, tem = load_data()
    n = x.size(0)
    check("graph size", n == 11701 and ei.size(1) // 2 == 215603, f"{n} nodes, {ei.size(1) // 2} edges")
    for s in SPLITS:
        check(f"split {s} masks disjoint", not (trm[s] & vam[s]).any() and not (trm[s] & tem[s]).any() and not (vam[s] & tem[s]).any(),
              f"train {int(trm[s].sum())} val {int(vam[s].sum())} test {int(tem[s].sum())}")
    print(f"INFO budget {BUDGET}: {ms.n_flips(ei, BUDGET)} flips per attack", flush=True)
    for kind in KINDS:
        atk, data, ei2, _ = build(0, kind, "cuda")
        if kind == "vatk":
            xd, adj, lab, sel, te = data
            q = mlp_probs(0)
            r, w, t = set(atk.R.tolist()), set(atk.W.tolist()), set(te.tolist())
            check("vatk: R and W split the test nodes", r | w == t and not (r & w), f"R {len(r)} W {len(w)}")
            check("vatk: M is the MLP prediction", bool((atk.M.cpu() == q.argmax(1)).all()))
            check("vatk: inner labels on test nodes are M", bool((lab[te] == atk.M[te]).all()))
            tr_idx = trm[0].nonzero().view(-1)
            check("vatk: true labels on training nodes", bool((lab.cpu()[tr_idx] == y[tr_idx]).all()))
            print(f"INFO MLP test accuracy {float((q.argmax(1)[tem[0]] == y[tem[0]]).double().mean()):.4f}", flush=True)
        flips = ms.run_flips(atk, data, 3, None)
        ms.apply_flips(ei2, n, flips)
        check(f"{kind}: short attack runs", len(flips) == 3, str(flips))
    print(f"selfcheck passed, hash {own_hash()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", type=int, choices=SPLITS)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--attack", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.tune is not None:
        run_tune(args.tune, args.threads)
    elif args.selfcheck:
        selfcheck()
    elif args.attack is not None:
        run_attack(args.attack, args.threads)
    else:
        parser.error("pass --tune, --selfcheck or --attack")


if __name__ == "__main__":
    main()
