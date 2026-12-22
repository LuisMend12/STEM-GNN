"""Diagnostic D11: a pipeline-aware evasion attack on the hard cuts, Cora / Citeseer / Pubmed (descriptive).

Cells: Amendment 16 Part A's 39 (dataset, split, training seed) cells, same seeds and settings, 20% budget.
Arms, each trained once on the clean graph with its cut computed on the clean graph:
  plain     A16's plain SAGE (reproduces A16)
  cosN_cut  keep P(real) >= 0.5, per-node Bayesian model on the text cosine, refit on any graph the defence receives
  agN_cut   the same on D10's class agreement (text-only MLP)
  ag_cut    keep agreement >= 0.5 (fixed pair mask)
Attacks: A16's four PRBCD/GRBCD attacks through each wrapped model; for the cuts, a hard variant (coefficient = cut x m)
and a soft/BPDA variant (same forward pass, backward through sigmoid((score - 0.5) / T)); cosN/agN in two rounds (round 1
attacks the cut refit on round 0's most damaging graph). Worst-node accuracy over the union of all arms' attacks.
Text references.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/pipe_attack.py --selfcheck
  python STEM-GNN/scripts/vgae_weighting/pipe_attack.py --attack 0       # 0..155 = cell x arm
  python STEM-GNN/scripts/vgae_weighting/pipe_attack.py --score 0        # 0..38 = cell
  python STEM-GNN/scripts/vgae_weighting/pipe_attack.py --analyze
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import zlib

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


kc = _load("class_cut", "class_cut.py")
ca, npr, ms, tw, be, an, fx, ps, oc, s2 = kc.ca, kc.npr, kc.ms, kc.tw, kc.be, kc.an, kc.fx, kc.ps, kc.oc, kc.s2
fu = ms.fu

OUT = os.path.join(fu.OUT, "pipe_attack")
CELLS = list(ms.ADAPT)  # (dataset, split, training seed): Cora 15, Pubmed 9, Citeseer 15
ARMS = ("plain", "cosN_cut", "agN_cut", "ag_cut")
CUTS = ARMS[1:]
JOBS = [(c, arm) for c in range(len(CELLS)) for arm in ARMS]
ROUNDS = {"plain": 1, "cosN_cut": 2, "agN_cut": 2, "ag_cut": 1}
VARIANTS = {"plain": (False,), "cosN_cut": (False, True), "agN_cut": (False, True), "ag_cut": (False, True)}
CUT = 0.5
T_SOFT = 0.05
AHEAD = 2.0
SAME_MODEL_TOL = 1e-4


def own_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read() + kc.own_hash().encode()).hexdigest()[:16]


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


def cell_tag(c: int) -> str:
    ds, split, si = CELLS[c]
    return f"{ds}_s{split}_{si}"


# ------------------------------------------------------------------ the defence's scores and cuts
class Defence:
    """Everything a cell's defences compute from text, training labels and the graph they receive."""

    def __init__(self, c: int):
        ds, split, si = CELLS[c]
        self.x, self.ei, self.y, trm, vam, tem = fu.load_data(ds)
        self.n = self.x.size(0)
        self.seed = ms.seed_of("adapt", ds, split, si)
        self.cell = ms.make_cell(self.x, self.ei, self.y, trm, vam, tem, split, self.seed)
        self.train_mask = trm[split]
        self.best = ms.best_settings(ds, split)
        model = s2.fit_mlp(self.x, self.y, trm[split], vam[split], 57_000_000 + self.seed)
        with torch.no_grad():
            q = F.softmax(model(self.x), dim=-1).double()
        q[self.train_mask] = F.one_hot(self.y[self.train_mask], q.size(1)).double()
        self.q = q
        self.fits = {}

    def score(self, kind: str, ei: torch.Tensor) -> np.ndarray:
        if kind == "cos":
            return be.text_score(self.x, ei).double().numpy()
        return (self.q[ei[0]] * self.q[ei[1]]).sum(1).numpy()

    def fit(self, kind: str, graph: torch.Tensor) -> tuple:
        """Per-node Bayesian curves on this graph. Seeds depend only on the edge set (white-box attacker)."""
        und = torch.tensor(sorted(pairs(graph)), dtype=torch.long).t()  # canonical: same edge set, same fit
        key = (kind, zlib.crc32(und.numpy().astype(np.int64).tobytes()))
        if key not in self.fits:
            graph = torch.cat([und, und.flip(0)], 1)
            mask, _ = be.undirected_view(graph, self.n)
            g = key[1] % 100_000_000 + (50_000_000 if kind == "ag" else 0)
            u, v = ps.random_pairs(ps.adjacency(graph, self.n), tw.N_PAIRS, 300_000_000 + g)
            s = self.score(kind, graph[:, mask])
            null = self.score(kind, torch.from_numpy(np.stack([u, v])))
            groups = npr.edge_groups((graph[0][mask], graph[1][mask]), self.train_mask)
            p, _ = npr.grouped_posterior(s, null, groups, 3_000_000_000 + g)
            pooled = ca.curve(s, p)
            self.fits[key] = [ca.curve(s[groups == k], p[groups == k]) if (groups == k).any() else pooled for k in range(npr.N_GROUPS)]
        return self.fits[key]

    def lookup(self, kind: str, curves: list, ei: torch.Tensor) -> np.ndarray:
        s = self.score(kind, ei)
        t = self.train_mask.long()
        g = (t[ei[0]] + t[ei[1]]).numpy()
        out = np.empty(len(s))
        for k, (xs, ys) in enumerate(curves):
            sel = g == k
            out[sel] = np.interp(s[sel], xs, ys)
        return out


class Keeper:
    """Score and 0/1 cut of one arm for any edge list, with the Bayesian curves fitted on a reference graph."""

    def __init__(self, d: Defence, arm: str, graph: torch.Tensor):
        self.d, self.arm = d, arm
        self.kind = "cos" if arm == "cosN_cut" else "ag"
        self.curves = d.fit(self.kind, graph) if arm in ("cosN_cut", "agN_cut") else None

    def __call__(self, ei: torch.Tensor) -> np.ndarray:
        if self.curves is None:
            return self.d.score("ag", ei)
        return self.d.lookup(self.kind, self.curves, ei)


class CutSAGE(ms.EvasionSAGE):
    """The trained cut model (node normalisation) with its cut recomputed for any edge list.
    Hard: coefficient = cut * m. Soft: a smooth stand-in, coefficient = sigmoid((score - 0.5) / T) * m, which the soft
    attacks optimise; every graph is scored on the hard cut."""

    def __init__(self, in_dim, hid, out_dim, keeper: Keeper, scale: float):
        super().__init__(in_dim, hid, out_dim, None, 0.0, 1.0, scale, True)
        self.keeper, self.soft = keeper, False

    def _coeff_mass(self, x, edge_index, edge_weight):
        m = torch.ones(edge_index.size(1), device=edge_index.device) if edge_weight is None else edge_weight
        with torch.no_grad():
            score = torch.from_numpy(self.keeper(edge_index.cpu())).to(device=m.device, dtype=m.dtype)
            hard = (score >= CUT).float() / self.scale
        if not self.soft:
            return hard * m, None
        return torch.sigmoid((score - CUT) / T_SOFT) / self.scale * m, None


def train_arm(d: Defence, arm: str) -> tuple:
    """Train on the clean graph; return the wrapped model and its validation accuracy."""
    x, cell = d.x, d.cell
    if arm == "plain":
        cfg = d.best["plain"]
        fixed, val = tw.train(cell, torch.ones(d.ei.size(1)), cfg, False)
        model = ms.EvasionSAGE(x.size(1), cfg["hidden"], cell["n_cls"], lambda xx, e: torch.ones(e.size(1)), 1.0, 1.0, 1.0, False)
    else:
        cfg = d.best["cosB"]
        keeper = Keeper(d, arm, d.ei)
        w = torch.from_numpy((keeper(d.ei) >= CUT).astype(np.float32))
        fixed, val = tw.train(cell, w, cfg, True)
        model = CutSAGE(x.size(1), cfg["hidden"], cell["n_cls"], keeper, w.mean().item())
    model.load_state_dict({k: v for k, v in fixed.state_dict().items() if k not in ("weight", "mass")})
    model.dropout = cfg["dropout"]
    model.eval()
    with torch.no_grad():
        gap = (model(x, d.ei) - fixed(x, d.ei)).abs().max().item()
    if gap > SAME_MODEL_TOL:
        raise RuntimeError(f"wrapped {arm} differs from the trained model by {gap}")
    return model, val


def right_on(d: Defence, model, arm: str, graph: torch.Tensor) -> torch.Tensor:
    """Test nodes the arm gets right on this graph, with the defence refit on the graph it receives."""
    if arm != "plain":
        model.keeper = Keeper(d, arm, graph)
        model.soft = False
    with torch.no_grad():
        return (model(d.x, graph).argmax(-1) == d.y)[d.cell["te"]]


# ------------------------------------------------------------------ graphs as edits
def pairs(graph: torch.Tensor) -> set:
    return set(map(tuple, graph[:, graph[0] < graph[1]].t().tolist()))


def edits(clean: torch.Tensor, pert: torch.Tensor) -> dict:
    a, b = pairs(clean), pairs(pert)
    return {"added": sorted(b - a), "removed": sorted(a - b)}


def rebuild(clean: torch.Tensor, e: dict) -> torch.Tensor:
    keep = pairs(clean) - set(map(tuple, e["removed"])) | set(map(tuple, e["added"]))
    und = torch.tensor(sorted(keep), dtype=torch.long).t()
    return torch.cat([und, und.flip(0)], 1)


# ------------------------------------------------------------------ attack job
def attack_seed(d: Defence, arm: str, off: int, rnd: int, soft: bool) -> int:
    if arm == "plain":
        return d.seed + off  # A16's seeds
    return d.seed + off + 1000 * (1 + CUTS.index(arm)) + 200 * rnd + 100 * int(soft)


def run_attack(j: int, attacks: tuple = None, write: bool = True) -> dict:
    c, arm = JOBS[j]
    t0 = time.time()
    d = Defence(c)
    model, val = train_arm(d, arm)
    te = d.cell["te"].nonzero().view(-1)
    budget = ms.n_flips(d.ei, ms.PRIMARY)
    graphs, ref, rounds = {}, d.ei, []
    for rnd in range(ROUNDS[arm]):
        if arm != "plain":
            model.keeper = Keeper(d, arm, ref)
        made = {}
        for name, off, mode, loss, lr in (attacks or ms.OWN_ATTACKS):
            for soft in VARIANTS[arm]:
                if arm != "plain":
                    model.soft = soft
                pert = fu.prbcd_strong(model, d.x, d.ei, d.y, te, budget, attack_seed(d, arm, off, rnd, soft), mode, loss, lr)
                e = edits(d.ei, pert)
                if len(e["added"]) + len(e["removed"]) > budget:
                    raise RuntimeError(f"{arm}/{name}: {len(e['added']) + len(e['removed'])} edits > budget {budget}")
                made[f"{arm}/r{rnd}/{name}/{'soft' if soft else 'hard'}"] = (pert, e)
        accs = {g: right_on(d, model, arm, p).float().mean().item() for g, (p, _) in made.items()}
        rounds.append(accs)
        graphs.update({g: e for g, (_, e) in made.items()})
        ref = made[min(accs, key=accs.get)][0]  # the attacker's most damaging graph, judged by the defence's refit
    blob = {"arm": arm, "val": val, "budget": budget, "graphs": graphs, "round_acc": rounds}
    if write:
        save(f"attack_{cell_tag(c)}_{arm}.json", blob, t0)
    return blob


# ------------------------------------------------------------------ score job
def run_score(c: int) -> dict:
    t0 = time.time()
    d = Defence(c)
    blobs = {arm: read(f"attack_{cell_tag(c)}_{arm}.json") for arm in ARMS}
    graphs = {"clean": d.ei}
    for arm in ARMS:
        for g, e in blobs[arm]["graphs"].items():
            graphs[g] = rebuild(d.ei, e)
            changed = len(pairs(graphs[g]) ^ pairs(d.ei))
            if changed > blobs[arm]["budget"] or changed != len(e["added"]) + len(e["removed"]):
                raise RuntimeError(f"{g}: rebuilt graph has {changed} edits (budget {blobs[arm]['budget']})")
    rows = {}
    for arm in ARMS:
        model, val = train_arm(d, arm)
        if abs(val - blobs[arm]["val"]) > oc.EXACT:
            raise RuntimeError(f"{arm}: retrained validation {val} differs from the attack job's {blobs[arm]['val']}")
        right = {g: right_on(d, model, arm, e) for g, e in graphs.items()}
        own = [g for g in graphs if g.startswith(arm + "/")]
        rows[arm] = {"val": val, "val_gap": abs(val - blobs[arm]["val"]), "clean": right["clean"].float().mean().item(),
                     "worst": torch.stack(list(right.values())).all(0).float().mean().item(),
                     "worst_own": torch.stack([right["clean"]] + [right[g] for g in own]).all(0).float().mean().item(),
                     "per_graph": {g: r.float().mean().item() for g, r in right.items()}}
    ds, split, si = CELLS[c]
    a16 = ms.read(f"adaptive_{ds}_s{split}_{si}.json")["rows"]["plain"]
    repro = {"val": abs(rows["plain"]["val"] - a16["val"]), "clean": abs(rows["plain"]["clean"] - a16["clean"])}
    for name, *_ in ms.OWN_ATTACKS:
        repro[name] = abs(rows["plain"]["per_graph"][f"plain/r0/{name}/hard"] - a16["per_graph"][f"plain/{name}"])
    out = {"rows": rows, "repro": repro, "n_graphs": len(graphs)}
    save(f"score_{cell_tag(c)}.json", out, t0)
    return out


# ------------------------------------------------------------------ analysis
def reading(r: dict) -> str:
    if r["mean"] >= AHEAD and r["lo"] > 0:
        return "AHEAD"
    if r["hi"] < 0:
        return "BEHIND"
    if r["lo"] > -AHEAD and r["hi"] < AHEAD:
        return "WITHIN"
    return "UNCLEAR"


def analyze() -> None:
    arr = lambda xs: np.array(xs, dtype=float)
    sc = {c: read(f"score_{cell_tag(c)}.json") for c in range(len(CELLS))}
    print(f"## Diagnostic D11: pipeline-aware evasion at 20% (points, paired over cells). hash {own_hash()}")
    gaps = [(cell_tag(c), k, g) for c in sc for k, g in sc[c]["repro"].items() if g > oc.EXACT]
    print(f"A16 reproduction of plain (validation, clean, and accuracy on the regenerated A16 attack graphs; A16 saved"
          f" accuracies, not graphs): {len(gaps)} of {sum(len(s['repro']) for s in sc.values())} checks not exact"
          + ("  INSPECT BEFORE READING" if gaps else ""))
    for t, k, g in gaps:
        print(f"  not exact: {t} {k} gap {g:.4f}")
    vgap = max(r["val_gap"] for s in sc.values() for r in s["rows"].values())
    print(f"largest attack-job vs score-job validation gap {vgap:.2e}")
    verdicts = {}
    for ds in be.DATASETS:
        cs_ = [c for c in sc if CELLS[c][0] == ds]
        if not cs_:
            continue
        col = lambda arm, key: arr([sc[c]["rows"][arm][key] for c in cs_])
        print(f"\n# {ds} ({len(cs_)} cells)   mean accuracy (%): clean / worst-node (union) / worst_own")
        for arm in ARMS:
            print(f"  {arm:9s} {100 * col(arm, 'clean').mean():7.2f} {100 * col(arm, 'worst').mean():7.2f} {100 * col(arm, 'worst_own').mean():7.2f}")
        for arm in CUTS:
            r = an.paired(col(arm, "worst") - col("plain", "worst"))
            verdicts[(ds, arm)] = reading(r)
            g = an.paired(col(arm, "clean") - col("plain", "clean"))
            print(f"  {arm} - plain: worst {an.fmt(r)} -> {verdicts[(ds, arm)]}; worst_own {an.fmt(an.paired(col(arm, 'worst_own') - col('plain', 'worst_own')))};"
                  f" clean {an.fmt(g)} guardrail {'MET' if be.guardrail(g) else 'NOT MET'}")
        print("  strongest attack on each arm (mean accuracy over cells, %), and hard vs soft on own attacks:")
        for arm in ARMS:
            names = [g for g in sc[cs_[0]]["rows"][arm]["per_graph"] if g != "clean"]
            means = {g: np.mean([sc[c]["rows"][arm]["per_graph"][g] for c in cs_]) for g in names}
            low = min(means, key=means.get)
            own = [g for g in names if g.startswith(arm + "/")]
            hard = [means[g] for g in own if g.endswith("/hard")]
            soft = [means[g] for g in own if g.endswith("/soft")]
            line = f"    {arm:9s} lowest {100 * means[low]:6.2f} ({low})"
            if soft:
                line += f"; own hard min {100 * min(hard):6.2f}, own soft min {100 * min(soft):6.2f}"
            print(line)
    print("\n## Pre-set reading (ahead: mean >= +2, lower CI > 0; behind: upper CI < 0; within: CI inside (-2, +2))")
    for (ds, arm), v in verdicts.items():
        print(f"{ds:9s} {arm:9s} {v}   learner's prediction (ahead by >= 2): {'RIGHT' if v == 'AHEAD' else 'WRONG'}")
    print(f"hash {own_hash()}")


# ------------------------------------------------------------------ selfcheck
def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def selfcheck() -> None:
    t_all = time.time()
    check("design size", len(CELLS) == 39 and len(JOBS) == 156)
    g = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    check("edits round-trip", torch.equal(rebuild(g, edits(g, torch.tensor([[0, 2], [2, 0]]))).sort(1).values,
                                          torch.tensor([[0, 2], [2, 0]]).sort(1).values))
    c = next(i for i, cell in enumerate(CELLS) if cell[0] == "cora")
    d = Defence(c)
    model, val = train_arm(d, "agN_cut")
    check("wrapped agN_cut matches its trained model (inside train_arm)", True, f"val {val:.4f}")
    m = torch.full((d.ei.size(1),), 0.7, requires_grad=True)
    outs, grads = [], []
    for soft in (False, True):
        model.soft = soft
        out = model(d.x, d.ei, m)
        g_, = torch.autograd.grad(out[d.cell["te"]].logsumexp(-1).sum(), m)
        outs.append(out.detach())
        grads.append(g_)
    model.soft = False
    blocked = torch.from_numpy(model.keeper(d.ei) < CUT)
    gap = (outs[0] - outs[1]).abs().max().item()
    check("hard variant gives cut edges zero gradient; the soft stand-in gives some a finite nonzero gradient",
          bool((grads[0][blocked] == 0).all()) and bool((grads[1][blocked] != 0).any()) and bool(torch.isfinite(grads[1]).all()),
          f"cut edges {int(blocked.sum())}, soft vs hard output gap {gap:.3f}")
    f1 = d.fit("cos", d.ei)
    check("refit is a deterministic function of the edge set", d.fit("cos", d.ei.flip(1)) is f1)
    t0 = time.time()
    short = (ms.OWN_ATTACKS[0], ms.OWN_ATTACKS[3])
    for arm in ARMS:
        blob = run_attack(JOBS.index((c, arm)), attacks=short, write=False)
        n_graphs = len(short) * len(VARIANTS[arm]) * ROUNDS[arm]
        check(f"{cell_tag(c)} {arm}: {n_graphs} attack graphs within budget", len(blob["graphs"]) == n_graphs,
              f"round acc {json.dumps(blob['round_acc'])} {time.time() - t0:.0f}s")
    ds, split, si = CELLS[c]
    a16 = ms.read(f"adaptive_{ds}_s{split}_{si}.json")["rows"]["plain"]
    model, val = train_arm(d, "plain")
    clean = right_on(d, model, "plain", d.ei).float().mean().item()
    check("plain reproduces A16 validation and clean accuracy", abs(val - a16["val"]) <= oc.EXACT and abs(clean - a16["clean"]) <= oc.EXACT,
          f"val gap {abs(val - a16['val']):.2e} clean gap {abs(clean - a16['clean']):.2e}")
    print("SELFCHECK PASSED", own_hash(), f"{time.time() - t_all:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--attack", type=int)
    parser.add_argument("--score", type=int)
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
    elif args.score is not None:
        run_score(args.score)


if __name__ == "__main__":
    main()
