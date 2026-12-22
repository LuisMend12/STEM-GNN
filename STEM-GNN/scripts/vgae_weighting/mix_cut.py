"""SKELETON for a possible Diagnostic D14: per-node mix of a cut GraphSAGE and the text-only MLP (not runnable yet).

Design NOT fixed; the learner decides after D13 and the mix checks:
  - which cut feeds the GNN (cosN, lpN or g0)
  - the gating signal per node (share of the node's edges cut, degree after the cut, GNN/MLP disagreement, or a
    single global weight) and how its parameter is chosen (validation nodes or held-out attack seeds, never test nodes)
  - the attack that knows the mix (it must optimise through cut + GNN + mix), the graphs, readings and predictions
Only the parts every design needs live here. Nothing writes results; there is no main() until the protocol exists.
Text is used as model input (MLP), never to build or weight the graph beyond the approved cut references.
"""
import importlib.util
import os
import sys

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


lc = _load("leftover_cut", "leftover_cut.py")
cc = _load("class_cut", "class_cut.py")
ca, mf, npr, ms, tw, fx = lc.ca, lc.mf, lc.npr, lc.ms, lc.tw, lc.fx

GRID = np.round(np.linspace(0.0, 1.0, 11), 2)  # candidate MLP weights


# ------------------------------------------------------------------ the two predictors
def mlp_probs(ai: int) -> torch.Tensor:
    """D10's text-only MLP probabilities (deterministic; training nodes one-hot). Edge attacks cannot change them."""
    return cc.class_probs(ai)


def gnn_probs(cell: dict, x: torch.Tensor, graph: torch.Tensor, keep: np.ndarray, back: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Softmax of GraphSAGE trained on the cut graph (0/1 weights, node normalisation), as D12's cut arms."""
    m, _ = mf.train(cell, torch.from_numpy(keep.astype(np.float32))[back], cfg, "node")
    with torch.no_grad():
        return F.softmax(m(x, graph), -1).double()


# ------------------------------------------------------------------ per-node signals a gate could use
def cut_share(keep: np.ndarray, u: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """Share of each node's received undirected edges that the cut removed (0 for isolated nodes)."""
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    lost = np.bincount(u[~keep], minlength=n) + np.bincount(v[~keep], minlength=n)
    return np.where(deg > 0, lost / np.maximum(deg, 1), 0.0)


def degree_after(keep: np.ndarray, u: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(u[keep], minlength=n) + np.bincount(v[keep], minlength=n)


def disagreement(pg: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    """Total-variation distance between the GNN's and the MLP's class distributions, per node."""
    return (0.5 * (pg - q).abs().sum(1)).numpy()


# ------------------------------------------------------------------ the mix and its evaluation
def mix(pg: torch.Tensor, q: torch.Tensor, w) -> torch.Tensor:
    """(1 - w) * GNN + w * MLP; w is a scalar or a per-node array of MLP weights in [0, 1]."""
    w = torch.as_tensor(np.asarray(w, dtype=np.float64))
    if w.dim() == 1:
        w = w[:, None]
    if torch.any(w < 0) or torch.any(w > 1):
        raise ValueError("mix weights must lie in [0, 1]")
    return (1 - w) * pg + w * q


def accuracy(p: torch.Tensor, y: torch.Tensor, idx) -> float:
    return float((p[idx].argmax(1) == y[idx]).double().mean())


def choose_global_weight(pg: torch.Tensor, q: torch.Tensor, y: torch.Tensor, val_idx) -> float:
    """The MLP weight on GRID with the best validation accuracy; ties go to the smaller weight (prefer the GNN)."""
    vals = [accuracy(mix(pg, q, w), y, val_idx) for w in GRID]
    return float(GRID[int(np.argmax(vals))])
