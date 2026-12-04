"""RUNG-lite collapse diagnostic for the follow-up's Part R (random injection, poisoning).

Part R does not save models, so each cell's RUNG-lite and RUNG-VG are refit with their original seeds
(train_ext: RUNG-lite = base + 702; RUNG-VG = same seed, VGAE weights trained with base + 900). A refit is
used only if its test accuracy and validation accuracy equal the stored Part R row exactly.

The K propagation steps are replayed by hand; the replay must equal the model's own output exactly. Per
step it records test accuracy, the share of test nodes given the most common predicted class, and the
number of classes predicted. At the last step it records how much weight original and injected edges keep,
and the neighbor share den / (den + lam) of each test node's update. Reads only; writes one JSON per cell.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/rung_collapse_diag.py --dataset wikics --cell 7
  python STEM-GNN/scripts/vgae_weighting/rung_collapse_diag.py --summarize
"""
import argparse
import glob
import importlib.util
import json
import os

import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter

HERE = os.path.dirname(os.path.abspath(__file__))
# followup_extra loads followup.py as 'vgae_followup' and registers Wiki-CS
_spec = importlib.util.spec_from_file_location("vgae_followup_extra", os.path.join(HERE, "followup_extra.py"))
_extra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_extra)
fu = _extra.fu
vw, arm_models = fu.vw, fu.arm_models

OUT = os.path.join(fu.OUT, "rung_diag")
GRAPHS = (0, 1, 2)
# Wiki-CS: every level; Cora (control, no collapse observed): the top level only
CELLS = {"wikics": [(li, g) for li in range(5) for g in GRAPHS], "cora": [(4, g) for g in GRAPHS]}
ARMS = ("RUNG-lite", "RUNG-VG")


def input_weights(arm, model, x, ei):
    """The edge weights each model passes into RUNG-lite's propagation (mirrors their forward passes)."""
    if arm == "RUNG-lite":
        return arm_models._weights(ei, None)
    w = torch.ones(ei.size(1))
    a = vw.neighbor_weights(model.scorer.scores(ei, None), ei, w, model.tau, model.eps, tgt=1)
    total = scatter(w, ei[1], dim=0, dim_size=x.size(0), reduce="sum")[ei[1]]
    return arm_models._weights(ei, a * total)


def summary(f, y, te, n_cls):
    pred = f.argmax(-1)[te]
    counts = torch.bincount(pred, minlength=n_cls)
    return {"acc": (pred == y[te]).float().mean().item(), "top_class": int(counts.argmax()),
            "top_class_frac": (counts.max() / len(pred)).item(), "classes_predicted": int((counts > 0).sum())}


def trace(model, x, ei, w, y, te, injected, n_cls):
    """RUNGLite.forward's MCP loop, step by step."""
    assert model.penalty == "mcp" and not model.text, "diagnostic assumes RUNG-lite's MCP penalty without text"
    src, dst = ei
    n = x.size(0)
    f0 = model.mlp(x)
    f, steps = f0, [summary(f0, y, te, n_cls)]
    for _ in range(model.k):
        p = F.softmax(f, dim=-1)
        dist = (p[src] - p[dst]).norm(dim=-1).clamp_min(1e-6)
        c = w * torch.clamp(model.delta / dist, max=1.0) * F.relu(1.0 - dist / model.gamma)
        num = scatter(c.unsqueeze(-1) * f[src], dst, dim=0, dim_size=n, reduce="sum")
        den = scatter(c, dst, dim=0, dim_size=n, reduce="sum")
        f = (num + model.lam * f0) / (den + model.lam).unsqueeze(-1)
        steps.append(summary(f, y, te, n_cls))
    share = (den / (den + model.lam))[te]
    deg = scatter(torch.ones(ei.size(1)), dst, dim=0, dim_size=n, reduce="sum")[te]
    last = {"kept_frac_original": (c[~injected] > 0).float().mean().item(),
            "kept_frac_injected": (c[injected] > 0).float().mean().item() if injected.any() else None,
            "mean_coef_original": c[~injected].mean().item(),
            "mean_coef_injected": c[injected].mean().item() if injected.any() else None,
            "mean_dist_original": dist[~injected].mean().item(),
            "mean_dist_injected": dist[injected].mean().item() if injected.any() else None,
            "test_neighbor_share_mean": share.mean().item(), "test_neighbor_share_median": share.median().item(),
            "test_in_degree_mean": deg.mean().item(),
            "f0_max_prob_mean": F.softmax(f0, -1).max(-1).values[te].mean().item(),
            "final_max_prob_mean": F.softmax(f, -1).max(-1).values[te].mean().item()}
    return f, steps, last


def stored_rows(ds, li, g):
    (path,) = glob.glob(os.path.join(fu.OUT, f"{ds}_R_l{li}_g{g}_*[0-9a-f].json"))
    with open(path) as fh:
        return {r["arm"]: r for r in json.load(fh)["rows"]}, os.path.basename(path)


def cell(ds, li, g):
    x, ei, y, trm, vam, tem = fu.load_data(ds)
    split = g % 3
    level = fu.level_counts(ei)[li]
    base = 100_000 * (li + 1) + 1000 * g + split  # = fu.run_r
    tr, va, te = trm[split], vam[split], tem[split]
    noisy, injected = vw.inject(ei, x.size(0), level, 50_000 + 1000 * g + level)
    n, n_cls = x.size(0), int(y.max()) + 1
    stored, source = stored_rows(ds, li, g)
    models = {"RUNG-lite": vw.fit_plain(lambda: arm_models.RUNGLite(x.size(1), vw.BASE_HID, n_cls, **fu.RUNG_KW),
                                        x, noisy, y, tr, va, base + 702)}
    vg = vw.train_vgae(n, noisy, base + 900)
    models["RUNG-VG"] = fu.fit_rung_vg(x, noisy, y, tr, va, base, vg)
    test_labels = torch.bincount(y[te], minlength=n_cls)
    out = {"dataset": ds, "level_idx": li, "level": level, "graph": g, "split": split, "source": source,
           "majority_label": int(test_labels.argmax()), "majority_label_frac": (test_labels.max() / len(y[te])).item()}
    for arm in ARMS:
        model, meta = models[arm]
        val = meta["val"] if isinstance(meta, dict) else meta
        with torch.no_grad():
            own = model(x, noisy)
            w = input_weights(arm, model, x, noisy)
            f, steps, last = trace(model, x, noisy, w, y, te, injected, n_cls)
        if not torch.equal(f, own):
            raise RuntimeError(f"{ds} l{li} g{g} {arm}: replayed propagation differs from the model's output")
        acc = (own.argmax(-1) == y)[te].float().mean().item()
        if acc != stored[arm]["acc"] or val != stored[arm]["val"]:
            raise RuntimeError(f"{ds} l{li} g{g} {arm}: refit does not reproduce the stored row "
                               f"(acc {acc} vs {stored[arm]['acc']}, val {val} vs {stored[arm]['val']})")
        out[arm] = {"acc": acc, "val": val, "steps": steps, "last_step": last}
    return out


def summarize():
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, "*.json"))):
        with open(path) as fh:
            rows.append(json.load(fh))
    for ds, cells in CELLS.items():
        have = {(r["level_idx"], r["graph"]) for r in rows if r["dataset"] == ds}
        print(f"\n# {ds}: {len(have)}/{len(cells)} cells (all refits reproduce the stored Part R rows exactly)")
        for li in sorted({li for li, _ in cells}):
            sel = [r for r in rows if r["dataset"] == ds and r["level_idx"] == li]
            if not sel:
                continue
            mean = lambda f: sum(f(r) for r in sel) / len(sel)
            print(f"## level {li} ({sel[0]['level']} injected edges); majority test label share "
                  f"{100 * mean(lambda r: r['majority_label_frac']):.1f}")
            for arm in ARMS:
                st = lambda k, key: mean(lambda r: r[arm]["steps"][k][key])

                def last(key):
                    vals = [r[arm]["last_step"][key] for r in sel if r[arm]["last_step"][key] is not None]
                    return sum(vals) / len(vals) if vals else None

                def fmt(value, scale=1, digits=1, suffix=""):
                    return "n/a" if value is None else f"{scale * value:.{digits}f}{suffix}"

                print(f"  {arm:<9} stored val {100 * mean(lambda r: r[arm]['val']):.1f} | acc by step k=0,1,2,5,10: "
                      + " ".join(f"{100 * st(k, 'acc'):.1f}" for k in (0, 1, 2, 5, 10))
                      + f" | top-class share k=0 {100 * st(0, 'top_class_frac'):.1f} -> k=10 {100 * st(10, 'top_class_frac'):.1f}"
                      f" | classes predicted k=10 {[r[arm]['steps'][10]['classes_predicted'] for r in sel]}"
                      f" | top class = majority label {[r[arm]['steps'][10]['top_class'] == r['majority_label'] for r in sel]}")
                print(f"  {'':<9} last step: kept original {fmt(last('kept_frac_original'), 100, 1, '%')} "
                      f"injected {fmt(last('kept_frac_injected'), 100, 1, '%')}; "
                      f"mean coef original {fmt(last('mean_coef_original'), digits=3)} "
                      f"injected {fmt(last('mean_coef_injected'), digits=3)}; "
                      f"neighbor share {fmt(last('test_neighbor_share_mean'), digits=3)}; "
                      f"test in-degree {fmt(last('test_in_degree_mean'))}; "
                      f"max prob k=0 {fmt(last('f0_max_prob_mean'), digits=2)} "
                      f"-> k=10 {fmt(last('final_max_prob_mean'), digits=2)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=tuple(CELLS), default="wikics")
    ap.add_argument("--cell", type=int)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize()
    torch.set_num_threads(8)  # = the Part R jobs' --threads 8
    torch.use_deterministic_algorithms(True, warn_only=True)  # = followup.py main
    li, g = CELLS[args.dataset][args.cell]
    os.makedirs(OUT, exist_ok=True)
    res = cell(args.dataset, li, g)
    path = os.path.join(OUT, f"{args.dataset}_l{li}_g{g}.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + ".tmp", path)
    print("wrote", path)


if __name__ == "__main__":
    main()
