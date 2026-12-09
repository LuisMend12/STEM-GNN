"""Analysis of the Jaccard-arm attack study (experiments/vgae-followup/protocol.md, Amendments 4, 5 Part I and 6).

Two separate Holm families, both two-sided paired t over Part A cells, in points, worst-node@20%:
  H120-H128  VG arm minus comparator on the full union (U_full), clean-accuracy guardrail per pair;
  M1-M2      how much weaker evaluation changes those comparisons (Amendment 6):
             M1 = (VG - base) on U_std  minus (VG - base) on U_full,
             M2 = (VG - SJ)   on U_full minus (VG - SJ)   on U_exp.
Confirmatory datasets are Cora, Pubmed and Citeseer and must be complete; Wiki-CS is descriptive and may be partial.

Usage (from repo root): python STEM-GNN/scripts/vgae_weighting/analyze_jaccard.py
"""
import glob
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("cap_an", os.path.join(HERE, "..", "capped", "analyze.py"))
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)  # paired t, Holm, formatting (same code as H110-H117 and family P)

RESULTS = os.path.join(HERE, "..", "..", "..", "experiments", "vgae-followup", "results")
CELLS = {"cora": (3, 5), "pubmed": (3, 3), "citeseer": (3, 5), "wikics": (3, 3)}  # (splits, seeds)
CONFIRMATORY = ("cora", "pubmed", "citeseer")
ARMS = ("S0", "S-VG", "S-SJ", "SAGE", "SAGE-VG", "SAGE-SJ", "GCN", "RUNG-lite", "RUNG-VG", "RUNG-SJ", "MLP-M")
SUPPORT_MIN, AGAINST_HI, ALPHA = 2.0, 1.0, 0.05
END = "worst_node@0.2"

H_TESTS = {"H120": ("SAGE-VG", "SAGE-SJ", "cora"), "H121": ("SAGE-VG", "SAGE-SJ", "pubmed"),
           "H122": ("RUNG-VG", "RUNG-SJ", "cora"), "H123": ("RUNG-VG", "RUNG-SJ", "pubmed"),
           "H124": ("S-VG", "S0", "citeseer"), "H125": ("RUNG-VG", "RUNG-lite", "citeseer"),
           "H126": ("SAGE-VG", "SAGE", "citeseer"), "H127": ("SAGE-VG", "SAGE-SJ", "citeseer"),
           "H128": ("RUNG-VG", "RUNG-SJ", "citeseer")}
M1_PAIRS = (("S-VG", "S0"), ("SAGE-VG", "SAGE"), ("RUNG-VG", "RUNG-lite"))
M2_PAIRS = (("SAGE-VG", "SAGE-SJ"), ("RUNG-VG", "RUNG-SJ"))
OWN_ATTACKED = ("S-VG", "SAGE-VG", "RUNG-VG", "SAGE-SJ", "RUNG-SJ")


def fraction(v, where):
    assert isinstance(v, (int, float)) and 0.0 <= v <= 1.0, (where, v)
    return float(v)


def load_cell(ds, split, seed):
    """{"parent": {arm: row}, "full": {arm: row}, "repro": dict, "hashes": (own, parent)} or None if absent."""
    paths = glob.glob(os.path.join(RESULTS, f"{ds}_A_s{split}_e{seed}_*_sj.json"))
    assert len(paths) <= 1, ("more than one result file for a cell", paths)
    if not paths:
        return None
    with open(paths[0]) as f:
        blob = json.load(f)
    assert (blob["args"]["dataset"], blob["args"]["split"], blob["args"]["seed"]) == (ds, split, seed), paths[0]
    out = {"repro": blob["repro"], "hashes": (blob["own_hash"], blob["parent_hash"])}
    for key, name in (("rows_parent_union", "parent"), ("rows_full_union", "full")):
        arms = [r["arm"] for r in blob[key]]
        assert sorted(arms) == sorted(ARMS), (paths[0], key, "each arm exactly once", sorted(arms))
        assert all((r["split"], r["seed"], r["part"]) == (split, seed, "A") for r in blob[key]), (paths[0], key)
        rows = {r["arm"]: r for r in blob[key]}
        out[name] = rows
    return out


def load():
    """{ds: [cell, ...]} in (split, seed) order; confirmatory datasets complete; one code/parent hash per dataset."""
    data, own_hashes = {}, set()
    for ds, (ns, ne) in CELLS.items():
        cells = [load_cell(ds, s, e) for s in range(ns) for e in range(ne)]
        present = [c for c in cells if c is not None]
        if ds in CONFIRMATORY:
            assert len(present) == len(cells), f"{ds}: {len(present)}/{len(cells)} cells; confirmatory data incomplete"
        assert len({c["hashes"][1] for c in present}) <= 1, f"{ds}: cells come from different parent runs"
        own_hashes |= {c["hashes"][0] for c in present}
        data[ds] = present
    assert len(own_hashes) == 1, f"results come from {len(own_hashes)} versions of jaccard_arms.py"
    return data


def series(cells, union, arm, metric):
    return np.array([fraction(c[union][arm][metric], (union, arm, metric)) for c in cells])


def verdict(r, p_holm):
    if r["mean"] >= SUPPORT_MIN and p_holm < ALPHA:
        return "SUPPORTED"
    return "AGAINST" if r["hi"] < AGAINST_HI else "INCONCLUSIVE"


def guard(r):
    return r["mean"] >= -1 and r["lo"] > -2


def h_family(data):
    tests, guards = {}, {}
    for h, (a, b, ds) in H_TESTS.items():
        c = data[ds]
        tests[h] = an.paired(series(c, "full", a, END) - series(c, "full", b, END))
        guards[h] = an.paired(series(c, "full", a, "clean") - series(c, "full", b, "clean"))
    ph = an.holm({h: t["p"] for h, t in tests.items()})
    print(f"## H120-H128: {len(tests)} tests, one Holm adjustment; worst-node@20% on the full union (points)")
    print(f"support = mean >= +{SUPPORT_MIN:g} and Holm p < {ALPHA}; against = upper CI < +{AGAINST_HI:g}; "
          "clean guardrail = mean >= -1 and lower CI > -2")
    verdicts = {}
    for h, (a, b, ds) in H_TESTS.items():
        verdicts[h] = verdict(tests[h], ph[h])
        g = guards[h]
        print(f"{h} {ds:9s} {a:8s} - {b:9s} {an.fmt(tests[h])} holm={ph[h]:.4f} -> {verdicts[h]}"
              f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}: guardrail {'MET' if guard(g) else 'NOT MET'}]")
    ok = lambda h: verdicts[h] == "SUPPORTED" and guard(guards[h])
    print(f"\nClaim C5 (SAGE): {'MET' if ok('H120') and ok('H121') else 'NOT MET'} (H120 and H121, with guardrails)")
    print(f"Claim C5 (RUNG-lite): {'MET' if ok('H122') and ok('H123') else 'NOT MET'} (H122 and H123, with guardrails;"
          " subject to the RUNG text qualification)")
    return tests, ph


def m_quantities(cells):
    """Per-cell M1 and M2 differences (fractions) for one dataset."""
    gap = lambda union, metric, a, b: series(cells, union, a, metric) - series(cells, union, b, metric)
    m1 = {(a, b): gap("parent", "std_worst_node@0.2", a, b) - gap("full", END, a, b) for a, b in M1_PAIRS}
    m2 = {(a, b): gap("full", END, a, b) - gap("parent", END, a, b) for a, b in M2_PAIRS}
    return m1, m2


def m_family(data):
    tests = {}
    for ds in CONFIRMATORY:
        m1, m2 = m_quantities(data[ds])
        tests.update({("M1", ds, a, b): an.paired(d) for (a, b), d in m1.items()})
        tests.update({("M2", ds, a, b): an.paired(d) for (a, b), d in m2.items()})
    ph = an.holm({k: t["p"] for k, t in tests.items()})
    print(f"\n## Family M (Amendment 6): {len(tests)} tests, one Holm adjustment (points)")
    print("M1 = (VG - base) on U_std minus on U_full: positive = gain larger under the weaker evaluation")
    print("M2 = (VG - SJ) on U_full minus on U_exp: positive = Jaccard baseline looked stronger while unattacked")
    verdicts = {}
    for k, t in tests.items():
        verdicts[k] = verdict(t, ph[k])
        mid, ds, a, b = k
        print(f"{mid} {ds:9s} {a:8s} - {b:9s} {an.fmt(t)} holm={ph[k]:.4f} -> {verdicts[k]}")
    m1_any = any(v == "SUPPORTED" for k, v in verdicts.items() if k[0] == "M1")
    m1_neg = any(t["mean"] < -2 for k, t in tests.items() if k[0] == "M1")
    m2_any = any(v == "SUPPORTED" for k, v in verdicts.items() if k[0] == "M2")
    print(f"\nClaim C-M1: {'MET' if m1_any and not m1_neg else 'NOT MET'} "
          f"(an M1 test supported: {m1_any}; an M1 mean below -2: {m1_neg})")
    print(f"Claim C-M2: {'MET' if m2_any else 'NOT MET'} (an M2 test supported: {m2_any})")
    return tests, ph


def describe_m_wikics(data):
    cells = data["wikics"]
    print(f"\n## Descriptive: M1/M2 on Wiki-CS ({len(cells)}/{np.prod(CELLS['wikics'])} cells)")
    if len(cells) < 2:
        print("fewer than 2 cells: not reported")
        return
    m1, m2 = m_quantities(cells)
    for name, q in (("M1", m1), ("M2", m2)):
        for (a, b), d in q.items():
            print(f"{name} wikics    {a:8s} - {b:9s} {an.fmt(an.paired(d))}")


def describe_paths(data):
    print("\n## Descriptive: worst-node@20% (%) along U_std -> U_exp -> U_full (Cora also U_orig, the original set)")
    for ds, cells in data.items():
        if len(cells) < 2:
            continue
        print(f"\n### {ds} (n = {len(cells)})")
        for arm in ARMS:
            steps = []
            if ds == "cora":
                steps.append(("orig", series(cells, "parent", arm, "old_worst_node@0.2")))
            steps += [("std", series(cells, "parent", arm, "std_worst_node@0.2")),
                      ("exp", series(cells, "parent", arm, END)), ("full", series(cells, "full", arm, END))]
            print(f"{arm:10s} " + "  ".join(f"{n} {100 * v.mean():6.2f}" for n, v in steps))
        print("gap (points)")
        for a, b in M1_PAIRS + M2_PAIRS + (("S-VG", "S-SJ"),):
            steps = [("std", "parent", "std_worst_node@0.2"), ("exp", "parent", END), ("full", "full", END)]
            if ds == "cora":
                steps.insert(0, ("orig", "parent", "old_worst_node@0.2"))
            cells_txt = [f"{n} {100 * (series(cells, u, a, m) - series(cells, u, b, m)).mean():+6.2f}"
                         for n, u, m in steps]
            print(f"{a:8s} - {b:9s} " + "  ".join(cells_txt))


def describe_own(data):
    print("\n## Descriptive: weight-aware share of own-attack drop, own_all - own_strong @20% (points; <= 0)")
    for ds, cells in data.items():
        if len(cells) < 2:
            continue
        for arm in OWN_ATTACKED:
            d = series(cells, "full", arm, "own_all@0.2") - series(cells, "full", arm, "own_strong@0.2")
            print(f"{ds:9s} {arm:8s} {an.fmt(an.paired(d))}")
    print("\n## Descriptive: each Jaccard arm's own drop when its attacks are added, U_exp - U_full (points; >= 0)")
    for ds, cells in data.items():
        if len(cells) < 2:
            continue
        for arm in ("SAGE-SJ", "RUNG-SJ"):
            d = series(cells, "parent", arm, END) - series(cells, "full", arm, END)
            print(f"{ds:9s} {arm:8s} {an.fmt(an.paired(d))}")


def describe_h_on_exp(data, ph_full):
    print("\n## Descriptive: H120-H128 scored on U_exp instead of U_full (shown only; never a verdict)")
    tests = {h: an.paired(series(data[ds], "parent", a, END) - series(data[ds], "parent", b, END))
             for h, (a, b, ds) in H_TESTS.items()}
    ph = an.holm({h: t["p"] for h, t in tests.items()})
    for h, (a, b, ds) in H_TESTS.items():
        print(f"{h} {ds:9s} {a:8s} - {b:9s} {an.fmt(tests[h])} holm={ph[h]:.4f} -> would be {verdict(tests[h], ph[h])}")


def describe_repro(data):
    print("\n## Reproduction flags (retrained SAGE / RUNG-lite parameters equal to stored models)")
    for ds, cells in data.items():
        flags = [v for c in cells for v in c["repro"].values()]
        print(f"{ds:9s} cells {len(cells)}: {sum(bool(f) for f in flags)}/{len(flags)} equal")


def main():
    data = load()
    print("S-SJ was never attacked itself (Amendment 6): every S-VG - S-SJ attack comparison is of the U_exp kind.\n")
    _, ph_full = h_family(data)
    m_family(data)
    describe_m_wikics(data)
    describe_paths(data)
    describe_own(data)
    describe_h_on_exp(data, ph_full)
    describe_repro(data)


if __name__ == "__main__":
    main()
