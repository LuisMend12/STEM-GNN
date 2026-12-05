"""Analysis of the paper-protocol study (experiments/vgae-followup/protocol.md, Amendment 5, Part II).

Primary family P (one Holm adjustment, 60 tests): per dataset, paired two-sided t over seeds of
  E1 = std test accuracy under 50% edge deletion, E2 = degree-shift OOD-worst,
for VG - unweighted and VG - Jaccard inside STEM-lite, SAGE and RUNG-lite. Guardrail: std clean accuracy of the
same pair, mean >= -1 and lower CI > -2. Everything else is descriptive (paper-style tables).

Usage (from repo root): python STEM-GNN/scripts/vgae_weighting/paper_analysis.py
"""
import glob
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("cap_an", os.path.join(HERE, "..", "capped", "analyze.py"))
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)  # paired t, Holm, formatting (same code as H110-H117)

RESULTS = os.path.join(HERE, "..", "..", "..", "experiments", "vgae-followup", "results", "paper")
DATASETS = ("cora", "pubmed", "wikics", "arxiv", "citeseer")
SEEDS = {"wikics": 20}
PROTOCOLS = ("std", "degree", "homophily", "tri")
ARMS = ("S0", "S-VG", "S-SJ", "SAGE", "SAGE-VG", "SAGE-SJ", "GCN", "RUNG-lite", "RUNG-VG", "RUNG-SJ", "MLP-M")
PAIRS = (("S-VG", "S0"), ("SAGE-VG", "SAGE"), ("RUNG-VG", "RUNG-lite"),
         ("S-VG", "S-SJ"), ("SAGE-VG", "SAGE-SJ"), ("RUNG-VG", "RUNG-SJ"))
ENDPOINTS = (("E1", "std", "edge@0.5"), ("E2", "degree", "ood_worst"))
SUPPORT_MIN, AGAINST_HI, ALPHA = 2.0, 1.0, 0.05  # pre-registered (same rules as H110-H128)
DESCRIPTIVE = {"std": ("clean", "edge@0.4", "edge@0.5", "edge@0.6", "mask@0.4", "mask@0.5", "mask@0.6"),
               "degree": ("id", "OOD-low", "OOD-high", "ood_worst"),
               "homophily": ("id", "OOD-low", "OOD-high", "ood_worst"),
               "tri": ("fit", "ood_worst", "perturb_mean", "avg")}


def check_metrics(path, proto, metrics):
    need = set(DESCRIPTIVE[proto]) | {m for _, p, m in ENDPOINTS if p == proto}
    for arm, vals in metrics.items():
        absent = need - set(vals)
        assert not absent, (path, arm, sorted(absent))
        bad = {m: vals[m] for m in need if not (isinstance(vals[m], (int, float)) and 0.0 <= vals[m] <= 1.0)}
        assert not bad, (path, arm, bad)


def load():
    """{(ds, protocol, seed): metrics}; every expected file present, no unexpected file, metrics validated,
    one code hash overall and one data hash per dataset."""
    expected = {f"{ds}_{p}_s{s}.json" for ds in DATASETS for p in PROTOCOLS for s in range(SEEDS.get(ds, 10))}
    present = {os.path.basename(p) for p in glob.glob(os.path.join(RESULTS, "*"))}
    unexpected = present - expected
    assert not unexpected, f"unexpected files in {RESULTS}: {sorted(unexpected)[:5]}"
    out, hashes, missing = {}, set(), []
    for ds in DATASETS:
        data_hashes = set()
        for proto in PROTOCOLS:
            for seed in range(SEEDS.get(ds, 10)):
                path = os.path.join(RESULTS, f"{ds}_{proto}_s{seed}.json")
                if not os.path.exists(path):
                    missing.append(os.path.basename(path))
                    continue
                with open(path) as f:
                    blob = json.load(f)
                assert (blob["dataset"], blob["protocol"], blob["seed"]) == (ds, proto, seed), path
                assert set(blob["metrics"]) == set(ARMS), (path, sorted(blob["metrics"]))
                check_metrics(path, proto, blob["metrics"])
                hashes.add(blob["code_hash"])
                data_hashes.add(blob["data_sha"])
                out[(ds, proto, seed)] = blob["metrics"]
        assert len(data_hashes) <= 1, (ds, data_hashes)
    assert len(hashes) <= 1, f"results come from {len(hashes)} code versions"
    return out, missing


def series(res, ds, proto, arm, metric):
    return np.array([res[(ds, proto, s)][arm][metric] for s in range(SEEDS.get(ds, 10))], dtype=float)


def verdict(r, p_holm, guard_ok):
    """A failed clean guardrail blocks support (as for H110-H128)."""
    if r["mean"] >= SUPPORT_MIN and p_holm < ALPHA:
        return "SUPPORTED" if guard_ok else "NOT SUPPORTED (clean guardrail failed)"
    return "AGAINST" if r["hi"] < AGAINST_HI else "INCONCLUSIVE"


def primary(res, datasets):
    tests, guards = {}, {}
    for ds in datasets:
        for a, b in PAIRS:
            g = an.paired(series(res, ds, "std", a, "clean") - series(res, ds, "std", b, "clean"))
            guards[(ds, a, b)] = g["mean"] >= -1 and g["lo"] > -2, g
            for eid, proto, metric in ENDPOINTS:
                tests[(eid, ds, a, b)] = an.paired(series(res, ds, proto, a, metric) - series(res, ds, proto, b, metric))
    ph = an.holm({k: v["p"] for k, v in tests.items()})
    print(f"## Primary family P: {len(tests)} tests, Holm; support = mean >= +{SUPPORT_MIN:g} and Holm p < {ALPHA}; "
          f"against = upper CI < +{AGAINST_HI:g}")
    for eid, proto, metric in ENDPOINTS:
        print(f"\n### {eid}: {proto} {metric} (points, VG arm minus comparator)")
        for ds in datasets:
            for a, b in PAIRS:
                k = (eid, ds, a, b)
                ok, g = guards[(ds, a, b)]
                v = verdict(tests[k], ph[k], ok)
                print(f"{ds:9s} {a:8s} - {b:9s} {an.fmt(tests[k])} holm={ph[k]:.4f} -> {v}"
                      f"   [clean {g['mean']:+.2f}, lo {g['lo']:+.2f}{'' if ok else ' FAIL'}]")
    return tests, ph


def descriptive(res, datasets):
    print("\n## Descriptive: arm means (accuracy %, mean ± sd over seeds), paper layout")
    for proto, metrics in DESCRIPTIVE.items():
        for ds in datasets:
            print(f"\n### {ds} / {proto}  (n = {SEEDS.get(ds, 10)})")
            print("arm        " + "  ".join(f"{m:>13s}" for m in metrics))
            for arm in ARMS:
                cells = []
                for m in metrics:
                    v = 100 * series(res, ds, proto, arm, m)
                    cells.append(f"{v.mean():6.2f}±{v.std(ddof=1):5.2f}")
                print(f"{arm:10s} " + "  ".join(f"{c:>13s}" for c in cells))
    print("\n## Descriptive paired differences (points): every pair, every non-primary endpoint")
    for proto, metrics in DESCRIPTIVE.items():
        for m in metrics:
            if (proto, m) in {(p, e) for _, p, e in ENDPOINTS}:
                continue
            for ds in datasets:
                for a, b in PAIRS:
                    r = an.paired(series(res, ds, proto, a, m) - series(res, ds, proto, b, m))
                    print(f"{proto:9s} {m:12s} {ds:9s} {a:8s} - {b:9s} {an.fmt(r)}")


def main():
    res, missing = load()
    complete = [ds for ds in DATASETS
                if all((ds, p, s) in res for p in PROTOCOLS for s in range(SEEDS.get(ds, 10)))]
    if missing:
        print(f"MISSING {len(missing)} result files (e.g. {missing[:3]}); the primary family needs all five datasets")
    if len(complete) == len(DATASETS):
        primary(res, DATASETS)
    else:
        print(f"Primary family not computed: complete datasets {complete}")
    omitted = [ds for ds in DATASETS if ds not in complete]
    if omitted:
        print(f"PARTIAL REPORT: descriptive tables omit incomplete datasets {omitted}")
    descriptive(res, complete)


if __name__ == "__main__":
    main()
