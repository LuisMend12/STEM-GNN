# Codex rigor review of reports/pseudo_label_defence.md (2026-12-22)

Scores: D1 4, D2 3, D3 3, D4 3, D5 3, D6 3.

Findings (summary of the full review returned by the Codex reviewer; quotes are from the brief):
1. HIGH: STRG mechanism stated more definitely than the paper supports ("STRG trains only where the structure is clean through its loss"). Verify against the code.
2. HIGH: "about 95% of Metattack's insertions touch training nodes" has no traceable source or denominator in the brief (Li et al. Cora 20% gives ~98.5% of flips; Metacon Citeseer 5% ~99.7%).
3. HIGH: STRG row invites a direct comparison despite GCN vs GraphSAGE/text-embedding differences; add standard deviations.
4. HIGH: the results table mixes protocols; split published and in-repo results and expose protocol fields.
5. MEDIUM: the pl_g0 edge mask ("drop every edge that touches a labelled training node, for training and prediction") is not documented with a code location.
6. MEDIUM: "cannot leak the clean graph" too broad; the check is still transductive and uses validation for cutoff and early stopping.
7. MEDIUM: absence claims ("not found in this pass") need scoping to the sources actually read.
8. MEDIUM: "report only non-adaptive Metattack" should read "no adaptive evaluation identified in the reviewed sections".
9. LOW: STRG clean-cost comparison should give 82.59 ± 0.65 vs 83.56 ± 0.25.
10. LOW: tie the motivation to the tested attacker implementations and 15-graph means.
Relevance to STEM-GNN: check STRG's implementation before using it as a baseline; matched STRG vs pl_g0 runs; explicit edge mask in scripts; inductive arm; purpose-built adaptive attacker; per-graph results with uncertainty.
