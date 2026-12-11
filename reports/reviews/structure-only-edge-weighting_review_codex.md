# Codex rigor review of reports/structure-only-edge-weighting.md (2026-12-09)

The review was returned inline by the Codex subagent, which could not write to the scratchpad. Content copied from that hand-back.

## Scores
D1 3/5 · D2 4/5 · D3 3/5 · D4 4/5 · D5 4/5 · D6 3/5

## Verification
- **H120/H121/H127:** +2.62 / +3.04 / +2.99 match jaccard_analysis.txt:5-6,12 (SAGE-VG − SAGE-SJ).
- **Weighting settings:** TAU=0.3 and EPS=0.2 (run.py:58,128-129).
- **Edge scores:** cosine of VGAE mu (run.py:68-81).
- **Attacked graphs:** the stored VGAE is re-encoded on each attacked graph and is not retrained (mechanism_diag.py:3-6,87; protocol.md:448-450).
- **Features:** the VGAE scorer has no node features, but the downstream SAGE and RUNG-lite do (protocol.md:16-17).

## Findings
1. **HIGH: the attack-effort caveat is missing** next to the +3 claim. protocol.md:299,327 say attack effort is not matched between arms, and the endpoint is the full-union worst-node.
2. **HIGH:** "Adaptive evaluation is now the field's standard" is overstated.
3. **HIGH:** "For the closest relatives, no" is too categorical. Adaptive evaluation was not checked for RS-GNN or GARNET.
4. **HIGH:** the novelty framing reads as settled even though several candidates were not opened.
5. **MEDIUM:** "structure-only" describes the scorer only. The downstream models use features.
6. **MEDIUM:** re-encoding is underspecified. The trained encoder is run on the attacked graph and is not retrained.
7. **MEDIUM:** the weighting formula should be stated per target node, with the uniform mix.
8. **MEDIUM:** score-scale versus detection is a diagnostic hypothesis, not an established mechanism.
9. **MEDIUM:** family P is described too broadly. It applies only to the registered endpoints: 50% deletion test accuracy and degree-shift OOD-worst.
10. **LOW:** mojibake in the file. The result column should also be labelled VG minus SJ.
