# Progress update: graph-poisoning robustness study (23 Dec 2026)

## Summary

- **Your three tests are done** (Amendment 16, Cora and Citeseer, Metattack at 20%).
  - Text-cosine edge weights recover a lot under Metattack.
  - The Bayesian step does not reliably beat using the cosine directly.
  - P(real) separates real from inserted edges well (AUC .966 / .984), but it ranks edges exactly as the raw cosine
    does, because it is a rising function of the cosine.
- **Structure-only scoring is closed** (a stopping decision, not proof that none can work). VGAE, Jaccard and the
  wider path score gave no reliable gain over plain GraphSAGE; the one exception, +1.17 on Cora after tuning, is
  exploratory. A VGAE trained without test-node edges barely detects inserted edges.
- **Edge cuts break once the attacker knows them.** A hard cut on the per-node P(real) (cosN) recovers almost all of
  ordinary Metattack's damage, but collapses (Cora 76.7 → 56.4) against a Metattack that knows the cut. Our best later
  cut (group-0) held up better but still fell to about the text MLP's level under an attack that knows it.
- **The most promising direction now changes where the supervision comes from.** Train GraphSAGE only on
  pseudo-labels from a text-only MLP (STRG, Li et al., ICLR 2023), and use the true validation labels to switch
  between that and plain GraphSAGE. In read-only checks this matches plain on clean Cora (Citeseer −0.27, not
  significant) and stays within about 1 point across the three poisoning attacks we tested it on.
- **Not yet shown:** robustness against an attacker who knows the switch. That attack is designed and is next.

Text features are used only as model input (the MLP) or in labelled text-reference arms, never to build the graph.

## 1. Your three tests (Amendment 16, Metattack at 20%, 15 attacked graphs per dataset)

Paired differences in test accuracy, Holm-adjusted over 14 tests. Cora / Citeseer.

| Test | Result |
|---|---|
| Accuracy drop under Metattack (plain GraphSAGE) | about 81.8 → 48.6 on Cora and 75.9 → 47.7 on Citeseer |
| Bayesian cosine weight − plain | +9.87 / +20.08, supported on both |
| Bayesian cosine weight − raw cosine weight ("remove the Bayesian step") | +1.46 inconclusive / −2.87 against |
| P(real) separation, AUC real vs inserted | cosine .966 / .984; Bayesian the same (it is monotone in cosine, so it cannot re-rank edges) |

Reading: in this setup the benefit appears to come from the cosine signal; the Bayesian step did not show a useful
accuracy gain over using the cosine directly.

## 2. Structure-only weighting (the original question): closed

| Check | Result |
|---|---|
| Amendment 10: VGAE weights without test-node edges (inductive) | worse than Jaccard and plain on all 3 datasets; the earlier advantage came from seeing test-node edges (+3.3 to +5.6) |
| Amendments 11–12: Bayesian mixture / wider path score | against or inconclusive; clean-graph cost 2–6 points |
| Amendment 13: tuned with Optuna | structure-only +1.17 on Cora only (exploratory); text cosine +2.0 / +2.2 |
| D9: VGAE held out from test-node edges, under Metattack | +0.05 / +0.12 over plain; detection AUC .59 / .66 |

## 3. Hard cuts on P(real): strong under Metattack, broken by an attacker who knows them

- **D3–D6:** a large part of the gap was how GraphSAGE averages weighted neighbours (soft weights shrink the
  neighbour term). Cutting edges with cosN's P(real) < 0.5 and renormalising per node gives Cora 76.68 under
  Metattack (plain 48.60), about the oracle that removes every inserted edge (76.51).
- **Where the attack lands:** 98.8% / 98.3% of inserted edges touch a training node (9.6% / 6.9% of real edges).
  A per-node prior on training endpoints (cosN) used this.
- **D8, an attacker that knows the cut:** the cut collapses, Cora 76.68 → 56.38 and Citeseer 74.94 → 58.05.
  68% / 81% of inserted edges pass it.
- **D10–D13, later fixes:** class agreement from a text MLP, a fake-edge model learned from the attacked graph
  (lpN), and an anchor built only from edges with no training endpoint (group-0).
  - The group-0 cut is the best cut we tried. Its clean cost is small and within the guardrail (−0.26 / −0.39 vs
    plain). On D8's cut-aware graphs it wins back +13.2 / +10.6 points over the collapsed cosN cut.
  - Against an attacker that knows it, it drops 7.9 / 6.3 points, to 69.7 / 68.6: about the text MLP (70.0 / 68.6);
    the oracle cut on those graphs is 69.9 / 71.2.
  - The D12 lpN cut fell further under its own attack (63.5 / 68.5).
- **D11 (evasion, pipeline-aware):** the cosine cut stays ahead of plain on all three datasets (+4.9 to +9.6).

## 4. The current approach: pseudo-label supervision plus a validation switch

**STRG** trains GraphSAGE only on the 80 most confident MLP pseudo-labels per class among the test nodes, on the
full poisoned graph. Its pseudo-labels are 89.6% / 83.9% correct.

**The switch** trains plain GraphSAGE and STRG, then keeps whichever has the higher true validation accuracy.

Mean test accuracy (%), 15 graphs per cell. "Cut-aware (D8)" knows the cosN cut; "lpN-aware" knows D12's lpN cut.
Neither attack knows STRG or the switch.

| | Clean | Metattack | Cut-aware (D8) | lpN-aware |
|---|---|---|---|---|
| **Cora** plain | 81.74 | 47.41 | 51.92 | 54.98 |
| Cora best cut (lpN) | 79.76 | 76.00 | 72.75 | 63.49 |
| Cora STRG | 78.30 | 77.83 | 77.70 | 77.09 |
| **Cora switch** | **81.74** | **77.83** | **77.70** | **77.09** |
| **Citeseer** plain | 75.51 | 46.57 | 55.49 | 59.34 |
| Citeseer best cut (lpN) | 75.37 | 74.62 | 72.12 | 68.49 |
| Citeseer STRG | 74.80 | 74.06 | 74.11 | 74.20 |
| **Citeseer switch** | **75.23** | **74.06** | **74.11** | **74.20** |

- On Cora the switch picked plain on all 15 clean graphs and STRG on every attacked graph, on both datasets.
- Cora, switch − best cut: +1.98 clean, +1.83 Metattack, +4.95 cut-aware, +13.59 lpN-aware.
- Citeseer: ties the cut on clean graphs and under Metattack; ahead on the cut-aware graphs (+1.99 / +5.72).
- Removing the training-node edges did not clearly help STRG (STRG on the group-0 graph vs the full graph: no clear
  gap except +0.83 on Citeseer Metattack).

## 5. Limits

- **No attack has yet targeted STRG or the switch.** Ordinary Metattack's objective includes validation nodes, and
  plain's validation accuracy fell with its test accuracy, which is consistent with how the switch noticed the
  attack. An attacker who spares validation might fool it.
- **Transductive:** STRG pseudo-labels the test nodes themselves (scored on their true labels).
- **Narrow evaluation of the switch:** two datasets (Cora, Citeseer) and Metattack-family poisoning only (the earlier
  cuts were also tested on Pubmed and under pipeline-aware evasion in D11).
- **Validation labels are used twice:** for early stopping and for the switch.
- These are read-only checks, not pre-registered tests. STRG is prior work, so the contribution would be the switch
  and the evaluation, not the pseudo-label idea.

## 6. Next

1. **Running now:**
   - iterated STRG (pseudo-labels from STRG's own GNN);
   - the number of pseudo-labels per class, chosen on validation;
   - edge cuts inside STRG;
   - an ensemble of 5 MLPs as the label source.
2. **Designed (D14):** a Metattack variant that damages test nodes while protecting validation, plus random-flip and
   fixed-arm controls.
3. **Candidate later steps:** PR-BCD, more datasets (Pubmed), and a pre-registered confirmatory test on fresh splits.
