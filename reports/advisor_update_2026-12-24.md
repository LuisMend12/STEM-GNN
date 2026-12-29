# Progress update: graph-poisoning robustness study (24 Dec 2026, results added 25–29 Dec)

This update follows the 23 Dec update. It covers the attacks aimed at our own defences (D14–D16), the ways of combining
models that came out of them, and what limits the current best rule.

## Summary

- **Attacks aimed at the defence.** We built three adaptive attacks, each aimed at the defence we had at the time.
  - **D14 (against the validation switch):** sa2 spares the validation nodes. On the 12 evaluation graphs it makes the
    validation switch from the last update keep plain GraphSAGE, which scores 70.2 (Cora) and 63.0 (Citeseer).
  - **D15 (against STRG):** a Metattack aimed at STRG's own pseudo-labelled set costs STRG about 3 points (15 graphs;
    STRG with its pseudo-label count chosen on validation).
    - Cora: 78.75 → 75.90 (ordinary Metattack → the stall attack).
    - Citeseer: 75.41 → 72.07.
    - In these results STRG stays above the text MLP: 75.9 vs 70.0 on Cora, 72.1 vs 68.6 on Citeseer.
  - **D16 (against the 3-way vote):** the vote meets the protocol's "holds" threshold, set in advance (a drop of less
    than 2 points): −1.4 on Cora, −1.5 on Citeseer, 15 graphs. The drop is still consistent: both intervals are below
    zero, and the vote did better under D16 on only 2/15 and 0/15 graphs. On Citeseer the vote ends only 2.2 points
    above the text MLP.
- **Best rule so far, on these attacks and datasets (voteC).** A per-node majority vote of three members:
  - STRG + true labels, a 5-seed ensemble;
  - STRG, a 5-seed ensemble;
  - the text MLP.

  It beats the plain vote by +0.7 to +2.3 under Metattack and its validation-sparing variants. Its worst mean over all
  7 attacks is similar to the plain vote's: 76.21 vs 76.25 on Cora, 70.91 vs 70.90 on Citeseer.
- **What limits it.** Pooled over 15 graphs, the vote's net extra errors under D16 fall mostly where the text MLP is
  wrong: 85% on Cora, 90% on Citeseer. Ranking each graph's test nodes by MLP confidence, 83% (Cora) and 97%
  (Citeseer) fall in the less-confident half. The variants in §3 moved the worst mean by at most about 0.5 points.
- **Latest checks (§4):**
  - abstaining on the MLP's less-confident nodes does not beat voteC;
  - Qwen-augmented text features raise the vote only under D16, and most of that edge disappears when the attack is
    aimed at the Qwen MLP (D18, Cora);
  - adaptive attacks on the 5-seed-MLP vote (D17) and the Qwen vote (D18) both meet the "holds" threshold, and every
    vote variant ends near the same level (about 76–77 on Cora, 71 on Citeseer).
- **Checks run 25–26 Dec (§5):**
  - Randomly dropping half the edges when the vote's graph members predict raises the worst mean to 76.72 (Cora) and
    72.35 (Citeseer), vs 76.29 and 70.91 for voteC, with no cost on clean graphs. No attack has yet been aimed at the
    random drops; that attack (D19) has since run (§6).
  - A fixed cap on how much neighbours count lowers the vote under the attacks aimed at STRG and the vote.
  - Softening the pseudo-labels on unsure nodes gives small positive differences; only 2 of the 16 comparisons
    (Cora stall, Citeseer vatk) have intervals that exclude zero.
  - At 5–10% budgets, the stall and vatk attacks cost plain GraphSAGE on Cora only 2.1–4.3 points, and voteC is not
    reliably better than plain there; voteC's clear wins at small budgets come against ordinary Metattack and sa2.
- **Checks run 26–27 Dec (§6):**
  - D19, an attack averaged over the random edge drops, meets the "holds" threshold. Edge-drop's lead over voteC
    shrinks but stays above zero: Cora +0.31 [+0.08, +0.54], Citeseer +0.93 [+0.54, +1.31].
  - Qwen-7B text features beat Qwen-1.5B (MLP +1.71 Cora, +1.13 Citeseer); the Qwen-14B MLP did not reliably improve on
    the 7B MLP. These are non-adaptive results.
  - D18 on Citeseer also meets the "holds" threshold, but the Qwen-1.5B vote's lead over voteC disappears under it
    (+1.00 under D16, −0.34 [−0.85, +0.17] under D18), as it largely did on Cora.
  - Among the votes compared, the one combining edge-drop with Qwen-1.5B features has the highest worst mean: 76.84 (Cora) and 72.76
    (Citeseer), vs 75.19 and 70.91 for voteC. No attack has yet been aimed at its Qwen MLP; D20 does this for the
    7B version (§7).
- **Checks run 27–29 Dec (§7):**
  - D20 combines D18 (using the Qwen-7B MLP's predictions) with D19's average over random edge drops. It is a "hit" on Cora (−2.25 vs D16) and holds on
    Citeseer. That vote's lead over voteC falls to +0.85 (Cora) and −0.20 (Citeseer, interval includes zero). The
    edge-drop vote's own lead over voteC stays above zero under D20: +0.37 [+0.08, +0.65] (Cora), +0.46
    [+0.10, +0.82] (Citeseer).
  - WikiCS (third dataset, 6 graphs, 5% budget): voteC beats plain GraphSAGE on all 6 graphs, by +7.31 under
    Metattack and +2.92 under D16, and D16 holds. Edge-drop adds little there (+0.18 under D16).

Text features are used only as model input (the MLP and its pseudo-labels), never to build or weight the graph.

## 1. Attacks aimed at our own defences

The two tables give mean test accuracy (%) on the **12 evaluation graphs** per dataset (attack seeds 1–4). The 3
seed-0 graphs per dataset were used to calibrate thresholds and are left out. The separate D15 and D16 analyses below
the tables use all 15 graphs. The attacks are:

| Name | What it does |
|---|---|
| meta | ordinary Metattack |
| sa1, sa2 | D14 variants that spare the validation nodes |
| rand | random flips at the same budget |
| st80 / stall | D15: Metattack aimed at STRG's pseudo-label set (80 per class / all test nodes) |
| vatk | D16: aimed at the vote |

All use a 20% budget.

| Cora (12 graphs) | clean | meta | sa1 | sa2 | rand | st80 | stall | vatk |
|---|---|---|---|---|---|---|---|---|
| text MLP | 69.87 | 69.87 | 69.87 | 69.87 | 69.87 | 69.87 | 69.87 | 69.87 |
| plain GraphSAGE | 81.74 | 46.89 | 46.39 | 66.33 | 79.86 | 75.83 | 75.85 | 74.97 |
| validation switch (last update) | 81.78 | 78.70 | 79.13 | **70.16** | 79.66 | 75.83 | 75.85 | – |
| STRG (5 seeds) | 79.09 | 79.25 | 79.23 | 78.43 | 78.41 | 75.73 | 76.00 | 75.39 |
| STRG + true labels (5 seeds) | 81.70 | 79.31 | 79.25 | **76.23** | 79.75 | 77.32 | 77.56 | 76.45 |
| vote (plain, STRG, MLP) | 80.39 | 77.19 | 77.17 | 78.17 | 79.10 | 76.60 | 77.55 | 76.25 |
| **voteC** | 80.02 | 79.36 | 79.43 | 78.91 | 79.23 | 76.85 | 77.73 | 76.21 |

| Citeseer (12 graphs) | clean | meta | sa1 | sa2 | rand | st80 | stall | vatk |
|---|---|---|---|---|---|---|---|---|
| text MLP | 68.65 | 68.65 | 68.65 | 68.65 | 68.65 | 68.65 | 68.65 | 68.65 |
| plain GraphSAGE | 75.47 | 46.51 | 47.46 | 60.81 | 73.39 | 71.84 | 70.52 | 69.77 |
| validation switch (last update) | 75.84 | 75.43 | 75.01 | **63.04** | 74.32 | 73.79 | 72.27 | – |
| STRG (5 seeds) | 75.89 | 75.44 | 75.13 | 75.17 | 74.53 | 73.50 | 72.33 | 70.88 |
| STRG + true labels (5 seeds) | 76.12 | 75.33 | 75.10 | **71.75** | 74.65 | 73.82 | 72.56 | 71.03 |
| vote (plain, STRG, MLP) | 76.29 | 74.27 | 73.92 | 74.55 | 74.81 | 74.05 | 72.63 | 70.90 |
| **voteC** | 76.09 | 75.62 | 75.20 | 75.24 | 74.62 | 73.94 | 72.65 | 70.91 |

- **D14.** When the attacker spares the validation nodes, validation accuracy stops flagging the attack, so the switch
  keeps plain. For the same reason, validation picks a large weight on the true labels under sa2, which is why
  STRG + true labels loses there.
- **D15 (15 graphs; STRG with its pseudo-label count chosen on validation).** Against ordinary Metattack, the drop is
  −2.86 [−3.60, −2.11] on Cora and −3.34 on Citeseer. Under these two attacks (st80/stall), every inserted edge has at least
  one test-node endpoint and only about 3% touch a training node. Under ordinary Metattack, 79–82% of inserted edges touch a test
  node.
- **D16 (15 graphs).** The attacker knows the MLP's predictions. It pushes STRG off the likely truth where the MLP looks
  right, and onto the MLP's label where the MLP looks wrong.
  - Vote under vatk − vote under stall: Cora −1.41 [−2.11, −0.71], Citeseer −1.54 [−2.04, −1.04]. That meets the
    pre-set "holds" threshold (mean drop under 2 points, lower interval end above −4), despite a consistent drop.
  - vatk is now the lowest-scoring attack for every vote variant.

## 2. Ways of combining the models

- **Agreement switch.** Keep plain only when plain and STRG predict the same label on at least a fraction τ of the test
  nodes. This needs no labels to apply. τ was calibrated with the test labels of the 3 seed-0 graphs and is reported on
  the other 12.
  - It avoids the validation switch's sa2 collapse: Cora sa2 78.04, the same as STRG.
  - Its worst result, 74.81 on st80 for Cora, is below the vote's 76.60.
- **STRG + true labels (joint).** The 5-seed version comes close to plain on clean Cora: 81.70 vs 81.74. It loses under
  sa2 because validation over-weights the true labels.
- **Label-free weight (A).** Choose the largest weight on the true labels whose predictions still agree with STRG on at
  least a fraction τ of the test nodes. τ is calibrated as above.
  - Under sa2 it improves over joint by +1.67 on Cora and +3.96 on Citeseer. On Cora it stays 0.29 below STRG, an
    interval that crosses zero.
  - On Cora it loses to STRG under meta (−1.20) and sa1 (−1.64).
- **voteC.** Against the plain vote, under meta / sa1 / sa2:
  - Cora: +2.18 / +2.26 / +0.74.
  - Citeseer: +1.35 / +1.28 / +0.69.
  - All of these intervals are above zero.
  - Cost on clean graphs: −0.36 on Cora, −0.20 on Citeseer (the Citeseer interval crosses zero).

## 3. What limits the vote now

**Where D16's damage lands** (net extra errors, vatk minus stall, pooled over 15 graphs):

| | On MLP-wrong nodes | In the less-confident half (within-graph rank of MLP confidence) |
|---|---|---|
| vote, Cora | 84.9% | 82.9% |
| vote, Citeseer | 89.5% | 97.1% |
| voteC, Cora | 76.9% | 78.6% |
| voteC, Citeseer | 77.3% | 96.0% |

*Correction:* the 24 Dec draft binned nodes by an absolute MLP confidence of 0.5. On 11 of the 30 graphs the MLP's
softmax is near flat (every test node below 0.5) although its predicted labels stay accurate, so that cutoff is not
comparable across graphs. The rank-based shares above replace it.

**Variants tried, each compared with voteC (12 graphs):**

| Variant | Cora | Citeseer |
|---|---|---|
| Confidence gate (less-confident fraction g → STRG + true labels; g calibrated as τ) | trade-off: clean +1.22, sa2 −1.25, vatk +0.48; worst mean 76.76 vs 76.29 | calibration chose no gating (identical to voteC) |
| Label propagation of the MLP, in place of the MLP | trade-off: clean +1.14, sa2 −1.13; worst mean 76.64 | clean +0.08, sa2 −0.42 (interval below zero) |
| 5-seed MLP throughout (voteD) | every interval crosses zero; worst mean 76.62 | st80 +0.51 and vatk +0.42 (intervals above zero); worst mean 71.33 vs 70.91 |

- The 5-seed MLP shows no significant accuracy difference from the single MLP, and the direction differs by dataset:
  69.59 vs 69.87 on Cora, 68.98 vs 68.65 on Citeseer.
- The voteD result is not adaptive, because the attacks were built against the single MLP. D17 tests it adaptively.
- Recomputing the same arms with the same seeds moves them by about 0.1. Differences of a few tenths should be read
  with care.

## 4. Latest checks (run 24–25 Dec)

**A. Abstain on unsure nodes.** STRG trains only on the more confident half of the test nodes (within-graph rank of
MLP confidence, fixed in advance), and on the less-confident half the MLP's ballot is dropped. (A first version used an
absolute 0.5 cutoff; it kept no nodes on the near-flat graphs and was discarded.) Against voteC, 12 graphs:

- Cora: no variant differs reliably under any attack, except a −0.52 loss under st80. Under vatk: +0.47 [−0.57, +1.52].
- Citeseer: below voteC under every attack (−0.66 to −1.80); only the meta interval excludes zero.

**B. Qwen-augmented text features.** MLP on the existing features plus Qwen2.5-1.5B embeddings (text as model input
only). Not adaptive: the attacks were built against the plain MLP.

| 12 graphs | Cora | Citeseer |
|---|---|---|
| Qwen MLP − plain MLP | +2.89 [+1.69, +4.09] | +0.95 [−0.23, +2.14] |
| voteQ − voteC, clean and the other 6 attacks | every interval crosses zero | every interval crosses zero |
| voteQ − voteC, vatk | +1.06 [+0.28, +1.83] | +1.27 [+0.37, +2.16] |
| worst mean, voteQ vs voteC | 77.34 vs 76.29 | 72.18 vs 70.91 |

**D17 and D18: adaptive attacks on the two new votes** (15 graphs; same reading rule as D16).

| | Attack aimed at | Change in the vote vs D16 | Edge over voteC: under D16 → under the aimed attack | Reading |
|---|---|---|---|---|
| D17, Cora | 5-seed MLP (voteD) | +0.28 [−0.14, +0.70] | +0.47 [+0.10, +0.85] → +0.13 [−0.11, +0.37] | holds |
| D17, Citeseer | 5-seed MLP (voteD) | −0.18 [−0.52, +0.17] | +0.24 [−0.15, +0.64] → −0.29 [−0.66, +0.09] | holds |
| D18, Cora | Qwen MLP (voteQ) | −0.71 [−1.52, +0.09] | +1.21 [+0.49, +1.92] → +0.30 [−0.25, +0.84] | holds |

- In each case the variant's edge over voteC is smaller once the attack is aimed at its text member. Most of the Qwen
  vote's non-adaptive edge came from the attack not being aimed at the Qwen MLP. D18 was run on Cora only.
- Under the attacks aimed at them, the vote variants end close together: Cora voteC, voteD and the label-propagation
  vote span 76.75–76.95 under D17, and voteQ is at 76.62 under D18; Citeseer 70.97–71.26 under D17.

## 5. Checks run 25–26 Dec

All on the 12 evaluation graphs, each change to voteC's graph members fixed in advance. None of the attacks below was
built against the changed members, so these are non-adaptive results.

| Change to the graph members | Clean | Attacks aimed at STRG and the vote (st80, stall, vatk) | Worst mean, Cora | Worst mean, Citeseer |
|---|---|---|---|---|
| voteC (reference) | – | – | 76.29 | 70.91 |
| Fixed neighbour share (each layer mixes self and neighbour mean 50/50) | about +0.25, intervals cross zero | worse: Cora −0.69 to −0.84; Citeseer −1.31 under stall | 75.60 | 70.79 |
| Edge-drop at prediction (mean over 30 random subgraphs keeping half the edges) | Cora −0.03, Citeseer +0.28 | better: Cora +0.44 to +0.59; Citeseer +0.66 to +1.44 (vatk +1.44 [+0.72, +2.16]) | 76.72 | 72.35 |
| Softer pseudo-labels on the less-confident half | about +0.3, intervals cross zero | small: only Cora stall (+0.53) and Citeseer vatk (+0.79) exclude zero | 76.68 | 71.70 |

- **Edge-drop improves the vote over voteC under all three of these attacks on both datasets, but it has not yet
  faced an attack aimed at it.** Random-smoothing
  defences often look stronger until the attacker optimises against their average prediction, so D19 rebuilds the D16
  attack to do exactly that. D19 is running together with two follow-ups: the keep rate chosen on validation and
  edge-drop during training, and edge-drop combined with the Qwen MLP.
- **Budget sweep** (the first 5% and 10% of each 20% attack's flips, an approximation to attacks run at those budgets).
  - On Cora, stall and vatk leave plain GraphSAGE at 77.4–79.6 at 5–10% budgets (clean 81.74). voteC is not
    reliably above plain under either at either budget, and it is 1.63 points lower on clean Cora.
  - voteC's large margins at small budgets come against ordinary Metattack (Cora +17.5 over plain at 5%) and sa2
    (+3.6 at 10%).
  - On Citeseer voteC is +0.66 to +1.39 above plain under stall and vatk at 5–10%; the interval crosses zero only
    for stall at 5%.

## 6. Checks run 26–27 Dec

**D19: an attack aimed at edge-drop.** D16 rebuilt so each flip is scored on the vote's average over 8 random
half-edge subgraphs, as the defence predicts. Reading on 15 graphs: holds on both datasets (Cora −1.26 [−1.98,
−0.54] vs D16; Citeseer +0.88 [+0.58, +1.18], so D19 is weaker than D16 there). On Cora, D19 is the lowest-scoring
attack for every vote, voteC included.

| 12 graphs | Cora | Citeseer |
|---|---|---|
| Edge-drop vote − voteC, under D16 | +0.46 | +1.43 |
| Edge-drop vote − voteC, under D19 | +0.31 [+0.08, +0.54] | +0.93 [+0.54, +1.31] |
| Worst mean: voteC / edge-drop vote / edge-drop + Qwen-1.5B vote | 75.19 / 75.50 / 76.84 | 70.91 / 72.34 / 72.76 |

- Choosing the keep rate on validation, or also dropping edges during training, gave no consistent further gain;
  a few individual comparisons were positive.
- The edge-drop + Qwen vote's lead has not been tested against an attack on its Qwen MLP.
- Reproducibility: rerunning the edge-drop members reproduced all but 0.14% of test predictions. A rerun of the same
  script changed one near-tied validation choice, so CPU training here is not bit-for-bit repeatable.

**Larger text models** (non-adaptive, 12 graphs; text MLP accuracy, which no attack changes):

| | Cora | Citeseer |
|---|---|---|
| Plain features / + Qwen-1.5B / + Qwen-7B / + Qwen-14B | 69.87 / 72.76 / 74.47 / 74.67 | 68.65 / 69.60 / 70.73 / 70.58 |
| 7B − 1.5B | +1.71 [+0.67, +2.75] | +1.13 [+0.55, +1.71] |
| 14B − 7B | +0.19 [−0.51, +0.90] | −0.16 [−1.50, +1.19] |

The 14B model ran in bfloat16 to fit one GPU (1.5B and 7B in float32), so precision changes along with size.

**D18 on Citeseer** (15 graphs): holds (−0.64 [−1.41, +0.13] vs D16). The Qwen-1.5B vote's lead over voteC goes from
+1.00 [+0.21, +1.80] under D16 to −0.34 [−0.85, +0.17] under D18; on Cora from +1.21 to +0.30 [−0.25, +0.84].

**Smaller checks.**
- Budget shortcut: in 8 comparisons (2 graphs per dataset, stall and vatk), a fresh 5% attack matched the first 5%
  of the stored 20% attack flip for flip.
- WikiCS as a third dataset: 11,701 nodes, 215,603 edges, 10 classes, texts for every node. One exact Metattack takes
  about 14.5 h at 20% (over the 12 h job limit) or 3.6 h at 5% on an A100.

## 7. Checks run 27–29 Dec

**D20: an attack aimed at the edge-drop + Qwen-7B vote.** D18 with the Qwen-7B MLP's predictions, plus D19's average
over random edge drops. Reading on 15 graphs: Cora "hit" (−2.25 [−2.81, −1.69] vs D16, 1/15 graphs better), Citeseer
holds (+0.35 [−0.25, +0.95]).

| 12 graphs | Cora | Citeseer |
|---|---|---|
| Edge-drop + Qwen-7B vote − voteC, under D16 | +2.90 | +2.33 |
| Edge-drop + Qwen-7B vote − voteC, under D20 | +0.85 [+0.27, +1.43] | −0.20 [−1.14, +0.74] |
| Edge-drop vote − voteC, under D20 | +0.37 [+0.08, +0.65] | +0.46 [+0.10, +0.82] |
| Worst mean over 10 attacks: edge-drop + Qwen-7B / edge-drop / voteC | 76.94 / 75.51 / 75.19 | 73.24 / 72.34 / 70.91 |

- As in D18, most of a Qwen vote's lead disappears once the attack uses the Qwen MLP's predictions. The edge-drop
  vote's mean is above voteC's under every attack in the D20 analysis; its paired intervals are above zero under
  D16, D19, D20 and D19 with 32 subgraphs.
- D19 with 32 random subgraphs per flip instead of 8 scored higher for the edge-drop vote (+0.83 on Cora, +0.82 on Citeseer),
  so D19 was not too weak.

**WikiCS, first round** (6 graphs: 3 splits × 2 attack seeds; 5% budget; GraphSAGE settings tuned on WikiCS
validation with plain GraphSAGE, so no text-weighted model is involved).

| | Clean | Metattack | D16 |
|---|---|---|---|
| Plain GraphSAGE | 80.31 | 70.48 | 73.94 |
| Text MLP | 70.90 | 70.89 | 70.89 |
| voteC | 79.33 | 77.78 | 76.87 |
| Edge-drop vote | 79.23 | 77.79 | 77.05 |

- voteC − plain: +7.31 [+5.62, +8.99] under Metattack and +2.92 [+1.17, +4.67] under D16, on all 6 graphs; −0.98 on
  clean graphs.
- D16 holds: voteC −0.92 [−1.89, +0.06] vs Metattack.
- Edge-drop vote − voteC: −0.10 clean, +0.00 Metattack, +0.18 [+0.00, +0.36] D16.
- With 6 graphs this shows direction only. A second round (9 more graphs at 5%, the same 6 graphs at 10%) and a
  degree-scaled edge-drop are running.

## 8. Limits

- **Scope.** Cora and Citeseer at a 20% budget, plus a first WikiCS round at 5% (6 graphs); Metattack-family
  poisoning with a linear surrogate.
- **These are read-only checks, not pre-registered tests.**
  - The thresholds τ and c were calibrated with the test labels of 3 graphs per dataset and are reported on the other
    12.
  - The pseudo-label count k and the true-label weight λ are chosen on validation labels, which an attacker can poison
    (D14).
- **Transductive.** STRG pseudo-labels the test nodes themselves. STRG is prior work (Li et al., ICLR 2023). The
  contribution would be the combination rules and the adaptive evaluation.
- **The floor is the text MLP.** Every member of the vote either is the MLP or learns from its labels, so an attack that
  locks in the MLP's mistakes limits all of them.
