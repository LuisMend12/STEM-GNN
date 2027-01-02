# Learning Progress

No learning events recorded yet.

## Pending decision: failed Part R reproduction check
- 2026-11-26: the pre-declared exact-reproduction check failed for Cora Part R: 7/50 cells differ from the original run in the STEM-based arms (and sometimes SAGE-VG); Part A reproduces exactly. Same CPU type everywhere; likely run-to-run floating-point nondeterminism. A probe rerunning two mismatched cells twice each is running (job 34203625).
- Stage: resolved 2026-11-26. Learner decision: report the 7 cells, continue with the new (reproducible) values, and recompute the original H100-H104. AI feedback: show original and recomputed side by side; only H100 and the R clean guardrail can change (all mismatches at 0/2000 edges); H102's S-VGr arm was not re-run. Recorded as protocol Amendment 3.
- Probe result (2026-11-26): the new code is deterministic (2 reruns x 2 cells on 3 nodes are bit-identical to the grid). The 7 mismatches are in the ORIGINAL experiment's runs (up to 3.48 points, S0 at 0 edges graph 9; earlier '2.3' was S-VG at 2000 edges graph 2), cause unidentified. The nondeterminism hypothesis is refuted for current runs. The original H100 at 2000 edges used 4 of the 7 affected cells.

## Pending decision: dataset extension
- Learner asked (2026-11-25) to also run on PubMed, Wiki-CS, Arxiv, WN18RR, FB15K237, HIV, PCBA, plus an "Avg." column.
- Stage: awaiting reasoning (Build checkpoint).
- Facts given: only Cora/Pubmed have ready .pt files; Wiki-CS and Arxiv need download and text encoding (Arxiv 169k nodes, very costly attacks); WN18RR/FB15K237 are link tasks and HIV/PCBA are graph tasks, needing new threat models and metrics; averaging mixes accuracy, AUC and AP.
- Awaiting: learner's scope, threat model and metric per task type, meaning of Avg., and Arxiv cost handling.
- Learner said "try our experimental setup on these datasets". Wiki-CS (node task, setup applies unchanged) was approved at an Implementation checkpoint and is being implemented as descriptive only (Amendment 1). Still awaiting: the threat model and metric for link tasks (WN18RR, FB15K237) and graph tasks (HIV, PCBA), Arxiv's cost, and the meaning of Avg.

## Pending decision
- 2026-11-25: learner asked for Codex to draft answers to all open questions; Codex draft saved at experiments/vgae-followup/design_options_codex_draft.md (proposals only, not learner decisions).
- 2026-11-26: Q1 resolved: learner adopted Codex's option B criteria verbatim (no own reasoning given), recorded as protocol Amendment 2 before Cora accuracy was inspected; AI chose the implementation details (per-node recompute from checkpoints; interim Bonferroni x8 bound). Q2-Q5 still awaiting the learner's choice.
- Decision: criteria for telling attack weakness (gradient obstruction) from real robustness in the VGAE follow-up, before any smoke or grid run.
- Stage: awaiting reasoning (Build checkpoint).
- Current AI-proposed plan: H110 (S-VG − S0 ≥ +2 on the expanded union) is the deciding test; the drop in S-VG's own-attack worst-node when weight-aware attacks are added is a descriptive flag (≤ −3 points).
- Awaiting: the learner's own criteria and how each new attack type would discriminate the two explanations.
- Learner chose (2026-11-25) to launch the smoke cells first and set the criteria later; still awaiting reasoning. Smoke cells 34128298-34128301 launched.
- Full grid queued 2026-11-25 (Rc 34146014, Rp 34146015, Ac 34146016/17, Ap 34146018/19/20, Pubmed smoke resume 34146021/22). Accuracy outcomes are not being inspected until the criteria are set; only reproduction equality and timing were checked.

Note: learning mode started 2026-11-25, after the VGAE follow-up protocol and code
(experiments/vgae-followup/) were already written by the AI and Codex-reviewed. Those
design choices are AI-proposed, not learner decisions.

## Interim Cora analysis (2026-11-27, job 34234992; Codex-reviewed)
- Recomputed original H100 +0.03 -> -0.44 (still AGAINST); original R clean guardrail flips to NOT MET; H103 unchanged (SUPPORTED).
- H110 +2.07 [+0.68,+3.45], Bonferroni bound .0511 -> pending full Holm; Q1 Cora INCONCLUSIVE (only the support p misses).
- H113, H117 AGAINST; H111, H112, H116 pending. Pubmed A grid complete; next: q1_diagnostic pubmed, then full analysis.

## Final H110-H117 analysis (2026-11-29, job 34419805; Codex results review applied)
- No claim C1-C4 met. H110 Cora +2.07, Holm .0511 -> INCONCLUSIVE; H114 Pubmed +1.20 inconclusive; H113/H117 AGAINST; rest inconclusive.
- Exploratory: SAGE-VG - SAGE adaptive +3.39 (15/15) Cora, +3.00 (9/9) Pubmed, incl. its own strong + weight-aware attacks; costs ~1 pt under heavy random noise on Pubmed.
- Wiki-CS R: 13 preempted cells resubmitted (job 34419811); Wiki-CS still descriptive-only and excluded.

## Wiki-CS complete (2026-11-30, job 34420592; Codex results review applied)
- H110-H117 unchanged. Wiki-CS (descriptive): S-VG - S0 random injection +0.72..+1.49 (top level +1.49 [+0.37,+2.62]); adaptive +0.99, 8/9; S-SJ beats S-VG under adaptive by 2.31 (9/9); SAGE-VG adaptive gain only +0.90.
- Anomaly: RUNG-lite collapses at Wiki-CS R levels 3-4 (acc ~23, macro-F1 ~4); cause unverified (prediction counts needed). RUNG-VG contrasts there are dominated by the collapse.

## RUNG-lite collapse diagnostic + advisor report (2026-12-02; Codex-reviewed)
- Wiki-CS L3-4: RUNG-lite fails to train (best val 22.8; MLP output ~uniform, single class at k=0); RUNG-VG avoids it. Mechanism (all edges kept, weak anchor) untested. Cora control fine.
- Advisor report written as a Claude Doc: https://claude.ai/artifact/9UHG4vSqh6h9GyGLiyqEoL

## 2026-12-04 — Research question broadened (slides)
- Learner asked to generalize the RQ beyond STEM-GNN to other architectures (e.g. SAGE).
- Cover now asks: "Do edge weights learned from graph structure make GNNs more robust?" and is scoped to STEM-lite, SAGE and RUNG-lite.
- Evidence gap: the "beyond simpler weighting" part (Jaccard, S-SJ) was tested only for STEM-lite. SAGE and RUNG were compared only to their unweighted versions.
- Codex reviews: round 2 NO-GO, 3 fixes applied; round 3 GO. Deck republished as version 1796436415-cb10.
- Pending learner decision: whether to add Jaccard arms for SAGE and RUNG (SAGE-SJ, RUNG-SJ), so the broader question is fully testable.

## 2026-12-04: Jaccard arms launched, Citeseer and paper protocols designed
- Jaccard arms SAGE-SJ and RUNG-SJ (Amendment 4): sparse differentiable Jaccard; the selfcheck passed (jobs 34876508/34876562). The grid was submitted as jobs 34877318-34877323: A = Cora 15, Pubmed 9, Wiki-CS 9; R = 50 per dataset.
- Codex review of jaccard_arms: NO-GO with 7 items. Applied 1, 2, 3 (partly: macro-F1 added; a mismatch is recorded rather than stopping the cell), 5, 6 (the bitwise test was extended to Pubmed and Wiki-CS) and 7. Rejected 4: JSON null loads as None and compares equal.
- Learner decision: add Citeseer, pre-registered (H124-H128 join the H120-H128 Holm family).
- Learner decision: mirror the STEM-GNN paper's evaluation (clean, edge deletion, feature masking, degree and homophily shift, tri-objective) on Cora, PubMed, WikiCS, Arxiv and Citeseer. Primary family P (60 tests) = edge deletion at 50% and degree OOD-worst; VG vs. unweighted and VG vs. Jaccard.
- Pending: Codex review of paper_rqs.py, prep_tags.py and followup_cs.py; data prep jobs 34877757 (Citeseer) and 34877758 (Arxiv).
- Open for the learner: whether to keep the +2/+1 thresholds for the paper-protocol family. Effects of random deletion may be smaller. Decide before any results are seen.
- 2026-12-05, learner decision: keep the +2 / +1 thresholds for family P, for consistency. Recorded in protocol.md before any paper result was opened.
- Paper grid: Cora, PubMed, WikiCS and Citeseer done (200/200). Arxiv submitted as job 34900844. paper_analysis.py: Codex NO-GO; fixes 1-4 applied. Fix 5 rejected: it flagged corrupted characters, but the file is valid UTF-8.

## 2026-12-06: Family P (paper protocols) results
- Arxiv 40/40 done (8 tasks preempted and resubmitted as job 34909706). The analysis ran on the cluster (job 34940948) on 240 files with one code hash. Output: experiments/vgae-followup/paper_analysis.txt on the cluster.
- Result: 1 of 60 supported, Wiki-CS RUNG-VG − RUNG-lite at E1 (+2.39, Holm p = .0006). Clean accuracy is +2.59 for the same pair, so the gain is in clean accuracy and simply persists under edge deletion. It also reflects RUNG-lite's known training collapse on Wiki-CS (sd 1.84 vs 0.43). Other verdicts: 47 against (no gain ≥ +1 point; this does not mean harmful), 12 inconclusive (mostly the noisy Cora and Citeseer cells).
- Codex review: GO with a framing requirement. Describe the result as a clean-accuracy gain, not a robustness gain, and do not present it as structure-only, since RUNG's coefficients read text. Codex's quoted table means were wrong, but its differences were right; I checked the differences myself.
- The watcher was down overnight; 25 attack cells stalled and were resubmitted at 08:52. H120-H128 is still waiting on Wiki-CS (0/9) and Citeseer (0/15) Jaccard cells.

## 2026-12-07: Slides updated
- Deck v1796676071-8855 (https://claude.ai/artifact/HVyrPBNMP3s1yqN11iMBuh): new slides paper (family P table), masking (exploratory lead), status (H120-H128 progress); updated cover, setup, answer, caveats, next.
- Codex fact-check: NO-GO with 8 items. Applied 1-4 and 7, plus the column label from 6. Rejected 6's ranges (they mixed up pairs; recomputed from paper_analysis.txt), 5 (H120-H123 are SAGE/RUNG, not STEM-lite) and 8's title change (the title is the learner's chosen research question; the pass is already qualified on the slide).
- Cluster: the self-renewing watcher job watch_sj (34961903) now resubmits stalled attack cells.

## 2026-12-09: Amendment 6 (family M) and H120-H128 results
- Learner decision: pre-register the methodological analysis first. Amendment 6 written (M1 = gain shrinkage from U_std to U_full; M2 = change in VG-vs-Jaccard gap once Jaccard arms are attacked; 15 tests, +2/+1 rules). Codex: GO with one wording fix (applied).
- analyze_jaccard.py: Codex NO-GO with 3 fixes (duplicate-row check, row split/seed check, sign of own-drop label), all applied. Ran on cluster job 35077798; output experiments/vgae-followup/jaccard_analysis.txt.
- H120-H128: SUPPORTED H120 (+2.62), H121 (+3.04), H122 (+3.54), H124 (+2.21), H126 (+2.79), H127 (+2.99); inconclusive H123, H125, H128. All guardrails met. C5 SAGE MET; C5 RUNG NOT MET (H123).
- Family M: 0/15 supported. M1 shrinkage 0.13-1.40 points; M2 between -0.27 and +0.64. C-M1 and C-M2 NOT MET: the "weak evaluation inflates comparisons" hypothesis was not supported at the +2 bar. Absolute worst-node drops a lot (e.g. Pubmed S0 42.3 -> 32.9), but gaps between arms are stable.
- Codex results review: verdicts, Holm values and gap arithmetic verified. Its NO-GO on a hash mismatch was a prompt error (I gave the script hash, not the output file hash). Caveats to keep: SAGE's gain is specific to adaptive attacks (family P vs SAGE-SJ was AGAINST on random deletion and degree shift); Wiki-CS 1/9; RUNG CIs wide; attack convergence not recorded; effort not matched.
- Slides updated (v1796820882-393a): new "jaccard" slide (H120-H128 table); "attacks" rewritten for family M; answer/cover/effects/next revised; "status" removed. Codex fact-check: NO-GO with 11 items, all numbers verified; 9 scope/label fixes applied (items 9 and 11 needed no change).

## 2026-12-09: Mechanism diagnostic, prior-art check, Amendment 8 screen
- Amendment 7 (family D) ran on cluster jobs 35078708 and 35078709. Result: 6/6 SUPPORTED, so the pre-registered reading is "detection" on Cora, Pubmed and Citeseer. Output: experiments/vgae-followup/mechanism_analysis.txt.
- Prior-art brief: reports/structure-only-edge-weighting.md; notes in research_notes/structure-only-edge-weighting/. Both rigor reviewers were run, and the verified fixes were applied; raw reviews are in reports/reviews/.
  - Key additions: GPR-GAE (adaptive, inductive, uses features), SVD-GCN, Geisler 2020 temperature result, and Gosch 2023's memorisation result for transductive evasion. The latter two were added in review and not read in full.
  - Rejected: the reviewer's "ICML 2025" venue for GPR-GAE.
- Learner decision: try structural node features in the VGAE. They exclude text, chosen over text features and over "both".
- Learner decision: run the memorisation check and the feature screen side by side.
  - This is Amendment 8, a descriptive transfer-only screen with five arms: VG-re, VG-ind, VGs, VGs-only, SJ.
  - Code: STEM-GNN/scripts/vgae_weighting/scorer_screen.py.
  - Codex review was NO-GO. The units finding was rejected (an.paired already scales by 100); the Pubmed cost, wording and gate points were accepted.
  - Selfcheck determinism failure: 4-thread float noise, also present in the original train_vgae; the check now uses a tolerance.
  - Selfcheck job 35079099, then Pubmed feasibility gate 35079100.
  - Pending: Codex fix-check and the grid after the gate.

## 2026-12-11: Screen, completion and Bayesian dev results
- Learner decisions:
  - test edge completion (Amendment 9);
  - build a Bayesian noisy-graph model to avoid memorisation, with an inductive split and expected-graph inference;
  - set rho with a sensitivity grid (0, .2, .4, .6), since it cannot be learned from one graph.
- **Amendment 8 screen** (transfer-only, Codex-checked):
  - VG-ind − VG-re worst-node: −2.87 / −5.73 / −3.62.
  - VG-ind − SJ: +0.09 / −1.92 / −0.49, i.e. no material advantage (< +1) on all 3 datasets.
  - VGs-only is at Jaccard level; VGs is NO-GO.
  - Reading: consistent with a substantial contribution from test-node edge information. This is not causal proof and does not refute the adaptive H120-H128 results.
- **Amendment 9 completion:**
  - 24/24 tests AGAINST; every point estimate is negative (−0.19 to −14.56).
  - The unperturbed-graph guardrail is NOT MET in 11/24.
  - Only 2–7% of added edges restore deleted ones.
- **Bayesian model, synthetic-SBM dev checks.** Both versions fail the pre-stated criteria.
  - v1: rates stuck near rho .7 and s .015.
  - v2 (EM):
    - learned s collapses to 0;
    - ranking AUC 0.62–0.71, against Jaccard 0.60–0.68 and the same-block benchmark 0.78–0.82;
    - completion AUC: Jaccard 0.91–0.98 vs the model's 0.68–0.75;
    - no sampled pair reaches q > .5.
  - Codex: the s collapse is not proof of non-identifiability (EM boundary, no prior used). The "oracle" is a benchmark, not a ceiling.

## 2026-12-13: Amendment 10, inductive adaptive test (family I)
- Learner decision ("continue working on this and getting some results"): follow the recommended next step, an inductive adaptive test.
- Design (pre-registered in protocol.md, Amendment 10, before any run):
  - classifiers are trained on the graph without test-node edges; the attacker perturbs the full clean graph (20% budget, the Part A suite of 61 graphs per cell);
  - arms: SAGE, SAGE-SJ, SAGE-VGi (VGAE without test edges), SAGE-VGt (VGAE with test edges = the memorising reference), MLP;
  - 9 Holm tests: I1 VGi − SJ, I2 VGi − SAGE, I3 VGt − VGi on Cora, Pubmed and Citeseer;
  - decision rule: I1 supported on at least 2/3 datasets → method paper; against on at least 2/3 → analysis paper.
- Code: STEM-GNN/scripts/vgae_weighting/inductive.py (a wrapper; no hashed file edited).
- Cluster: selfcheck job 35267815, then Pubmed timing gate 35267816. Codex review running.
- Codex review NO-GO (guardrail not gating verdicts, stray-file resume, attack-gradient wording, weak selfcheck); all fixed, fix-check GO.
- Selfcheck 35267881 passed (all checks). Pubmed gate 35267882 running; Cora + Citeseer grid array 35267998 (30 cells) submitted under hash 312184fbfb0f6847. Pubmed remaining 8 cells wait for gate timing.
- 2026-12-14 interim (Cora 15/15, Citeseer 15/15; Pubmed 1/9; Pubmed grid 35291375 + resume 35291376 running). Codex interpretation check applied.
  - I1 VGi - SJ worst-node: Cora -1.09 [-1.97,-0.20], Citeseer -1.27 [-1.66,-0.89] -> AGAINST on 2/3 -> pre-registered decision fixed: analysis paper.
  - I3 VGt - VGi: +3.33 / +3.56 (15/15 wins each). VGt - SJ: +2.24 / +2.29 (descriptive). Consistent with test-edge access explaining the earlier transductive advantage.
  - SJ - SAGE: -0.10 / +0.17 (descriptive, CIs include 0).
  - Graph arms ~38-41% worst-node vs edge-invariant MLP ~69-70% at the 20% budget.
- 2026-12-14: committed 73460ed and updated the slides (version 1797241820-5070): new memory and beyond slides; answer, next, mechanism and jaccard revised after a Codex fact-check.

## 2026-12-17: Amendment 10 final, and the course-paper method on GraphSAGE (Amendment 11)
- **Amendment 10 final** (39/39 cells; inductive_analysis.txt). Codex check of the final reading is pending.
  - I1 VGi − SJ: −1.09 Cora, −2.74 Pubmed, −1.27 Citeseer. AGAINST on 3/3.
  - I2 VGi − SAGE: −1.18 / −2.71 / −1.10. AGAINST on 3/3.
  - I3 VGt − VGi: +3.33 / +5.55 / +3.56. SUPPORTED on 3/3.
  - Pre-registered outcome: analysis paper.
- **Learner decisions:**
  - try the course-paper method (Gaussian mixture + Gibbs edge weights) on GraphSAGE;
  - run both a structure-only version and a text-cosine version. The text arms are labelled references, an approved exception to the no-text rule;
  - submit the 30 jobs once the checks pass.
- **Amendment 11** (family B, 12 tests): protocol and bayes_edges.py written before any run. Cluster selfcheck, Pubmed timing job and Codex review are running; no results yet.
- Codex on Amendment 11: NO-GO, then GO after one wording fix and an added check (two findings rejected; reasons in the protocol). Selfcheck passed on hash d8219c9cc13f8155.
- Grid submitted: array 35450584 (30 jobs). Slides updated with the final Amendment 10 numbers (version 1797515382-4100).
- Codex on the Amendment 10 reading: verdicts and the analysis-paper outcome agreed.
- Learner decision: build the anchored (empirical null) version with the hurdle model. Code: bayes_anchor.py (development; share-recovery diagnostic only, one fake-edge draw per level, no GNN trained). Selfcheck passed; Codex found no sampler error.
  - pi and q1 are not identified from zero counts alone, so the prior decides. Variant A (Beta(840,160)) stays near .84 at every level.
  - Variant B (q1 prior from the other two clean datasets): Cora .92 .89 .86 .78 .49 and Citeseer .83 .79 .75 .66 .42 against true 1.00 .91 .84 .73 .51; clean Pubmed fails (.45 vs 1.00).
  - The first Gaussian version gives weights of .00-.04 to all zero-Jaccard edges, 46-66% of the real ones.
  - Codex agrees: no GraphSAGE grid on this version yet. Pending learner decision: a wider structural score (scored edge removed).
- Wider structural score (learner decision: "build the wider score and run the check"). Code: path_scores.py (development; 2- and 3-step paths, scored edge removed, no text, no GNN trained, 3 fake-edge draws).
  - AUC real vs fake at top noise, Jaccard then wide: Cora .764/.837, Citeseer .700/.778, Pubmed .670/.826.
  - Real edges scoring 0 on clean graphs, Jaccard then wide: Cora .46/.28, Citeseer .60/.43, Pubmed .66/.34.
  - Codex: NO-GO on the 3-step edge removal. Rejected: the endpoint factor is already inside `star`, and the code equals direct path counting on every pair of 3 graphs (gap 1.8e-15). Wording fixes accepted.
  - Pending learner decision: use this score in the anchored hurdle model and rerun the share-recovery test. A GraphSAGE test needs new fake-edge draws and a new amendment.
- **Amendment 11 final** (30/30 jobs; bayes_analysis.txt). 12 tests: 1 supported, 5 inconclusive, 6 against. Codex agreed with the numbers and the reading.
  - B1 structure-only − SAGE at top noise (Cora / Pubmed / Citeseer): −2.07 against, −0.53 against, +1.52 inconclusive. Clean graph: −5.51 / −2.28 / −2.99, guardrail not met on any.
  - B2 structure mixture − raw Jaccard: +1.80 inconclusive, −0.82 against, −0.10 against.
  - B3 text − SAGE: +1.14 inconclusive, +0.88 inconclusive, +2.58 SUPPORTED. Clean graph: −0.28 / −0.03 / −0.56.
  - B4 text mixture − raw cosine: +1.05 inconclusive, −0.73 against, −0.45 against.
  - Oracle − SAGE: +2.94 / +2.59 / +3.97 (descriptive).
  - Extra check on graph index 0: on Cora at top noise the lowest 1% of cosines get weight .43 with 2% real (lowest 10%: .28). Plausible cause: the wider real component. Zero-Jaccard real edges get .00-.04.
- Learner decision: "put the wider score into the anchored model and run it". Code: anchor_wide.py (development wrapper, sampler unchanged; output in anchor_wide_check.txt; fake-edge draws 3-5; no GNN trained).
  - Pass rule fixed before the run: inferred real share within .10 of the truth at all five levels on all three datasets, every R-hat < 1.05.
  - **FAILED.** Levels passed by the wider version: Cora 5/5, Pubmed 0/5, Citeseer 1/5. Anchored Jaccard on the same draws: 5/5, 0/5, 3/5.
  - Mean absolute share error, Jaccard then wider: Cora .04/.05, Pubmed .33/.11, Citeseer .10/.19.
  - Pubmed clean share rose from .45 to .90, but at top noise it is .36 vs .51 with an interval only .03 wide, and chains did not mix well (R-hat up to 1.12).
  - Positive-score edges are graded within .09; the error sits in the score-0 edges. Weights rank edges no better than the raw score.
  - Plausible, untested causes: the Beta shapes do not fit Pubmed; the borrowed q1 prior is too low for Citeseer (.31 vs .43).
  - Codex: no flaw that changes the results; one selfcheck assertion added and everything rerun with identical numbers (hash a964ea4d8a049e70). Two of its corrections were arithmetic slips and were not used.
  - By the rule: no GraphSAGE test of this model. Pending learner decision: stop the Bayesian share model and write the analysis paper (recommended), or first pre-register one GraphSAGE test of the raw wider score.
- Learner decision: "run the last GraphSAGE test with the wider score". **Amendment 12** (family W, 6 tests) written and Codex-reviewed (GO) before the run. Code: wide_sage.py; new fake edges (graph indices 10-19, own seed range); 150/150 tasks under hash e3a2766860cc5225; output in wide_sage_analysis.txt.
  - W1 wider − plain SAGE at top noise (Cora / Pubmed / Citeseer): −1.40 / −0.59 / −0.78, AGAINST on 3/3. Clean graph: −5.86 / −2.68 / −3.76, guardrail not met on any. The mean is negative in all 15 dataset x level cells.
  - W2 wider − Jaccard (both scaled): +1.20 inconclusive, +1.15 inconclusive, −0.91 against.
  - Oracle − SAGE: +3.17 / +2.90 / +3.23 (descriptive).
  - Plausible, untested reason: fake edges get small weights (.13 / .04 / .06 against about 1.9 for real), but 23-41% of real edges also get 0 at top noise (28-43% on clean graphs). Very uneven weights could also contribute.
  - Pre-registered decision: **CLOSE**. The project stops testing structure-only edge weights (a stopping rule, not proof that none can work). Codex agreed with the reading.
  - Next: the analysis paper. Public slides updated with this result on 2026-12-17 (learner request), after a Codex fact-check.
- Learner decisions: "use optuna to optimize the hyperparameters and try to find any advantage"; tune both a structure-only and a text version, kept separate. This extends the text exception to this one study and reopens structure-only weights as exploratory work after the stopping rule.
- **Amendment 13** (family O, 12 tests) written before the run. Code: tune_weights.py. Arms: tuned plain SAGE, raw cosine, anchored Bayesian cosine (monotone), wider structural score. 60 Optuna trials per dataset, split and arm on validation accuracy only (tuning graphs 20-25); one confirmation on graphs 30-39.
  - Codex: NO-GO on wording (the monotone step is post-processing, not the posterior); accepted and fixed, computation unchanged. Selfcheck passed on hash e836b6464d9e3aba.
  - Anchored text model on one Cora graph at top noise: inferred real share .50, truth .51 (the earlier Gaussian version gave .77).
  - Submitted: 36 studies (35457555), 150 confirmation tasks (35457556), analysis (35457557). No results yet.
- **Amendment 13 final** (36 searches, 150/150 confirmation tasks, hash e836b6464d9e3aba; output in tune_analysis.txt). Order below: Cora / Pubmed / Citeseer, top noise. Guardrail met in all 12 tests.
  - O1 Bayesian text − tuned plain SAGE: +2.79 SUPPORTED / +0.71 inconclusive / +2.47 SUPPORTED. Clean graph −0.41 / +0.59 / +0.08.
  - O2 Bayesian text − tuned raw cosine: +0.76 inconclusive / +0.51 inconclusive / +0.22 against. By the plan, the Bayesian step has not earned its place.
  - O3 raw cosine − plain: +2.03 SUPPORTED / +0.20 inconclusive / +2.24 SUPPORTED.
  - O4 structure only (wider score) − plain: +1.17 SMALL ADVANTAGE (Holm .0439) / +0.51 inconclusive / +0.05 against. Fragile and exploratory.
  - Split check (descriptive): O1 is positive in every split on Cora (+2.1 to +4.4) and Citeseer (+2.1 to +2.8); O4 on Cora is positive in every split, but uneven (+0.5 / +0.8 / +2.4).
  - The anchored model recovers the true real-edge share within .05 in all 15 cells (the Gaussian version gave .77 / .47 / .68 against .51 at top noise).
  - Tuned structural weights keep a minimum weight for every edge (floors .07-.48 Cora, .25-.68 Pubmed, .74-.90 Citeseer). Plausible reason the outcome changed from Amendment 12; not tested separately.
  - Codex agreed with the reading; one wording caution accepted (O4 is exploratory).
  - Public slides updated 2026-12-17 (new 'tuned' slide; answer, wider and next revised) after a Codex fact-check. Answer card 3 corrected from '<= +0.3' to '<= +0.2' and limited to the 10 planned SAGE-vs-Jaccard tests.

## Architecture figure for the advisor, and how to improve the Bayesian model (2026-12-17)
- Figure: experiments/vgae-followup/figures/bayes_architecture.{svg,pdf,png}, arm cosB (text reference). Curves are real, exported on the cluster for Cora graph 30 at top noise; the export reproduced the saved share and weights exactly. Codex fact-check: GO after wording fixes.
- Room left at top noise (perfect fake-edge removal minus cosB, descriptive): Cora 2.01, Pubmed 0.94, Citeseer 1.32 points.
- Reading: p is a rising function of one cosine, so the Bayesian step cannot re-rank edges. New evidence per edge looks more promising (hypothesis). Codex agrees on the ranking limit and warns that better calibration is not ruled out.
- Stage: awaiting reasoning. Proposed first step, not approved: a no-training check of whether text + wider structural score separates real from fake edges better than text alone (held-out log loss, AUC, calibration). Needs a new text-use approval from the learner.

## Amendment 14: text plus structure check (2026-12-17)
- Learner approved: "yes, run the text plus structure check on the cluster" (a new text use, labelled reference only). No GNN trained. Output: experiments/vgae-followup/joint_check.txt.
- Planned rule: GO (2 of 3 datasets pass). Joint minus text at top noise: AUC +2.94 / +2.06 / +1.09 points; log loss lower on all three (Holm p < .0001). Cora FAILS only on calibration: error rose 1.93 points (limit 1).
- Real edges kept when 5% of fakes pass (text, then joint; descriptive): Cora .69 to .82, Pubmed .77 to .86, Citeseer .83 to .89.
- The joint model ranks edges as well as a logistic model that sees the flags and the same two clues (AUC within .002), so ranking is close to that ceiling; calibration remains a concern. The cause of Cora's calibration miss is not tested.
- Limits: random fakes only; same real edges in all 10 graphs; better detection need not mean better GraphSAGE accuracy.
- Pending learner decision: Amendment 15, GraphSAGE with the joint weight (planned comparison against text only and raw cosine), and what to do first about calibration and non-random fakes.

## Amendment 15: joint text + structure weight in GraphSAGE (2026-12-17)
- Learner approved: "yes, write Amendment 15 and run it on the cluster". The AI chose the keep rule (J2, joint minus raw cosine, on at least 2 of 3 datasets), because the learner did not answer which result would convince them. Still worth asking.
- Design: 4 arms, joint tuned like the others, 30 new graphs, random and degree-matched fakes, 18 tests.
- Status: chain submitted (selfcheck, 9 studies, 630 confirmation tasks, analysis). Results pending.
- Public slides updated 2026-12-17 with the Amendment 14 result (new 'joint' slide after 'tuned') after a Codex fact-check.

## Repo organised, timeline written, improvement options (2026-12-17)
- Learner request: think about improving the Bayesian model, organise the repo, and write a progress timeline.
- Added TIMELINE.md and experiments/README.md; README layout updated; research_report.md moved to reports/; 63 compiled cache files untracked (still on disk). Two cache files (lipschitz, splitter) stay tracked because no source file for them exists. No experiment folder moved.
- Codex fact-check: NO-GO with 3 wording fixes, all applied after checking the source (Jaccard attribution, memorisation caveat, small Cora structure-only gain).
- Improvement options, AI recommendation, not approved:
  1. Change the target: estimate whether an edge is useful (endpoints likely the same class), not only whether it is real. First a reference check with true labels: GraphSAGE with cross-class edges removed against fake edges removed, at matched edge counts. Stop if the ceiling is not clearly higher.
  2. Noise rate by degree. Cheap, but may only exploit uniform random fakes; degree-matched fakes are the test.
  3. Train on graphs sampled from the posterior, against the posterior mean and DropEdge at the same keep rate.
  4. Cosine density per structural bin, for calibration. May not change accuracy.
  5. VGAE clue from the noisy graph. Leakage risk even with held-out edges; lowest priority.
- Why option 1: the two current clues are near their ranking ceiling, and perfect fake-edge removal is only 2.01 / 0.94 / 1.32 points above the Bayesian text weight.
- Codex agreed with waiting for Amendment 15 and then doing option 1's check; it would put 2 before 3 (accepted).
- Stage: awaiting the learner's view. Option 1 would need a new text-use approval if class predictions come from text features.
- 2026-12-17 15:48, learner decision before any Amendment 15 result was seen: the joint weight must gain at least 1 point over raw cosine to be worth keeping. Recorded as an addendum in protocol.md; the registered rule is unchanged and reported first.

## Amendment 15 result: joint weight dropped (2026-12-17)
- 9/9 searches, 630/630 confirmation runs, hash 4ba1818c5c08c86f. Output: experiments/vgae-followup/joint_sage_analysis.txt. Order below: Cora / Pubmed / Citeseer, top noise.
- Registered decision: **DROP**. J2 (joint minus raw cosine) with random fakes is an advantage on 0 of 3 datasets: +0.29 / +0.15 / +0.39, all AGAINST. With degree-matched fakes 1 of 3: -0.03 / +0.25 / +0.50 (Citeseer, small advantage).
- Learner's bar (at least +1 point, recorded before the results): not met on any dataset. The highest upper CI limit in the six J2 tests is +0.82.
- J1 (joint minus Bayesian text): random -0.27 / +0.28 / +0.44; degree -0.29 / +0.63 / +0.29. Two small advantages of six (Citeseer random, Pubmed degree).
- J3 (joint minus plain SAGE): random +2.28 / +0.99 / +2.70; degree +2.44 / +1.23 / +1.81. All six are advantages, but raw cosine gets nearly the same: random +1.99 / +0.84 / +2.31 (descriptive).
- Clean-graph guardrail met in all 18 tests.
- Detection improved without a useful accuracy gain: random-fake AUC .930 to .960, .950 to .970, .965 to .976.
- Pubmed with degree-matched fakes: joint AUC falls below cosine (.896 vs .939) and the inferred real share is .79 against a true .51, yet joint is 0.63 points more accurate than the Bayesian text weight. So detection quality and accuracy can move in opposite directions (one case, descriptive).
- Reading: in this setup, adding structure to text is not worth its complexity; raw cosine is the simpler choice. Not tested: fakes between similar papers, adaptive attacks.
- Codex: decision, means, intervals and Holm values confirmed. Two scope notes accepted. Rejected: its claim that upper limits of +.71 and +.59 are not below +1 (they are, so AGAINST stands), and a comparator mix-up.
- Pending learner decision: whether to run the ceiling check for useful edges (cross-class edges removed vs fake edges removed, true labels, reference only).
- Public slides updated 2026-12-17 with the Amendment 15 result (new 'jointsage' slide after 'joint'; joint, answer and next revised), version 1797553015-f0f4, after a Codex fact-check. Accepted: blue label and scope of 'never'. Rejected: its count of 6 advantages (the output has 9) and a missing-AUC note caused by a truncated prompt.

## 2026-12-17 Amendment 16: Metattack and adaptive attack (advisor's tests)
- Request: the advisor's three tests (accuracy drop under Metattack; remove the Bayesian step and use the cosine directly; how well P(real) separates real from fake edges).
- Learner decisions: DeepRobust's Metattack, isolated; text and structure arms (a new text use, approved for this study as a labelled reference); Cora, Citeseer and approximate Pubmed; Metattack plus an adaptive attack.
- Isolation done by vendoring: only DeepRobust's reviewed Metattack/MetaApprox code was copied into vendor_meta.py (MIT, wheel hash recorded). The package itself was never installed or run, because importing it pulls in scikit-learn and every other attack.
- Plan written in protocol.md before any run. Family T has 18 tests. The pre-registered readings use the learner's +1 point minimum.
- Selfcheck passed on the cluster (18 checks, 163 s).
- Codex review: added per-split reporting. The test-label worst-case attacker is stated as the threat model. Tests stay at the seed level, as in earlier amendments.
- Pubmed timing gate running. Full submission (39 attack jobs on GPU, 234 victim jobs, 39 adaptive jobs) waits for the gate and learner approval.- Public slides updated 2026-12-18 with the Amendment 16 plan (new 'metaplan' slide after 'jointsage', marked 'planned, not yet run'), version 1797556515-361a, after a Codex fact-check. Accepted: wording for P(real) metrics, the Pubmed gate, the selfcheck scope, text vs structure arms, attribution, Part A's rationale. Corrected Codex: victims are trained on the poisoned graph (poisoning), not only evaluated there.
- Learner decision (2026-12-18): keep the 'metaplan' slide when Amendment 16 results arrive and add a separate results slide after it.
- Pubmed gate (2026-12-18, A100): 10.4 s per flip, projected 25.7 h for 20% and 32.1 h for 25%, so the pre-registered plan is 'none'. Pubmed is dropped from Part M; family T has 14 tests, and the Metattack readings need both Cora and Citeseer. Pubmed stays in Part A.
- Submitted: attack array 35474087 (30 GPU runs), victim 35474088 (180), adaptive 35474089 (39), analysis 35474090.
- Interim Part M (2026-12-17 21:45 EST): all 30 attacks and 180 victim runs finished; Part A 20 runs going, 18 queued. Unadjusted at 20%: T1 cosB-plain +9.87 / +20.08; T2 cosB-cos +1.46 [-0.75,+3.67] / -2.87 [-4.18,-1.57]; T3 joint-cos +1.73 / -2.01; T4 wide-plain +4.68 / +1.32 (Cora / Citeseer). AUC cos = cosB (.966/.984), joint .971/.989. T2 reading will be NO USEFUL DIFFERENCE regardless of Holm. Codex checked the summary. Rejected: its claim that 'useful' needs +2 (it is +1).
- Public slides updated 2026-12-18 with the interim Part M results: new 'metainterim' slide after 'metaplan', version 1797563595-4e67, marked interim and unadjusted. Codex fact-check: accepted the title and wording softening, exact clean costs and averaged flip counts. Rejected: 'adaptive still running is false', the oracle description, 'monotone ranking unsupported' and 'adjustment could change the T2 reading' (Holm only raises p, and Cora's T2 already fails).
- Final Amendment 16 analysis (2026-12-18): all 250 jobs COMPLETED; saved to experiments/vgae-followup/metattack_analysis.txt. Holm over 14 tests: T1 cosB-plain SUPPORTED on Cora (+9.87) and Citeseer (+20.08); T2 cosB-cos inconclusive (+1.46) / AGAINST (-2.87); T3 joint-cos small advantage (+1.73, Holm p .049) / AGAINST (-2.01); T4 wide-plain SUPPORTED (+4.68) / inconclusive (+1.32); T5 cosB-plain adaptive small advantage +1.72 / supported +3.94 (Pubmed) / supported +2.31; T6 cosB-cos adaptive AGAINST -3.09 / inconclusive -2.13 / AGAINST -7.88. Readings: HELPS, SURVIVES, Bayesian step NO USEFUL DIFFERENCE under both (the rule only tests benefit; where it differs it is worse). Codex checked the summary: accepted naming the worst-case column; corrected Codex on own-attack accuracy (raw cosine is higher there too).
- Public slides updated 2026-12-18 with a final 'metafinal' slide after 'metainterim' (learner choice: add, keep interim), version 1797643750-b61c. Codex fact-check: accepted softer title, own-attack check, calibration measured by log loss and share, borderline Holm p, oracle = zero weight on inserted edges. Rejected: 'guardrails failed' (rule is clean mean >= -1 and lower CI > -2; all met) and 'NO USEFUL DIFFERENCE misattributed'.- Bayesian model review (2026-12-18): diagnoses = (1) cosB is a monotone rescaling of cos, so it cannot change the ranking; (2) its shape may saturate or over-cut real edges; (3) floor and power are tuned on clean accuracy; (4) posterior uncertainty and node context are discarded. Learner decision: run the cheap shape check first, on the cluster. Readings pre-stated in protocol.md (Amendment 16 shape check). Script shape_check.py; Codex review NO-GO, 2 points: accepted exact top-1% selection (ties); the Pubmed point led to a real bug Codex did not name (ms.max_budget exits on Pubmed), fixed by limiting Part M to Cora and Citeseer. Jobs: selfcheck 35520875, cells 35520876 (0-8), report 35520877.
- Shape check results (2026-12-18): 11 jobs COMPLETED, selfcheck passed, all rebuilt AUCs matched. Pre-stated readings: saturation MIXED (6/9), over-cutting MIXED (3/9). Post hoc and exploratory: the top-1% metric separates the arms weakly because cosB is ~1.0 there and cos 0.68-1.03; in the middle band cosB gives harmful pairs much more weight (90th percentile: cosB .97-1.0 vs cos .19-.87; harmful mean higher in 7/9). P(real) >= .95 from cosine .23-.46, covering 92-97% of real edges and 13-31% of harmful pairs. Under Metattack (refit) cosB cuts more real edges in 5/6 cells. Codex NO-GO on the first reading: accepted narrower wording (no 'like plain SAGE', the two-regime story is a hypothesis). Copied to experiments/vgae-followup/shape_check.txt (uncommitted).
- Shape check slide published 2026-12-18 ('metashape' after 'metafinal', version 1797651668-8970). Codex: accepted the softer title; rejected its misreading of 0.92 as a P(real) level.
- Learner decisions (2026-12-18), Amendment 17 predicted-label loop: approved as a text exception (reference only); Metattack graphs only first (adaptive decided after); reuse cosB's tuned settings; fixed 3 rounds. Pre-registered in protocol.md (family L: L1 cosL-cos, L2 cosL-cosB, Holm over 4). Script label_loop.py; Codex review GO. Jobs: selfcheck 35523551, 180 jobs 35523552, analysis 35523553.
- Amendment 17 results (2026-12-18): 180 jobs done; job 68 failed the exact reproduction once (0.7103 vs 0.7113, node cn528), passed on retry 35523750. Family L, Holm over 4: L1 cosL-cos Cora +3.46 [-0.60,+7.52] inconclusive, Citeseer -0.31 inconclusive; L2 cosL-cosB Cora +2.00 inconclusive, Citeseer +2.56 [+1.46,+3.66] SUPPORTED. Both readings NOT ESTABLISHED. Descriptive: Cora driven by split 2 (+12.85 vs cos); round 1 gives most of the gain (rounds 2-3 +0.52, unadjusted); agreement alone well below cos; true-label ceiling +8.4 over cos on Cora, +1.2 inconclusive on Citeseer; guardrails met. Codex NO-GO on the first summary, wording only; all 7 accepted. Saved to experiments/vgae-followup/label_loop_analysis.txt (uncommitted).
- Label loop slide published 2026-12-18 ('labelloop' after 'metashape', version 1797653450-eeac); Codex: accepted the round-by-round wording and dropped 'no lock-in'.
- Learner decisions (2026-12-18), Amendment 18 tuning: tune on held-out attacked graphs (attack seed 0, test on seeds 1-4); search the Bayesian model plus weight mapping; tune raw cosine with the same budget; try both Optuna and Hyperopt. Hyperopt 0.2.7 (+future, cloudpickle, py4j) installed in ~/stem-llm/hyperopt_layer, appended to sys.path only in Hyperopt studies; shared env unchanged (numpy 2.4.4, scipy 1.16.3). Pre-registered family M (loopT-cosT per library, Holm over 4). Script tune_loop.py; Codex review GO. Jobs: selfcheck 35524201, 24 studies 35524202, 48 evals 35524203, analysis 35524204.
- Amendment 18 results (2026-12-19): 72 jobs COMPLETED, selfcheck passed. Family M, Holm over 4: tuned loop - tuned cosine Cora +1.41 (Optuna) / +1.63 (Hyperopt) inconclusive; Citeseer -1.54 / -1.84 AGAINST. Both readings NOT ESTABLISHED. Libraries agree within 0.54 points. Descriptive: tuning on an attacked graph lifts raw cosine +8.7-9.0 (Cora) and +3.5-3.7 (Citeseer) over clean-tuned settings, at a clean cost of about -1.7 to -1.9 on Cora; tuner picks near-zero floor and high power; share-prior mean 0.51-0.91 with no consistent pattern. Codex: claims 1-6 confirmed; claim 7 rests on the protocol. Saved to experiments/vgae-followup/tune_loop_analysis.txt (uncommitted).

### 2026-12-19: Amendment 18 slide
Added the slide 'tuning' after 'labelloop' (artifact version 1797661428-59a9). Codex review: the title was softened to 'no reliable edge' because the Cora tests are inconclusive, and the floor and power claim now covers tuned cosine only (floors 0.001-0.023, powers 1.4-4.0).

### 2026-12-19: Amendment 19 (family W), tuned cosine under the weight-aware attack
Learner decisions: evasion as in Amendment 16 Part A; attack both libraries' tuned settings; prediction before the run: on Cora, tuned cosine stays >= +1 point ahead of untuned cosine (worst-node). Flagged before the run: Amendment 18's Cora clean cost (about -1.9) may fail the guardrail, which would block a Cora advantage; the rule is kept as written. New script weight_attack.py (plain/cos/cosB must reproduce Amendment 16 exactly); protocol Amendment 19 appended. Codex review: GO, no bugs. Cluster: selfcheck 35540656, jobs 35540657 (30), analysis 35540658.

### 2026-12-19: Diagnostic D1 (attack profile) before changing the Bayesian model
Learner asked to work on the Bayesian model, then approved running the diagnostic first. Directions on the table: learn the fake density from the attacked graph; a per-node share of fake edges; a pessimistic posterior. New script attack_profile.py; protocol section 'Diagnostic D1'. Codex: two NO-GOs, both applied. (c) is association only; a cross-fitted supervised linear benchmark (c2) was added and is not called an upper bound. Cluster: selfcheck 35548432, run 35548433, report 35548434. Also fixed: Amendment 19 jobs had asked for 24h, above the 12h partition limit, so they sat pending; lowered to 12h and they started. Commit abb65f7 (not made here) holds the Amendment 19 plan under a wrong message; left as is pending the learner.

### 2026-12-19: Diagnostic D1 results (selfcheck passed, hash 018031f1f617eb7a)
(a) AUC of inserted vs random pairs: Cora 0.381 (LOWER), Citeseer 0.405 (MIXED); median inserted cosine is below the random-pair median on both. My hypothesis (fakes look more real than the anchor) was wrong, so learning the fake density is not justified. Cosine AUC real vs inserted: 0.966 / 0.984. (b) CONCENTRATED: the top 10% of nodes hold 64% / 65% of inserted endpoints (1.9x / 1.6x random). About 50% of inserted endpoints are training nodes, which are 5% / 4% of nodes; endpoints have lower clean degree. (c) Within cosine deciles: 0.510 (little association) / 0.561 (mixed). (c2) cosine + context gain: -0.000 / +0.001, NO BETTER. Codex fact-check: wording softened (over-representation, not targeting; quantiles do not measure overlap). Saved: experiments/vgae-followup/attack_profile.txt (cluster).

### 2026-12-19: Diagnostic D2 (training-node and degree benchmark)
Learner chose option 1, the cheap benchmark, before building a per-node Bayesian model. Features a defender sees: cosine, training endpoints, attacked-graph degree, known cross-class training pairs. Two-fold cross-fitted supervised linear benchmark. Primary measure: inserted edges kept at >= 95% real recall, relative reduction vs cosine; >= 25% help, <= 10% no real help. Codex: NO-GO over the tie and zero-division cases, fixed (achieved recall reported; undefined graphs left out and counted), then GO. Cluster: selfcheck 35553709, run 35553710, report 35553711.

### 2026-12-19: Diagnostic D2 results (selfcheck passed, hash a0470cd1f39aa0f5)
NODE FEATURES HELP on both datasets. All features: inserted edges kept at 95% real recall fall from 18.2% to 0.8% (Cora) and from 7.7% to 0.2% (Citeseer), a 96% / 97% reduction. cos+train alone: 94% / 97%. Degree alone: 0.3% / 34%. 98.8% / 98.3% of inserted edges touch a training node, against 9.6% / 6.9% of real edges. Combined with D1's endpoint share, about 4% of inserted edges join two training nodes and about 95% have exactly one training endpoint. Codex fact-check: wording softened (observed, not deliberate placement; the benchmark does not test a defence rule). Rejected: its claim that 'known' pairs were never compared (the all vs cos+train+degree rows compare them). Amendment 19: jobs 1 and 10 failed the exact Amendment 16 reproduction check (nondeterministic training); retry 35553949, analysis moved to 35553950.

### 2026-12-19: Amendment 20 plan (family N), per-node Bayesian weight with a training-node prior
Learner decisions: text cosine as the score (text exception approved, reference only); groups = number of training endpoints (0/1/2), each with its own Beta(1,1) share, shared real density; adaptive attack = Metattack barred from training-node pairs; prediction before the run: under the barred attack on Cora, cosN stays >= +1 ahead of cos. Tests N1 cosN-cos (Metattack), N2 cosN-cosB, N3 cosN-cos (barred), Holm over 6. Fixed in advance: N1 useful but N3 not means a counter to Metattack's habits, and the prior stops. Codex NO-GO on the plan, all accepted: blocked pairs set to -1 rather than multiplied by 0 (all-zero argmax tie); the one-group selfcheck needs cosB's draw order; N3 limited to this strategy, plus a pre-set 'attack disarmed' reading (plain within 2 points of clean). No code or jobs yet.
### 2026-12-19: Amendment 20 script node_prior.py, selfcheck PASSED (hash 513f513c4fa7c976)
New wrapper; no hashed file edited. grouped_posterior (per-group Beta(1,1) share, shared real density; empty groups take no draws, so one group = cosB exactly; this is checked on every graph). Barred attack: mixin on vendor_meta classes sets pairs touching training nodes, and self-pairs, to -1 after the source's filters; reuses ms.build_attack, so the surrogate and seeds match. Codex code review NO-GO, 6 points: accepted the resume check against the block, 'NOT TESTED' printed for disarmed N3, and the non-vacuous share check; rejected the share-averaging claim (np.mean over axis 0 is per group); clean graphs have no saved scores to compare. Found myself: the all-zero tie picked a self-pair (12,12), so self-pairs are now blocked. Selfcheck 35559481: 18 checks pass. On one Cora graph at 20% the rebuilt scores match Amendment 16 exactly; cosN group shares are 0.98/0.26/0.25 and inserted edges kept at 95% real recall fall from 17.8% to 1.2% (one graph, not a result). Nothing submitted beyond the selfcheck.
### 2026-12-19: Amendment 20 submitted; Amendment 19 retry failed again
Amendment 20 (learner approved submission): barred attack 35560677 (30, GPU), Part M 35560678 (60), barred victims 35560679 (30, after the attacks), analysis 35560680 -> experiments/vgae-followup/node_prior_analysis.txt. Cluster file sha 87369d51843fa3f4. Amendment 19: retry 35553949 failed with exactly the same numbers as the first try (job 1 plain clean 0.82785 vs 0.82979; job 10 cosB val 0.844 vs 0.834), so the mismatch is consistent, not random; all nodes involved are epyc128. Analysis 35553950 was stuck (DependencyNeverSatisfied) and cancelled. Diagnostic rerun on Amendment 16's own nodes: job 1 on cn656 (35560722), job 10 on cn475 (35560723); new analysis 35560724 waits on both. No rule changed.
### 2026-12-19: Amendment 19 reproduction failures explained (thread count)
Pinned rerun of job 10 on Amendment 16's node cn475 failed with the same numbers, so the node is not the cause. Amendment 16's adaptive jobs ran with 8 threads (-c 8); Amendment 19's with 4. Rerun of jobs 1 and 10 with 8 threads (35561523) passed the exact reproduction check (both past 15 min; job 10 used to fail at about 30 s). The rule stays exact. Cancelled my pinned job 35560722 and analysis 35560724; new analysis 35561524 waits on the 28 jobs and the 8-thread reruns.
### 2026-12-19: Amendment 20 results (120 jobs COMPLETED; hash 513f513c4fa7c976; experiments/vgae-followup/node_prior_analysis.txt)
Family N, Holm over 6, all guardrails met. N1 cosN-cos (Metattack) +0.33 / +0.42 inconclusive; N2 cosN-cosB -1.13 AGAINST (Cora) / +3.29 SUPPORTED (Citeseer); N3 cosN-cos (barred) -0.03 AGAINST / +0.41 inconclusive. All three readings NOT ESTABLISHED; the stop rule (N1 useful, N3 not) did not trigger. Barred attack not disarmed (plain -4.1 / -6.5 from clean; the original costs -33.2 / -28.2). Learner's prediction wrong (Cora N3 -0.03). Detection: cosN keeps 1.0% / 0.3% of inserted edges at 95% real recall vs cosine 18.1% / 7.6% (AUC 0.996 / 0.999), close to D2's cos+train benchmark; label-free shares 0.98 vs 0.22-0.30. Under the barred attack every inserted edge is in group 0, so cosN behaves like cosB. Untested hypothesis: zero-weight edges still dilute degree-normalised aggregation (oracle only 63.6% on Cora under Metattack vs 81.8% barred). Codex fact-check: accepted all wording fixes (N2 not established overall; no causal claim from 5; 6 is a hypothesis only; 8 'not established', not 'stops').
### 2026-12-19: Amendment 19 results (30 jobs, two via 8-thread reruns; experiments/vgae-followup/weight_attack_analysis.txt)
Family W, Holm over 4. Worst-node cosT - cos: Cora +4.76 (Optuna) / +4.88 (Hyperopt), 15/15 wins, but the clean guardrail fails (clean -1.79 / -1.89, lower CI below -2), so INCONCLUSIVE (flagged before the run); Citeseer Optuna +2.76 SUPPORTED, Hyperopt -0.74 inconclusive (split 0 -6.63). Both readings NOT ESTABLISHED. Learner's prediction (Cora >= +1) HELD for both. On own attacks only, Cora cosT - cos +0.05 / +0.46 (no observed advantage); the union gain is a descriptive pattern of other arms' attacks hurting cos more. Amendment 16's union column is a different, weaker attack set (excludes cosT attacks). Attacks were not bit-identical to Amendment 16 (up to 2.42 points on its graphs, 29/30 jobs), so cross-amendment numbers are not one-for-one. Codex fact-check: wording narrowed (no causal claim for the union gap; 'no observed advantage', not 'no more robust').
### 2026-12-19: Slides for Amendments 19 and 20 written, not published
New slides 'weightattack' and 'nodeprior' after 'tuning'; deck.json order and the s2 description updated (old scratchpad deck/project). Rendered at 1920x1080 and fitted (titles shortened). Codex fact-check: one fix, the node-prior title overstated detection; now 'keeps 1% or fewer of inserted edges'. Publishing blocked: get_artifact returns HTTP 403 org_mismatch, because the signed-in account is not in the artifact owner's organisation.
### 2026-12-20: Deck copied to a new private artifact (learner choice)
The old public deck (slug 859e147e..., other organisation) cannot be edited from the current account. Created a new private deck from this account's Slides type: slug 3ee65a3c-591d-4261-8fb3-6ecb7b2355b3, https://claude.ai/artifact/8mVegUT4jWDZqdJToMtUug, version 1797726127-c69e. It holds all 28 slides in order, including the new 'weightattack' and 'nodeprior'; the unordered old 'status' slide was left out. The old public link still shows the deck up to 'tuning'.### 2026-12-20: Diagnostic D3 (oracle check), plan, script and submission
Found while reading the code: zero-weight edges add nothing to FixedWeightSAGE's neighbour average (it divides by the weight sum). The open question is the degree "mass" (weight sum / edge count), which shrinks the neighbour term of nodes with many inserted edges. Oracle with node normalisation is mathematically the same model as oracle with inserted edges deleted. Saved Amendment 16 numbers at 20%: Cora oracle 63.63 vs clean 81.78 with 56 removals; Citeseer 74.28 vs 75.89 with 4 removals. Optuna had already picked node normalisation for cosB on Cora splits 0 and 2.
Learner decisions: oracle decomposition plus label-free cos/cosB/cosN with forced degree/node normalisation, descriptive only; all budgets 0-25%; prediction before the run: on Cora at 20%, node normalisation recovers more than 10 points (oNode - oDeg > +10). Readings: S = oNode - oDeg is a bottleneck if mean >= +2 with lower CI > 0, not one if upper CI < +1; R = clean - oNode is a descriptive residual.
Script oracle_check.py (new wrapper; no hashed file edited). Codex review: NO-GO on one bug (None per-node values would crash the summary), fixed; wording accepted (label-free settings not retuned; R is a residual, not an isolated removal effect). Codex confirmed the oNode = oRemoved equivalence and that oDeg, cos, cosB and cosN rebuild the saved runs' seeds and settings.
Cluster login node now refuses to run Python ("Permission denied"); compute nodes work, so peeks go through srun. Jobs: selfcheck 35580800 -> 180 jobs 35580801 (only if it passes) -> analysis 35580802 -> experiments/vgae-followup/oracle_check_analysis.txt. File sha abe906c5aedb3acc.### 2026-12-20: Diagnostic D3 results (selfcheck PASSED c9a8975a4b13203f; 180 jobs; experiments/vgae-followup/oracle_check_analysis.txt)
Shrinkage S = oNode - oDeg at 20%: Cora +12.87 [+11.14, +14.60], 15/15 -> BOTTLENECK; Citeseer +1.47 [+0.43, +2.51] -> UNCLEAR. Learner's prediction (Cora S > +10) RIGHT. Cora's 18.1-point oracle gap = 12.9 shrinkage + 5.3 residual (R = clean - oNode); on Cora both grow with budget (S +3.05 at 5% to +13.75 at 25%; R about 0 to +8.03, with removals 7 to 78); Citeseer R within 0.25. Per node (Cora 20%): under oDeg, test nodes without an inserted edge do worse (60.0%) than touched ones (70.9%); node normalisation lifts them +15.3 vs +8.1 (two-hop harm is a hypothesis only). Label-free text arms with forced node normalisation (not retuned): no gain under attack (Cora 20% cos -3.61, cosB -1.66, cosN -1.00 n.s.; Citeseer cos -3.34, cosB +0.39 n.s., cosN -2.75); clean differences within 0.53. Reproduction: selfcheck exact; 176/180 jobs exact, 4 small gaps on nodes that were exact elsewhere (oDeg <= 0.15 points, cosB <= 0.63, cosN 1.89 on one graph); oNode vs oRemoved within 0.44. Codex fact-check: accepted wording on 6, 7 (exact-zero idea is an untested hypothesis) and 9 (pre-set consequence: a label-free node-normalised arm is a candidate for a new amendment, current forced results show no gain); rejected its point 5 (it called the uplifts reversed but gave the same numbers).### 2026-12-20: Diagnostic D4 (order controls), plan, script and submission
Learner's idea: destroy the order on purpose (shuffle) and use noise to make graded random orders, with the real order as the treatment. Learner chose both; no prediction recorded. AI-chosen defaults: D3's 30 graphs at 0 and 20%; arms cosN and cos with tuned settings; within-node shuffle (keeps per-node totals, so mass), global shuffle (keeps the multiset), rank-noise dose-response sigma 0.02-0.5 (rank noise instead of the Gibbs spread, which the sampler does not save); 3 repeats. Readings: O = real - within, M = within - global, U = global - plain; 'detection still pays near the top' if real - sigma 0.02 >= +1 with lower CI > 0. Script shuffle_check.py (wrapper on oracle_check.py). Codex review GO (caveat: within-node shuffle breaks symmetry, so O is about directed messages). Jobs: selfcheck 35586632 -> 60 jobs 35586633 -> analysis 35586634 -> experiments/vgae-followup/shuffle_check_analysis.txt. File sha cf5dc5bec528e7d2.### 2026-12-20: Diagnostic D4 results (selfcheck PASSED 1b3d35811b4f8727; 60 jobs; experiments/vgae-followup/shuffle_check_analysis.txt)
The order carries almost all of the weighting gain: Cora 20% cosN 57.34 vs plain 48.60, within-node shuffle 48.82 (O +8.52 [+6.53, +10.51], 15/15); Citeseer cosN O +16.85. Per-node totals (M): Citeseer cosN +6.43, cos +4.23; Cora cosN +0.87 (n.s.), cos +1.29 (CI above 0). Uninformative weights (U) about 0 on Cora; Citeseer cos +3.54. My earlier claim "the layer barely reads the order" was wrong. Dose-response: the script's rule says flat near the top for all four (sigma 0.02: AUC -0.0013 to -0.0015, accuracy -0.07 to -0.60; Citeseer cosN's -0.60 is significant), steep below (Cora cosN AUC 0.987 costs 1.0, 0.963 costs 3.3; Citeseer cosN 0.990 costs 4.5). Clean point changes under 1 point (Citeseer cos U -0.94 is significant). Largest |real - D3| 0.0189, equal to D3's own largest cosN gap. Codex fact-check GO with wording fixes, all accepted.
### 2026-12-20: Diagnostic D5 (two fixes: hard cut and trust mass), plan, script and submission
Learner asked to try both fixes; no prediction recorded; AI fixed tau in {0.5, 0.9} and kappa in {0.5, 1, 2} before any run. Bases cosB/cosN, cosB's settings; variants cut{tau}_node/deg, cutsoft_node, trust{kappa}, cut_trust; reference oTrust. Promising = 20% diff >= +2 with lower CI > 0 and clean mean >= -1 with lower CI > -2; exploratory (many variants), any lead needs a pre-registered amendment with an adaptive attack. Script mass_fix.py. Codex NO-GO: cut_deg mass after the global mean rescale is kept fraction / graph-wide kept fraction, not the raw kept fraction; kept as is because it matches oDeg exactly, protocol wording added. Jobs: selfcheck 35591456 -> 60 jobs 35591457 -> analysis 35591458. File sha f7e5e44555763066.### 2026-12-20: Diagnostic D5 results (selfcheck PASSED d8391929c00ad639; 60 jobs; experiments/vgae-followup/mass_fix_analysis.txt)
Hard cut + node normalisation closes most of the gap under (non-adaptive) Metattack. Cora 20%: cosN cut at P >= 0.5, node norm 76.68 (+19.21 [+16.27, +22.16] over tuned cosN 57.47, 15/15, clean +0.03), about oNode (76.51); cutsoft 77.01; cut_trust 76.59. cosB (no training prior) cut0.5_node 74.90 (+16.43) although it keeps 12.6% of inserted edges (cosN 2.3%). Citeseer: cosN cut0.5_node 74.94 (+3.88, 13/15) vs oNode 75.75; cosB 73.81 (+6.05). Degree-normalised cuts gain less (Cora cosN +7.97, cosB +5.02). Trust mass alone helps less (Cora +2.8 to +9.2, larger kappa more, clean cost up to -0.78). Node-normalised cuts at tau 0.5 cost within 0.15 points clean; tau 0.9 costs 0.3-0.6. 33/36 comparisons meet the pre-set 'promising' bar (exploratory, unadjusted). Tuned arms reproduce D3 exactly. Caveats: Metattack attacked a surrogate GCN, not this defence; text reference; settings not retuned; low-similarity pruning is the idea behind GCN-Jaccard and GNNGuard, so whether Bayesian P(real) beats a plain cosine cutoff is open. Codex fact-check: count corrected to 33/36; 'the cut does most of the work' softened (no causal attribution); kept the surrogate claim (Amendment 16 code builds a surrogate GCN).### 2026-12-20: Diagnostic D6 (plain cosine cutoff baseline), plan, script and submission
Learner chose the cosine cutoff baseline before an adaptive attack; no prediction recorded. Key point: cosB's P(real) is monotone in cosine, so its cut is already a cosine threshold; only cosN can cut in a different order. Arms (0/1 weights, node norm, cosB settings): drop lowest q in {5,10,15,20,25}% by raw cosine; cosine < 0.1 (GNNGuard default); match_cosN / match_cosB (same count as the Bayesian cuts); cosN/cosB cuts retrained (must reproduce D5). Reading: Bayesian adds if cosN's cut beats match_cosN and every q by >= +1 with lower CI > 0 on both datasets; no added value if one is within 1 point. Script cos_cut.py. Codex NO-GO: clamped cosine ties negatives at 0, so match_cosB could differ from cosB's cut; fixed (raw cosine; equality recorded per graph). Rejected its point that the reading omits t0.1/match_cosB (the protocol names match_cosN and q cutoffs). Jobs: selfcheck 35591769 -> 60 jobs 35591770 -> analysis 35591771. File sha fb95d0d2bfeb2b3a.### 2026-12-20: Diagnostic D6 results (selfcheck PASSED 991576023c833063; 60 jobs; experiments/vgae-followup/cos_cut_analysis.txt)
Pre-set reading MIXED on both datasets; "Bayesian adds over a plain cosine cutoff" NOT ESTABLISHED. Under attack the best fixed fraction (drop the lowest 25% by cosine) is within about a point of cosN's cut (Cora +0.86 [-0.28, +1.99], Citeseer +0.89 [+0.33, +1.46]) but costs clean accuracy (78.47 vs 81.54; 72.82 vs 75.53), while small fractions that are safe clean fail under attack (drop-10%: 58.16 / 67.77); cosN's cut is within 0.4 of plain clean. Same count: cosN cut - match_cosN +2.62 [+0.85, +4.39] / +0.92 [+0.37, +1.47]; inserted share of the cut 0.861 vs 0.740 and 0.911 vs 0.831; overlap 0.624 / 0.772. cosB's cut is a cosine threshold (identical to match_cosB on 60/60 graphs); cosN beats it by +1.78 / +1.12. GNNGuard's 0.1 threshold cuts too few (424 / 223 edges; 53.79 / 54.04). D5 reproduction exact. Codex fact-check GO; softened 'the model's value is mainly choosing how many to cut' to an observation (fixed fractions do not adapt) plus an untested hypothesis.

## 2026-12-20 Diagnostic D7 plan: the cut vs fixed fractions at every budget
- **Learner decision:** run the cut-versus-fixed-fraction comparison at every budget (0–25%) before an adaptive attack that knows the cutoff.
- **Question:** does cosN's cut win because it adapts how many edges it cuts to the attack, where a fixed fraction cannot?
- **Design:**
  - `cut_sweep.py`; 180 CPU jobs (30 graphs × 6 budgets); D6's arms.
  - Reproduction guards: D3's tuned cosN at every budget, and D6's arms at 0 and 20%.
- **Reading:** "adapts" if no q5–q25 is within 1 point at every budget and every q trails by ≥ 1 point at some attacked budget.
- **Codex NO-GO, two of three accepted:**
  - clean-only losses no longer count as "trailing";
  - the claim is bounded to q5–q25;
  - rejected the selfcheck-coverage point (the selfcheck runs at 20% and 10%, and the full run records every gap).
- **Submitted:** selfcheck 35594507 → jobs 35594508 → analysis 35594509.
- **Status:** awaiting results. Learner prediction: pending.

## 2026-12-20 Diagnostic D7 results
- **Run:** selfcheck passed (hash 0fd40c1ef9fccd15); 180/180 jobs.
- **Reproduction:** 773/780 checks exact. The largest gaps are 1.89 points (cosN vs D3, cora s2 a2 b20, the same graph as D3's own gap) and 0.92 points (q25 vs D6, a clean graph). Each moves a 15-graph mean by at most 0.13 points.
- **Pre-set reading:** ADAPTS on Cora and Citeseer, so "the cut adapts the count where a tested fixed fraction (q5–q25) cannot" is YES, within the protocol's limits.
- **Cut counts:** cosN cuts track the inserted edges. On Cora it cuts 307 / 587 / 861 / 1134 / 1393 edges at 5–25%, against 257 / 504 / 755 / 1000 / 1242 inserted; about 95–98% of inserted edges fall in its cut. Clean: 7 cut.
- **Fixed fractions:**
  - Small q fail under heavy attack (Cora q10 at 20%: −18.52).
  - Large q pay on clean and light attack (q25: +3.01 clean, +2.54 at 5%).
  - Against the best q chosen after the fact per budget, cosN is within about 1 point (Cora +0.74 to +1.20, −0.81 n.s. at 25%; Citeseer +0.52 to +0.89).
- **Interpretations (Codex-flagged as interpretations):**
  - At Cora 25%, q25 (74.58) is above cosN (73.77) and oNode (73.75), which is consistent with extra low-cosine real cuts helping.
  - cosN beats match_cosN at the same count (Cora 5–20%, every attacked Citeseer budget), consistent with the training-node prior choosing better edges.
- **Codex:** NO-GO on wording only (claims 5–7); fixed.
- **Learner prediction:** not given before the results.

## 2026-12-21 Diagnostic D8 plan: a Metattack that knows the cutoff
- **Learner decisions:**
  - threat model: cut-aware Metattack (poisoning, the D3–D7 pipeline);
  - attacker knowledge: refits the per-node Bayesian model every 100 flips and inserts only pairs with P(real) ≥ 0.5;
  - budget: 20% only.
- **Learner prediction:** on Cora the cut holds, within 2 points of its D7 score (76.68).
- **Design:**
  - `cut_attack.py`: 30 GPU attacks (A16's surrogate and seeds; insertions restricted, deletions free).
  - 30 CPU victim jobs, each running the full pipeline on both the ordinary and the cut-aware graph.
  - Arms: plain, oNode, tuned cosN, cosN/cosB cut, match_cosN, q25.
- **Reading:** Δ = cut on ordinary − cut on cut-aware. Holds if the upper CI < +2; collapses if mean > +10; drops if 2–10 with lower CI > 0.
- **Codex NO-GO:**
  - rejected the claim that Citeseer uses MetaApprox (`EXACT["citeseer"]` is True);
  - stale masks within a chunk: kept the learner's 100-flip refit, added a still-passing share per refit and a protocol limit;
  - other points noted.
- **Submitted:** selfcheck 35610098 → attacks 35610099 → victims 35610100 → analysis 35610101.

- **2026-12-21, D8b pre-registered:** if D8 reads holds on at least one dataset, rerun with the attacker refitting every 10 flips (`cut_attack10.py`, a wrapper; D8's code is unchanged). Codex: GO; softened one causal sentence.

## 2026-12-21 Diagnostic D9 plan: a structure-only VGAE with test-node edges held out
- **Learner decisions:**
  - hide test-node edges entirely;
  - poisoning, on the D3–D8 graphs;
  - uses: a structure-only Bayesian cut, and a second check with the text cut.
- **Learner prediction:** the structure-only cut gains more than +10 over plain SAGE on Cora under Metattack at 20%.
- **Design:** `vgae_holdout.py`; 90 CPU jobs (30 graphs × clean / Metattack / cut-aware). The VGAE is run.py's StructVGAE, trained on the edges that touch no test node and encoded on the full received graph. Per-group Bayesian model on its score.
- **Codex NO-GO:**
  - rejected the clean-graph claim (`setup` with no flips is clean);
  - added a reproduction-failure flag and a check that the VGAE module comes from run.py;
  - noted the untrained test-node vectors as a limit.
- **Submitted:** selfcheck 35610532 → jobs 35610533 (after D8's analysis) → analysis 35610534.

## 2026-12-21 Diagnostic D8 results: the cut collapses under a cutoff-aware Metattack
- **Run:** selfcheck passed (hash 68e30a0e207668b7); 30/30 attacks, 30/30 victims. The cuts reproduce D7 exactly on the ordinary graphs; plain SAGE differs from A16 by at most 0.05 points.
- **Pre-set reading:** COLLAPSES on both datasets.
  - Cora: Δ +20.30 [+16.72, +23.88]; cosN cut 76.68 → 56.38.
  - Citeseer: Δ +16.88 [+15.10, +18.67]; 74.94 → 58.05.
- **Learner prediction (Cora holds):** wrong. The D8b trigger was not met, so D8b was not run.
- **Inserted edges surviving the defence's own cut:** 68% / 81%, against 2.3% / 1.7% under ordinary Metattack. The cut shrank from 1134 / 907 edges to 350 / 171 (the inference that insertions shifted the refit is an interpretation).
- **The restricted attack is weaker against plain SAGE** (51.45 vs 48.60; 56.87 vs 47.69), yet the cut fell much further.
- **The cut's remaining gain over plain:** Cora +4.93 [+2.34, +7.51]; Citeseer +1.18 n.s.
- **q25 fixed fraction:** 71.31 / 72.45 on the cut-aware graphs. It wasn't the attack's target, so this is not a robustness claim.
- **Staleness didn't save the defence:** 72% / 87% of earlier insertions still passed at the last refit.
- **Codex:** GO; two claims softened to interpretations.
- **D9 rerun (2026-12-21):** the first selfcheck failed before any result: the VGAE seed (49,000,000 + k) overflowed numpy's 2^32 limit through run.py's seed × 1009. Seed changed to 1,000,000 + k; the stuck jobs were cancelled and the chain resubmitted (selfcheck 35610602 → jobs 35610603 → analysis 35610604).

## 2026-12-21 Diagnostic D9 results: the held-out structure-only VGAE barely detects inserted edges
- **Run:** rerun selfcheck passed (hash 98047deb837db838); 90/90 jobs. 178/180 reproduction checks exact; the two gaps (0.05 and 0.92 points on single graphs) move a mean by at most 0.06 points.
- **Pre-set reading:** LITTLE OR NONE on both datasets.
  - Structure-only cut − plain under Metattack: Cora +0.05 [−0.60, +0.71], Citeseer +0.12 [−0.56, +0.80].
  - Clean: −0.81 / −0.30 (guardrail met).
- **Learner prediction (Cora over +10):** wrong.
- **Detection:** score AUC 0.59 / 0.66; 92.5% / 87.6% of inserted edges survive the VGAE cut.
- **Second check:** adds nothing. both − text cut is within about half a point, not significant (descriptive, not equivalence), and costs 0.68 / 0.43 points on clean graphs.
- **Interpretation (Codex-flagged as interpretation):** a starved VGAE. Holding out every test-node edge left 6.8–8.9% of edges for training on the selfcheck graph, and test-node vectors are untrained.
- **Codex:** GO, with wording qualifications.
## 2026-12-21 Diagnostic D10 plan: class-agreement evidence from a text-only MLP
- **Learner decisions:** work on class-aware similarity first; text exception approved (reference only); two arms side by side (agreement inside the per-node Bayesian model, cut at P ≥ 0.5, and a direct cut at agreement ≥ 0.5); attacks = D7's ordinary graphs at every budget plus a cut-aware attacker against each arm (20%, refits every 100 flips); prediction: on Cora the class-agreement cut holds (within 2 points).
- **AI-chosen details:** the repository MLP (`stage2.fit_mlp`), training nodes one-hot as in A17, agreement s = q_u · q_v; the direct-cut threshold 0.5 ("more likely the same class than not"); matched-count cosine cuts as controls.
- **How it differs from A17:** the predictions come from a text-only MLP (structure poisoning cannot change them), hard cut with node normalisation, and the attacker knows the cut.
- **Codex NO-GO, fixes applied:** a selfcheck requiring at least one insertion in each short attack and dense/per-edge agreement to match; None filtering; non-exact reproductions listed; the protocol reading scoped to the two new arms. Rejected: "thresholds are in fractions" (`paired` multiplies by 100).
- **Submitted:** hash b21ee655d0a0424c; selfcheck 35612286 → ordinary 35612287 (180) and attacks 35612288 (60) → victims 35612289 (30) → analysis 35612290.

## 2026-12-21 Settings and evaluation gaps: plan, and Diagnostic D11 submitted
- **Learner decisions:**
  - Retune only after D10, and only the winning cut. Search SAGE settings plus the cut threshold, giving plain SAGE the same budget. Tune on held-out attack seeds (as in A18).
  - Fill all three evaluation gaps: a pipeline-aware attacker, Pubmed attack graphs, and a confirmatory test, which runs last on fresh splits.
  - Pipeline-aware attacker: evasion first. Gradients through a soft stand-in, refit between rounds. Pubmed by PRBCD evasion.
  - **Prediction:** at 20%, the best cut is ahead of plain SAGE by ≥ 2 points on worst-node accuracy.
- **D11 design:**
  - `pipe_attack.py`; A16 Part A's 39 cells (Cora 15, Citeseer 15, Pubmed 9).
  - Arms: plain, cosN_cut, agN_cut, ag_cut.
  - Attacks: A16's four attacks through each wrapped model, hard and soft variants; two rounds for the refit cuts.
  - Union worst-node accuracy; readings ahead / within / behind / unclear.
- **Changes before any run:**
  - My own catch: a straight-through soft variant divides by about 1e-9 at fully cut nodes, so the soft variant now attacks a smooth stand-in and every graph is scored on the hard cut.
  - Refits are made canonical: the same edge set gives the same fit.
- **Codex NO-GO; fixes applied:**
  - a fatal check that each retrained model matches its attack job;
  - a budget check on rebuilt graphs;
  - device-safe tensors;
  - the A16 check labelled as accuracy on regenerated graphs.
  - Rejected: the device mismatch (all CPU) and asymmetric candidates (the scores are symmetric).
- **Submitted:** hash cc714ce34add41cd. Selfcheck 35613512 → attacks 35613513 (156) → scores 35613514 (39) → analysis 35613515.
- **Pending:** tuning (after D10) and the confirmatory test (last).

## 2026-12-21 Diagnostic D10 results: class agreement from a text-only MLP does not beat the cosine cut
- **Run:** selfcheck passed (hash 24df10ce0c0f5223); 180 ordinary, 60 attacks and 30 victims done. 5 of 360 reproduction checks are not exact (largest 1.79 points on one graph). Their total is 2.75 points, so they move a dataset mean by at most about 0.18 points. The readings use the new arms.
- **Pre-set readings:**
  - Cora: agN_cut DROPS (+8.51 [+2.21, +14.82]); ag_cut DROPS (+5.59 [+3.77, +7.40]).
  - Citeseer: agN_cut UNCLEAR (+3.76 [−2.47, +9.99]); ag_cut DROPS (+2.66 [+1.35, +3.96]).
- **Learner prediction (Cora holds):** wrong for both arms. Neither arm collapsed as D8's cosine cut did.
- **Ordinary Metattack:** both agreement cuts trail cosN_cut at every budget on both datasets, by about 3.8–10.9 points. Both fail the clean guardrail (−7.43 / −8.72 Cora, −4.21 / −5.32 Citeseer).
- **Detection at 20%:**
  - ag_cut keeps 22.5% / 28.9% of real edges and cuts 5031 / 3831 edges.
  - agN_cut keeps 48% / 53% of real edges, and 45% of inserted edges survive it.
  - MLP test accuracy: 70.0% / 68.6%.
- **Cut-aware:** ag_cut ends at 65.00 / 68.17, slightly below plain on the same graphs (−2.37 / −1.46, n.s.). That attack is weak against plain (plain rises 18.8 / 22.0 points), because only 4.6% / 6.2% of pairs are eligible. agN_cut ends above plain on its own graph (+4.62 / +3.48).
- **Codex fact-check:** GO after revisions. The causal readings ("blunt MLP", "robustness from ignoring the graph") are now interpretations, not established results, and the reproduction bound was corrected to 0.18.
- **Consequence for the plan:** the cosine cut stays the candidate for tuning; neither agreement arm wins. D11 still tests all three cuts.

## 2026-12-22 Design decision: fix the fake-edge model by learning it from the attacked graph (option A)
- **Problem framed:** f_fake is a KDE of random non-edge cosines, a fixed map the attacker can read. D8's attacker inserted only pairs at P ≥ 0.5, so 68–81% of its insertions passed the cut.
- **Options offered:** A learn f_fake from the attacked graph (mixture, f_real pinned by trusted edges, f_fake free); B worst-case f_fake (highest-cosine non-edges); C f_fake fitted on simulated attack insertions (seed 0, test seeds 1–4); D joint f_fake over cosine plus structure features.
- **Learner chose:** A, with a per-node cap as a backstop (recommended).
- **Learner prediction:** against a D8-style attacker that knows and refits the new model, it wins back most of the collapse (over 10 of Cora's 20.3 points).
- **Still open (before any code):** what counts as a trusted edge that pins f_real; how f_fake is constrained so the mixture stays identifiable; the cap's form. The evidence stays text cosine, so results are text references.
- **Status:** design only; no protocol, script or run yet. D11 still running.
- **Learner decision (2026-12-22):** pin f_real with same-label training edges.
- **Feasibility count (cluster, clean graphs, read-only script scratch_checks/trust_count.py):** same-label edges between two training nodes: Cora 10/22/13 (splits 0/1/2), Citeseer 5/2/2, Pubmed 0/0/1. Too few to fit a curve, and the D8 attacker made most of its flips at training nodes, so it could also add such edges. Raised with the learner before any plan is written; alternative offered: same-label training *pairs* (text and labels only, not graph edges, so the attacker cannot change them; about 570–1330 per split, if each class has 20 training nodes), at the cost of a mismatch between same-class pairs and real edges.
- **Learner decision (2026-12-22):** pin f_real with same-label training *pairs* (linked or not), not edges. Accepted cost: f_real sits somewhat lower than real-edge cosine; the clean guardrail will show it.
- **Still open before a plan:** how f_fake is left free yet identifiable (for example, a monotone likelihood ratio or a shape limit); the per-node cap's form; whether f_real is per training-endpoint group or pooled.
- **Learner decision (2026-12-22):** f_fake = the leftover at the smallest π that keeps it non-negative, plus a direction rule (the fake share may not rise with cosine). Reason given in the options: blocks the inversion that the pair-vs-edge cosine shift would cause; cost: the rule is readable, so a high-cosine attacker may still pass.
- **Learner decisions (2026-12-22):** π and the leftover f_fake fitted per training-endpoint group (0/1/2), with one pooled f_real from same-label training pairs; per-node cap tested both ways (new model alone, and with a cap where no node loses more than half its edges, keeping its highest-P edges).
- **Design complete; awaiting implementation approval** (protocol section D12, script, Codex review, cluster selfcheck).

## 2026-12-22 Diagnostic D11 results: under pipeline-aware evasion, the cosine cut stays ahead of plain on all three datasets
- **Run:** 156 attack jobs (6 preempted and rerun with --requeue), 39 score jobs, analysis; hash 171f4fb67d34cc6c. 96 of 234 A16 reproduction checks not exact (largest 0.87 points; accuracies on regenerated attack graphs). Attack-vs-score validation gap 0.
- **Pre-set readings (worst-node, union, cut − plain):**
  - cosN_cut AHEAD on all three: Cora +4.87 [+3.68, +6.05], Pubmed +6.46 [+5.16, +7.76], Citeseer +9.60 [+7.95, +11.25]; clean guardrail MET everywhere (−0.20, +0.12, −0.16).
  - ag_cut AHEAD by the most (+31.55, +25.10, +25.43) but fails the clean guardrail on all three (−11.54, −3.44, −8.05).
  - agN_cut UNCLEAR on Cora and Citeseer (CIs about ±12–13), AHEAD on Pubmed (+12.76); guardrail not met anywhere.
- **Learner prediction (ahead by ≥ 2):** right in 7 of 9 cut–dataset pairs; wrong for agN_cut on Cora and Citeseer; right on all three for cosN_cut.
- **Caveats:** cosN_cut's own-attack gain is smaller (Cora +2.25, Citeseer +3.50, Pubmed −2.42 n.s.). Soft stand-in attacks gave lower minima than hard ones on Pubmed and Citeseer (51.35 vs 56.15; 60.59 vs 68.56); minima from this suite, not a bound. Evasion, not poisoning, so D11 does not overturn D8.
- **Codex fact-check:** GO after qualifying ag_cut's MLP explanation (interpretation), the union-vs-own inference, the soft-attack "upper bound" wording, and the threat-model causality.

## 2026-12-22 Diagnostic D12 written: leftover fake-edge model (protocol, script, Codex review, selfcheck submitted)
- **Learner approved** writing the script and running the selfcheck.
- **Protocol:** D12 section in protocol.md, written before any run. Win-back W = new arm on its own cut-aware graph − cosN_cut on D8's cut-aware graph; MOST > +10, SOME +3..+10, LITTLE upper CI < +3. Prediction scored on Cora (right if MOST).
- **Fixed before any run:** P = min(1, h / h_95), a finite-sample guard for smallest-π; groups under 20 edges use the pooled fit. D8 did not bar training nodes, and the protocol now says so (R is pairs, so it is unaffected).
- **Codex NO-GO; verified fixes applied:** one total order (P, cosine, pair id) shared by the cap and the attacker's rule; the cap check must test at least one pair; a synthetic comparison with the true posterior; a hand-worked PAVA case. The protocol now defines g_g as the received-edge mixture density.
- **Rejected:** "h estimates the wrong ratio" (Codex read g_g as the fake density; with balanced weights h = f_real/g_g and P = h/max h follows from the mixture); "the cap should count only actual cuts" (the pre-registered rule counts every candidate, which keeps the attacker's rule exact).
- **Submitted:** selfcheck 35652003 (GPU), hash de5c5d4bf9b145ef. The full jobs wait for the learner after the selfcheck.
- **Selfcheck PASSED** (35652003, run hash 69e318b08b116c74, file hash de5c5d4bf9b145ef; 151 s). Every check passed, including exact reproduction of D7, D8 and A16 on cora_s0_a0, a synthetic posterior error of 0.012, and 100/100 cap-only insertions surviving.
- **One-graph anecdote (cora_s0_a0; not a result):**
  - Clean: lpN cuts 0 edges (fitted fake share 0 in every group); accuracy 82.01 vs cosN_cut 82.11 vs plain 83.37.
  - Ordinary 20%: lpN cuts 610 edges vs cosN's 1106; 39.7% of insertions survive (cosN 2.3%); accuracy 68.42 vs cosN_cut 78.00; the cap 54.69. Group 0 (no training endpoint) gets fake share 0.
  - D8's cut-aware graph: lpN cuts 12 edges and 98.8% of insertions survive; 53.19 vs cosN_cut 69.78.
  - The short attacks found every pair eligible at the first refit.
- **Hypothesis (unverified):** same-label training pairs spread to lower cosine than real edges, so the direction rule flattens the fit and the leftover finds little, especially in group 0. Raised with the learner before the full run.
- **Learner decision (2026-12-22):** measure the shift before any full run.
- **Shift check (read-only, CPU, all 30 graphs, scratch_checks/shift_check.py; Codex-checked, wording corrected):**
  - The shift is confirmed and large. Median real-edge cosine exceeds the same-label pairs' median by +0.171 (Cora) and +0.292 (Citeseer); only 13.1% / 2.7% of real edges fall below the pairs' median.
  - Inserted-edge medians (0.11–0.18) lie in the lower part of R (R's 10th–25th percentiles are 0.11–0.21). Interpretation: relative to R, many fakes look like ordinary same-label pairs.
  - Ordinary Metattack's insertions are mostly in group 1 (one training endpoint): 947 of 999 per graph on Cora, 813 of 841 on Citeseer. Group 0 gets 12–14, so its fake share of 0 had little to find.
  - Fitted fake share on the 20% graphs, group 1: 0.376 / 0.337. Across all insertions, 34.9% / 48.0% survive (cosN about 2%).
  - Real-edge 10th percentiles sit at or above inserted-edge 90th percentiles in every group except Cora group 2.
  - Clean graphs: fake share 0 and nothing cut in every group.
- **Status:** the anchor as designed fails on ordinary Metattack before any adaptive attack. The full D12 run is not submitted; the learner chooses the next step.
- **Learner decision (2026-12-22):** try a nearest-neighbour anchor: each training node's k most similar same-label training nodes. The learner chose to calibrate k on attack seed 0; I raised that every attack seed of a split shares one clean graph, so that leaks; the learner switched to calibrating on **Pubmed** (not in D12's test), using the smallest mean KS statistic over k ∈ {1, 2, 3, 5}.
- **Learner prediction:** 5–20% of ordinary insertions survive the new cut at 20%.
- **Built:** protocol "D12 amendment A"; leftover_cut.py edited in place (no results had been saved under the old version). Codex NO-GO; accepted: a hand-built k-NN case (tie, self, other class, dedup) and a Pubmed-split check. Rejected: "dense 19,717² matrix" (reference() uses training nodes only, 60×60 on Pubmed).
- **Submitted:** selfcheck 35652701 (GPU) and the read-only detection check 35652702 (CPU, clean and ordinary 20% graphs only); hash 7f844e6187824574.
- **Selfcheck PASSED** (35652701, run hash 6954fb5297b37bbc). Pubmed calibration picked **k = 1** (mean KS 0.274 vs 0.363 / 0.419 / 0.498 for k = 2 / 3 / 5). Codex fact-check: GO after qualifying the clean-cost explanation.
- **Detection check (30 graphs, read-only):**
  - Anchor median 0.507 (Cora) / 0.512 (Citeseer) vs real-edge median 0.488 / 0.588; about 115 / 92 pairs per graph.
  - Inserted edges surviving lpN_cut on the ordinary 20% graphs: **Cora 1.5%, Citeseer 5.0%** (all-pairs anchor 34.9% / 48.0%).
  - **Learner prediction (5–20%):** Cora below the range (better than predicted); Citeseer at the lower boundary.
  - Clean graphs: Cora cuts 737 edges (fake share about 0.17 in every group); Citeseer 36 (about 0.02). Interpretation: the Pubmed-picked k sits slightly above Cora's real edges, which puts Cora's clean guardrail at risk.
- **One-graph anecdote (cora_s0_a0):**
  - Clean: 80.61 lpN vs 82.11 cosN vs 83.37 plain.
  - Ordinary 20%: 78.63 vs 78.00.
  - D8's graph (aimed at cosN): lpN lets 2.9% through (cosN 50.9%), 71.13 vs 69.78.
  - Short attacks: eligible pair share at the first refit 16% (lpN) / 20% (cap), vs 100% with the all-pairs anchor. The cap lets 41% of ordinary insertions survive.
- **Pending:** the learner's go/no-go on the 60 GPU attacks and 30 victims.
- **Learner approved the full D12 run (2026-12-22).** Hash 7f844e6187824574 (same as the passed selfcheck). Attacks 35653952 (60 GPU, 10 at a time, --requeue) → victims 35653953 (30 CPU) → analysis 35653954 (writes experiments/vgae-followup/leftover_cut_analysis.txt). The watcher alerts on failure, timeout or a dependency that can never be met.

## ✦ Result: D12 leftover fake-edge model (2026-12-22)
---
- All 90 jobs completed (run hash 6954fb5297b37bbc, file 7f844e6187824574). Analysis: experiments/vgae-followup/leftover_cut_analysis.txt. Codex fact-check: no wrong numbers; causal wording softened, cap survival range corrected to 41-49%.
- Win-back (lpN_cut own cut-aware - cosN_cut on D8 graph): Cora +7.05 [+3.62,+10.48] SOME; Citeseer +10.43 [+8.25,+12.61] MOST. lpN_cap LITTLE on both.
- Learner prediction (MOST on Cora): WRONG (SOME).
- lpN_cut under its own cut-aware attack: Cora 76.00 -> 63.49 (COLLAPSES), Citeseer 74.62 -> 68.49 (DROPS); still +9.28 / +8.74 over plain.
- Ordinary Metattack: lpN_cut ties cosN_cut (-0.65, -0.32).
- Clean guardrail: Cora NOT MET (-2.02; 737 edges cut, fitted fake share ~0.17 on clean graph); Citeseer MET (-0.52).
- lpN_cap is a loophole (41-49% of insertions survive; -20.66 / -11.27 vs cosN_cut under ordinary attack). Drop it.
- Reproduction 3/150 not exact, largest 0.0092 points.

## ✦ Decision: group-0 anchor for f_real (2026-12-22)
---
- Learner chose: try the group-0 anchor first (over randomised cut and Gibbs hybrid).
- Shift check first (read-only, no training): group-0 edges vs true real edges in groups 1-2, fakes inside group 0, preview cut with g0 anchor vs k-NN anchor, on clean/meta/d8aware/aware_lpN graphs.
- Anchor set: all group-0 edges as received (no trimming).
- Prediction: Cora lpN_cut clean cost passes the guardrail with the group-0 anchor.
- Expected design consequence to watch: with the anchor equal to group 0's own edges, group 0's curve is near flat, so group 0 is almost never cut.

## ✦ Result: group-0 shift check (2026-12-22)
---
- Read-only (job 35659713, leftover_cut.py 7f844e6187824574). Script and output: scratchpad g0_check.py / g0_out.txt.
- Group-0 edges match true real edges of groups 1-2: median gap -0.001..+0.013, mean KS 0.05-0.09 on all four graph types, both datasets.
- Clean: g0 anchor cuts 3 (Cora) / 0 (Citeseer) edges, real kept 0.999 / 1.000 (k-NN anchor: 737 / 36).
- Metattack: inserted surviving 5.4% / 4.4% (k-NN 1.5% / 5.0%); real kept 0.984 / 0.993 (k-NN 0.843 / 0.982).
- D8 graph: surviving 11.5% / 13.4% (k-NN 3.2% / 13.7%).
- Blind spot: group 0's fitted fake share is 0.000 (anchor = group 0's own edges), so essentially no group-0 edge is cut; all cuts fall in groups 1-2. Attackers already put 7-10% (D8) and 23-32% (lpN-aware) of fakes in group 0; anchor contamination up to 5.9%.
- Codex: claim "group 0 never cut" was flagged WRONG citing total cut counts; rejected after checking (cut counts are totals over all groups; a mean fake share < 0.0005 allows at most a handful of group-0 cuts). Softened "nothing is cut / attacker can" to an untested risk.
- Prediction (Cora clean passes guardrail): cut preview strongly favours it (3 edges cut); accuracy not yet measured.

## ✦ Result: pooled curve for group 0, preview (2026-12-22)
---
- Learner chose option A (pooled curve for group-0 edges). Read-only preview (scratchpad g0p_check.py / g0p_out.txt).
- Clean unchanged: 3 / 0 edges cut, 0 group-0 cuts.
- Metattack: cuts 184 (Cora) / 122 (Citeseer) group-0 edges. Cora real kept 0.984 -> 0.951; Cora group-0 fakes are ~12 per graph (1.2% of ~1000), so at least ~170 of the 184 cuts are real edges. Citeseer survival 4.4% -> 2.8%, real kept 0.993 -> 0.967.
- D8 graph: Cora 4 group-0 cuts, 97.4% of group-0 fakes survive; Citeseer 406 cuts, 3.5% survive, overall real kept 0.987 -> 0.911.
- lpN-aware graph: ~100% of group-0 fakes survive on both.
- Codex: flagged claim 3 (cuts mostly real) WRONG; rejected after arithmetic (≤ ~12 group-0 fakes vs 184 cuts; real-kept drop matches ~170 real edges). Softened interpretation: consistent with the pooled curve cutting low-cosine group-0 edges, cosines of cut edges not printed.
- Reading: option A does not close the group-0 blind spot against the cut-aware attackers (Cora D8, lpN-aware) and adds real-edge loss elsewhere. Decision pending.

## ✦ Decision: D13 design (2026-12-22)
---
- Learner chose: run D13 with the group-0 anchor, no pooled curve for group 0.
- Graphs: reuse D12 (clean, meta, d8aware, aware_lpN) + new g0-aware attack (30 GPU jobs). Primary reading: clean guardrail.
- Predictions: Cora clean guardrail passes; g0-aware attacker puts under 30% of fresh insertions in group 0.
- Protocol section written in protocol.md before any run. Script group0_cut.py (hash 18cf4016f32c8a7a). Codex review: GO, no findings. Selfcheck job 35659918 submitted.
- D13 full run submitted: attacks 35659989 (30), victims 35659990, analysis 35659991 (selfcheck PASSED, run hash afccdf906c496d9a).

## ✦ Decision: parallel work while D13 runs (2026-12-22)
---
- MLP accuracy already known from D10 (same 30 graphs): Cora 70.04, Citeseer 68.62, identical on every edge-attacked graph. Above lpN_cut under its own aware attack on Cora (63.49), about equal on Citeseer (68.49).
- Running read-only checks: per-node GNN vs MLP check (job 35660299) and a validation-chosen global mix (job 35660541).
- Learner prediction (global mix): beats lpN_cut alone by 1+ point on ordinary Metattack graphs.
- D12 slide (leftovercut) and updated next slide added to the deck (version 1797976522-b3f4); Codex check: one wording fix applied ("running" -> "submitted"), one claim rejected (41%/44% are the ordinary-graph values).
- D14 skeleton mix_cut.py written (reusable parts only; gate, attack and readings left to the learner).

## ✦ Decision: pseudo-label check (2026-12-22)
---
- New approach from the evidence: learn from the nearly clean region (group-0 edges) with MLP pseudo-labels, since Metattack works through training nodes.
- Learner chose: group-0 edges only (train and predict); MLP-confidence cutoff 0.5/0.7/0.9 chosen on validation (ties: higher). Prediction: on D8's graphs the pseudo-label GNN lands above the MLP.
- Read-only check (scratchpad pl_check.py), array 35661118 + report 35661119 -> scratch_checks/pl_report.txt. Arms: g0_only (control), pl_g0, pl_full; references from D12's saved accuracies.
- Codex review NO-GO: test nodes can get pseudo-labels (kept: transductive self-training, true labels never used; disclosed in the report); report crash on empty selections (fixed before the report runs).

## ✦ Result: pseudo-label check (2026-12-22)
---
- Read-only, 30 graphs (scratchpad pl_report.txt). pl_g0 is flat across graph types: Cora 75.27-75.63, Citeseer 73.61-73.96 (clean, Metattack, D8, lpN-aware).
- Prediction (pl_g0 above the MLP on D8's graphs): RIGHT, +5.42 Cora / +5.02 Citeseer (14/15 wins each).
- vs cuts: ties under ordinary Metattack; D8 graph +2.71/+1.52 over lpN_cut, +19.0/+15.6 over cosN_cut; lpN-aware graph +11.78/+5.13 over lpN_cut.
- Clean cost vs plain: -6.15 Cora, -1.93 Citeseer.
- g0_only (no pseudo-labels) 72.6/72.4 on every graph; pseudo-labels add ~2.8/1.5. pl_full (pseudo-labels, full graph) 61.65/62.74 under Metattack (interpretation, not isolated: dropping training-node edges matters).
- No attack here knew pl_g0 (all graphs predate it). Test nodes can get MLP pseudo-labels (transductive).
- Codex fact-check applied (softened causal claim 6).

## ✦ Result: prior-art check on the pseudo-label approach (2026-12-22)
---
- Nearest prior work: STRG (Li et al., ICLR 2023, App. A.8): MLP top-m pseudo-labels, GCN trained where structure is clean, same motivation (Metattack concentrates at training nodes). Non-adaptive only.
- Tip 6 (same paper): Jaccard/GNNGuard on training-node structure only beats the full versions.
- Gosch et al. NeurIPS 2023: self-training drives transductive robustness; warns about leakage via pseudo-labels on clean test nodes -> run an inductive variant.
- beta-GNN: global GNN/MLP mix; per-node gate not found in this pass. No adaptive evaluation of any of these found.
- Brief: reports/pseudo_label_defence.md; notes research_notes/pseudo_label_defence/prior-art.md; papers in papers/pseudo_label_defence/ (gitignored, per learner's request). Rigor review running.

## ✦ Result: global GNN/MLP mix check (2026-12-22)
---
- Read-only (scratchpad gmix_check.py / gmix_out.txt); one MLP weight per graph chosen on validation nodes (which the models also early-stop on).
- Prediction (mix beats lpN_cut by 1+ point on ordinary Metattack): WRONG, +0.48 Cora [+0.02, +0.94], +0.37 Citeseer [-0.22, +0.96].
- Clean: no change (mean differences -0.02..+0.23). Attacked graphs where cuts fail: mix lifts every arm to at or above the MLP (70.04 / 68.62), e.g. lpN_cut +2.00/+1.57 (D8), +7.53/+2.80 (lpN-aware). Chosen MLP weight rises on attacked graphs (Cora plain 0.11 clean -> 0.87-0.94).
- Best mix on lpN-aware graphs (lpN_cut+mix 71.02 / 71.29) stays below pl_g0 (75.27 / 73.61). Fixed 50/50 worse than chosen weight everywhere. 1/180 reproduction checks not exact (0.005).
- Codex fact-check: softened "tracks damage" to an association; noted CIs on claim 1.
- Rigor review done (Claude + Codex, reviews in reports/reviews/pseudo_label_defence_review_*.md). Verified and applied: STRG code drops training labels from the GCN loss, pseudo-labels only test nodes, keeps all edges, and scores pseudo-labelled test nodes against MLP guesses (utils.py line 30); 95% corrected to 98.8% / 98.3% touching a training node; tables split into published vs in-repo; SimP-GCN added (not read in full); Gosch leakage reframed (evasion setting; ours is transductive); absence claims scoped. Next per brief: STRG replica arms with true-label scoring, inductive variant, PR-BCD / Metacon attacks.

## ✦ Result: D13 group-0 anchor (2026-12-22)
---
- All 60 jobs completed (run hash afccdf906c496d9a). Analysis: experiments/vgae-followup/group0_cut_analysis.txt. Codex fact-check: all claims supported; "costs" wording kept as observed paired differences.
- PRIMARY clean guardrail MET on both: g0_cut - plain -0.26 [-0.74, +0.21] Cora, -0.39 [-0.82, +0.05] Citeseer. Prediction (Cora passes): RIGHT.
- Win-back over cosN_cut on D8's graph: MOST on both (+13.23 Cora, +10.58 Citeseer).
- Own g0-aware attack: DROPS (7.89 / 6.32); g0_cut 69.67 / 68.63 under it (oracle 69.85 / 71.22; +16.35 / +10.73 over plain).
- vs lpN_cut: clean Cora +1.79; lpN-aware graph +6.14 / +2.14.
- Prediction (under 30% of g0-aware fresh insertions in group 0): WRONG, 30.3% Cora / 44.3% Citeseer; anchor contamination 5.6% / 8.0%. Group 0 never cut (0 in every row).
- Reproduction 4/480 not exact (max 0.0053).

## ✦ Decision: STRG comparison (2026-12-22)
---
- Learner chose: STRG cells + inductive (strg exact replica, strg_g0, pl_g0_topm, pl_g0_ind), all scored on true test labels. Prediction: STRG higher than pl_g0 on Cora ordinary Metattack (by more than 1 point).
- Read-only check strg_check.py, array 35662536 + report 35662537.

## ✦ Result: STRG comparison (read-only check, 2026-12-22)

---

- Jobs 35662536 (30 cells) + 35662537 (report), all COMPLETED. Report: scratch_checks/strg_report.txt. Codex reviewed the script (GO) and fact-checked the reading (claims 3, 4, 5 corrected; 8 and 10 kept with reasons).
- Learner's prediction (STRG > pl_g0 by more than 1 point on Cora meta): RIGHT, +2.39 [+0.75, +4.03].
- Citeseer: STRG vs pl_g0 between +0.22 and +0.84 on every graph kind, all CIs cross 0.
- STRG flat: Cora 77.09-78.28, Citeseer 74.06-74.80, on the full poisoned graph. Beats lpN_cut on d8aware/aware_lpN (Cora +4.95/+13.59, Citeseer +1.99/+5.72). Clean cost vs plain (unpaired means): -3.50 / -1.09.
- strg_g0 - strg: no clear gap except Citeseer meta +0.83 [+0.41, +1.25]; Cora points <=0.23 but CIs up to about ±0.7.
- pl_g0_topm vs strg_g0: clearly positive only on aware_lpN (Cora +0.57, Citeseer +0.22).
- pl_g0_ind not testable: 0 candidates (every node is train/val/test in these splits).
- No attack targeted STRG or pl_g0; adaptive robustness untested.

## ✦ Decision: validation switch between plain GraphSAGE and STRG (2026-12-22)

---

- Learner chose the validation switch (keep whichever of plain / STRG scores higher on true validation labels; tie -> plain) to attack STRG's clean cost (-3.50 Cora).
- Prediction: "Most (>2.5)" of the clean Cora gap won back (switch - strg on clean Cora > 2.5).
- Read-only check scratch_checks/switch_check.py, Codex GO (caveat: validation labels drive both early stopping and the switch; disclose). Jobs 35663303 (30 cells) + 35663304 (report -> scratch_checks/sw_report.txt).

## ✦ Result: validation switch plain / STRG (2026-12-23)

---

- Jobs 35663303 + 35663304 COMPLETED (watcher's ssh dropped, exit 4; fetched manually). Report scratch_checks/sw_report.txt. Codex fact-check: claims 3, 5, 7 corrected.
- Prediction "Most (>2.5)" RIGHT: clean Cora switch - strg +3.44 [+2.72, +4.15] = 100% of the gap; plain picked 15/15 (switch 81.74 = plain).
- Every attacked graph, both datasets: STRG picked 15/15 (switch = STRG: Cora 77.09-77.83, Citeseer 74.06-74.20).
- Cora: switch > lpN_cut on clean +1.98 (15/15), meta +1.83 (13/15), d8aware +4.95, aware_lpN +13.59.
- Citeseer clean: validation can't separate (76.21 vs 76.59), STRG picked 9/15, switch - plain -0.27 [-0.85, +0.31]. Citeseer meta vs lpN_cut -0.56 (CI crosses 0).
- Plain reproduction drifts up to about 1.4 points vs earlier reference (Cora clean exact-ish 81.74 vs 81.78).
- No attack targeted the switch, STRG or the validation set.

## ✦ Decision: second STRG round (iterated pseudo-labels) (2026-12-23)

---

- Learner chose iterated STRG: round r re-picks top-80 per class among test nodes from round r-1's GraphSAGE predictions; 3 rounds; switch_r = plain vs round r by true validation.
- Prediction: "More than 2" points gain of round 2 over round 1 on Cora ordinary Metattack (round 1 = 77.83).
- Read-only check scratch_checks/round_check.py, Codex GO. Jobs 35696710 (30 cells) + 35696711 (report -> scratch_checks/rd_report.txt).

## ✦ Decision: parallel checks A/B/C + adaptive-attack design D (2026-12-23)

---

- Learner chose all four: A (k for STRG, chosen on validation), B (STRG on lpN-cut and group-0-cut graphs), C (5-MLP ensemble as label source), D (write the adaptive attack on the switch; run after rounds).
- Prediction (B): edge cuts add nothing to STRG on Cora meta (both within ±0.5).
- Script scratch_checks/par_check.py. Codex NO-GO on ranking by probability instead of raw logit: rejected (same deliberate choice as strg_check; switching would break comparison with strg_ref); tie rule now stated. Jobs 35696848 + 35696849 (report -> scratch_checks/par_report.txt).
- D: design draft written at experiments/vgae-followup/d14_switch_attack_design.md (SA-0..SA-3 + random control; strong/weak label access). Codex reviewed (12 findings); verified ones applied (label sources, softened claims, per-dataset paired readings, controls). Open choices for the learner: strong vs weak primary, SA-3 or not, mu=1 vs sweep.
- E: per-node mix check (job 35660299) read: per-node "either" ceiling Cora clean 86.54 / meta (plain) 78.65; the 50/50 mix sits below the GNN when the GNN is healthy. Superseded by the switch.

## ✦ Result: STRG rounds + parallel checks A/B/C (2026-12-23)

---

- Reports scratch_checks/rd_report.txt and par_report.txt; Codex fact-check: all 8 claims supported (scope notes applied).
- Rounds: re-picking from STRG's own GNN HURTS. r2 - r1 -1.78 to -3.16, r3 - r1 -3.25 to -4.25, all CIs < 0, though r2 labels are more accurate (Cora meta 89.6 -> 94.9%). Learner's prediction (>+2) WRONG: -1.81.
- A (k chosen on validation): helps everywhere, Cora +0.55 to +1.05, Citeseer +1.02 to +1.35, all CIs > 0. Switch with tuned k: Cora 81.74/78.71/78.25/78.14, Citeseer 75.96/75.41/75.46/75.22. Validation often picks k=all (labels 70% correct).
- B (cuts inside STRG): learner's prediction (both within ±0.5 on Cora meta) WRONG: lpN -0.97 (loss), group-0 +0.31. lpN hurts STRG on Cora everywhere (-0.97 to -1.58); group-0 within ±0.31. Citeseer meta small gains (+0.55 / +0.68).
- C (5-MLP ensemble): no detected effect (MLP 69.94 / 68.83; STRG CIs cross 0).

## ✦ Decision: D14 adaptive attack on the switch + soft-label check (2026-12-23)

---

- Learner chose D14 + soft labels in parallel; D14 primary = strong attacker (true validation labels); prediction: Cora HOLDS. SA-3, weak variant and MU sweep not run; MU = 1.
- Soft-label check (scratch_checks/soft_check.py; Codex NO-GO on model construction rejected: identical to sg.fit's tw.train with normalise=True and ei=graph; missing switch_soft_tr comparison added). Jobs 35697643 + 35697644.
- D14: protocol section written before any run; script STEM-GNN/scripts/vgae_weighting/switch_attack.py (wrapper, hash 203f8091f387d063 file sha). Codex: GO (one low note: sa2-vs-sa1 difference only printed). Chain: selfcheck 35697788 → attacks 35697789 (60, GPU) → victims 35697790 (30) → analysis 35697791 → experiments/vgae-followup/switch_attack_analysis.txt.

## ✦ Result: soft pseudo-labels (2026-12-23)

---

- Report scratch_checks/soft_report.txt; Codex fact-check: claims 1-3 supported (its range note on 3 covered one arm only; my ranges span both soft arms), 4 reworded as a decision.
- Soft labels have lower point estimates than hard STRG with k on validation on every kind, both datasets: soft_all -6.11 to -6.65 (Cora, all CIs cross 0, half-widths ~7), -2.72 to -3.08 (Citeseer); soft_tr -2.24 to -5.34 / -1.85 to -3.40.
- Inside the switch: tie on clean (CIs cross 0), lower under attack (Cora -4.29 to -5.48, Citeseer -2.24 to -3.31).
- Decision (AI recommendation): keep hard top-k with k on validation; soft labels not pursued.

## ✦ Result: D14 adaptive attack on the switch (2026-12-23)

---

- Selfcheck passed (hash bbd72cb65a822cf2); 60/60 attacks, 30 victims, analysis saved to experiments/vgae-followup/switch_attack_analysis.txt. Codex fact-check: 8/8 supported (its caveat on claim 3 misread 'picked' = STRG count).
- PRIMARY (sa2, strong): Cora MIXED (switch 70.36, only 0.32 above the MLP 70.04, kept plain 11/15), Citeseer FOOLED (63.00 < 68.62, kept plain 13/15). Learner's prediction (Cora HOLDS) WRONG.
- switch sa2 - meta: -8.38 [-11.51, -5.24] / -12.41 [-15.57, -9.25].
- Mechanism: sa2 lifts plain's validation accuracy (45.96 -> 91.89; 48.11 -> 85.41), above STRG's (89.01 / 84.07), while plain's test stays low (66.20 / 61.22). 40% of insertions touch validation nodes (17-18% under Metattack).
- STRG itself barely moves under sa2 (-0.54 / -0.30, CIs cross 0): fixed STRG 78.20 / 75.11. The weak point is the validation switch, not STRG.
- sa1 (test-only objective) does not fool it (+0.40 / -0.23). Random flips: plain recovers to 79.73 / 73.38.

## ✦ Decision: agreement switch + parallel STRG improvements (2026-12-23)

---

- Learner chose B (agreement switch: trust plain only when plain and the text MLP agree on validation above τ). Prediction: Cora SA-2 agreement switch lands near STRG (77-79). τ is tuned on attack-seed-0 graphs (clean + meta) using their test labels; disclosed, and scored only on the other graphs. Jobs 35704848 + 35704849 (scratch_checks/agree_report.txt).
- In parallel the learner chose: #2 noise-robust loss (GCE q=0.7, label smoothing 0.1) + #4 per-class k fraction + #3 tuned text MLP (more_check, jobs 35705033 + 35705034); #1 Optuna tuning of STRG settings on validation only (tune_check, 35705216 → 35705217 → 35705218; prediction: Cora meta tuned − default < 0.5; Codex NO-GO on hidden test computation fixed with val_only); #5 attack STRG directly (D15, protocol written before any run).
- D15 (attack aimed at STRG): protocol section written before any run; script STEM-GNN/scripts/vgae_weighting/strg_attack.py (wrapper over switch_attack.py; file sha 93de7451945d9260). Codex: GO (one low note on selfcheck coverage, applied: train-label and LS assertions, one graph per dataset). Chain: selfcheck 35705501 → attacks 35705502 (60, GPU) → victims 35705503 (30) → analysis 35705504 → experiments/vgae-followup/strg_attack_analysis.txt. Learner's prediction still to record.
- Learner's prediction for D15 (before results): Cora HOLDS (within 2 points).

## ✦ Result: agreement switch, STRG variants, STRG tuning, D15 (2026-12-23)

---

- Reports: scratch_checks/ag_report.txt, more_report.txt, tune_report.txt; experiments/vgae-followup/strg_attack_analysis.txt (D15). Codex fact-check: 5/9 claims supported, 4 overstated; wording fixed (its claim-8 plain number for Cora stall corrected: 75.84, not 75.90).
- Agreement switch: under sa2 it matches STRG (Cora 78.04, Citeseer 75.02), +7.88 / +11.98 over the validation switch, kept plain 0/12. Learner's prediction (77-79) RIGHT. Cost: clean Cora −1.99 vs the validation switch (keeps plain 6/12); Citeseer clean tie. τ tuned on 3 calibration graphs per dataset using their test labels.
- Variants: GCE q=0.7 is the only one with CIs > 0 on both datasets for clean and meta (Cora +0.69/+0.72, Citeseer +0.53/+0.37); sa2 Cora +0.13 (crosses 0), Citeseer +0.58. Label smoothing and tuned MLP: no reliable gain. Per-class fraction: one gain (Citeseer clean +0.44, CI lower end 0.00). Loop check exact except Cora meta (max |diff| 0.73, cause not established).
- Tuning: Cora +0.81/+0.89/+0.98 (clean/meta/sa2, CIs > 0, 12 eval graphs); Citeseer no gain (meta −0.40, crosses 0). Learner's prediction (<0.5) WRONG on Cora.
- D15 (attack aimed at STRG, primary stall): HIT on both. strg_kv 78.75 → 75.90 (−2.86) Cora, 75.41 → 72.07 (−3.34) Citeseer; still above the MLP (70.04 / 68.62). Learner's prediction (Cora HOLDS) WRONG. The attack moves insertions off training nodes (3% touch training, 100% touch test), so plain recovers (Cora 75.84, Citeseer 70.40); Cora switch keeps plain 15/15 (75.84). Fixed k=80 is fragile under st80 (−11.32 / −5.53); k on validation limits it (−3.31 / −1.88).

## ✦ Decision: combine the models + worst-case table (2026-12-23)

---

- Learner chose all four in parallel: A per-node 3-way vote (plain, STRG, text MLP); B stack GCE + tuned settings + k on validation; C hybrid switch (plain only if validation prefers it AND agreement ≥ τ); D worst-case table over clean, meta, sa2, rand, D15 stall/st80 for every rule.
- Prediction: Cora 3-way vote worst case across attacks below 75.
- Combined check submitted: scratch_checks/vote_check.py (Codex GO; two low fixes applied: argument check, missing-result check). Jobs 35730927 (30, CPU) + 35730928 (report → scratch_checks/vote_report.txt).
- 2026-12-24: combined check had sat PENDING (PartitionTimeLimit: asked 16h, general max 12h); lowered to 12h with scontrol, now running. A duplicate submission I made by mistake (35785571/35785572) was cancelled before it ran.

## ✦ Decision: STRG + true labels, seed ensemble, attack the best rule (2026-12-24)

---

- Learner chose A (joint loss: MLP pseudo-labels at selected test nodes + λ × true training labels; λ and k on validation), B (5-seed GraphSAGE ensemble of STRG), C (D16: adaptive attack on the winning combination rule, protocol first, after the vote results).
- Prediction for A: Cora Metattack, joint − STRG < −0.5 ("Hurts").
- A+B check submitted: scratch_checks/joint_check2.py (Codex GO; fixes applied: code-hash on each result, loop check also compares validation). 210 tasks (graph × kind), jobs 35785816 + 35785817 (→ scratch_checks/joint2_report.txt). C (D16) waits for the vote results.

## ✦ Result: STRG + true labels (A) and seed ensemble (B) (2026-12-24)

---

- Report scratch_checks/joint2_report.txt (local copy in scratchpad); Codex fact-check: 3 supported, 4 overstated, wording fixed (Citeseer fixed λ=0.1 still loses on sa2; validation-inflation mechanism is a link to D14, not shown in this report; loop check rounds to 0.00; joint_ens positive in all 7 Cora kinds, CIs > 0 in 5).
- A, joint: clean Cora +2.15 (78.99 → 81.14, closes ~78% of the gap to plain 81.74; 14/15); Citeseer clean −0.04. Metattack: Cora +0.14 (crosses 0), Citeseer −0.18. Learner's prediction ("Hurts") WRONG: no change.
- A loses under sa2: Cora −2.13, Citeseer −4.35; validation picks λ 1–3 there. Helps under D15 on Cora (st80 +1.52; stall +0.67, crosses 0); Citeseer ~0.
- B, ensembles: strg_ens Cora meta +0.47, sa2 +0.35 (CIs > 0), Citeseer sa2 +0.16; joint_ens − joint positive in all 7 Cora kinds (CIs > 0 in 5).
- Worst attacked-kind mean: Cora strg 75.44 / strg_ens 75.88 / joint 76.07 / joint_ens 76.24; Citeseer 72.07 / 72.24 / 70.76 / 71.44.

## ✦ Result: 3-way vote, hybrid switch, GCE + tuning, worst-case table (2026-12-24)

---

- Report scratch_checks/vote_report.txt (local copy in scratchpad); 12 evaluation graphs per dataset. Codex fact-check: 5 supported, 2 overstated, 1 wrong (stack's means exceed GCE alone and tuned CE alone, CIs cross 0); wording fixed.
- Vote worst case: Cora 76.60 (st80), learner's prediction (<75) WRONG. Vote variants have the best worst case of the listed rules on both datasets (Cora 76.60/76.61 vs agree 74.81/74.56, val_switch 70.16/70.37; Citeseer 72.63 vs agree 72.31, val_switch 63.04); on Cora above every STRG option's worst case (best strg_ce_tuned 76.12).
- Vote cost: below STRG on Metattack/sa1 (Cora −1.51/−1.97, Citeseer −1.17/−1.09, CIs < 0); clean Cora −1.51 vs val_switch (80.27 vs 81.78) but +1.36 vs STRG; clean Citeseer +0.45 vs val_switch. sa2: ≈ STRG; stall Cora +1.63 vs STRG.
- Hybrid = agree switch (except Cora rand −0.20): dropped.
- GCE + tuned: Cora +1.07/+0.94/+0.68 vs base (clean/meta/sa1); vs each component alone not reliable; st80 −1.87 vs tuned CE (CI < 0). Citeseer clean +0.53.
- agree/gce_tuned ties best Cora clean/meta (81.78/79.64), sa2 78.76, worst 74.56 (st80).

## ✦ Decision: A + B + C + D16 together (2026-12-24)
---
- Evidence: joint (STRG + true labels) gained +2.15 on clean Cora but lost 2.1 / 4.4 under sa2, because validation chose lambda 1-3. Label-free signals (agreement) held under sa2.
- Learner chose all four:
  - A: label-free lambda, the largest lambda whose test predictions agree with STRG on at least tau of the nodes. tau is calibrated on the seed-0 graphs.
  - B: vote(plain, strg_ens, MLP).
  - C: vote(joint_ens, strg_ens, MLP).
  - D16: an adaptive attack on the vote (target chosen by me as the best-worst-case rule). The loss pushes STRG off LS where MLP = LS and pulls it onto the MLP label where MLP != LS.
- Learner's prediction for A (Cora sa2, A - strg): Matches (within 0.5). D16 prediction (Cora vote): HOLDS (within 2 pts).
- Scripts: vote_attack.py (new wrapper) and scratch abc_check.py, both Codex GO. Jobs: abc 35843307, d16_self 35843308, d16_atk 35843309, vatk 35843310, report 35843311.

## ✦ Result: partial A/B/C (7 kinds, 12 evaluation graphs, Codex fact-checked) (2026-12-24)
---
- voteC = vote(joint_ens, strg_ens, MLP) beats the base vote under meta/sa1/sa2 on both datasets, with intervals above zero (Cora +2.18/+2.26/+0.74, Citeseer +1.35/+1.28/+0.69). Clean cost: Cora -0.36, Citeseer -0.20 (interval crosses zero). Worst cases are essentially unchanged: Cora 76.85 vs 76.60, Citeseer 72.65 vs 72.63.
- voteB (strg_ens in the vote): only Cora meta +0.39 and clean -0.27 exclude zero.
- A (label-free lambda): the learner's prediction "Matches" was RIGHT (Cora sa2 A - strg -0.29 [-1.07, +0.50]). A beats joint under sa2 (+1.67 / +3.96), but on Cora it loses to strg under meta/sa1 (-1.20/-1.64). Cora worst 75.98, below every vote.
- D16 attacks queued; widened to a30 GPUs with throttle 30 so all tasks can run at once.

## ✦ Result: D16 adaptive attack on the vote (Codex fact-checked, 8/8 supported) (2026-12-24)
---
- Reading HOLDS on both datasets (vote vatk - stall: Cora -1.41 [-2.11, -0.71], Citeseer -1.54 [-2.04, -1.04]; 15 graphs). The learner's prediction (Cora HOLDS) was RIGHT.
- The damage is still real: intervals exclude zero, wins 2/15 and 0/15, Citeseer -3.21 vs st80. vatk is now the worst kind for every vote variant. On Citeseer the vote (70.85) sits only 2.23 above the MLP (68.62).
- Under vatk the vote variants converge (voteC - vote -0.04 / +0.01). Worst cases are flat within 0.2 across the vote and joint arms: Cora about 76.1-76.25, Citeseer about 71.0.
- Saved: experiments/vgae-followup/vote_attack_analysis.txt.

## ✦ Decision: post-D16 A + B + C + D (2026-12-24)
---
- Evidence: under D16 every vote variant falls to the same floor (Cora ~76.2, Citeseer ~71.0). All three members either are the MLP or learn from its labels.
- Learner chose all four:
  - A: damage breakdown.
  - B: confidence-gated vote (low MLP confidence -> joint_ens).
  - C: label-propagation member.
  - D: 5-seed MLP (not adaptive).
- Learner's prediction: Most (> 60%) of the vote's net extra errors under vatk vs stall fall on MLP-wrong nodes.
- Script: scratch def_check.py (Codex GO; low fix applied: unrounded confidence). Jobs: def 35904427 (240 tasks, no throttle), report 35904428.

## ✦ Result: post-D16 A/B/C/D (Codex fact-checked; wording fixes applied) (2026-12-24)
---
- A: the learner's prediction "Most (> 60%)" was RIGHT. Net extra errors of the vote under vatk vs stall fall on MLP-wrong nodes: Cora 84.9%, Citeseer 89.5% (voteC 76.9% / 77.3%). For the vote, about two thirds sit on nodes with MLP confidence < 0.5.
- B gate: Cora c* = 0.9 -> clean +1.63 (12/12), sa2 -2.20, worst 76.66 vs 76.29. Citeseer c* = 0, so it is the same as voteC.
- C: lp alone collapses (about -17 / -15 under meta). voteLP on Cora: clean +1.14, rand/st80/vatk small gains, sa2 -1.13. On Citeseer it is about the same as voteC. voteL2 is worse.
- D: 5-seed MLP shows no reliable gain over the single MLP. voteD: Citeseer st80 +0.51 and vatk +0.42 (above zero), worst 71.33 vs 70.91. On Cora every interval crosses zero. Not adaptive.
- Run-to-run noise is about 0.1 on recomputed arms. The Cora worst-case gains (+0.33 to +0.37) are small.
- Saved: experiments/vgae-followup/post_d16_analysis.txt.

## ✦ Decision: abstention + Qwen features + D17 + write-up (2026-12-24)
---
- Evidence: two thirds of the D16 damage sits on MLP-unsure nodes (confidence < 0.5). Re-weighting the vote moved the worst case by only about 0.35.
- Learner chose all four:
  - A: abstain on unsure nodes (t = 0.5 fixed).
  - B: Qwen-augmented MLP on Cora.
  - C: D17, an adaptive attack on voteD.
  - D: write-up.
- Learner's prediction: A gains more than +1 over voteC under vatk on Cora.
- Scripts: d17_attack.py (repo, new wrapper), scratch abst_check.py and d17_check.py. All Codex GO.
- Jobs: abst 35918872 / report 35918873; d17 self 35918874, attacks 35918875, victims 35918876, report 35918877.
- Write-up (D): reports/advisor_update_2026-12-24.md drafted. Codex fact-check took two passes:
  - first pass: scope (12 vs 15 graphs) and overclaims fixed; the encoding complaint was a false alarm (file is valid UTF-8);
  - second pass: wording only.
  The section 4 results are pending. The Claude Doc update is planned once A/B/D17 land.

## ✦ Finding: abstention check (A) invalid — MLP confidence not comparable across graphs (2026-12-25)
On 16/30 graphs the text MLP's softmax is near-flat (max < 0.5 on every test node) though argmax accuracy is fine (validation picks an early epoch). The t = 0.5 filter kept 0 nodes there, strgA05 trained label-free and collapsed to one class (~50% overall). abst − voteC = −27.5 is a pipeline artifact; the "Gain > +1" prediction is untested. Also contaminates: post-D16 "two thirds of damaged nodes have conf < 0.5" and the gate's c*. The 85–90% MLP-wrong share (argmax-based) stands. Qwen (Cora): mlpQ +2.89 over mlp; voteQ − voteC vatk +1.06 [+0.28, +1.83] (not Codex-checked yet, not adaptive).
---

## ✦ Decision: run all four — fair abstention rerun, Qwen on Citeseer, attack voteQ (D18), recheck confidence claims (2026-12-25)
Prediction (learner, recorded before results): fair abstention vs voteC on Cora under vatk → "Gain > +1" (kept).
---

## ✦ Status: four checks submitted + D17 unblocked (2026-12-25)
- D17 selfcheck had crashed (reference MLP fitted inside torch.no_grad) and Slurm held it; fixed in d17_attack.py (selfcheck only + defensive enable_grad), amendment noted in protocol.md, job released.
- A+D: scratch_checks/rank_check.py (within-graph confidence rank; X = 0.5 fixed) — jobs 36008399 / report 36008445.
- B: qwen_features_cs.py (Citeseer Qwen features, GPU 36008446) → qwen_check.py (36008447 / 36008448).
- C: D18 = d18_attack.py (vote-aware attack aimed at mlpQ, Cora) — selfcheck 36008449 → attacks 36008450 → victims 36008451 → report 36008452. Protocol D18 written before any run.
- All new code Codex-reviewed (one MEDIUM: rank ties → fixed with average ranks).
---

## ✦ Result: fair (rank-based) abstention — prediction "Gain > +1" WRONG (2026-12-25)
Cora vatk abstR − voteC +0.47 [−0.57, +1.52], 7/12 wins → "Small". No abstention variant beats voteC reliably; Citeseer abstR is below voteC everywhere (meta significant, −1.45). Rank gate Cora: clean +1.22, vatk +0.48, sa2 −1.25 (same trade as the old gate); Citeseer g* = 0. Corrected confidence claim: the vote's extra errors sit in the less-confident half by rank, 82.9% Cora / 97.1% Citeseer (replaces "two thirds below 0.5"). Near-flat graphs: 11 of 30 (not 16). Codex fact-checked; fixes applied.
---

## ✦ Result: D17 HOLDS on both datasets (2026-12-25)
voteD datk − vatk: Cora +0.28 [−0.14, +0.70], Citeseer −0.18 [−0.52, +0.17]. Aiming at mlpD was no stronger than D16. voteD's edge over voteC shrinks/reverses under datk (Cora +0.47 → +0.13; Citeseer +0.24 → −0.29). All vote variants within 0.3 of each other under datk. Codex fact-checked; wording fixes applied.
---

## ✦ Result: Qwen features on Citeseer (non-adaptive) (2026-12-25)
mlpQ − mlp +0.95 [−0.23, +2.14] (a third of Cora's +2.89). voteQ ≈ voteC everywhere except vatk: +1.27 [+0.37, +2.16] (Cora showed the same shape, +1.06 only at vatk). Worst case 72.18 vs 70.91. Gain sits on the attack aimed at the plain MLP → D18 decides whether it is real. Codex fact-checked (claim 4 verified by me; claim 5 softened to a hypothesis).
---

## ✦ Result: D18 HOLDS on Cora, but the Qwen edge mostly disappears (2026-12-25)
voteQ qatk − vatk −0.71 [−1.52, +0.09]. voteQ − voteC: +1.21 (vatk, significant) → +0.30 [−0.25, +0.84] (qatk). ~¾ of the edge was evasion of an attack aimed at the plain MLP. Same direction as D17. Codex fact-checked; wording fixes applied.
---

## ✦ Status: advisor write-up updated with A, B, D17, D18 (2026-12-25)
reports/advisor_update_2026-12-24.md: summary + §3 confidence correction (rank-based shares, 11/30 near-flat), rank-gate row, §4 rewritten as "Latest checks". Codex fact-checked against all source reports; its two flags (LP and voteD rows) verified against post_d16_analysis.txt — they match. Claude Doc for the advisor not yet updated (awaiting the learner's go-ahead).
---

## ✦ Decision: run all four — robust aggregation (A), random edge-drop at inference (B), soft pseudo-labels on unsure nodes (C), budget sweep + write-up (D) (2026-12-25)
Prediction (learner, before results): A, vote's worst case on Cora under an attack built against it → "Gain > +1".
---

## ✦ Decision + status: A done structure-only; A/B/C/D submitted (2026-12-26)
Learner chose the structure-only aggregator (fixed-share SAGE, B = 0.5) over Soft Median, keeping the no-text-edge-weights rule. robust_check.py (A fixed-share, B edge-drop at inference, C smoothed pseudo-labels) jobs 36052079 / report 36052080; budget_check.py (D: 5% / 10% prefixes of meta, sa2, stall, vatk) 36052081 / 36052082. Protocol section written before the run; Codex review: one MEDIUM (B's checkpointing) — kept the inference-only design and corrected its description.
---

## ✦ Result: A worse, B helps, C small, D budget sweep (2026-12-26)
A fixed-share: worse under D15/D16 (Cora vatk −0.69) → prediction "Gain > +1" WRONG. B edge-drop at inference: Cora +0.44–0.59 on D15/D16, Citeseer vatk +1.44, no clean cost; worst 76.72 / 72.35 (best so far; not adaptive). C soft labels: small. D: at 5–10% the D15/D16 attacks barely hurt plain on Cora and voteC ≈ plain; voteC's value at low budget is against Metattack / sa2. Codex fact-checked, all claims correct.
---

## ✦ Decision: run all four — D19 adaptive attack on edge-drop (A), tune edge-drop (B), edge-drop + Qwen (C), write-up (D) (2026-12-26)
Prediction (learner, before results): A, Citeseer gain of edge-drop vote over voteC under D19 → "Shrinks to 0 to +1".
---

## ✦ Status: D19 + edge-drop follow-up submitted; write-up §5 added (2026-12-26)
drop_attack.py (D19, EOT over 8 random keep-0.5 subgraphs in the outer loss) and scratch_checks/drop_check.py (drop05 / dropV / dropTr / voteQd, 270 tasks); Codex code review: no bugs. Jobs: selfcheck 36071520, attack 36071521, checks 36071522 (old kinds) + 36071523 (eatk), report 36071524. Advisor update §5 (fixed-share, edge-drop, soft, budget sweep) added, Codex fact-checked, its five wording fixes applied. Claude Doc not updated yet (awaiting OK).
---

## ✦ Decision: parallel runs — D18 on Citeseer (A), Qwen-7B features (B), true 5%/10% attacks (C), third-dataset scoping (D) (2026-12-26)
Prediction (learner, before results): B, Citeseer Qwen-7B MLP − Qwen-1.5B MLP → "More than +1".
---

## ✦ Status: parallel runs submitted (2026-12-26)
A D18 Citeseer (36073002 self → 36073003 atk 15–29 → 36073004 vic → 36073005 report); B Qwen-7B features 36072999 → qwen7_check 36073000 → 36073001; C prefix_check 36073006 (C narrowed: exact Metattack's flips don't depend on the total budget, so a 4-graph prefix comparison replaces the full small-budget rerun); D WikiCS timing 36073007 (PubMed gate already ~26 h per 20% attack). Codex review: one MEDIUM (7B file provenance) fixed. Protocol section written before the run.
---

## ✦ Decision: add Qwen2.5-14B features (2026-12-26)
Learner chose 14B (over 32B / both). Prediction (before results): Citeseer mlpQ14 − mlpQ7 → "More than +1 better". bfloat16 (disclosed). qwen14_check.py; Codex review: no findings.
---

## ✦ Result: D18 Citeseer HOLDS; 7B helps (prediction RIGHT); 14B ≈ 7B (prediction WRONG); prefix exact; WikiCS feasible (2026-12-26)
D18 Citeseer: voteQ qatk − vatk −0.64; Qwen-1.5B edge over voteC +1.00 → −0.34 (crosses zero). 7B: mlpQ7 − mlpQ +1.13 Citeseer → "More than +1" RIGHT; voteQ7 worst 78.88 / 72.72 (non-adaptive). 14B: mlpQ14 − mlpQ7 −0.16 Citeseer → "More than +1 better" WRONG; plateau. Prefix check 8/8 identical. WikiCS exact Metattack ~14.5 h per 20% attack, 3.6 h at 5%. D19 report still pending. Codex fact-checked.
---

## ✦ Result: D19 HOLDS; edge-drop edge shrinks but survives — prediction "Shrinks to 0 to +1" RIGHT (2026-12-26)
Citeseer vote_drop05 − voteC under D19 +0.93 [+0.54, +1.31] (vatk +1.43); Cora +0.31 (vatk +0.46). D19 is the strongest attack on Cora for every vote. Tuning (dropV, dropTr) adds nothing reliable. voteQd best worst-case (76.84 / 72.76), non-adaptive to Qwen. Reproducibility: 0.14% prediction differences traced to non-bit-reproducible CPU runs (self-rerun flipped a near-tied λ). Codex fact-checked.
---

## ✦ Decision: D20 (edge-drop + 7B vote, attack aimed at both), stronger D19, WikiCS at 5%, write-up (2026-12-27)
Prediction (learner, before results): A, Citeseer voteQ7d − voteC under D20 → "More than +1".
---

## ✦ Status: D20 + D19s submitted; write-up §6 added (2026-12-27)
d20_attack.py (fatk = D18 with mlpQ7 + D19 EOT; e32 = D19 with 32 subgraphs) and scratch_checks/d20_check.py (330 tasks); Codex: no bugs. Jobs: self 36195726, fatk 36195727, e32 36195728, checks 36195729/30/31, report 36195732. Advisor update §6 (D19, size curve, D18 Citeseer, prefix, WikiCS) Codex fact-checked; 4 wording fixes applied, 1 Codex misread (Cora row) verified and kept.
---

## ✦ Decision: WikiCS design (2026-12-28)
Tune GraphSAGE on WikiCS validation (Optuna, as Cora/Citeseer); 6 graphs (3 splits × 2 seeds) at 5% budget; first round Metattack + D16.
---

## ✦ Result: D20 HIT on Cora, HOLDS on Citeseer; prediction "More than +1" WRONG (2026-12-28)
voteQ7d − voteC under D20: Cora +0.85, Citeseer −0.20 (crosses zero). Most of the 7B vote's lead was evasion; the edge-drop part's lead survives (+0.37 / +0.46). voteQ7d still has the highest worst case (76.94 / 73.24). D19s: 32 subgraphs weaker than 8 → D19 not under-powered. Codex fact-checked.
---

## ✦ Status: WikiCS first round submitted (2026-12-28)
wikics_attack.py (tuning on validation with the plain arm, exact Metattack + D16 at 5%, 6 graphs) and scratch_checks/wikics_check.py. Codex: one HIGH (GPU memory) answered by the timing job (6.6 GB peak). Jobs: tune 36269083, self 36269084, attacks 36269085, victims 36269086/87, report 36269088. Protocol written before the run.
---

## ✦ Result: WikiCS first round — voteC's Metattack gain carries over, D16 HOLDS (2026-12-29)
6 graphs, 5%: voteC − plain +7.31 (meta), +2.92 (D16); D16 reading HOLDS (−0.92); clean cost −0.98; edge-drop ≈ voteC (+0.18 under D16). Codex fact-checked.
---

## ✦ Decision + status: WikiCS 10% (A), degree-scaled edge-drop (B), 15 WikiCS graphs (C), write-up + commit (D) (2026-12-29)
Prediction (learner, before results): A, WikiCS vote_drop05 − voteC under D16 at 10% → "More than +1". Jobs: w2_atk 36408994, w2 checks 36408995/96, w2_rep 36408997, deg_chk 36408998, deg_rep 36408999. Codex review: no findings. Advisor update §7 (D20, WikiCS round 1) Codex fact-checked, fixes applied; committed and pushed as edab9aa.
---

## ✦ Result: degree-scaled edge-drop does not help on Cora / Citeseer (2026-12-29)
≈ voteC, below uniform edge-drop under every attack aimed at STRG / the vote (Citeseer vatk −1.48). Likely reason: at c = 4 most low-degree nodes keep all edges, so almost nothing is dropped where one fake edge matters most. Codex fact-checked.
---

## ✦ Decision: Qwen2.5-32B text features (29 Dec 2026)
Learner asked whether Qwen 30B had been tried (it had not; largest was 14B, which did not beat 7B: Citeseer -0.16 [-1.50, +1.19]).
Chose to run Qwen2.5-32B (same family, bfloat16, split over 2 A100s with device_map="auto" via new wrapper
qwen_features_big.py; originals unchanged). Check: scratch_checks/qwen32_check.py, same 240 tasks as the 14B check.
Prediction: "it should be better" -> scored as Citeseer mlpQ32 - mlpQ7 > 0 on the mean (interval reported too).
Codex review: LOW (1.5B arms missing from report) fixed; MEDIUM (extra device_map meta key) kept on purpose.
Jobs: q32_feat 36420544, q32_chk 36420545, q32_rep 36420546.

---

## ✦ Decision: evaluate the current approach on more metrics (29 Dec 2026)
Learner: "we dont only care about this metric" -> chose all four: macro-F1 + worst-node accuracy, the STEM-GNN paper
tests (inference-time edge deletion and feature masking on test nodes at .4/.5/.6, degree and homophily shift),
the clean-cost guardrail (mean >= -1, lower end > -2), and calibration (ECE, NLL).
Prediction: Cora worst-node accuracy (correct under all 10 attacks), voteC - plain: "More than +10".
Scripts: scratch_checks/metrics_check.py (saved predictions; job 36421268) and paper_eval_check.py (retrains members;
180 tasks = 6 protocols x 30 graphs; jobs 36421422 / report 36421423). Vote probability = that of the member whose
label it outputs. Codex: metrics_check HIGH (path) rejected - the path exists on the cluster; paper_eval_check LOW
(task range) not needed with a fixed array.

---

## ✦ Result: macro-F1, worst-node accuracy, clean guardrail (29 Dec 2026)
Saved: experiments/vgae-followup/more_metrics_analysis.txt (+ _raw). Worst-node voteC - plain: Cora +37.69
[+34.32, +41.06], Citeseer +33.39; learner's prediction (> +10) RIGHT. voteQ7d best vote on worst-node (67.97 / 61.96)
but text MLPs higher (69.87-74.47 / 68.65-70.73) since they never change. Guardrail: Cora voteC -1.64 and edge-drop
vote -1.71 FAIL; voteQ7 / voteQ7d PASS on both datasets; all graph arms PASS on Citeseer. Codex fact-check fixes applied.

---

## ✦ Result: paper tests + calibration (29 Dec 2026)
Saved: experiments/vgae-followup/paper_tests_calibration_analysis.txt (+ _raw). Edge deletion 0.5: Citeseer every vote
ahead (+2.7 to +3.1), Cora voteQ7d +1.22. Masking: Cora voteC / edge-drop vote -0.9 behind, others no clear difference.
Degree shift: no clear difference. Homophily shift: Cora every vote behind (-2.7 to -3.9), Citeseer no clear difference.
Calibration: votes far lower NLL under Metattack; Citeseer voteC better ECE/NLL everywhere; edge-drop votes have higher
ECE than voteC in all 8 cells. Codex fact-check: 3 fixes applied, 1 rejected (vote_drop05 masking claim).

---

## ✦ Note: WikiCS round 2 — 10% attacks hit the 12 h limit (2026-12-29)
- Metattack 10% tasks 0–5 timed out at 19,600–19,800 of ~21,560 flips; checkpoints kept.
- D16 10% tasks 6–11 project to ~13–14 h, so they will time out too.
- Resubmitted: 0–5 resume (36442134, 4 h); 6–11 resume after each ends (36442135–40); check 36442141 and report 36442142 re-chained. Old 36408996/7 cancelled. Watcher bgongqq3a.
- Lesson: the 12 h limit was set from the 5% runtime; doubling the budget more than doubled the time.

---

## ✦ Decision: run all four — better text labeler (A), end-to-end PRBCD attack on the vote (B), neighbour-disagreement gate (C), calibration + bigger graph (D) (2026-12-31)
- Evidence: 85–90% of the vote's extra errors under D16 sit on MLP-wrong nodes; Qwen-7B features lifted worst-node by ~5; Cora homophily loss matches the MLP's weak spot; D20 breaks the vote through the MLP-reliant members.
- Learner's prediction (A): if the text labeler's clean accuracy rises, voteQ7d's Cora worst-attack accuracy (76.9) rises by More than +2.
- Constraint kept: text is model input / pseudo-label source only, never edge weights. GPU work waits for Qwen-32B to get its GPUs.

---

## ✦ Status: steps A–D submitted (2026-12-31)
- A: qwen_prior_any.py (new repo file; 7B zero-shot scores for Cora + Citeseer) → scratch labeler_check.py (mlpZ, mlpA, voteAd primary, voteAA; 330 tasks; not adaptive). Jobs zs7 36530489 (starts after q32_feat starts), lab_chk 36530490, lab_rep 36530491.
- B: scratch prbcd_check.py, PRBCD evasion on voteQ7d's 10 GraphSAGE members (full graph and edge-drop-aware EOT) and on plain, 5% / 10%. Jobs 36530492 / 36530493.
- C + D(calibration): scratch gate_check.py wraps paper_eval_check: neighbour-disagreement gate (tau on validation) + temperature scaling. Jobs 36530494 / 36530495.
- D(bigger graph): Pubmed deferred until A–C report; the vote pipeline is tied to the Cora/Citeseer graphs.
- Codex review: HIGH (PRBCD ignores edge weights) checked and rejected (parent-class method is called explicitly); its suggested gradient check added anyway. MEDIUM (zero-shot metadata check) and LOW (prediction reading when the condition fails) fixed.

---

## ✦ Result: neighbour-disagreement gate (C) + temperature scaling (D) (2026-12-31)
- Cora homophily OOD-worst: gateQ7d - voteQ7d +4.66 [+2.14, +7.17] (80.50 -> 85.16; plain 83.17 cross-run). Pre-set reading CLOSES.
- Cost under attack: Cora vatk -0.83 [-1.31, -0.35] (short of the -1 COSTLY rule); meta -0.10, fatk +0.42. Citeseer small, crossing 0.
- Temperature: ECE down in all 20 cells (Cora clean 13.74 -> 2.99, Citeseer 25.02 -> 4.74); T < 1 in 174/180 and 179/180 -> votes under-confident.
- Saved gate_calibration_raw.txt / _analysis.txt; Codex fact-check applied.

---

## ✦ Result: Step B PRBCD adaptive evasion attack on voteQ7d (2026-12-31)
- Worst of 3 PRBCD attacks per graph (plain / vote-members / vote-members+EOT). Cora: voteQ7d − mlpQ7 +3.24 at 5% (ABOVE TEXT), +0.71 [−0.68, +2.09] at 10% (AT TEXT). Citeseer: +4.16 / +2.87 (ABOVE TEXT).
- voteQ7d beats plain under each one's worst attack everywhere (+1.05 to +2.91).
- The script's headline line fixed the attack to EOT, which was the weaker attack on Cora; a supplement (prbcd_worst.py) took the per-graph worst. Evasion only; the vote rule itself was not in the surrogate.
- Codex fact-check: numbers OK, 5 wording fixes applied. Files: experiments/vgae-followup/prbcd_raw.txt, prbcd_analysis.txt.

---

## ✦ Decision: PRBCD poisoning = transfer variant (2026-12-31)
- Learner chose: transfer poisoning (step-B perturbations recomputed, all graph members retrained on the poisoned graph). Rejected: extra re-attack round (2× cost), Meta-PGD (new implementation, days).
- Prediction: Cora 10% voteQ7d(worst) − mlpQ7 lands between 0 and +2 (evasion was +0.71).
- Script scratch_checks/prbcd_poison_check.py (Codex: VERDICT OK). Jobs 36550575 (180 tasks), report 36550576.

---

## ✦ Result: PRBCD transfer poisoning (2026-12-31)
- voteQ7d stays ABOVE TEXT everywhere under poisoning: Cora +4.33 / +2.80, Citeseer +4.21 / +3.12 (12/12). Beats plain +1.24 to +4.77.
- Prediction (Cora 10% between 0 and +2): WRONG — observed +2.80 [+1.86, +3.74]; poisoning was weaker than evasion for voteQ7d (+2.13 on Cora 10%), plain unchanged.
- So evasion (step B, Cora 10% AT TEXT) remains the worst PRBCD case. Evasion recomputation matched step B within 1.69 pts (mean 0.25).
- Codex fact-check: 4 fixes applied (mixed-run comparison, wording). Files: experiments/vgae-followup/prbcd_poison_raw.txt, prbcd_poison_analysis.txt.

---

## ✦ Decision: Meta-PGD poisoning design (2026-12-31)
- Learner chose: both objectives (margin on the unrolled members + D16's vote-rule-aware loss), plus a plain-target reference; budgets 5%, 10%, 20%.
- Prediction: Cora 10% voteQ7d(worst) − mlpQ7 between 0 and +2.
- Script scratch_checks/metapgd_check.py (dense unrolled Adam, PGD on relaxed flips, retrain-and-score). Codex review: 4 fixes applied (validation-label wording, surrogate called an approximation with val acc reported, exact-budget fill, runtime benchmark first). Smoke test 36568917 (tasks 5, 266).

---

## ✦ Result: Meta-PGD poisoning (2027-01-01)
- voteQ7d ABOVE TEXT everywhere (Cora +5.54/+5.38/+5.15, Citeseer +4.30/+3.45/+2.90 at 5/10/20%), drop from clean only 1.1–2.5. Plain collapses (Cora 57.96, Citeseer 58.92 at 20%).
- Prediction (Cora 10% between 0 and +2): WRONG — +5.38 [+4.15, +6.62].
- Caveat: unrolled surrogate 2.6–4.8 pts below real members on validation; one seed, no edge-drop in the outer loss.
- Codex: numbers OK, 3 wording fixes. Files: metapgd_raw.txt, metapgd_analysis.txt.

---

## ✦ Result: Step A better text labeler (2027-01-01)
- mlpZ (Qwen-7B zero-shot) weak: Cora 60.19, Citeseer 66.45 (below mlpQ7). mlpA +1.43 / +1.83 over mlpQ7 clean.
- voteAd − voteQ7d: Cora worst-kind +1.72 (only fatk significant, +1.73, the attack that knew mlpQ7); Citeseer +0.83 worst, clean +0.74 significant. Non-adaptive.
- Prediction (More than +2): WRONG (band +0.5 to +2).
- Codex: numbers OK, 3 wording fixes. Files: labeler_raw.txt, labeler_analysis.txt.

## ✦ Note: Qwen-32B feature job failed (2027-01-01)
- q32_feat 36420544 finished all Cora nodes, then stopped: "some node features are missing or non-finite"; requeued once, now held. WikiCS holds released since the priority reason no longer applies.

---

## ✦ Status: Qwen-32B features fixed and resubmitted (2027-01-01)
- Likely cause: mean_pool multiplies by the mask, so a NaN at a padding position (bf16, 32B) makes the whole feature NaN. New qwen_features_big_v2.py: padding excluded with torch.where (same dtype/ops as mean_pool, identical for finite states), single-row retry, row-id diagnostics in meta. Codex: 2 fixes applied (keep bf16 arithmetic, store row ids).
- Old chain 36420544–46 cancelled; new feat 36661721 → chk 36661722 → rep 36661723. Pending WikiCS tasks held until q32 starts (auto-release).

---

## ✦ Decision: next four steps after the attack series (2027-01-01)
- Learner chose all four: (1) adversarially train the vote's graph members against PRBCD, (2) close attack gaps (attack aimed at mlpA, attack aimed at the gate, Meta-PGD with a closer surrogate), (3) combine voteAd + gate + temperature with an ablation table, (4) certify the edge-drop vote (randomized smoothing).
- Prediction: adversarial training lifts Cora 10% PRBCD-evasion voteQ7d − mlpQ7 (now +0.71) above +2.

---

## ✦ Status: six next steps submitted; Qwen-32B NaN diagnosis (2027-01-01)
- Scripts (scratch_checks): cert_check (certificates, keep 0.5/0.2/0.1), advt_check (PRBCD adversarial training), gatk_check (attack aimed at the gate), metapgd2_check (closer Meta-PGD surrogate), aatk_attack + aatk_check (D20 aimed at mlpA, GPU), combo_check (full = temp(gate(voteAd)) + ablations). Each: smoke task first, array afterok. IDs in scratchpad next6_ids.txt.
- Codex batch review: cert "sum not max" finding rejected after checking (overlap is min of (1-k)^|D|, (1-k)^|R|); gatk per-directed-edge EOT documented as step-B approximation; metapgd2 memory -> smoke first at 128G; path findings not applicable (cluster layout).
- Qwen-32B: padding fix did not help (2618/2708 rows NaN). Diagnostics on gpu22 (A100-40GB, torch 2.12+cu130, transformers 5.12): weights finite; NaN from layer 1 even for 4-token inputs with sdpa, eager and math kernels; nondeterministic across runs -> suspect GPU node / library, not the model code. Test on L40: job 36682559.

---

## ✦ Note: faulty GPU node gpu22 (2027-01-01)
- Same 32B diagnostic on L40 (gpu43): all finite, normal activation scale (~13k early layers). On gpu22 (A100): ~0.6 then NaN from layer 1 -> gpu22 computes wrong values, even where finite.
- Earlier jobs on gpu22: mt_atk (Amendment 16 Metattack) graphs 0, 3, 5; ca_atk (cut_attack) 4 graphs; lc_atk (leftover_cut) all 30. No Qwen feature job, no D16–D20 attack ran there.
- Actions: gpu22 excluded from pending GPU jobs; float32 health test on gpu22 vs a control A100 (36682578 / 36682579); Qwen-32B rerun on a100|l40 without gpu22 (36682580 -> 36682581 -> 36682582).

---

## ✦ Result: gpu22 health test (2027-01-01)
- float32 Qwen-7B features on gpu22 match the saved gpu21 file (max |diff| 3.5e-4 at row scale ~171), identical to a control A100 (gpu39); fp32 and bf16 4096x4096 matmuls identical to the control. -> December float32 attacks on gpu22 (mt_atk 3 graphs, ca_atk 4, lc_atk 30) are not in doubt.
- The fault is specific to the Qwen-32B bf16 run there (both failed runs and both NaN diagnostics show gpu22's 3x A100-PCIE-40GB header). gpu22 stays excluded for LLM jobs. Qwen-32B rerun 36682580 running on gpu43 (L40).

---

## ✦ Result: Qwen-32B rerun (2027-01-01)
Features rerun on L40 (gpu43): 0 non-finite rows on Cora and Citeseer. Check: 240 tasks; report 36682582.
mlpQ32 − mlpQ7: Cora +0.63 [+0.07, +1.19]; Citeseer −0.37 [−1.82, +1.08].
voteQ32 − voteQ7: no condition significant on either dataset (Citeseer vatk −0.86, p=0.058).
Learner's prediction ("32B should be better", Citeseer) → WRONG on the mean; interval includes 0.
Takeaway: labeler size past 7B doesn't move the defence; the supervised mlpA moved the text MLP more. Qwen-7B stays the default.
Analysis: experiments/vgae-followup/qwen32_analysis.txt (Codex-checked, 3 wording fixes).

---

## ✦ Result: attack aimed at mlpA (aatk) (2027-01-01)
D20 fatk re-aimed at mlpA, poisoning, 12 graphs/dataset. voteAd(aatk) − voteAd(fatk): Cora −1.20 [−1.50, −0.90], Citeseer −0.51 → HOLDS.
Labeler gain voteAd(aatk) − voteQ7d(fatk): Cora +0.51, Citeseer +0.53, both intervals include 0 → UNCLEAR. The earlier +1.72 / +0.83 was partly from not attacking mlpA.
Analysis: experiments/vgae-followup/aatk_analysis.txt (Codex: no errors).

---

## ✦ Result: combined method + ablations (step H) (2027-01-01)
full = temperature(gate(voteAd)). vs voteQ7d: Cora clean +1.02*, hom-OOD +4.29*; Citeseer PRBCD10 +0.97*; never significantly worse.
Gate: Cora hom-OOD +4.37*, but poison worst −0.86* and PRBCD10 −1.47* (gate costs under attack); Citeseer inert (fires on 10%).
Vote helps under attack, edge-drop under OOD and attack, temperature cuts ECE (Citeseer −16 pts), mlpA adds little.
mask0.5 exposes mlpA (55.98 / 50.77 vs mlpQ7 73.26 / 67.63).
Analysis: experiments/vgae-followup/combo_analysis.txt (Codex: no errors).

---

## ✦ Result: randomized-smoothing certificates (step E) (2027-01-01)
Edge-deletion smoothing, 12 graphs/dataset. Max radius is capped by the bound: KEEP 0.5 → 0, 0.2 → 3, 0.1 → 6 (insertions and deletions each).
vote > plain at every certifiable radius (KEEP 0.1, r≥4: Cora +5.52, Citeseer +8.94). vote > mlpQ7 only at 1–2 flips (Citeseer up to r≥2 at KEEP 0.1; Cora r≥1 only).
Certificates are tiny against empirical budgets (hundreds of edges); supports stability, not certified robustness at realistic budgets.
Codex "sum not max" objection rejected again with a written derivation; one wording fix.
Analysis: experiments/vgae-followup/cert_analysis.txt

---

## ✦ Decision: next tries to widen the advantage (2027-01-01)
Learner chose all four: attack-resistant gate, two-referee vote (mlpQ7 + mlpA), heavier drop at inference (smoothed vote), and wait for adversarial training to compare.
Prediction: best of these lifts Cora PRBCD 10% voteQ7d − mlpQ7 (now +0.71) above +2.
Plan: each new arm is also attacked with PRBCD aimed at it (adaptive), not only with step B's transferred perturbations.

---

## ✦ Design: widen_check (step I) (2027-01-01)
60 tasks: 30 std (attacked, evasion) + 30 homophily-OOD (clean).
New arms:
- rgate: the gate fires only if d > tau on at least a share qf of 32 keep-0.5 resamples; (tau, qf) chosen on validation.
- vote2: keep s if it agrees with either referee (mlpQ7 or mlpA); else a if it does; else s.
- smooth20 / smooth10: voteQ7d with inference drop at keep 0.2 / 0.1, T=60.
- vote2_s20 / vote2_s10: vote2 on the smoothed members.
Attacks: step B's 3, plus adaptive rgate_eot, smooth20_eot and smooth10_eot. The surrogates use voteQ7d's selection rule (Codex MEDIUM fix); a gradient check runs before each attack.
Readings: W − mlpQ7, W − voteQ7d(W), clean cost, rgate vs gateQ7d on homophily OOD-worst; prediction on Cora 10% best arm (post hoc, noted).
Codex review: no blocking issues; MEDIUM (surrogate mean vs vote rule) fixed; LOW (masks shared across members) documented.
Smoke 36693168 (tasks 0, 30; 3+2 PRBCD epochs) passed. Array 36693308 (60 tasks), report 36693309.

---
