# Protocol: VGAE neighbor weighting, follow-up (stronger attacks, RUNG-VG, noise-aware VGAE, Pubmed)

Written 2026-11-24, before any run. Revised after the Codex design review and fix-check (`../reviews/codex_vgae_followup_fix_check_2026-11-24.md`)
(`../reviews/codex_vgae_followup_design_review_2026-11-24.md`, NO-GO), still before any run. Code:
`STEM-GNN/scripts/vgae_weighting/followup.py`, analysis `analyze_followup.py`. It builds on `../vgae-weighting/`
(same τ = 0.3, ε = 0.2, VGAE, recipes and seeds).

**Why:** the first experiment found a +3.09-point adaptive gain for S-VG over S0 on Cora (H103). It left four
open questions, which the user asked to test:
1. Is the gain partly attack weakness?
2. Do VGAE weights help inside the strongest baseline, RUNG-lite?
3. Does a VGAE trained to resist noise fix the null random-injection result?
4. Does it replicate on a second dataset?

**Constraint, as applied here.** The *added* edge weights (VGAE, masked VGAE, pruned VGAE, Jaccard) use graph
structure only and never read text. Two qualifications:
- **RUNG-lite's own propagation coefficients depend on model predictions, which read the node text features.**
  So RUNG-lite and RUNG-VG are *not* structure-only defenses. RUNG-VG is run because the user asked for "VGAE
  weights inside RUNG-lite"; it is reported with this qualification.
- The STEM and SAGE arms have no prediction-dependent edge coefficients.

The attacker choosing edits through the model's loss is the threat model, not part of the defense.

## New arms and scorers

| Arm | What |
|---|---|
| RUNG-VG | RUNG-lite (λ 0.3, δ 0.3, γ 1.2, as before) with VGAE neighbor weights as its input edge weights. Each target's weights are rescaled to keep their total, so uniform scores give back RUNG-lite (up to numerical tolerance). It uses the same VGAE, the same τ/ε and the same fit seed as RUNG-lite (base + 702). The two fits start from the same initialization; their training paths can still differ. |
| S-VGm | STEM with a masked-edge VGAE (MaskGAE-style). Each epoch, the encoder sees a random 50% of undirected edges and reconstructs the hidden 50% against negative samples. Inference encodes the full graph. |
| S-VGp | STEM with a self-pruned VGAE. Score every edge with the standard VGAE, drop the lowest 30% of undirected edges, fit a fresh VGAE on the pruned graph, and fix its posterior means. An edge's score is the cosine of those fixed means. |

The 50% mask and 30% prune are fixed in advance, with no tuning.

The Jaccard score is computed from sparse two-hop counts, converted to float32 before the original degree scatter
and division. For the intended simple unweighted graphs, the selfcheck requires bit-for-bit equality with the
original on the tested Cora graphs. Pubmed peak memory and runtime are measured in the feasibility gate.

## Part A: adaptive evasion with a stronger, weight-aware attack suite

**Cells.**
- **Cora:** the 15 original cells (splits 0–2 × seeds 0–4). They reuse the original checkpoints: the same
  trained models (the eight shared arms), the surrogate and the 52 attacked graphs.
  - Each checkpoint's tag, Cora data hash and code hash are verified against the current files.
  - Every original metric must reproduce exactly on the original graphs.
- **Pubmed:** 9 cells (splits 0–2 × seeds 0–2, from Pubmed's own splits), trained from scratch with the same
  recipe and seed formula.
  - Pubmed's splits have 60 training nodes, 500 validation nodes and about 19,157 test nodes.

**Attacked arms:** S0, S-VG, SAGE, SAGE-VG, RUNG-lite and RUNG-VG. Budgets are 10% and 20% of the undirected
edges.

**Graphs per cell (per budget), 89:**
1. **Standard suite (31).** The original five PRBCD variants on each attacked arm, plus SAGE-surrogate transfer.
   On Cora this is reused; only RUNG-VG's graphs are new.
2. **GCN transfer (1).** A strong PRBCD on the independently trained GCN, transferred.
3. **Strong suite, every attacked arm (48 = 6 × 8).** Seven strong PRBCD runs (400 epochs, 300 with resampling,
   200,000-edge block):
   - learning rate ×1 (two seeds), ×0.1, and ×10 (two seeds), all `ste`/prob-margin;
   - `soft`/prob-margin and `ste`/tanh-margin at ×1;
   - plus a distinct greedy RBCD attack (GRBCD; 125 steps, prob-margin).

   This sweep runs through the *true* differentiable VGAE path for the weighted arms, and identically for
   the unweighted ones.
4. **Weight-aware attacks, weighted arms only (9 = 3 × 3).** S-VG, SAGE-VG and RUNG-VG; strong settings,
   prob-margin.
   - **bpda_flat:** the forward pass uses the true weights; the backward pass uses the derivative of the uniform
     weights w/Σw.
   - **detach:** no gradient flows through the scorer.
   - **twin:** the same trained model with uniform weights (τ → ∞, a deep copy) is attacked, and the graph is
     transferred.

   bpda_flat and detach both suppress the scorer gradient, so they test obstruction from the scorer, not a
   larger true gradient. The learning-rate sweep covers that.

Every graph is validated (edit count within budget, symmetric, no self-loops or duplicates) as soon as it is
produced, then saved atomically in its own file with its job key, configuration and the checkpoint's identity.
- **On resume,** each file must match all three and is validated again. Unexpected files, or graph files without a
  checkpoint, stop the run.
- The original Cora graphs are imported the same way, after the checkpoint identity is saved.

**Endpoint: worst-node accuracy over the expanded union.** This is all 89 graphs of a budget level and below,
plus the clean graph. Every arm is scored on it, including the unattacked S-SJ, GCN and MLP-M.

**Effort is not matched exactly.** Weighted arms get three extra targeted attacks. The comparison is fair *on the
shared union*, since every arm is scored on the same graphs, but it does not establish equal attack strength.

**Sensitivity diagnostic (descriptive).** The paired change in S-VG's own-attack worst-node@20% when the
weight-aware graphs are added to standard plus strong, including individual cells. A drop of at least 3 points
flags sensitivity to the added attacks; it does not identify the cause. No drop does not rule out gradient
masking.

## Part R: random edge injection (poisoning, as before)

- 5 levels × 10 graphs per dataset, using the original seed formulas.
- **Cora** uses 0/500/1000/2000/5000 added edges.
- **Pubmed** uses the same fractions of its undirected edge count: 0, 9.5%, 18.9%, 37.9% and 94.7%.
- Arms: S0, S-VG, S-VGm, S-VGp, S-SJ, SAGE, SAGE-VG, GCN, RUNG-lite, RUNG-VG and MLP-M.
- Edge AUC (original versus injected) for S-VG, S-VGm, S-VGp and S-SJ.
- **Reproduction:** on Cora, the eight arms shared with the original experiment must reproduce its accuracy and
  macro-F1 exactly in all 50 cells.

## Hypotheses (one Holm family; two-sided paired t; 95% CI; points)

**What the statistics mean.** The cell-level paired summaries, t intervals and Holm-adjusted p-values are
operational decision rules, conditional on these fixed graphs and splits. Cells are dependent:
- seeds share a graph and test population;
- only three splits are reused.

They are not independent dataset replications and support no population-level claim. All paired cell
differences and split-level means are reported.

- **Support:** mean ≥ +2 and Holm p < .05 against zero.
- **Evidence against:** upper CI < +1.

| ID | Comparison | Endpoint | n |
|---|---|---|---|
| H110 | S-VG − S0 | Cora A worst-node@20%, expanded union | 15 |
| H111 | RUNG-VG − RUNG-lite | Cora A worst-node@20%, expanded union | 15 |
| H112 | S-VGm − S0 | Cora R accuracy, 5000 added edges | 10 |
| H113 | S-VGp − S0 | Cora R accuracy, 5000 added edges | 10 |
| H114 | S-VG − S0 | Pubmed A worst-node@20%, expanded union | 9 |
| H115 | RUNG-VG − RUNG-lite | Pubmed A worst-node@20%, expanded union | 9 |
| H116 | S-VGm − S-VG | Cora R accuracy, 5000 added edges | 10 |
| H117 | S-VGp − S-VG | Cora R accuracy, 5000 added edges | 10 |

**Guardrails (not in the family).** The clean comparison of the same pair must have mean ≥ −1 and lower CI > −2:
- Part A clean accuracy for H110, H111, H114 and H115;
- Part R at 0 added edges for H112 and H113.

**Claims.**
- **C1:** S-VG retains a gain on Cora's declared expanded attack union (H110 plus its guardrail). This is
  evidence against the attacks in that suite, not evidence that gradient masking or stronger attacks are absent.
- **C2:** the same on Pubmed (H114 plus its guardrail).
- **C3:** VGAE weights add robustness inside RUNG-lite: H111 (Cora) and H115 (Pubmed), each with its guardrail,
  subject to the RUNG text qualification above.
- **C4:** a noise-aware variant improves accuracy over S0 under 5000 injected edges (H112 or H113, plus its
  guardrail) *and* over the original S-VG (H116 or H117 for the same variant).

**What would count as a new frontier.** C1 and C2 together are a *replication signal on two fixed graphs*, not
enough by themselves to establish a new frontier. A frontier would also need:
- independent datasets or graph instances;
- stronger, independently validated attacks;
- comparisons with competitive, tuned baselines.

The report will say which of these are still missing.

**Descriptive:**
- Pubmed Part R, including S-VG, S-VGm and S-VGp versus S0 at every level.
- Edge AUCs.
- Own-attack worst-node per arm for the standard, +strong and +weight-aware sets, and per-attack accuracy.
- Old-union versus expanded-union S-VG − S0.
- GCN and SAGE transfer.
- RUNG-VG versus MLP-M.
- Per-split effects.

## Feasibility gate (before the full grid)

**Before submitting the full grid:**
1. **Selfcheck.** Correctness tests on the real graphs with short attack settings. This is an integration check,
   not a tiny synthetic unit test:
   - hand-computed derivatives for bpda_flat and detach, including a zero edge weight, and restoration of the
     weight function by identity;
   - sparse Jaccard bit-identical to the dense version;
   - exact reproduction of every original metric from one old checkpoint, and the provenance checks;
   - twin isolation, and restoration of the attack mode and eval state;
   - every attack type returning a valid graph (short settings);
   - pickling in a fresh process.
2. **Smoke cells:**
   - one Cora Part A cell (split 0, seed 0), interrupted once during attacks and resumed;
   - one Cora Part R cell (level 5000, graph 0), checked for exact reproduction of the original JSON;
   - one Pubmed Part A cell and one Pubmed Part R cell (level 94.7%), measuring peak memory, time per attack
     type and arm, scoring time, and per-graph file size.

**Pubmed amendment rule.** If a Pubmed Part A cell can't finish within three chained 12-hour jobs, one
dataset-wide amendment will reduce the Pubmed strong suite. In order:
1. drop learning-rate ×1 seed b and ×10 seed b;
2. then cut strong epochs to 200/150.

It will be decided from timing logs only, before any accuracy is scored (scoring happens only when a cell
finishes all attacks). It will be recorded here and reported as an amended suite. The weight-aware attacks,
GRBCD and the standard suite are kept.

## Declared risks

- **The attacks are stronger checks, not a certificate.** A stronger attack may exist; no loss trajectories are
  recorded, only the final graphs and their accuracies.
- **Cora Part A reuses trained models**, so its new-attack results are conditional on those 15 fits.
- **RUNG-lite is a simplified reimplementation, and the baselines are untuned.** RUNG's coefficients read text
  (see the constraint section).
- **Pubmed has a large test set (about 19k nodes) and a 60-label training set.** Attack budgets are
  graph-global.
- **No novelty claim.** Masked-edge GAEs (MaskGAE), structural pruning and similarity reweighting are known.

## Amendment 1 (2026-11-25, after the Cora/Pubmed smoke cells, before any accuracy was inspected): Wiki-CS, descriptive only

The user asked to extend the setup to more datasets.
- **Wiki-CS is a node-classification graph, so the setup applies unchanged.** It uses the same arms, attack
  suite, levels (Cora's fractions), seeds and endpoints, with 9 Part A cells (splits 0–2 × seeds 0–2) and 50
  Part R cells.
- **It is reported as descriptive only.** It is added after the Holm family was fixed, so it is never added to
  the family, the claims or the frontier criterion.

**Data.** `STEM-GNN/scripts/vgae_weighting/prep_wikics.py` builds the dataset:
- the PyG WikiCS graph, with its 20 train/val splits and the shared test set;
- node text from the repo's OFA recipe. Metadata and PyG label sequences are compared after mapping label
  names to integer IDs. This detects label-sequence mismatches but not permutations within a class; the
  upstream dataset documents a shared metadata and vectorized-data ordering;
- 384-d `all-MiniLM-L6-v2` embeddings, computed with `transformers` using sentence-transformers' recipe (masked mean pooling, L2 normalization, 256 tokens), because `sentence-transformers` is not installed and installing it could change the torch version the queued Pubmed jobs check. The repo doesn't record the encoder of Cora's and Pubmed's features, so
  comparability is assumed, not verified.

**Code.** `followup_extra.py` runs `followup.py` unchanged. The queued Cora and Pubmed cells check
`followup.py`'s hash, so it isn't edited. The wrapper's own source is folded into the Wiki-CS code hash.

**Wiki-CS feasibility gate.** Before launching the full grid:
1. Record the loaded graph's undirected edge count, the two integer attack budgets and the five injection
   counts, and verify each attack budget is strictly below its candidate block size.
2. Run one Part A cell and one Part R cell at the largest injection level, recording peak memory, wall time,
   per-attack timing and graph-file size.

Don't launch the remaining Wiki-CS cells unless these fit the allocated resources. Any change to the attack
suite, or a resource-driven stopping rule, will be recorded as an amendment before Wiki-CS accuracy is
inspected, and results from an altered suite will be labeled accordingly.

**Not yet decided:** Arxiv's cost, and the link (WN18RR, FB15K237) and graph (HIV, PCBA) tasks. The setup
isn't defined for them; that decision is pending.

## Amendment 2 (2026-11-26, before any Cora Part A or Part R accuracy was inspected): Q1 diagnostic classification

The user adopted the Codex-drafted Q1 criteria (`design_options_codex_draft.md`, option B). They are
*diagnostic classifications* added next to H110. They replace no hypothesis and prove no mechanism. They apply
to Cora at the 20% budget; Pubmed and Wiki-CS get the same diagnostics, reported separately.

**Definitions (per cell, then mean over the 15 Cora cells):**
- **Base set B** for an arm: its own standard suite plus its own strong true-gradient PRBCD graphs (`s_lr*`,
  `s_soft`, `s_tanh`), at budgets ≤ 20%, plus the clean graph.
- **Families F:**
  - greedy: the arm's own GRBCD graphs;
  - gcn: the GCN-transfer graphs;
  - bpda_flat, detach, twin: the arm's own graphs of that name, S-VG only.
- **Incremental drop for F:** worst-node(B ∪ F) − worst-node(B), in points.
- **Gap shrinkage:** old-union S-VG − S0 worst-node@20% (the original suite; reproduces H103) versus the H110
  estimate on the expanded union.

**Classification for S-VG versus S0:**
- **Consistent with attack weakness:** (H110 mean < +1, or H110 upper CI < +1) *and* at least one family F
  gives S-VG a mean incremental drop of ≤ −3 points.
- **Consistent with suite-specific robustness:** H110 meets its support rule and clean guardrail; S-VG − S0
  worst-node@20% is positive in all three split means; and no family gives S-VG a mean incremental drop of ≤ −3
  points.
- **Otherwise inconclusive.**

**Also reported:**
- each family's drop for S-VG and S0, where defined;
- the number of test nodes each family newly breaks;
- the learning-rate sweep (×0.1 / ×1 / ×10) separately.

A learning-rate gain suggests optimization sensitivity; transfer or altered-backward attacks beating the
true-gradient ones can suggest obstruction. Neither proves it, and no drop does not rule it out. Convergence
can't be assessed, because loss trajectories were not saved.

**Interim Cora report.** Pubmed's cells (H114, H115) are still running, so the Cora hypotheses are reported with
a conservative Bonferroni bound, 8 × p, which is at least the Holm-adjusted p. "Support" is declared early only
if the bound is < .05; otherwise the verdict waits for the full Holm family.

## Amendment 3 (2026-11-26, learner decision; before any H110-H117 estimate was computed): failed Part R reproduction check

Only the mismatches themselves had been seen: values that differ from the original run, in 7 cells. No estimate, p-value or verdict for H110-H117 had been computed or inspected.

- **What happened.** The exact-reproduction check passes for Part A (15 cells × 8 arms). For Part R, 7 of 50 Cora cells differ from the original run in the STEM-based arms, and sometimes in SAGE-VG, by up to 3.48 points (S0 accuracy, 0 edges, graph 9; first reported as 2.3 before the full mismatch list was printed):
  - 0 edges: graphs 7, 8, 9;
  - 2000 edges: graphs 2, 5, 6, 7.
- **Probe (job 34203625).** Two affected cells were rerun twice each on three nodes. Those reruns were bit-identical to each other and to the follow-up grid, supporting repeatability for the tested cells. The cause of their disagreement with the original results remains unidentified (same code tag and CPU type).
- **Decision.**
  - Part A must still reproduce exactly.
  - Part R mismatches are reported cell by cell (new value, original value, difference), and the analysis continues using the new values.
  - H110-H117 are unaffected in definition.
- **Correction to the original experiment.** The original H100-H104 family is reported twice, as originally reported and as recomputed with the reproducible new runs:
  - Shared arms take the new values.
  - S-VGr was not re-run, so its original values are used in both versions (H102).
  - All mismatches are at 0 or 2000 edges. So only H100 and the Part R clean guardrail can change in value. Holm adjustment is recomputed across the family.
  - H103 (Part A) reproduces exactly.
  - Both versions also report the original Part A clean guardrail.

## Amendment 4 (2026-12-04, learner request; before any SAGE-SJ or RUNG-SJ model was trained): Jaccard arms for SAGE and RUNG-lite

**Why.** The research question was broadened to "Do edge weights learned from graph structure make GNNs more robust, beyond simpler structural weights?" Only STEM-lite had a Jaccard arm (S-SJ), and S-SJ was never attacked itself, so it gives no fair adaptive comparison. This amendment adds the simpler-weight comparison for SAGE and RUNG-lite.

**New arms** (`STEM-GNN/scripts/vgae_weighting/jaccard_arms.py`; followup.py and followup_extra.py are unchanged):
- **SAGE-SJ:** SAGE-VG's model and neighbor-weight formula (same tau 0.3, eps 0.2, seed base + 700), with the VGAE cosine replaced by the structural Jaccard of the edge's endpoints.
- **RUNG-SJ:** RUNG-VG's model with the same replacement (seed base + 702).
- **Jaccard computation.** It is computed sparsely, with an exact hand-written gradient in the edge weights, so attacks can go through it on every dataset. It is checked against the dense scorer (forward and gradient) and a finite difference. It uses structure and attack edge weights only, never node text.

**Part A** (all cells: Cora 15, Pubmed 9, Wiki-CS 9):
- **Own attacks.** Each new arm gets the same suite as SAGE-VG and RUNG-VG, at 10% and 20% budgets and with the same seed offsets: 5 standard, 8 strong and 3 weight-aware attacks (bpda_flat, detach, twin).
- **Validation.** Graphs are validated and saved atomically, as in the main protocol.
- **Reproduction checks.**
  - The stored arms must reproduce their stored clean, worst-node@10%/20% and own_all@20% values exactly on the stored graphs, or the cell stops.
  - SAGE and RUNG-lite are retrained with their seeds, and parameter equality with the stored models is recorded.
- **Endpoint: worst-node accuracy over the full union.** The full union is the stored expanded union plus the new graphs: 2 arms × 16 attacks = 32 per budget, so the 20% endpoint, which counts both budgets as before, adds 64. The clean graph is included. Every arm, old and new, is rescored on it. Adding graphs can only lower an arm's worst-node score; this also applies to SAGE-VG and RUNG-VG.

**Part R** (all datasets, 5 levels × 10 graphs):
- The new arms are trained on the same noisy graph and seeds as SAGE-VG and RUNG-VG.
- SAGE, SAGE-VG, RUNG-lite and RUNG-VG are retrained in the same job. Exact agreement with the stored rows (accuracy, validation, macro-F1) is recorded, and any mismatch is reported cell by cell as in Amendment 3. Comparisons use the values from the same job.
- Part R is descriptive.

**Hypotheses (new Holm family; same rules as H110-H117: two-sided paired t, 95% CI, points; support = mean ≥ +2 and Holm p < .05; evidence against = upper CI < +1).**

| ID | Comparison | Endpoint | n |
|---|---|---|---|
| H120 | SAGE-VG − SAGE-SJ | Cora A worst-node@20%, full union | 15 |
| H121 | SAGE-VG − SAGE-SJ | Pubmed A worst-node@20%, full union | 9 |
| H122 | RUNG-VG − RUNG-SJ | Cora A worst-node@20%, full union | 15 |
| H123 | RUNG-VG − RUNG-SJ | Pubmed A worst-node@20%, full union | 9 |

**Guardrails.** For each pair, Part A clean accuracy must have mean ≥ −1 and lower CI > −2.

**Claim C5.** VGAE weights beat the simpler structural weight inside a model: SAGE, if H120 and H121 are both supported with their guardrails; RUNG-lite, if H122 and H123 are. This is subject to the RUNG text qualification above and to the RUNG-lite training collapse seen on Wiki-CS.

**Descriptive:**
- Wiki-CS (as in Amendment 1);
- SAGE-SJ − SAGE and RUNG-SJ − RUNG-lite;
- the same comparisons on the stored expanded union;
- SAGE-VG and SAGE − their H110-era values (how much the new graphs lower them);
- own-attack worst-node per family;
- Part R at every level.

**Effort.** Attack effort is matched between each VG/SJ pair (same suite, same offsets), but the Jaccard is parameter-free, so "detach" and "bpda_flat" act on a different gradient path than for the VGAE. These comparisons are therefore treated as stated, not as equal attack strength.

## Amendment 5 (2026-12-04, learner decisions; before any Citeseer data, any paper-protocol result, or any H120-H123 output was seen): Citeseer, and the STEM-GNN paper's evaluation protocols

**Decisions.** The learner asked for:
1. more datasets: Citeseer, pre-registered;
2. the research questions of the STEM-GNN paper (arXiv 2602.09258, Sec. 5), on the paper's node datasets plus Citeseer;
3. confirmatory tests on the structural endpoints only.

When this was written, the Amendment 4 jobs were running, but no output file had been read.

### Part I: Citeseer in the attack study (`followup_cs.py`)
- **Data** (`prep_tags.py`).
  - Citeseer-TAG: 3,186 nodes, 6 classes, title + abstract, from Graph-COM/Text-Attributed-Graphs at a pinned revision. The pickles were read with a restricted loader.
  - Text is re-encoded with all-MiniLM-L6-v2, as for Wiki-CS.
  - Split 0 is the public split (120/500/2,566). Splits 1-9 are Cora-style random splits (20 training nodes per class, 500 validation, the rest test) from a fixed generator.
- **Cells.** Part A uses Cora's layout: splits 0-2 × seeds 0-4, so n = 15. Part R has 50 cells. Arms, recipes, attack suite and Jaccard arms are identical to Cora/Pubmed (main protocol and Amendment 4).
- **Endpoint.** Worst-node@20% over the full union (the follow-up's graphs plus the SAGE-SJ/RUNG-SJ graphs) for every Citeseer test.
- **Family.** The tests below join the Amendment 4 family, which is now **H120-H128** with one Holm adjustment. Rules and clean guardrails are the same.

| ID | Comparison | Endpoint | n |
|---|---|---|---|
| H124 | S-VG − S0 | Citeseer A worst-node@20%, full union | 15 |
| H125 | RUNG-VG − RUNG-lite | Citeseer A worst-node@20%, full union | 15 |
| H126 | SAGE-VG − SAGE | Citeseer A worst-node@20%, full union | 15 |
| H127 | SAGE-VG − SAGE-SJ | Citeseer A worst-node@20%, full union | 15 |
| H128 | RUNG-VG − RUNG-SJ | Citeseer A worst-node@20%, full union | 15 |

H126 is the first confirmatory test of the exploratory SAGE-VG gain seen on Cora and Pubmed.

### Part II: the paper's protocols (`paper_rqs.py`)
- **Datasets.** Cora, PubMed, WikiCS and Arxiv (the paper's node datasets) plus Citeseer.
  - Arxiv is ogbn-arxiv with the official split and title + abstract encoded like Wiki-CS.
  - The paper's full STEM-GNN is replaced by our STEM-lite (S0), as in the rest of this study. These are evaluations that use the paper's protocols. They are not a reproduction of the paper's model or numbers.
- **Seeds.** 10 per dataset and protocol; 20 on WikiCS, as in the paper. The standard protocol uses split = seed mod (number of splits): Arxiv has one split, so its seeds vary only initialisation and training.
- **Arms.** All 11: S0, S-VG, S-SJ, SAGE, SAGE-VG, SAGE-SJ, GCN, RUNG-lite, RUNG-VG, RUNG-SJ, MLP-M. Recipes and seed offsets are those of `train_ext` / `fit_new`.
- **Protocols.** All under frozen deployment. Buckets and ID splits use the repo's own functions, executed unchanged.
  - **std:** clean test accuracy; inference-time undirected edge deletion on test nodes at p = .4/.5/.6 (nested draws, seeded by split as in the repo script); Bernoulli feature masking on test nodes at α = .4/.5/.6.
  - **degree:** 15% low/high degree buckets, class-stratified ID split (50/25/25); OOD-worst = min(OOD-low, OOD-high).
  - **homophily:** the same with buckets by mean one-hop feature cosine. Features define the buckets only; edge weights never see them.
  - **tri:** feature-alignment buckets (bottom 10/20/30% = OOD3/2/1; ID = 30-80%).
    - Fit = ID test accuracy.
    - OOD-worst = min over OOD1-3.
    - Perturb-mean = ID test accuracy under masking at .2/.4/.6/.8.
    - Avg = mean of the three.
- **Primary family P (separate Holm adjustment; 60 tests).** Each test is a paired two-sided t over seeds on one dataset, with the same support and evidence-against rules as H110-H128.
  - Endpoints:
    - **E1:** std test accuracy under 50% edge deletion;
    - **E2:** degree-shift OOD-worst.
  - Comparisons:
    - VG − unweighted: S-VG − S0, SAGE-VG − SAGE, RUNG-VG − RUNG-lite;
    - VG − Jaccard: S-VG − S-SJ, SAGE-VG − SAGE-SJ, RUNG-VG − RUNG-SJ.
  - Size: 6 comparisons × 2 endpoints × 5 datasets.
  - **Guardrail:** std clean accuracy of the same pair and dataset, mean ≥ −1 and lower CI > −2.
- **Descriptive:**
  - edge deletion at .4/.6;
  - feature masking (a control: structure-only weights cannot react to features);
  - homophily shift;
  - every tri-objective quantity;
  - ID accuracies, GCN and MLP-M;
  - per-dataset tables in the paper's layout.
- **Caveats.**
  - Seeds share splits (always on Arxiv and Citeseer's std protocol), so the t-tests are conditional on these splits, as before.
  - The RUNG-lite training collapse seen on Wiki-CS may recur.
  - The thresholds (+2 support, +1 against) are kept from the attack study for consistency. Random deletion and shift effects may be smaller, so means and intervals are reported for every test.

**Amendment 5 threshold confirmation (2026-12-05, learner decision).** Family P keeps support = mean ≥ +2 points and Holm p < .05, and evidence against = upper CI < +1. The reason is consistency with H110-H128. This was decided before any paper-protocol result file was opened. Only the selfcheck's single smoke-test seed (Cora, seed 0) had been printed, and it is not part of the analysis.

## Amendment 6 (2026-12-09, learner decision; before any H120-H128 output or any quantity below was computed): how much weak evaluation inflates the comparisons

**Why.** The candidate methodological contribution is: "claims that learned edge weighting improves robustness need attacks that are strong and aimed at the weights, and simple baselines that are attacked too." This amendment tests it on stored Part A results only, with no new training or attacks. The Amendment 4 / Part I result files (`*_sj.json`) were listed and their field names read to design this. No accuracy value from them, and no H120-H128 estimate, had been computed or printed. The learner chose to pre-register before computing.

**Data.** Part A worst-node@20% from the `*_sj.json` files. Confirmatory datasets: Cora (n = 15), Pubmed (n = 9) and Citeseer (n = 15). Wiki-CS is descriptive only (Amendment 1), whenever its cells finish.

**Attack sets (all nested, all include the clean graph, both budgets as in the main protocol).**
- **U_std:** the standard suite only (`std_worst_node@0.2` in `rows_parent_union`): the five PRBCD variants on each attacked arm plus SAGE-surrogate transfer. This is the closest stored analogue of the original, weaker evaluation, and it exists on every dataset.
- **U_exp:** the expanded union (`worst_node@0.2` in `rows_parent_union`): U_std plus the strong suite, GCN transfer and the weight-aware attacks on the VG arms.
- **U_full:** the full union (`worst_node@0.2` in `rows_full_union`): U_exp plus every attack aimed at SAGE-SJ and RUNG-SJ.

**Family M (one Holm adjustment, 15 tests; separate from H120-H128 and P; two-sided paired t over cells; 95% CI; points).** Thresholds follow the learner's decision to keep the same rules everywhere: **support** = mean ≥ +2 and Holm p < .05; **evidence against** = upper CI < +1; otherwise inconclusive.

| ID | Quantity (per cell) | Pairs | Datasets | Tests |
|---|---|---|---|---|
| M1 | **Gain shrinkage under the fuller evaluation:** (VG − base) on U_std minus (VG − base) on U_full | S-VG − S0, SAGE-VG − SAGE, RUNG-VG − RUNG-lite | Cora, Pubmed, Citeseer | 9 |
| M2 | **Unattacked-baseline bias:** (VG − SJ) on U_full minus (VG − SJ) on U_exp, i.e. how much the VG-vs-Jaccard gap changes once the Jaccard arm is attacked itself | SAGE-VG − SAGE-SJ, RUNG-VG − RUNG-SJ | Cora, Pubmed, Citeseer | 6 |

Positive M1 means the learned-weight gain is larger under the weaker evaluation. Positive M2 means the Jaccard baseline looked stronger, relative to the VG arm, while it was not attacked.

**Why M2 is a gap and not the Jaccard arm's own drop.** Adding graphs can only lower an arm's worst-node score, so "SJ loses accuracy when attacked" is guaranteed to be ≥ 0 and is reported descriptively only. The VG arm is rescored on the same new graphs, so the change in the gap can have either sign.

**Claims.**
- **C-M1 (the fuller evaluation protocol shrinks the learned-weight gain; this does not isolate attack strength per graph):** at least one M1 test supported, and no M1 test with a mean below −2.
- **C-M2 (an unattacked simple baseline distorts the comparison):** at least one M2 test supported.
- The methodological contribution is stated as supported only for the pairs and datasets whose tests are supported; otherwise it is reported as a hypothesis with its estimates.

**Descriptive (no tests):**
- every M1/M2 quantity on Wiki-CS;
- the three-step path U_std → U_exp → U_full for each arm's worst-node and each pair's gap;
- for Cora only, the original attack set (`old_worst_node@0.2`) as a fourth, weakest step;
- the weight-aware share of the drop: `own_all@0.2 − own_strong@0.2` for S-VG, SAGE-VG, RUNG-VG, SAGE-SJ and RUNG-SJ;
- each SJ arm's own drop (U_exp − U_full);
- whether any H120-H128 verdict would differ if scored on U_exp instead of U_full (shown, never used as a verdict).

**Known instance, stated in advance.** S-SJ (STEM-lite with Jaccard weights) was never attacked itself in any part of this study. Every S-VG − S-SJ attack-study comparison, including the descriptive Wiki-CS "S-SJ beats S-VG by 2.31" from H110-H117, is therefore of the U_exp kind that M2 examines, and is reported with that caveat. No S-SJ attacks are added by this amendment.

**Caveats.**
- U_std → U_full adds both more attacks and different attack types; M1 measures the combined effect of the evaluation an author might have stopped at, not attack strength per graph.
- Attack effort is not matched between arms (main protocol, Amendment 4); M1 and M2 are statements about these evaluation protocols, not about equal attack budgets.
- Attack convergence was not recorded, so U_full is not a guaranteed worst case; stronger attacks could shrink gains further.
- Prior work (e.g. Mujkanovic et al., NeurIPS 2022) already shows that adaptive attacks break many GNN defenses; any contribution here is the measurement for learned structural edge weighting and its simple baselines, and is positioned after a prior-art check.

**Analysis code.** One script computes H120-H128 (Amendments 4-5, as registered) and family M, and is Codex-reviewed before it runs on the cluster.

## Amendment 7 (2026-12-09, learner decision; before any quantity below was computed): why do learned weights help SAGE under attack?

**Why.** H120, H121 and H127 found SAGE-VG beats SAGE-SJ by about +3 points of worst-node accuracy under adaptive attack, while family P found no such gain under random deletion or degree shift. Before building a method on this, the learner asked for a mechanism diagnostic. It uses stored checkpoints and attack graphs only: no training and no new attacks.

**Two candidate mechanisms, stated in advance.**
- **Detection:** the VGAE ranks attacker-inserted edges below real edges better than Jaccard does.
- **Scale:** both scorers rank attacker edges about equally well, but VGAE cosine scores (range −1 to 1) spread much more than Jaccard scores (mostly 0 to 0.3). Under the same softmax temperature (τ = 0.3, ε = 0.2), VGAE weights are sharper, so less weight lands on attacker edges even without better ranking.

**Data.** Confirmatory cells: Cora 15, Pubmed 9, Citeseer 15 (Part A). Graphs per cell: the 20%-budget attack graphs aimed at SAGE-VG (its 16 own attacks: 5 standard, 8 strong, 3 weight-aware; from the follow-up checkpoint) and at SAGE-SJ (its 16; from the Amendment 4 checkpoint), so 32 graphs. Each graph file is checked against its checkpoint (key, checkpoint id, edit validation) as in the producing scripts. Both scorers are evaluated on every graph, exactly as the models see it:
- VGAE: the stored SAGE-VG scorer, `scores(g)` (it re-encodes the attacked graph);
- Jaccard: unweighted structural Jaccard of the attacked graph (`sparse_jaccard`, bit-equal to the SAGE-SJ scorer for unweighted graphs).

Inserted edges = directed edges in the attacked graph but not the clean graph; retained = in both.

**Family D (one Holm adjustment, 6 tests; two-sided paired t over cells).** A cell's value is its mean over those of its 32 graphs where the quantity is defined: D1 needs at least one inserted edge; D2 needs at least one inserted edge reaching a test node. The number of graphs excluded per dataset is reported. A confirmatory cell with no defined graph stops the analysis.

| ID | Quantity per graph | Units | Support | Against |
|---|---|---|---|---|
| D1 | AUC of the scores, retained (positive) vs inserted (negative) edges; VGAE minus Jaccard | AUC points (×100) | mean ≥ +5 and Holm p < .05 | upper CI < +2 |
| D2 | Neighbor-weight share on inserted edges, averaged over test nodes receiving at least one inserted edge (SAGE aggregation targets, `tgt = 1`); Jaccard weights minus VGAE weights | percentage points | mean ≥ +2 and Holm p < .05 | upper CI < +1 |

D1 and D2 each run on Cora, Pubmed and Citeseer. Positive values favour the VGAE (better ranking; less weight on attacker edges).

**Reading, fixed in advance (per dataset, then summarized across datasets).**
- D1 supported and D2 supported: **detection** mechanism.
- D1 against and D2 supported: **scale** mechanism.
- D1 inconclusive and D2 supported: weights explain the gain, ranking unresolved.
- D2 against: less weight on attacker edges does not explain the SAGE gain; look elsewhere (for example, the architecture).
- Anything else: inconclusive.

**Descriptive (no tests):**
- each scorer's AUC and weight share separately, and the uniform-weight share (inserted edges' share of neighbors), per dataset;
- the same split by attack kind (standard, strong, weight-aware) and by attacked arm (SAGE-VG vs SAGE-SJ graphs);
- weight sharpness on the clean graph: mean effective number of neighbors, exp(entropy of a test node's weights) divided by its degree, for VGAE vs Jaccard weights; and the within-neighborhood standard deviation of score/τ;
- the share of attack edits that are deletions rather than insertions;
- any descriptive group with no defined graph in a cell is reported as unavailable, not dropped silently.

**Not covered.** Why SAGE and not STEM-lite or RUNG (for example SAGE's separate self path) needs new model arms and is not tested here. Wiki-CS has 1 of 9 Jaccard cells and is not reported. A scale finding would motivate a calibrated-Jaccard control (for example a rescaled temperature), which needs new training and a new amendment.

**Code.** `STEM-GNN/scripts/vgae_weighting/mechanism_diag.py`, Codex-reviewed before it runs on the cluster.

## Amendment 8: scorer screen — memorisation check and structural-feature VGAE (written 2026-12-09, after family D results, before any screen run)

**Why.** Family D read "detection" on all three datasets. Two open issues remain. (1) The VGAE is fitted transductively on the clean graph including test nodes' edges, and its per-node embeddings are free parameters, so it may partly *remember* clean neighbourhoods; in transductive evasion that alone can give robustness (Gosch et al., NeurIPS 2023, as reported in review; not yet read in full here). This would also inflate D1. (2) The user asked whether giving the VGAE structural node features increases the advantage. Text features stay excluded (user decision, 2026-12-09: structural features only).

**Design (descriptive screen, transfer-only).** Per Part A cell (Cora 15, Pubmed 9, Citeseer 15), five SAGE arms are fitted on the clean graph with the same recipe as SAGE-VG but fit seed base + 750 (attacked models used base + 700), so every arm is evaluated by **transfer only**. Scorers (all structure-only, τ = 0.3, ε = 0.2, VGAE recipe unchanged, VGAE fit seed base + 950 for all four VGAEs):

| Arm | Scorer |
|---|---|
| VG-re | plain StructVGAE (control) |
| VG-ind | plain StructVGAE fitted on the clean graph minus every edge touching a test node |
| VGs | learned embedding concatenated with structural features |
| VGs-only | structural features only (no per-node parameters) |
| SJ | structural Jaccard |

Structural features of the graph the scorer is given (recomputed on each attacked graph): log(1 + degree) and random-walk return probabilities diag((D⁻¹A)^k), k = 1..16. No text.

**Graph pool per cell.** Every stored 20%-budget attacked graph of the follow-up cell plus SAGE-SJ's own 16, validated by the existing loaders. Per arm: clean accuracy, worst-node accuracy over clean + pool, AUC (retained vs inserted edges) and inserted-edge weight share (test nodes receiving ≥ 1 inserted edge), per graph.

**Reading rules, fixed now (descriptive; paired t over cells; no Holm; no confirmatory claim).**
- Memorisation, per dataset, on worst-node(VG-ind) − worst-node(VG-re): mean ≤ −2 and upper CI < 0 → "removing test-node edges from VGAE fitting lowers robustness"; lower CI > −1 → "no sign that test-edge memory matters"; otherwise unresolved. VG-ind is an **incident-edge ablation**: test nodes keep their (negatively sampled, KL-regularised) embeddings, so it does not remove every route of test-node information. VGs-only (no per-node parameters) is the complementary check.
- Survival, per dataset, on worst-node(VG-ind) − worst-node(SJ): mean ≥ +2 and lower CI > 0 → "advantage over Jaccard survives without test-edge memory"; upper CI < +1 → "no material advantage over Jaccard (< +1)"; otherwise unresolved.
- Features, per arm (VGs, VGs-only), on worst-node(arm) − worst-node(VG-re): **GO** to a new adaptive amendment if the mean is ≥ 0 on at least 2 of 3 datasets and the clean-accuracy mean difference is ≥ −1 on all 3; otherwise NO-GO. This is a permissive screening gate on point estimates; it only prioritises an adaptive test.

**Known biases.** The pool was attacked against models with the VG-re recipe (SAGE-VG) and Jaccard (SAGE-SJ), so transfer is likely strongest against VG-re and SJ and weakest against VG-ind, VGs and VGs-only: the screen favours the new scorers. A GO therefore only licenses an adaptive test; it is not evidence of a gain. VG-ind's test nodes are isolated during VGAE fitting, so its test-node embeddings are trained only by negative samples and the KL term. Neighbours' embeddings still encode non-test structure.

All differences are in points (the shared `paired` helper multiplies by 100).

**Feasibility gate.** One Pubmed cell (split 0, seed 0) runs first; its wall time and peak RSS are recorded. The grid is submitted only if that cell fits within 6 h and 28 GB on 4 CPUs; otherwise the pool or features are reduced in a new, reviewed amendment.

**Code.** `STEM-GNN/scripts/vgae_weighting/scorer_screen.py` (wrapper; no hashed file is edited).

**Review log (before any screen run).**
- Codex review: NO-GO.
  - **Unit mismatch: rejected.** `capped/analyze.py:30` scales the differences to points, as in family D.
  - **Pubmed cost: accepted.** This motivates the feasibility gate above and a feature cache shared across the two feature arms.
  - **VG-ind wording and the "lost" label: accepted** and reworded.
  - **Permissive gate: accepted**, and labelled as such.
- Cluster selfcheck: the bit-exact determinism check failed.
  - The plain `train_vgae` shows the same ~1e-6 run-to-run noise with 4 threads, and both are bit-exact with 1 thread.
  - The check now uses a tolerance of 1e-4.

## Amendment 9: edge completion with a structure-only VGAE (family C)

Written 2026-12-11, before any completion run. The learner decided to test edge completion as the first VGAE use beyond reweighting. Self-path and embedding-input tests were deferred.

**Why.** Family P ruled out reweighting gains of +1 point or more under two conditions:
- inference-time 50% edge deletion;
- degree shift (worst OOD bucket).

Reweighting can only redistribute weight among a node's remaining edges. Completion adds likely missing edges instead.

**Design.** Datasets are Cora, Pubmed and Citeseer, with 10 seeds each. Family P's protocols, splits, buckets, seeds and training recipes are reused unchanged (`paper_rqs.base_seed`, `followup.train_ext`).

Four arms are trained on the clean graph, exactly as in family P:
- S0 and S-VG (STEM-lite);
- SAGE and SAGE-VG.

Each arm is evaluated on the observed graph (K = 0) and on its K-completion:
- **Completion scorer.** A plain StructVGAE (unchanged recipe), fitted on the observed graph: after deletion for `std`, the clean graph for `degree`. Seed: base + 960.
- **No leakage.** The completion scorer is refitted, never the arms' clean-fitted VGAE. That VGAE saw the deleted edges and could recall them.
- **Candidates.** For each evaluated node (test nodes for `std`; ID-test plus both OOD buckets for `degree`), the top-K non-neighbours by the inner product of posterior means. Edges are added in both directions with weight 1.
- **No text.** No scorer reads text. Labels are used only in a descriptive same-label share of added edges.

**Family C (one Holm adjustment, 24 tests; two-sided paired t over seeds; points).** Each test is completion at K = 3 minus no completion, for each arm × dataset × endpoint:
- E1 = `std` test accuracy at edge@0.5;
- E2 = `degree` ood_worst.

Verdicts:
- **Support:** mean ≥ +2, Holm p < .05, and the guardrail met.
- **Against:** upper CI < +1.
- **Guardrail:** completion applied to the unperturbed graph (`std`: clean test accuracy; `degree`: ID test accuracy) must have mean ≥ −1 and lower CI > −2.

**Reading.** Support for SAGE-VG and S-VG would mean that a structural VGAE can help under deletion or shift by adding edges, where reweighting could not. Support for SAGE and S0 alone would mean that completion helps regardless of the weights.

**Descriptive (no tests):**
- K = 1 and K = 5;
- edge@0.4 and edge@0.6;
- OOD-low and OOD-high;
- the number of added edges;
- the same-label share of added edges;
- under deletion, the share of added edges that restore a deleted edge.

The no-completion numbers should reproduce family P's arms up to thread-level noise. They are reported only as a consistency check.

**Known limits.**
- The arms' own VG scorers are still the clean-fitted ones from family P, so S-VG and SAGE-VG may carry information about deleted edges. Within-arm K = 3 vs K = 0 comparisons stay valid, but a gain in those arms is not attributed to the completion scorer alone.
- K = 3 and weight 1 are fixed now without tuning.
- Wiki-CS and Arxiv are not included.
- Only evaluated nodes select candidates. Added edges are symmetric, so a candidate (possibly a training node) also gains the edge.

**Code.** `STEM-GNN/scripts/vgae_weighting/edge_completion.py` (a wrapper; no hashed file is edited). It gets a selfcheck on the cluster and a Codex review before the grid runs.

**Review log (before any completion run).** Codex: NO-GO on wording, not logic. Applied:
- the training-node scope wording;
- the memorisation caveat for the VG arms;
- a selfcheck that verifies the completion scorer's signature takes no node features.

Runtime and peak memory are recorded per job.

## Amendment 10: inductive adaptive test (family I)

Written 2026-12-13, before any inductive run. The learner asked for gains that do not come from memorisation (2026-12-11). The recommended next step was this test.

**Why.** Every adaptive result so far (H120–H128, Part A) is transductive: the VGAE was fitted on the clean graph, test-node edges included, and the attacker then perturbs that same graph. Gosch et al. (2023) show that in this setting memorising the clean graph gives trivial robustness. The Amendment 8 screen (transfer attacks only) found that refitting without test-node edges cost 3–6 worst-node points and left no material gap to Jaccard. Family I asks the question under adaptive attack, with nothing in the defence having seen a test node's clean edges.

**Setting.**
- G_tr = the clean graph minus every edge with a test-node endpoint. Test nodes are isolated in G_tr.
- Every classifier is trained on G_tr (fit seed base + 700, unchanged SAGE recipe). Validation and training nodes keep their edges among themselves.
- At test time the classifier sees the full graph. The attacker perturbs the full clean graph with budget int(0.2 × undirected edges), the same budget as Part A.

**Arms** (τ = 0.3, ε = 0.2; VGAE recipe unchanged, seed base + 900, frozen after fitting):
- SAGE: no weights.
- SAGE-SJ: structural Jaccard weights (`SparseJaccard`; no parameters, differentiable in edge weights).
- SAGE-VGi: VGAE fitted on G_tr. Test nodes' free embeddings get no positive-edge signal during the fit (only the KL term and negative samples), so their posterior means are formed at test time from their (possibly attacked) neighbourhood.
- SAGE-VGt: VGAE fitted on the full clean graph (the memorising reference); its classifier is still trained on G_tr.
- MLP: features only; reference, not attacked. It keeps Part A's MLP-M recipe and seed (base), the one exception to the base + 700 classifier seed.

No scorer reads text. The selfcheck verifies that edge weights do not change when node features are replaced.

**Attacks.** Each attacked arm gets the Part A suite, reused unchanged: 5 standard + 8 strong PRBCD/GRBCD attacks, plus the 3 weight-aware attacks (bpda_flat, detach, twin) on the weighted arms. That is 61 graphs per cell. The scorer is fixed at test time, so the true-gradient attacks (standard and strong) differentiate through the exact frozen scorer. bpda_flat, detach and twin are the specified gradient and transfer controls from Part A.

**Endpoint.** Worst-node accuracy at the 20% budget: the share of test nodes correct on the clean graph and on all 61 attacked graphs of the cell (the full union, so every arm faces every other arm's attacks too).

**Cells.** Cora 3 splits × 5 seeds, Pubmed 3 × 3, Citeseer 3 × 5 (Part A cells; seed base = 1000·seed + split).

**Family I (one Holm adjustment, 9 tests; two-sided paired t over cells; points).**
- I1 = SAGE-VGi − SAGE-SJ (does the learned scorer beat Jaccard without test-edge memory?);
- I2 = SAGE-VGi − SAGE;
- I3 = SAGE-VGt − SAGE-VGi (how much does test-edge memory add?);

each on Cora, Pubmed and Citeseer. Verdicts as before:
- **Support:** mean ≥ +2 and Holm p < .05; for I1 and I2 the clean-accuracy guardrail must also hold (mean ≥ −1, lower CI > −2).
- **Against:** upper CI < +1.
- Otherwise inconclusive.

**Decision rule (fixed now).** If I1 is supported on at least two of the three datasets, the project pursues a method paper on inductive structure-only weighting. If I1 is against on at least two, the project pursues an analysis paper (memorisation explains the transductive gain). Mixed results are reported as such, with no further rescue arms.

**Descriptive (no tests):** per-arm clean, worst-node, worst-node over standard attacks only, worst-node over own attacks; SAGE-VGt − SAGE-SJ, SAGE-SJ − SAGE, SAGE-VGt − SAGE; attack runtimes.

**Known limits.**
- The inductive regime here isolates test nodes during training but keeps them in the node set (their free VGAE embeddings exist but are untrained). Fully new nodes arriving at test time are not tested.
- A test-time refit of the VGAE on the observed graph is not tested: it would have to be inside the attack loop to be adaptive.
- τ, ε and the budget are fixed from earlier families, without tuning on this setting.
- Wiki-CS and Arxiv are not included.

**Code.** `STEM-GNN/scripts/vgae_weighting/inductive.py` (a wrapper; no hashed file is edited). It gets a selfcheck on the cluster, a Pubmed timing gate (one cell) and a Codex review before the grid runs.

**Review log (before any inductive run).** Codex: NO-GO. Applied:
- the clean guardrail now gates I1/I2 support inside the verdict, and the decision rule counts the guarded I1 verdicts (the first draft only printed the guardrail);
- resume rejects graph files that are not in the planned attack set;
- attack-gradient wording narrowed (above);
- the selfcheck tests the union scoring on hand-built inputs with a known answer, runs one standard attack through `run_one`, and unit-tests the verdict, guardrail and decision rule;
- the MLP seed exception is stated.

Kept: the VGAE reproducibility check with tolerance 1e-4, which passed on the cluster with the same recipe in the Amendment 8 selfcheck after the 4-thread noise fix. The check that the inductive and transductive VGAEs differ, together with this refit on G_tr, ties SAGE-VGi to G_tr.

Codex fix-check: GO (six fixed, one kept with justification; no new findings). It verified the hand-computed union answers.

## Amendment 11: Bayesian edge weighting on GraphSAGE (family B)

Written 2026-12-17, before any run. The learner asked to try their course-paper method ("Bayesian Edge Weighting for Robust GCNs") here, on GraphSAGE.

**Scope of the no-text rule.** Edge weights stay structure-only in this project. On 2026-12-17 the learner approved one exception: the text-cosine arms below run as labelled references. No structure-only claim may rest on them.

**Method.** Each observed edge has a hidden flag (real or fake) with prior share π. Its score is drawn from one Gaussian if real and another if fake. A Gibbs sampler (2000 iterations, 500 burn-in) gives the posterior probability that each edge is real, and this is its weight. Priors follow the paper: π ~ Beta(840, 160), means ~ N(0, 10), variances ~ Inverse-Gamma(2, 0.1).

**Differences from the paper.**
- GraphSAGE replaces the GCN. Each weight scales its neighbour's message in the mean: W_nb · Σ_j w_ij x_j / degree_i.
- The Beta prior is the same at every noise level and on every dataset. The paper's PubMed runs matched it to the true noise level, which a user would not know.
- When the two components swap labels, the means, variances, share and flags are all relabelled together. The swap remains a heuristic, because the Beta prior is asymmetric; swaps after burn-in are counted.
- Node features are the repo's 384-dimensional sentence embeddings, not binary word vectors. This is therefore not a replication of the paper's numbers.
- The paper's code was not available; the sampler is written from its Methods section.

**Design.** Cora, Pubmed and Citeseer; 10 graph indices each (split = index mod 3); five noise levels. Level counts, fake edges and seeds are those of part R (`followup.run_r`): 0, 500, 1000, 2000 and 5000 random edges on Cora, and the same fractions elsewhere (top level about 95% of the clean edge count). Fake edges are present in training and at test time. The sampler sees only the noisy graph's scores.

**Arms.** All SAGE arms share one recipe and one fit seed per cell.
- SAGE: weight 1.
- SAGE-Bsj: posterior from structural Jaccard (structure only).
- SAGE-sj: the Jaccard score itself as the weight (structure only).
- SAGE-Bcos: posterior from feature cosine (text reference; the paper's method).
- SAGE-cos: the cosine itself, clipped at 0 (text reference).
- Descriptive only: SAGE-BcosN (each node's neighbour weights normalised to sum to 1), SAGE-orc (oracle: fake edges get weight 0), MLP.

**Family B (12 tests, one Holm adjustment; two-sided paired t over the 10 graph indices; test accuracy at the top noise level, points).** Each on Cora, Pubmed and Citeseer:
- B1 = SAGE-Bsj − SAGE: does the structure-only version help?
- B2 = SAGE-Bsj − SAGE-sj: does the mixture add anything over the raw structural score?
- B3 = SAGE-Bcos − SAGE: does the paper's method help on GraphSAGE?
- B4 = SAGE-Bcos − SAGE-cos: does the mixture add anything over the raw cosine?

Verdicts:
- **Support:** mean ≥ +2, Holm p < .05 and the guardrail met.
- **Guardrail:** the same difference with no fake edges has mean ≥ −1 and lower CI > −2.
- **Against:** upper CI < +1.
- Otherwise inconclusive.

**Descriptive:** all levels; mean weight on real and fake edges; ranking AUC; inferred against true share of real edges; sampler drift between the first and second half of the kept samples; label swaps.

**Known limits.**
- Fake edges are random. No adaptive attack is run, so no claim about attackers follows.
- The 10 graph indices reuse 3 splits, so the intervals understate split-to-split variation.
- Jaccard is exactly 0 on about half of the clean edges, so a Gaussian is a poor fit there. That is a limit of the structure-only arm, stated before the run.

**Code.** `STEM-GNN/scripts/vgae_weighting/bayes_edges.py` (a wrapper; no hashed file is edited).

**Review log (before the grid).** The cluster selfcheck passed. Codex: NO-GO, on three points.
- Accepted: "normalised to sum to 1" was ambiguous for SAGE-BcosN. It means per node. The wording is fixed and the selfcheck now tests it; the computation is unchanged.
- Rejected: that the selfcheck compares the last draw of π. `gibbs` returns the mean over the kept draws.
- Rejected: that the message-rule check divides by the weight total. It divides by the node's degree, as stated above.

## Amendment 12: the wider path score as a GraphSAGE edge weight (family W)

Written 2026-12-17, before any run. This is the last planned test of structure-only edge weights. The learner chose it after the anchored Bayesian model failed its share-recovery rule.

**Question.** The wider score ranks real edges above random fake ones better than Jaccard (development check: AUC .78-.84 against .67-.76 at the top noise level). Does using it directly as the edge weight make GraphSAGE more accurate under random fake edges?

**Weight.** For an edge u-v, with that edge removed: (sum over 2-step paths of 1/d(a) + sum over 3-step paths of 1/sqrt(d(a)d(b))) / sqrt(d'(u)d'(v)), and 0 if either end has no other neighbour. It is then divided by its mean over all edges of the observed graph, so the average weight is 1. Edges only: no text, class labels or injected-edge flags.

**Design.** As Amendment 11: the same layer (W_nb · Σ_j w_ij x_j / degree_i), training recipe, datasets, splits and five noise levels, with fake edges present in training and at test time. The fake edges are new: graph indices 10-19, seed 7,000,000 + 100,000 · graph + level. The score was chosen on other draws.

**Arms.**
- SAGE: weight 1.
- SAGE-wide: the wider score, scaled to mean 1.
- SAGE-sj: structural Jaccard, scaled to mean 1. Amendment 11 used it unscaled, so the two SAGE-sj arms are not the same.
- Descriptive only: SAGE-wideU (unscaled), SAGE-wideN (each node's weights normalised to sum to 1), SAGE-orc (oracle: fake edges get weight 0), MLP.

**Family W (6 tests, one Holm adjustment; two-sided paired t over the 10 graph indices; test accuracy at the top noise level, points).** Each on Cora, Pubmed and Citeseer:
- W1 = SAGE-wide − SAGE: does it help?
- W2 = SAGE-wide − SAGE-sj: is it better than Jaccard?

Verdicts are those of Amendment 11: support needs a mean ≥ +2, Holm p < .05 and the guardrail (the same difference with no fake edges has mean ≥ −1 and lower CI > −2); against means upper CI < +1; otherwise inconclusive.

**Decision rule.**
- W1 supported on at least 2 of 3 datasets: the score is worth a follow-up under adaptive attack.
- Otherwise: this project stops testing structure-only edge weights, and the result goes into the analysis paper as it stands. This is a stopping rule, not evidence that no structural weight can work. The descriptive arms cannot change it.

**Known limits.**
- Fake edges are random. No adaptive attack is run, so no claim about attackers follows.
- The 10 graph indices reuse 3 splits, so the intervals understate split-to-split variation.
- On clean graphs 28-43% of real edges score 0 and lose all weight, so a clean-graph cost is expected. The guardrail tests it.

**Code.** `STEM-GNN/scripts/vgae_weighting/wide_sage.py` (a wrapper; no hashed file is edited).

**Review log (before the grid).** The cluster selfcheck passed. Codex: GO, with two minor points, both accepted: the stopping rule was worded too broadly, and the code now stops if a score's mean is zero or not finite.

## Amendment 13: Optuna search for any advantage (family O, exploratory)

Written 2026-12-17, before any run. The learner asked to tune the hyperparameters with Optuna and look for any advantage.

**Status.** Exploratory. The stopping rule of Amendment 12 had already fired for structure-only weights, and the learner chose to reopen them for this one study. The learner also extended the text exception to this study: the text arms are labelled references, and no structure-only claim may rest on them.

**Arms.** Each is tuned separately, with the same number of trials.
- plain: GraphSAGE with weight 1. Tuned plain SAGE is the baseline.
- cos: the text cosine, clipped at 0 (text reference).
- cosB: an anchored Bayesian weight from the text cosine (text reference). P(real | cosine) by Gibbs sampling. The fake component is fixed from the cosines of random unconnected pairs; the real component is Normal with the Amendment 11 priors; the real share has a flat Beta(1, 1) prior; the probability is then forced to rise with the cosine (isotonic regression). That last step is post-processing, so the weight is a monotone version of the posterior, not the posterior itself.
- wide: the wider path score of Amendment 12 (structure only), divided by its 95th percentile and capped at 1.

**Search.** 60 Optuna trials (TPE) per dataset, split and arm, starting from the current default settings.
- All arms: hidden size 32, 64 or 128; learning rate .001 to .05; weight decay 1e-6 to 1e-2; dropout 0 to .8.
- Weighted arms also: w = floor + (1 − floor) · score^power, with floor 0 to 1 and power .25 to 4, and division by the degree or by the node's own weight total. A floor of 1 is plain SAGE, so the search can choose no weighting.
- Objective: mean validation accuracy over two tuning graphs and noise levels 0, 2 and 4. Test labels are blanked out in the tuning data. One setting per dataset, split and arm is used at every noise level.

**Confirmation.** Graph indices 30-39 (new fake edges), five noise levels, once, with the settings frozen. Tuning uses indices 20-25.

**Family O (12 tests, one Holm adjustment; two-sided paired t over the 10 graph indices; test accuracy at the top noise level, points).** Each on Cora, Pubmed and Citeseer:
- O1 = cosB − plain, O2 = cosB − cos, O3 = cos − plain (text reference)
- O4 = wide − plain (structure only)

Verdicts:
- **Small advantage:** mean > 0, Holm p < .05 and the guardrail met (the same difference with no fake edges has mean ≥ −1 and lower CI > −2).
- **Supported:** the same with mean ≥ +2.
- **Against:** upper CI < +1. Otherwise inconclusive.

Reading rules:
- The Bayesian step is worth keeping only if O2 shows an advantage. O1 and O2 test the whole recipe (anchored mixture plus monotone step), not the posterior alone.
- Only O4 can speak for structure-only weights.
- There is one search and one confirmation. Settings are not changed after the confirmation results are seen.

**Descriptive:** all levels, untuned plain SAGE, an oracle with fake edges removed, the tuned settings, average weights, and cosB's inferred share of real edges.

**Known limits.**
- The confirmation graphs are new, but the 3 splits are the same as in the search, so their validation nodes were used for tuning. Test nodes of a split were never used to tune that split.
- Weighted arms tune three more settings than plain SAGE with the same number of trials.
- Fake edges are random, which is exactly what cosB's fake component assumes. No adaptive attack is run, so no claim about attackers follows.

**Code.** `STEM-GNN/scripts/vgae_weighting/tune_weights.py` (a wrapper; no hashed file is edited). Optuna runs from a separate layer on top of the project environment.

**Review log (before the run).** The cluster selfcheck passed. Codex: NO-GO on one point, accepted: the monotone step means cosB is not the plain posterior. The wording above now says so; the computation is unchanged. Its two minor points need no change: cosines cannot leave the density grid, and the missing fake-edge weight on clean graphs is only printed as nan.


## Amendment 14: does structure add to text for spotting fake edges? (no GNN training)

Written 2026-12-17, before any run. The learner approved this check, including this new use of text.

**Status.** A go/no-go check for a joint Bayesian edge weight. It is a text reference study: no structure-only claim may rest on it.

**Question.** Amendment 13's Bayesian weight is a rising function of one text cosine, so it cannot re-rank edges. Does the wider path score (Amendment 12) add information that the cosine lacks?

**Models, fitted without the injected-edge flags.**
- text: the probability from the current model (cosB of Amendment 13), after its monotone step but before the tuned floor and power. Those turn it into a weight, which is no longer a probability, and they do not change the ranking.
- joint: the same two-group mixture on two clues, assumed independent within each group. Clue 1 is the cosine. Clue 2 is the bin of the wider score: bin 0 for a score of exactly 0, then 7 quantile bins of the positive observed scores. The fake densities of both clues are fixed from random unconnected pairs. The real ones are inferred: Normal for the cosine, Dirichlet(1, …, 1) for the bins. The real share has a flat prior. There is no monotone step.

**Data.** Cora, Pubmed, Citeseer; 10 new fake-edge graphs each (indices 40-49); five noise levels. The flags are used only to score the predictions.

**Planned test (top noise level, joint − text, two-sided paired t over the 10 graphs, Holm over the 3 datasets).** A dataset passes if all three hold:
- log loss is lower, with Holm p < .05 (probabilities clipped to [.001, .999]);
- AUC rises by at least 1 point;
- calibration error (10 equal-width bins) rises by at most 1 point.

**Decision.** GO if at least 2 of 3 datasets pass: the joint weight may then be proposed for a GraphSAGE test, under its own amendment. Otherwise STOP and drop the joint model.

**Descriptive.** All noise levels, Brier score, real edges kept when 5% of fakes pass, the inferred real share, structure alone, the correlation of the two clues inside each group, and a ceiling: cross-fitted logistic regression that does see the flags, with and without the structural bins.

**Known limits.**
- The real edges are the same in all 10 graphs, so intervals cover the random fake edges only.
- Fake edges are random, which is what the fake densities assume.
- Better edge detection need not give better GraphSAGE accuracy.

**Code.** `STEM-GNN/scripts/vgae_weighting/joint_check.py` (a wrapper; no hashed file is edited).

**Review log (before the run).** The cluster selfcheck passed. One Pubmed task was run for timing; its accuracy measures were not looked at. Codex: no defect in the sampler, flags or seeds; NO-GO because "text" was described as the full cosB weight. Wording fixed above; the computation is unchanged.

**Result (2026-12-17).** GO: Pubmed and Citeseer pass; Cora fails on calibration only. Output: `joint_check.txt`.

## Amendment 15: the joint text + structure weight in GraphSAGE (family J)

Written 2026-12-17, after the Amendment 14 result and before any run of this amendment. Approved by the learner.

**Status.** Text reference study. No structure-only claim may rest on it.

**Question.** Amendment 14 found that the wider path score helps the text cosine separate real from random fake edges. Does that give better GraphSAGE accuracy, and does it hold when fake edges attach to nodes the way real ones do?

**Arms.** plain, cos and cosB are those of Amendment 13. joint = P(real | cosine, bin of the wider score) from Amendment 14, turned into a weight exactly like cosB: w = floor + (1 − floor) · p^power, divided by the degree or by the node's weight total. It has no monotone step.

**Tuning.** plain, cos and cosB keep the settings Amendment 13 chose. joint gets the same search: 60 Optuna trials per dataset and split, the same ranges, sampler settings, tuning graphs (indices 20-25), noise levels and validation objective, with test labels blanked out. Degree-matched fakes are never used for tuning.

**Confirmation.** Graph indices 50-79 (new fake edges, 10 graphs per split), once, with settings frozen.
- random: both ends uniform, as before; five noise levels.
- degree: both ends drawn in proportion to their degree in the original graph; levels 2 and 4 (top). The model's fake densities still come from uniform random pairs, so they are knowingly wrong here.

**Family J (18 tests, one Holm adjustment; two-sided paired t over the 30 graph indices; test accuracy at the top noise level, points).** For each dataset and each kind of fake edge:
- J1 = joint − cosB (does structure help the Bayesian weight?)
- J2 = joint − cos (does the whole model beat the simplest text weight?)
- J3 = joint − plain

Verdicts and the clean-graph guardrail are those of Amendment 13: small advantage (mean > 0, Holm p < .05, guardrail met), supported (the same with mean ≥ +2), against (upper CI < +1), otherwise inconclusive.

**Decision, on J2.**
- KEEP: an advantage on at least 2 of 3 datasets with random fakes, and on at least 2 of 3 with degree-matched fakes.
- KEEP FOR RANDOM FAKES ONLY: the first holds and the second does not.
- DROP: the first does not hold.

J1 says whether structure is the reason; it does not change the decision. There is one search and one confirmation. Nothing is changed after the confirmation results are seen.

**Descriptive.** All levels, differences by split, edge-ranking AUC, average weights, the inferred real share, and an oracle with the fake edges removed.

**Known limits.**
- The 3 splits are the same as in the search, so intervals cover fake edges and training seeds, not new splits. Test labels were never used for tuning.
- The real edges are the same in every graph.
- "Small advantage" has no minimum size, and 30 graphs can detect gains well below 1 point. Sizes are reported next to every verdict.
- No adaptive attack is run, and no fakes between similar papers, so no claim about attackers follows.

**Code.** `STEM-GNN/scripts/vgae_weighting/joint_sage.py` (a wrapper; no hashed file is edited).

**Review log (before the run).** The cluster selfcheck passed. It printed edge-ranking AUCs for one old graph (Cora 30): joint .959 on random fakes and .929 on degree-matched fakes, against .929 and .919 for the cosine; nothing was changed after seeing them. Codex: the first review could not find the files; the rerun with the code pasted in found no defects, GO.

**Addendum (2026-12-17 15:48, learner decision; 270 of 630 confirmation runs done, analysis not run, no accuracy seen).** The learner set a minimum useful gain: at least +1 point over the raw cosine (J2 mean). It is applied on top of the registered decision, which stays as written and is reported first. A dataset counts as a useful gain only if J2 is an advantage under the registered rule and its mean is at least +1. The learner's KEEP needs this on at least 2 of 3 datasets with random fakes and at least 2 of 3 with degree-matched fakes; random fakes only, or neither, is read the same way as in the registered decision. The dataset counts are carried over from the registered rule, not chosen separately by the learner.

## Amendment 16: Metattack and an adaptive attack on the edge weights (family T)

Written 2026-12-17, after the Amendment 15 result and before any run of this amendment. Requested by the learner (an advisor's suggested tests: accuracy drop under Metattack on standard datasets; remove the Bayesian step and use the cosine directly; how well P(real) separates real and fake edges). Learner choices: DeepRobust's Metattack, isolated; text and structure arms; Cora, Citeseer and approximate Pubmed; Metattack plus an adaptive attack.

**Status.** Text reference study (cos, cosB, joint read node text; approved by the learner for this study). wide is structure only. No structure-only claim may rest on the text arms.

**Attack code.** `vendor_meta.py`: DeepRobust 0.2.10's Metattack and MetaApprox (MIT licence; wheel sha256 recorded in the file), reduced to the structure attack. Two changes that leave the mathematics unchanged: products are evaluated as A(HW) instead of (AH)W, and the normalisation scales by a vector instead of multiplying by diagonal matrices. The degree log-likelihood constraint is off, as in Pro-GNN's attack scripts. The selfcheck shows on a small graph, in double precision, that the changed code picks the same flips as the source's order of operations.

**Part M: Metattack (poisoning).** Meta-Self (lambda 0, self-training labels) on Cora and Citeseer; A-Meta-Self (approximate meta-gradients) on Pubmed. The surrogate is DeepRobust's linearised two-layer GCN (16 hidden units, no bias, no dropout), trained on the clean graph with the split's training labels and early-stopped on its validation nodes (patience 30); every non-training node is unlabelled for the attack. Same data, features and splits as Amendments 13 and 15. One greedy run per (dataset, split, attack seed) up to 25% of the undirected edges; the graph for budget b is the first round(b x E) flips of that run (Metattack is sequential, and the selfcheck confirms that a shorter run equals the prefix of a longer one). Budgets 5, 10, 15, 20 and 25%; primary 20%. Attack seeds: 5 per split on Cora and Citeseer (15 graphs per budget), 3 per split on Pubmed (9). Long runs checkpoint and resume; the selfcheck confirms that resuming gives the same flips.

**Pubmed gate.** One timing job on Pubmed (split 0, 200 flips). Projected hours per run = setup + time per flip x flips. Plan: "full" if 25% fits in 10 hours, else "primary" (Pubmed up to 20% only) if 20% fits, else "none" (no Metattack on Pubmed; the Metattack tests use Cora and Citeseer and need both). The script applies the rule and records it.

**Victims (Part M).** On every poisoned graph and on the clean graph (budget 0, same seeds): plain SAGE, cos, cosB, joint and wide, each with the settings Optuna chose in Amendments 13 (plain, cos, cosB, wide) and 15 (joint) for that split. Nothing is tuned on attacked graphs. Scores are computed from the poisoned graph only, with the same code as Amendments 13 and 15 (checked against them in the selfcheck). Descriptive arms: oracle (inserted edges weighted 0; removed edges stay removed), plain GCN (DeepRobust-style victim, default settings) and an MLP (no graph).

**Part A: adaptive evasion.** plain, cos and cosB are trained on the clean graph (same settings; 5 training seeds per split on Cora and Citeseer, 3 on Pubmed). Each is wrapped so that its weight is recomputed for any edge, including the attack's candidate edges (cosB through its fitted P(real) as a function of the cosine), so the attack's gradient passes through the defence. Against each model, four attacks at 20% of the undirected edges, aimed at the test nodes: PRBCD (learning-rate multipliers 1 and 10, probability margin), PRBCD with the tanh margin, and greedy GRBCD (the Part A recipes of the earlier follow-up). Each model is then evaluated on the clean graph and on all 12 attacked graphs. Worst-node accuracy = share of test nodes right on every one of them. joint and wide are not attacked adaptively (their weights depend on the graph's paths).

**Family T (18 tests, one Holm adjustment; two-sided paired t; points).** Per dataset:
- Part M, test accuracy at 20%: T1 = cosB - plain; T2 = cosB - cos (does the Bayesian step matter?); T3 = joint - cos; T4 = wide - plain (structure only).
- Part A, worst-node accuracy at 20%: T5 = cosB - plain; T6 = cosB - cos.

Verdicts as in Amendments 13 and 15: supported (mean >= +2, Holm p < .05, guardrail met), small advantage (the same with mean > 0), against (upper CI < +1), otherwise inconclusive. Guardrail: the same difference on the clean graph (Part M: budget 0 with the same seeds; Part A: the same models' clean accuracy), mean >= -1 and lower CI > -2. If the gate drops Pubmed from Part M, the family has 14 tests.

**Pre-registered readings.** "Useful" uses the learner's minimum from Amendment 15: an advantage with mean >= +1.
- Bayesian step under Metattack: MATTERS if T2 is useful on at least 2 of 3 datasets (both, if Pubmed is dropped); otherwise NO USEFUL DIFFERENCE.
- Bayesian step under adaptive attack: MATTERS if T6 is useful on at least 2 of 3.
- Bayesian weight under Metattack: HELPS if T1 is supported on at least 2 of 3 (both).
- Bayesian weight under adaptive attack: SURVIVES if T5 is useful on at least 2 of 3.

**Descriptive.** Accuracy and its drop from the clean graph for every arm and budget (the advisor's first question); other differences by budget; for every poisoned graph, how well cos, cosB, joint and wide separate original from inserted edges (AUC), P(real) log loss for cosB and joint, inferred against true share of original edges, and how many flips removed edges; Part A clean, worst-node and own-attack-only worst-node accuracy.

**Known limits.**
- Metattack does not know the defence: it is aimed at a separate GCN. Text-similarity defences are known to do well against it, because its inserted edges tend to join dissimilar nodes. Part A is there for that reason.
- Removed edges cannot be restored by any weight; the oracle shows how much of the damage is from insertions.
- The features are sentence embeddings, not the bag-of-words features of the Metattack paper, so absolute drops are not comparable with published tables.
- Settings were tuned on random fake edges; none was tuned on attacks.
- Part A's union is finite: worst-node accuracy is an upper bound on what a stronger attacker could do.
- The 3 splits are those of the earlier amendments; intervals cover attack seeds and training seeds, not new splits. The tests are conditional on these splits; per-split means of every family T difference are reported.
- Part A's attacker has full knowledge, including the test nodes' true labels in its margin loss (the standard worst case of the adaptive-attack literature and of the earlier follow-up's Part A). The defence never sees them. Metattack (Part M) uses self-training labels only.

**Review before running (Codex).** Selfcheck passed on the cluster (18 checks). Codex raised two points. Seeds sharing three splits: accepted as a limit and reported per split; the tests stay at the seed level, as in every earlier amendment, because three split means would give a test with almost no power. True test labels in the adaptive attack: kept as the stated worst-case threat model (above); not a leak into the defence.

**Code.** `STEM-GNN/scripts/vgae_weighting/metattack_sage.py` (a wrapper) and `vendor_meta.py`; no hashed file is edited.

### Amendment 16 shape check (descriptive, written 2026-12-18 before any run)

**Why.** The Bayesian weight (cosB) ranks edges exactly like the raw cosine (cos) but loses to it, more under the attack that sees the weights (T6) than under Metattack (T2). Two explanations compete. *Saturation*: cosB's S-shaped curve gives near-full weight to every edge above some cosine, so harmful edges with a fairly high cosine count fully. *Over-cutting*: cosB underestimates the real share and cuts real edges. This check is descriptive: no tests and no new claims. Both arms read node text, so it is a reference diagnostic under the Amendment 16 exception.

**Script.** `STEM-GNN/scripts/vgae_weighting/shape_check.py`, a new file; no hashed file changes. It has 9 cells (3 datasets x 3 splits) and one report.
- Part C, clean graph: the exact cosB lookup of adaptive run (dataset, split, seed 0) with the tuned floor, power and normalisation. Harmful pairs are 200,000 random non-edges whose endpoints have different labels; "top" means the 1% of them with the highest cosine. Relative weight = weight / mean weight on the clean graph.
- Part M, Cora and Citeseer, every Metattack graph at 20%: scores rebuilt exactly as the victim runs built them. The run stops unless the rebuilt cosB AUC equals the saved one. Reported: the share of weight mass on inserted edges and on harmful inserted edges, and the share of original edges with relative weight below 0.25.

**Readings (fixed now).**
- Saturation SUPPORTED if cosB gives the top harmful pairs a higher mean relative weight than cos in at least 7 of 9 cells; NOT SUPPORTED if in at most 2; otherwise MIXED.
- Over-cutting SUPPORTED if cosB has a larger share of real edges below 0.25 than cos in at least 7 of 9 clean cells; NOT SUPPORTED if at most 2; otherwise MIXED.
- Part M is reported as counts (cells where cosB leaves more weight on inserted edges, or cuts more real edges) without a verdict.
- Limits: the tuned settings differ between the arms, so a difference mixes the curve shape with the tuned floor and power. Node normalisation spreads weight within each node, so global mass shares are approximate for arms tuned with it. Seed 0 only for Part C.

## Amendment 17: the Bayesian weight with a predicted-label loop (family L), written 2026-12-18 before any run

**Why.** Amendment 16 and its shape check showed that the Bayesian weight (cosB) is a monotone rescaling of the cosine. It cannot change the edge ranking, and it gives near-full weight early. The learner chose to add new evidence: whether an edge's two endpoints are predicted to share a class.

**Text exception.** Approved by the learner (2026-12-18). Both new arms read node text: the cosine, and predictions from a model on text features. They are labelled text references, and no structure-only claim rests on them.

**Method (cosL).**
- Round 0 weight = cosB, exactly as in the Amendment 16 victims.
- Each of 3 rounds (fixed, learner choice):
  - Train weighted GraphSAGE with the current weights.
  - Predict class probabilities q for every node; training nodes keep their known one-hot labels.
  - agreement(u, v) = q_u · q_v.
  - Refit P(real | cosine, agreement bin) with the Amendment 15 mixture (`joint_check.mixture_posterior`; 7 quantile bins plus a zero bin). The fake side is the same 100,000 random non-edge pairs used for the victim's cosB, scored with the same q.
  - The posterior becomes the next weight.
- cosL = the model trained after round 3; cosL1 = after round 1.
- Floor, power and normalisation are cosB's tuned settings (learner choice); there is no new tuning.

**Graphs and seeds.** Every Amendment 16 victim on Cora and Citeseer: 30 Metattack graphs × budgets 0, 5, 10, 15, 20, 25% (180 jobs), with the same training seed and scores. Each job stops unless its first model reproduces the saved cosB accuracy exactly. plain, cos, cosB and the oracle are read from the saved victim files.

**Tests (family L, one Holm adjustment over 4).** At 20%, on Cora and Citeseer:
- L1: cosL − cos.
- L2: cosL − cosB.
- Verdicts and the clean-graph guardrail (budget 0) follow Amendment 13.

**Readings.**
- "Loop beats raw cosine" if L1 is useful (an advantage with mean ≥ +1) on both datasets.
- "Loop improves the Bayesian weight" if L2 is useful on both. Otherwise NOT ESTABLISHED.

**Descriptive only.**
- cosL1, to see whether repeating rounds matters.
- agree: agreement only, without the cosine, one round.
- ceiling: agreement from the TRUE labels of every node, test nodes included. It is a ceiling, never a defence.
- Accuracy by budget, per-split means, and per round: the real share, AUC, accuracy, test accuracy of the predicted labels (scoring only) and labels changed.

**Known limits.**
- Self-confirmation: wrong predictions can lock in across rounds.
- Metattack does not know the weights. A weight-aware attack is not covered here and is decided after these results.
- Seeds share 3 splits.
- Settings are borrowed from cosB, which may not suit cosL.

## Amendment 18: Optuna and Hyperopt tuning of the label-loop Bayesian weight and of raw cosine (family M), written 2026-12-18 before any run

**Why.** The learner asked to tune the Bayesian model's hyperparameters. Amendments 13 to 17 fixed the share prior at Beta(1, 1), the fake-density bandwidth, the agreement bins and the rounds, and tuned the weight mapping on clean graphs only.

**Learner decisions (2026-12-18).**
- Tune on held-out attacked graphs.
- Tune the Bayesian model plus the weight mapping.
- Give raw cosine the same tuning budget.
- Try both Optuna and Hyperopt.

**Text exception.** Both arms read node text and are labelled references, as in Amendment 17.

**Tuning.**
- One study per library × dataset (Cora, Citeseer) × split × arm: 24 studies.
- Graph: the Amendment 16 Metattack graph of attack seed 0 at 20%.
- Objective: validation accuracy averaged over 2 training seeds. 60 TPE trials, with Optuna TPESampler or Hyperopt tpe.suggest. The best trial is the highest validation accuracy; the earliest trial wins ties.
- **cosT:** floor in [0, 1], power in [0.25, 4] (log scale), normalisation by degree or node total. SAGE settings stay as Amendment 13 chose them for cos.
- **loopT:** the same three settings, plus:
  - the real-share prior Beta(m k, (1 − m) k), with m in [0.5, 0.99] and k in [2, 2000] (log scale);
  - the fake-density bandwidth factor in [0.5, 2] (log scale);
  - agreement bins in {4, 7, 10};
  - rounds in {1, 2, 3}.
  - SAGE settings stay as Amendment 13 chose them for cosB. The defaults Beta(1, 1), factor 1 and 7 bins lie inside the space.
- A selfcheck confirms that the tunable posteriors equal the Amendment 13 and 15 code exactly at those defaults.
- Hyperopt 0.2.7 (with future, cloudpickle and py4j) is installed in a separate folder, appended to the end of the Python search path only when a Hyperopt study runs. The shared environment is unchanged.

**Evaluation.**
- Attack seeds 1 to 4 (never used in tuning), at 20% and on their clean graphs (budget 0). That is 12 graphs per dataset, using the Amendment 16 victims' training seeds.
- plain, cos and cosB come from the saved victims; the untuned loop (cosL) comes from Amendment 17.

**Tests (family M, one Holm adjustment over 4).** loopT − cosT at 20%, per library (M1 Optuna, M2 Hyperopt), on Cora and Citeseer. Verdicts and the clean-graph guardrail follow Amendment 13.

**Readings.** "Tuned loop beats tuned cosine" holds for a library if its test is useful (an advantage with mean ≥ +1) on both datasets; otherwise NOT ESTABLISHED.

**Descriptive only.**
- Tuned minus untuned for each arm.
- Tuned loop minus Amendment 13 cosine.
- Optuna minus Hyperopt.
- The chosen settings.

**Known limits.**
- Tuning uses one attacked graph per split, so the chosen settings may fit that graph.
- Metattack does not know the weights.
- Seeds share 3 splits.
- 12 test graphs per dataset is fewer than the 15 of Amendments 16 and 17.

## Amendment 19: tuned cosine under the weight-aware evasion attack (family W), written 2026-12-19 before any run

**Why.** Amendment 18 found that tuning raw cosine on Metattack graphs gave +8.7 to +9.0 points on Cora and +3.5 to +3.7 on Citeseer. The tuners chose floors near zero, which nearly silence low-cosine edges. Metattack does not know the weights, so the gain might be a fit to how Metattack picks its edges. An attacker who sees the weights could add links between nodes that already look similar.

**Learner decisions (2026-12-19).**
- Evasion attack, as in Amendment 16 Part A.
- Attack both libraries' settings as separate arms.
- Prediction recorded before the run: on Cora, tuned cosine stays at least +1 point ahead of untuned cosine (worst-node mean).

**Text exception.** All weighted arms read node text and are labelled references, as in Amendments 16 to 18.

**Design.**
- Jobs: Amendment 16 Part A's (dataset, split, training seed) on Cora and Citeseer, 5 seeds × 3 splits each, so 30 jobs.
- plain, cos and cosB are trained on the clean graph exactly as in Amendment 16. Each job stops unless their validation and clean test accuracy equal the saved Amendment 16 run (tolerance 1e-9).
- cosT_optuna and cosT_hyperopt use the floor, power and normalisation Amendment 18 chose for that split, with Amendment 13's SAGE settings for cos, trained on the clean graph with the same seed.
- Every arm is wrapped as Amendment 16's EvasionSAGE, so weights are recomputed for every candidate edge. Amendment 16's four attacks (PRBCD lr 1, PRBCD lr 10, PRBCD tanh margin, GRBCD), with the same seeds, target each of the five arms. The budget is 20% of the edges.
- Worst-node accuracy: the share of test nodes right on the clean graph and on every graph in the union of all five arms' attacks (20 graphs).

**Tests (family W, one Holm adjustment over 4).** Worst-node accuracy of cosT minus cos, per library (W1 Optuna, W2 Hyperopt), on Cora and Citeseer. Verdicts follow Amendment 13. The guardrail is the same difference in clean test accuracy (mean ≥ −1, lower CI > −2).
- Known before the run: in Amendment 18, tuned cosine lost about 1.7 to 1.9 points of clean accuracy on Cora. If that repeats here, the Cora guardrail fails and the Cora tests cannot show an advantage, whatever happens under attack. The rule is kept as written.

**Readings.** "Tuned cosine's gain survives the weight-aware attack" holds for a library if its test is useful (an advantage with mean ≥ +1) on both datasets; otherwise NOT ESTABLISHED. The learner's prediction is scored separately on the Cora mean.

**Descriptive only.**
- Clean, worst-node, own-attack worst-node, and worst-node over Amendment 16's union, for every arm.
- cosT minus plain, cosT minus cosB, cosT minus cos on own attacks only, and Optuna minus Hyperopt.
- Differences by split, and each arm's accuracy under each of its own attacks.
- Reproduction: the largest gap from Amendment 16's per-graph accuracies on its own attack graphs.

**Known limits.**
- This is evasion on a clean-trained model, not the poisoning setting tuned cosine was tuned on.
- The attack's gradient flows through the edge masks; the weights are recomputed for each candidate edge but not differentiated, as in Amendment 16.
- Seeds share 3 splits. Pubmed has no tuned settings.
## Diagnostic D1: what Metattack's inserted edges look like, written 2026-12-19 before any run

**Why.** Amendments 16 to 18 showed that the Bayesian weight never beats raw cosine and reaches full weight early. The learner asked to work on the Bayesian model. Before changing it, this diagnostic checks two assumptions behind possible fixes. First, the model's fake-edge density is built from random non-edge pairs. Second, every edge has the same prior share of fake edges.

**Design.** Descriptive only: no model is trained and no test is run. The script is `attack_profile.py`, run on every Amendment 16 Metattack graph of Cora and Citeseer at 20% (15 per dataset). Each graph must reproduce Amendment 16's saved cosine AUC exactly.
- **(a) Cosine profile.** AUC of inserted-edge cosines against the model's own random pairs (same graph, count and seed). Also reported: the same AUC against random pairs of different classes, and quantiles of inserted, real and random-pair cosines.
- **(b) Concentration.** The share of inserted-edge endpoints on the 10% of nodes that receive the most, divided by that share under uniform random placement of the same number of edges (200 independent placements, repeats allowed). Also: endpoints in the train, test and validation sets, and their clean degree.
- **(c) Node context.** Within own-cosine deciles, the AUC of real against inserted edges for the mean cosine of the other edges at both endpoints, weighted by inserted edges. This shows association only.
- **(c2) Combined ranking, a supervised linear benchmark.** A logistic score on (own cosine, context) is fitted with the true labels on a random half of each graph's edges and scored on the other half, in both directions. Gain = its AUC minus cosine's AUC on the same edges. Real models never see these labels; this is an estimate for one linear score, not a bound on every model.

**Readings (per dataset, on the mean over its 15 graphs).**
- (a) ≥ 0.60: higher than random pairs. 0.45 to 0.55: like random pairs. ≤ 0.40: lower. Otherwise mixed.
- (b) ≥ 1.5: concentrated. ≤ 1.2: spread. Otherwise mixed.
- (c) ≥ 0.60: context associated. ≤ 0.55: little association. Otherwise mixed.
- (c2) gain ≥ +0.03: combined ranking better. ≤ +0.01: no better than cosine. Otherwise mixed.

**How the readings map to next steps.**
- (a) Higher than random pairs → learn the fake density from the attacked graph.
- (b) Concentrated, or (c2) combined ranking better → a per-node share of fake edges.
- Neither → the cosine-only Bayesian model may already be close to as good as cosine allows.

**Text.** Node text cosines are read as a diagnostic; no edge weight is built.
## Diagnostic D2: training-node and degree features, written 2026-12-19 before any run

**Why.** D1 found inserted edges concentrated on a few nodes. About half of their endpoints are training nodes, which are only 4–5% of nodes, and endpoints have low degree. The node-context cosine added nothing over cosine. The learner chose to test the features D1 did not, before building a per-node Bayesian model.

**Design.** Descriptive only; `node_benchmark.py`, run on the same 30 graphs as D1 (each must reproduce Amendment 16's saved cosine AUC exactly).
- Features per undirected edge, using only what a defender sees (the attacked graph, the training set and its labels):
  - cosine;
  - the number of endpoints in the training set;
  - log(1 + degree) of the lower- and higher-degree endpoint, taken on the attacked graph;
  - whether both endpoints are training nodes with different labels.
- Feature sets: cos; cos + train; cos + degree; cos + train + degree; all.
- For each set, a two-fold cross-fitted logistic score, fitted with the true labels on half the edges and scored on the other half. This is a supervised linear benchmark, not a bound on every model.
- **Primary measure:** the inserted edges kept at the cutoff that keeps at least 95% of held-out real edges (ties can keep more; the recall achieved is reported), as a relative reduction against cosine alone on the same edges. A graph where cosine keeps no inserted edges has no defined reduction; it is left out and counted. AUC is also reported.

**Reading (per dataset, mean over 15 graphs, all features).** Reduction ≥ 25%: node features help. ≤ 10%: no real help. Otherwise mixed.

**What follows.** If node features help, the next step is a per-node Bayesian model, which must then face an adaptive attack that knows the prior, as tuned cosine does in Amendment 19. If they don't help, the per-node idea stops here.

**Caution, recorded before the run.** A training-node feature would work only because of where Metattack places its edits. An attacker aware of it could move its edits elsewhere.

## Amendment 20: a per-node Bayesian weight with a training-node prior, and a Metattack that avoids training nodes (family N), written 2026-12-19 before any run

**Why.** D2 found that 98.8% (Cora) and 98.3% (Citeseer) of Metattack's inserted edges touch a training node, against 9.6% and 6.9% of real edges. With cosine, a supervised benchmark using training endpoints kept 94-97% fewer inserted edges at 95% real recall. That benchmark was fitted with the true labels, so it does not show what a label-free model will reach. cosB gives every edge the same prior share of fake edges, so it cannot use this. This amendment tests a Bayesian weight whose share depends on the edge's training endpoints. It also tests whether the gain lasts when the attacker knows about the prior. D2 recorded the risk in advance: this signal is a habit of Metattack, and an attacker aware of the prior can avoid it.

**Learner decisions (2026-12-19).**
- Score: text cosine, as in cosB, so any change comes from the prior alone.
- Groups: the number of training endpoints (0, 1 or 2).
- Adaptive attack: Metattack barred from flipping any pair that touches a training node.
- Prediction recorded before the run: under the barred attack on Cora, cosN stays at least +1 point ahead of cos (test accuracy at 20%).

**Text exception.** Approved by the learner (2026-12-19). cosN reads node text through the cosine. It is a labelled text reference, as in Amendments 16 to 19, and no structure-only claim rests on it. The groups use only the training split's membership, never labels.

**Method (cosN).**
- The same mixture as cosB (`tune_weights.anchored_posterior`): real cosines follow Normal(m1, v1), and fake cosines follow the fixed anchor KDE f0 from random non-edge pairs.
- The change: each group g (0, 1 or 2 training endpoints) has its own real share pi_g with a Beta(1, 1) prior. m1 and v1 are shared by all groups. The Gibbs sampler, iteration counts, starting values and anchor are cosB's.
- P(real) is made monotone in the cosine within each group by isotonic regression, as in cosB.
- The weight mapping (floor, power, normalisation) and the SAGE settings are cosB's from Amendment 13 for that split; there is no new tuning.
- The model is fitted without labels, on whatever graph the victim trains on.
- Selfcheck: with every edge put in one group, cosN must equal cosB exactly. The grouped sampler takes the same scores, anchor and seed, in the same order, and makes its random draws in the same order as `anchored_posterior`.

**Part M: the original Metattack.** Every Amendment 16 Metattack graph on Cora and Citeseer at 20% and its clean graph (budget 0): 15 graphs per dataset, with the victims' training seeds. Each job stops unless its rebuilt cosine AUC equals the saved Amendment 16 value (tolerance 1e-9). plain, cos and cosB are read from the saved victim files.

**Part B: Metattack barred from training nodes.**
- The attacker's knowledge: the defence's rule, that edges at training nodes are suspect. It responds by never flipping a pair with a training endpoint.
- Code: a subclass of `vendor_meta`'s Metattack and MetaApprox whose `get_adj_score` sets every pair touching a training node to -1, after the source's filters. Eligible scores are min-shifted to at least 0, so a blocked pair can never win `argmax`, even in an all-zero tie. The run stops with an error if no eligible pair is left. vendor_meta.py is not edited.
- Everything else is Amendment 16 Part M's: Meta-Self, surrogate, splits, attack seeds (5 per split) and 20% of the undirected edges.
- Selfcheck, for both Metattack and MetaApprox: on a small graph, an empty block list reproduces the unbarred flips exactly; under the real block list, no flip touches a training node; and a forced all-zero score matrix still picks an eligible pair.
- Victims on every barred graph: plain, cos, cosB and cosN, with the Amendment 16 training seeds and settings. Descriptive arms: oracle (inserted edges weighted 0) and MLP.

**Tests (family N, one Holm adjustment over 6; two-sided paired t; points).** Per dataset, test accuracy at 20%:
- N1: cosN - cos, original Metattack.
- N2: cosN - cosB, original Metattack (does the per-node prior improve the Bayesian weight?).
- N3: cosN - cos, barred Metattack (does the gain survive an attacker who knows the prior?).

Verdicts follow Amendment 13. The guardrail is the same difference on the clean graph (budget 0, same seeds): mean >= -1 and lower CI > -2. All three tests share it, because both attacks start from the same clean graph.

**Readings.** "Useful" = an advantage with mean >= +1.
- "The prior helps against Metattack" if N1 is useful on both datasets.
- "The prior improves the Bayesian weight" if N2 is useful on both.
- "The prior survives the attacker who knows it" if N3 is useful on both.
- Fixed in advance: if N1 is useful but N3 is not, the gain is a counter to Metattack's habits, not a defence, and the per-node prior stops here.
- Attack disarmed: if plain's mean accuracy under the barred attack is within 2 points of its clean accuracy on a dataset, N3 on that dataset is reported as "barring disarms the attack; the prior is not tested there", whatever its verdict.
- N3 speaks only to this barred strategy, not to every attacker who knows the prior.
- The learner's prediction is scored separately on the Cora N3 mean.

**Descriptive only.**
- Attack strength given up: plain, cos and oracle accuracy under the barred attack against the original, by dataset and split.
- Under each attack, the fitted share per group, the share of flips that are insertions, the AUC of cosN and cos (real vs inserted), and inserted edges kept at 95% real recall.
- cosN - plain under both attacks, per-split means, and clean accuracy for every arm.

**Known limits.**
- The barred attack is one adaptive strategy. It removes the prior's signal but does not differentiate through cosN; its surrogate is still a GCN. A stronger attack aimed at cosN itself is not tested.
- Barring training nodes may weaken Metattack, because poisoning acts through the training loss. N3 then compares defences on a weaker attack; the plain and oracle drops are reported so this can be read.
- Evasion is not covered: a model fitted on the clean graph sees no fake edges, so its prior has nothing to act on.
- Seeds share 3 splits. Pubmed has no Metattack graphs (Amendment 16 gate).
- Settings are borrowed from cosB and may not suit cosN.

**Code.** A new wrapper, `STEM-GNN/scripts/vgae_weighting/node_prior.py`; no hashed file is edited. Cluster jobs: one selfcheck, 30 barred attack runs (GPU), 60 Part M cosN jobs (30 graphs x budgets 0 and 20), 30 Part B victim jobs, one analysis.

## Diagnostic D3: where the oracle's Metattack gap comes from, written 2026-12-20 before any run

**Why.** Under Metattack at 20%, the Amendment 16 oracle (inserted edges weighted 0, using the true flip records) reaches 63.6% on Cora against 81.8% clean; on Citeseer it reaches 74.3% against 75.9%. The cosN detection in Amendment 20 almost matches the supervised benchmark, but gives no established accuracy gain, so better detection alone looks unlikely to help.

How FixedWeightSAGE handles zero-weight edges: the neighbour average divides by the sum of the weights, so a weight-0 edge adds nothing to it. With degree normalisation, though, the average is multiplied by a "mass" = (sum of weights) / (number of edges). A node with many inserted edges has its neighbour term shrunk towards zero. Node normalisation sets this mass to 1.

The oracle's remaining gap to clean has two possible sources:
- this shrinkage;
- Metattack's edge removals (56 of 1056 flips on Cora, 4 of 845 on Citeseer, at 20%).

**Learner decisions.**
- Oracle decomposition plus the label-free arms with forced normalisation, descriptive only. No test family; any test of a label-free change needs a new amendment.
- All Metattack budgets (5–25%), plus budget 0.
- Prediction before the run: on Cora at 20%, node normalisation recovers more than 10 of the 18 points (oNode − oDeg > +10).

**Design.** `oracle_check.py`; one job per Amendment 16 Metattack graph of Cora and Citeseer and per budget (0, 5, 10, 15, 20, 25%): 30 × 6 = 180 CPU jobs. Every arm uses Amendment 16's victim seed, graph and settings.
- **oDeg:** the Amendment 16 oracle as it was (inserted edges weighted 0, degree normalisation, plain SAGE settings). It must reproduce the saved oracle accuracy; the gap is recorded and checked exactly in the selfcheck.
- **oNode:** the same weights with node normalisation (mass 1).
- **oRemoved:** plain SAGE on the attacked graph with the inserted edges deleted. This is mathematically the same model as oNode. The selfcheck compares their outputs before training; any difference in the jobs comes from floating-point summation order.
- **clean:** Amendment 16's budget-0 plain accuracy (inserted edges gone, removed edges back).
- **Label-free, descriptive (text arms, labelled references):** cos, cosB and cosN, each trained twice, with normalisation forced to degree and forced to node. The other settings are the arm's tuned ones (cosN uses cosB's, as in Amendment 20); they were tuned under one normalisation and are not retuned for the other, so this is a controlled contrast, not a tuned node-normalised arm. The scores use Amendment 16/20's seeds, so cosN at 20% must reproduce Amendment 20 when the forced normalisation matches its tuned one.
- **Per-node view (descriptive):** the oracle arms' accuracy on test nodes with at least one inserted edge, and on the rest. A graph where a group is empty is left out of that group's mean, and the number of graphs used is printed.

**Readings (per dataset, at 20%, paired over 15 graphs; graphs share 3 splits, so the split breakdown is shown).**
- Shrinkage cost S = oNode − oDeg. A bottleneck if mean ≥ +2 points with 95% CI lower bound > 0; not a bottleneck if the upper bound is < +1; otherwise unclear.
- Residual R = clean − oNode, descriptive. It includes Metattack's removals and any other effect of the changed graph, so it is not an isolated removal effect.
- The learner's prediction holds if Cora's S > +10.

**What follows, fixed in advance.**
- If S is a bottleneck, a label-free arm with node normalisation becomes a candidate for a new pre-registered amendment, with the clean guardrail and an adaptive attack.
- If not, the dilution hypothesis is dropped, and the oracle gap is reported as the residual R, descriptively.
- No reading here is a robustness claim. The oracle uses the attack's own records.

## Diagnostic D4: how much of the weighting gain comes from the order, written 2026-12-20 before any run

**Why.** D3 showed that the oracle's exact zeros gain a lot from node normalisation, while the label-free weights do not. cosN ranks inserted edges almost perfectly (AUC 0.996), but the layer reads weight values, not ranks. D4 measures how much of cosN's gain over plain SAGE (+8.7 points on Cora at 20%) depends on which edge gets which weight. It does this by destroying that order on purpose while keeping the weight values.

**Learner decisions.** Run both controls the learner proposed: shuffles, and a graded loss of order using noise (a dose-response). No prediction was recorded before the run.

**Design.** `shuffle_check.py`, descriptive only. Same 30 Amendment 16 Metattack graphs as D3 (Cora and Citeseer), at budgets 0 and 20%: 60 CPU jobs. Arms cosN and cos (text references), each with its tuned settings and normalisation, as in D3. Their scores use D3's seeds, so the unshuffled arm must reproduce D3 exactly.
- **real:** the weights as computed.
- **within-node shuffle:** each node's incoming weights are permuted among its own incoming edges. Each node's weight total, and so its degree mass, is unchanged; only which neighbour gets which weight changes. This breaks the symmetry w(u,v) = w(v,u).
- **global shuffle:** the weights of undirected edges are permuted across the graph, so the set of values is kept while the order and the per-node totals are destroyed.
- **dose-response:** key = rank of the weight / number of edges + sigma × Normal(0, 1), on undirected edges. The original sorted weight values are dealt out in key order. sigma = 0 is the real order; larger sigma moves towards the global shuffle. sigma ∈ {0.02, 0.05, 0.1, 0.2, 0.5}.
- **Repeats:** each random control is run 3 times per graph (seeds 52_000_000 onwards) and averaged per graph before pairing.

**Readings (per dataset and arm, at 20%; paired over 15 graphs; descriptive, no test family).**
- O = real − within-node: the value of the order inside each node's average.
- M = within-node − global: the value of the per-node totals (mass) the weights produce.
- U = global − plain: what weights carrying no edge information do.
- The dose-response table gives the mean AUC (weights, real vs inserted) and accuracy for each sigma.
  - Fixed reading: detection quality still pays near the top if real − (sigma = 0.02) ≥ +1 point with a 95% CI lower bound > 0.
  - Otherwise it is flat near the top, and the remaining loss is downstream of the ranking.
- Budget 0 rows show what the same controls cost on the clean graph.

No reading is a robustness claim, and none changes a pre-registered verdict.

## Diagnostic D5: two fixes for the mass bottleneck, written 2026-12-20 before any run

**Why.** D3 showed the oracle's exact zeros gain 12.9 points on Cora from node normalisation, while soft label-free weights lose with it. Two candidate fixes come from that:
- **(1) Hard cut:** the label-free version of the oracle. Edges below a P(real) cutoff get weight exactly 0.
- **(2) Trust mass:** the neighbour volume depends on how much trusted weight a node has, not on its headcount: mass = S / (S + kappa), where S is the node's total weight after the global mean rescale (so S is roughly "how many trusted friends"). This is the `trust_budget` form in adaptive_robustness/models.py.

**Learner decision.** Try both. No prediction was recorded before the run. The AI fixed the cutoffs and kappa values below before any run; none is tuned on these graphs.

**Design.** `mass_fix.py`, descriptive and exploratory. Same 30 Metattack graphs at budgets 0 and 20% (60 CPU jobs), D3's seeds and scores. Bases cosB and cosN (text references, P(real) from their posteriors), all with cosB's tuned SAGE settings, not retuned.
- **tuned:** the base as in D3 (must reproduce D3).
- **cut{tau}_node / cut{tau}_deg:** w = 1 if P(real) >= tau else 0, node or degree normalisation; tau ∈ {0.5, 0.9}. 0.5 means "the model says more likely real than fake".
  - As in every arm (and in the oracle oDeg), weights are divided by their global mean before training. Under degree normalisation, a cut arm's mass is therefore (node's kept fraction) / (graph-wide kept fraction), and can exceed 1 for lightly attacked nodes. This matches oDeg exactly, so cut{tau}_deg is oDeg's label-free counterpart. Under node normalisation, the rescale cancels.
- **cutsoft_node:** the tuned soft weight where P(real) >= 0.5, else 0; node normalisation.
- **trust{kappa}:** tuned soft weights with mass = S / (S + kappa); kappa ∈ {0.5, 1, 2}.
- **cut_trust:** w = 1[P(real) >= 0.5] with mass = S / (S + 1).
- **Reference (true flip records):** oTrust = inserted edges weighted 0, trust mass with kappa = 1, plain settings.

**Readings (per dataset and base, at 20%, paired over 15 graphs).**
- Each variant − tuned, with 95% CI, unadjusted, plus its budget-0 difference (clean cost).
- A variant is **promising** if its 20% difference is ≥ +2 with lower CI > 0, and its clean difference has mean ≥ −1 with lower CI > −2.
- With 9 variants × 2 bases × 2 datasets, a promising result is a lead for a pre-registered amendment with an adaptive attack, not a finding. A hard cutoff is a clear target for an attacker who knows it.
- Descriptive: share of inserted and real edges kept by each cutoff.

## Diagnostic D6: a plain cosine cutoff baseline for the hard cut, written 2026-12-20 before any run

**Why.** In D5, a hard cut at P(real) >= 0.5 with node normalisation brought cosN to 76.68% on Cora at 20% (oracle oNode 76.51). Pruning low-similarity edges is the idea behind GCN-Jaccard and GNNGuard. cosB's P(real) is monotone in the cosine, so its cut is already a cosine threshold chosen by the model; only cosN (per-group shares) can cut in a different order from cosine. D6 asks whether either Bayesian model adds anything over a plain cosine cutoff.

**Learner decision.** Run the plain cosine cutoff baseline before an adaptive attack. No prediction was recorded before the run. The cutoffs below were fixed by the AI before any run.

**Design.** `cos_cut.py`, descriptive. Same 30 Metattack graphs at budgets 0 and 20% (60 CPU jobs), D3's seeds and scores. Every arm uses 0/1 weights, node normalisation, and cosB's tuned SAGE settings, so only the set of kept edges differs. Text references. Cosine arms rank edges by the raw (unclamped) cosine, the order cosB was fitted on; whether match_cosB equals cosB's cut is recorded per graph.
- **q{5,10,15,20,25}:** drop the lowest q% of undirected edges by cosine (a model-free fixed fraction).
- **t0.1:** drop edges with cosine < 0.1 (GNNGuard's default threshold, for reference).
- **match_cosN / match_cosB:** drop the k lowest-cosine undirected edges, where k is the number cosN / cosB cut at P(real) < 0.5 on that graph.
  - match_cosB should equal cosB's cut up to ties (check).
  - cosN − match_cosN is the value of cosN choosing *which* edges at the same count, i.e. its training-node prior.
- **References:** cosN and cosB cut at 0.5 with node normalisation, retrained in the same job. They must reproduce D5 exactly.
- **Descriptive:** share of cut edges that are inserted, real edges kept, and overlap (Jaccard) between cosN's and match_cosN's cut sets.

**Readings (per dataset, at 20%, paired over 15 graphs).**
- **The Bayesian model adds over a plain cosine cutoff** if cosN's cut beats match_cosN *and* every q cutoff by ≥ +1 point with lower CI > 0, on both datasets.
- **No added value** if match_cosN or some q cutoff is within 1 point (upper CI of cosN − it < +1) on a dataset.
- Otherwise mixed.
- Choosing the best q after the fact favours the baseline, so this reading is conservative towards the Bayesian claim. Clean (budget 0) differences are reported for every arm.

## Diagnostic D7: does the cut adapt the count as the attack grows? Written 2026-12-20 before any run

**Why.** In D6, the best fixed fraction (q25) came within about 1 point of cosN's cut at 20% but cost about 3 points clean, and q10 failed under attack. That suggests the Bayesian cut's value may lie in choosing *how many* edges to cut for the graph in front of it. D6 saw only two budgets, so it could not test this. D7 runs the same arms at every budget.

**Learner decision.** Run the cut-versus-fixed-fraction comparison at every budget before an adaptive attack that knows the cutoff. The reading rules below were fixed by the AI before any run.

**Design.** `cut_sweep.py`, descriptive. All of D3's 180 graphs: 30 Cora/Citeseer Metattack graphs × budgets 0, 5, 10, 15, 20, 25%, one CPU job each. D3's seeds and scores. Arms, settings and edge ranking are exactly D6's (`cos_cut.keep_sets`): 0/1 weights, node normalisation, cosB's tuned SAGE settings, and raw-cosine order. Text references.
- **Arms:** q5–q25, match_cosN, cosN_cut, cosB_cut, with t0.1 and match_cosB carried along.
- **References:** plain SAGE (saved victim runs) and the oracle oNode (D3) at every budget.
- **Descriptive:** edges cosN cuts, inserted edges present, and inserted edges among cosN's cut, per budget.
- **Checks:**
  - Every job retrains tuned cosN with cosB's settings and must reproduce D3's run exactly.
  - At 0 and 20%, every arm must reproduce D6 exactly.

**Readings (per dataset, paired over 15 graphs, over budgets 0–25% including clean).**
- **No added value** if some fixed fraction q is within 1 point at every budget, meaning the upper CI of (cosN_cut − q) < +1 at all six budgets.
- **Adapts** if no q matches everywhere and every q trails cosN_cut at some *attacked* budget (5–25%): mean ≥ +1 with lower CI > 0. A clean-only loss does not count.
- Otherwise **mixed**.
- "The cut adapts the count" is claimed only if both datasets read **adapts**, and only relative to the tested fractions q5–q25.
- The best q chosen after the fact per budget is reported for reference. It favours the baseline and is not part of the reading.
- These are descriptive diagnostics with no multiplicity correction, against a non-adaptive Metattack on a surrogate GCN. An attacker who knows the cutoff is left to a later test.

## Diagnostic D8: a Metattack that knows the cutoff, written 2026-12-21 before any run

**Why.** D5–D7 found that cutting edges with P(real) < 0.5 (cosN, node normalisation) reaches the oracle on Cora at 20% and scales its count with the attack. All of that was against an ordinary Metattack, whose insertions mostly have low cosine. The attacker can't change node text, so an edge's cosine is fixed. The only way past the cut is to insert edges the model scores as real, or to delete real edges.

**Learner decisions.**
- **Threat model:** cut-aware Metattack (poisoning, the same pipeline as D3–D7).
- **Attacker knowledge:** it refits as it goes.
- **Budget:** 20% only.
- **Prediction:** on Cora the cut holds, within 2 points of its D7 score.

**Design.** `cut_attack.py`. The 30 Cora/Citeseer graphs of D3–D7 (3 splits × 5 attack seeds).
- **Attack:**
  - A16's Metattack: same surrogate, seed and settings, exact meta-gradients, 20% budget. The single change is that insertions are restricted.
  - Every 100 flips, the attacker refits the per-node Bayesian model (cosN: training-endpoint groups, `node_prior.grouped_posterior`) on its current graph, with its own seeds.
  - It may insert a pair only if P(real) ≥ 0.5 under that refit. A pair's P is the fitted monotone curve of its group (0, 1 or 2 training endpoints) read at the pair's cosine; a group with no edges falls back to the pooled curve. Deletions and re-insertions follow the same rule; deletions are always allowed.
  - The attacker uses the training labels, as Metattack does. It optimises against the surrogate GCN, not through the cut and SAGE. Its adaptivity is the restriction.
- **Victims (CPU):** each graph is attacked twice, once by the ordinary A16 Metattack (D7's graph) and once cut-aware. On each, the full pipeline runs: refit, cut, train with D3's seeds. Arms:
  - plain SAGE;
  - the oracle oNode (inserted edges removed);
  - tuned soft cosN;
  - cosN cut and cosB cut;
  - match_cosN and q25 (0/1 weights, node normalisation, cosB's settings, as in D6/D7).
- **Recorded:**
  - inserted and deleted edge counts;
  - how many inserted edges survive the defence's own refit and cut;
  - the attacker's P at insertion time;
  - flips at training nodes;
  - the attacker's fitted shares per refit.
- **Checks:**
  - On the ordinary graph, the cosN and cosB cuts must reproduce D7 exactly, and plain SAGE must reproduce the saved victim run.
  - Every cut-aware insertion must have attacker P ≥ 0.5 when made.
  - Edits must stay within budget.

**Readings (per dataset, paired over 15 graphs).** Δ = cosN cut on the ordinary graph − cosN cut on the cut-aware graph.
- **Holds** if the upper CI of Δ < +2.
- **Drops** if 2 ≤ mean Δ ≤ 10 with lower CI > 0.
- **Collapses** if mean Δ > 10.
- Otherwise **unclear**.

Also reported, descriptively:
- the cut's gain over plain SAGE on the cut-aware graph;
- plain SAGE on the ordinary vs the cut-aware graph, i.e. how much the restriction weakens the attack itself.

A cut that holds because the restricted attack is weak against every model is a different finding from one that holds while plain SAGE still falls.

**Limits.**
- Descriptive, with no multiplicity correction. Text references.
- One attack family, meta-gradients on a surrogate GCN. A stronger attacker could optimise through the cut and SAGE directly.
- Within each 100-flip chunk the eligibility mask is stale: a pair inserted late in a chunk was eligible under the previous refit. Each refit therefore records the share of earlier insertions that still pass, and the defence's own survival share is the outcome measure.
- Metattack on GPU is not bit-deterministic (as in A16).

## Diagnostic D8b: the same attack refitting every 10 flips, written 2026-12-21 before any D8 result

**Why.** In D8's selfcheck, the attacker's first 100 insertions were almost unrestricted: the clean-graph fit kept 96% of pairs. After its next refit, only 9% of those insertions still passed. A 100-flip refit interval may therefore favour the defence.

**Learner decision.** Run this follow-up if D8 holds. Pre-set trigger: D8 reads **holds** on at least one dataset. It is decided from the D8 analysis before any other D8 number is read.

**Design.** `cut_attack10.py` loads D8's code unchanged and sets only the refit interval to 10 flips, its own output folder and its own code hash. Everything else matches D8: graphs, seeds, budget, arms, checks.

**Readings.**
- D8's reading, on the refit-10 graphs, with the same thresholds: holds, drops, collapses or unclear.
- Also reported:
  - cut on refit-100 graph − cut on refit-10 graph, paired;
  - plain SAGE under both;
  - the share of inserted edges that survive the defence's cut, under both;
  - the still-passing share at the last refit, under both.
- If D8 holds and D8b does not, D8's hold depended on the refit interval, which is evidence against a shortage of real-looking edges, not proof of the mechanism.

## Diagnostic D9: a structure-only VGAE with test-node edges held out, written 2026-12-21 before any run

**Why.** The original VGAE weights were trained on the clean graph, including test-node edges, and their gain matched memorising that graph. The text cut (D5–D8) works, but reads text. D9 asks whether a VGAE that never trains on any test-node edge can drive the same Bayesian cut using structure alone, and whether it adds a second, independent check to the text cut.

**Learner decisions.**
- **Holdout:** test-node edges hidden entirely.
- **Setting:** poisoning, on the D3–D8 graphs.
- **Uses:** a structure-only cut, and a second check with the text cut.
- **Prediction:** on Cora under ordinary Metattack at 20%, the structure-only cut gains more than 10 points over plain SAGE.

**Design.** `vgae_holdout.py`, descriptive. 30 Cora/Citeseer graphs × 3 kinds (clean; ordinary Metattack 20%; D8's cut-aware Metattack 20%) = 90 CPU jobs. The cut-aware kind waits for D8.
- **The VGAE:**
  - It's `run.py`'s StructVGAE, unchanged: learned node vectors, GCN 64 → (μ, log σ) 32, 200 epochs, with no text and no labels.
  - It's trained on the received graph's edges that touch no test node; every job checks that none leaked.
  - It then encodes the full received graph, and an edge's score is the cosine of its endpoints' μ.
- **The Bayesian model:** node_prior's per-group model, with groups by number of training endpoints, fitted on that score. The fake density is the VGAE scores of 100,000 random non-edge pairs. Own seeds.
- **Arms** (0/1 weights, node normalisation, except plain SAGE):
  - **plain:** plain SAGE, plain settings, degree normalisation.
  - **oNode:** oracle, inserted edges removed.
  - **cosN_cut:** D7's text cut, cosB settings; reference.
  - **vgN_cut:** structure-only cut, P_struct ≥ 0.5, with plain SAGE's settings, so no text anywhere.
  - **both_cut:** keep only edges both cuts call real, cosB settings.
- **Recorded:** the AUC of the VGAE score and of P_struct (real vs inserted); inserted edges surviving each cut; real edges kept.
- **Checks:**
  - no VGAE training edge touches a test node;
  - on clean and ordinary graphs, the text cut reproduces D7 and plain reproduces A16 exactly;
  - on cut-aware graphs, both reproduce D8.

**Readings (per dataset, paired over 15 graphs).**
- **Structure-only:** G = vgN_cut − plain under ordinary Metattack.
  - Big gain: mean > +10 with lower CI > 0.
  - Some gain: mean ≥ +2 with lower CI > 0.
  - Little or none: upper CI < +2.
  - Otherwise unclear.
  - A clean guardrail (vgN_cut − plain on clean graphs: mean ≥ −1, lower CI > −2) is reported with it.
- **Second check:** both_cut − cosN_cut. "Adds" if mean ≥ +1 with lower CI > 0, read separately on ordinary and cut-aware graphs; its clean cost is reported.

**Limits.**
- Descriptive, with no multiplicity correction.
- Neither attack targets the VGAE; D8's attacker only knows the text cut. A gain from the second check is therefore against attackers blind to it.
- The structure-only arm uses no text, but its training-node groups use the list of training nodes (no labels), as cosN does.
- Test nodes' own learned vectors never get a training signal, because all their edges are held out. Their means come only from aggregating trained neighbours when the full graph is encoded. This is the price of the holdout, and part of what D9 measures.
- The analysis counts non-exact reproduction checks and flags any before the readings are used.

## Diagnostic D10: class-agreement evidence from a text-only MLP, written 2026-12-21 before any run

**Why.** D8 showed that the text cosine leaves room for fake edges that look real. A cut-aware attacker found them, moved the fitted share π, and cut accuracy by 17–20 points. D9 showed the honest structure-only VGAE barely detects inserted edges. D10 changes the evidence: an edge counts as harmful if its two endpoints are likely to be in different classes, not merely if it looks random. Amendment 17 tried predicted-class agreement before, but from GraphSAGE, which reads the attacked graph, under degree normalisation and an ordinary attacker only. D10 differs on all three: the class predictions come from a text-only MLP, which structure poisoning cannot change; edges are hard-cut under node normalisation; and an attacker that knows the cut is tested from the start.

**Text exception.** Approved by the learner (2026-12-21). The MLP reads node text, so every new arm is a labelled text reference. No structure-only claim rests on D10.

**Learner decisions.**
- Text exception approved, reference only.
- Two arms side by side: agreement inside the per-node Bayesian model, and a direct cut on agreement.
- Attacks: D7's ordinary Metattack graphs at every budget, plus a cut-aware attacker against each new arm (refits every 100 flips, 20% budget).
- **Prediction:** on Cora, under the cut-aware attacker, the class-agreement cut holds (within 2 points of its ordinary-Metattack accuracy).

**Evidence.** `class_cut.py`. For each graph, a text-only MLP (`stage2.fit_mlp`, the repository's MLP reference; seed base 52,000,000 + attack index) is trained on node text with the split's training labels; validation labels are used only for early stopping, as everywhere else. It never sees the graph, so its predictions are identical on clean and attacked versions of a graph. q_u = the MLP's class probabilities; training nodes keep their known one-hot labels (as in A17). Agreement s(u, v) = q_u · q_v, the probability that the endpoints share a class if the two predictions are independent.

**Arms** (0/1 edge weights, node normalisation, cosB's tuned settings, D3's training seeds, as in D6–D8):
- **agN_cut (arm A):** s replaces the cosine inside the per-node Bayesian model (`node_prior.grouped_posterior`: training-endpoint groups, random non-edge pairs scored with the same q as the fake side). Keep an edge if P(real) ≥ 0.5.
- **ag_cut (arm B):** keep an edge if s ≥ 0.5 ("more likely the same class than not"). There is no fitted share for the attacker to move.
- **References:** plain SAGE; the oracle oNode; cosN_cut (D7); match_agN and match_ag, which cut the same number of edges as each new arm but by lowest cosine, separating "which edges" from "how many".

**Attacks.**
- **Ordinary:** D7's 30 Cora/Citeseer graphs (3 splits × 5 attack seeds) at 0, 5, 10, 15, 20, 25%. 180 CPU jobs.
- **Cut-aware (GPU, 20%):** A16's Metattack with insertions restricted as in D8, once against each new arm (60 attacks). Against agN_cut, the attacker refits the Bayesian model on its current graph every 100 flips (own seeds) and may insert only pairs with P ≥ 0.5. Against ag_cut, the MLP does not depend on the graph, so the mask is fixed: it may insert only pairs with s ≥ 0.5. The attacker uses the same MLP as the defence (white-box, same seed), plus the training labels, as Metattack does. Deletions are always allowed.
- **Victims on the cut-aware graphs (CPU):** every arm is trained on both cut-aware graphs (30 jobs). So each arm is scored against the attack aimed at it and against the attack aimed at the other arm.

**Checks.**
- On ordinary graphs, cosN_cut must reproduce D7 exactly and plain SAGE must reproduce the saved A16 victim. A job reports any gap, and the analysis counts non-exact reproductions.
- Every non-original cut-aware insertion must have the attacker's score ≥ 0.5 when made. The selfcheck also requires at least one such insertion in its short attacks, and requires the attacker's dense agreement matrix to match the defence's per-edge agreement.
- Edits stay within budget.

**Readings (per dataset, for each of the two new arms, paired over 15 graphs).** Δ = new arm on the ordinary 20% graph − the same arm on the graph attacked against it. The reference arms' accuracies on both cut-aware graphs are reported descriptively. Holds: upper CI < +2. Drops: 2 ≤ mean ≤ 10 with lower CI > 0. Collapses: mean > 10. Otherwise unclear (D8's rule). The learner's prediction is scored on Cora for each arm.

**Descriptive only.**
- Each arm − cosN_cut and − plain at every ordinary budget.
- A clean-graph guardrail at budget 0: arm − plain must have mean ≥ −1 and lower CI > −2 (as in A13).
- Each arm's gain over plain on its own cut-aware graph, and plain SAGE on the ordinary vs the cut-aware graph.
- Detection: inserted edges surviving each cut, and real edges kept.
- The cut-aware attacker's eligible pair share.
- MLP test accuracy.
- With true labels, for analysis only: the share of real cross-class edges each cut removes, and the share of inserted edges that join different classes.

**Limits.**
- Descriptive, with no multiplicity correction. Text references.
- One attack family: meta-gradients on a surrogate GCN, with the cut acting only as a restriction. The attacker doesn't optimise through the MLP or SAGE, and it can't change text, so the MLP itself is not attacked. A feature or evasion attacker on the MLP is out of scope.
- A class-agreement cut also removes real cross-class edges by design, so a clean-graph cost is possible; the guardrail reports it.
- Within each 100-flip chunk, agN_cut's mask is stale (as in D8). ag_cut's mask is exact.
- The MLP's errors are correlated across an edge's endpoints, so s is not a calibrated probability.
- Metattack on GPU is not bit-deterministic.


## Diagnostic D11: a pipeline-aware evasion attack on the hard cuts, three datasets, written 2026-12-21 before any run

**Why.** Every attack on the cuts so far (D3–D10) was a Metattack aimed at a surrogate GCN; the cut acted only as a restriction. Pubmed had no attacked graphs. D11 closes two evaluation gaps: an attacker that optimises through the defence itself (cut + SAGE), and Pubmed. Settings are not retuned here: the learner chose to retune only the winning cut, after D10, on held-out attack seeds. A confirmatory test on fresh splits comes last.

**Learner decisions (2026-12-21).**
- Evasion first: reuse A16 Part A's weight-aware PRBCD/GRBCD suite.
- Gradients through the hard cut: a soft stand-in for the attacker, with graphs scored on the real hard cut; refit between rounds for the cuts that depend on the graph.
- Pubmed: the same evasion suite.
- **Prediction:** at 20%, the best cut is ahead of plain SAGE by ≥ 2 points on worst-node accuracy.

**Cells.** A16 Part A's 39 cells: (dataset, split, training seed); Cora 15, Citeseer 15, Pubmed 9. Same seeds (`seed_of("adapt", …)`), cell construction and settings (`best_settings`). Budget: 20% of undirected edges.

**Arms** (each trained once on the clean graph with its cut computed on the clean graph):
- **plain:** A16's plain SAGE (it must reproduce A16).
- **cosN_cut:** keep a pair if the per-node Bayesian P(real) on the text cosine is ≥ 0.5.
- **agN_cut:** the same with D10's class agreement.
- **ag_cut:** keep a pair if agreement ≥ 0.5.

The cut arms use node normalisation and cosB's settings, as in D6–D10. The MLP follows D10's recipe, with seed base 57,000,000 + the cell seed. All three cuts read text, so they are labelled text references. The per-node model is refit on any graph the defence receives, at test time. Its seeds are a deterministic function of the graph's edge set, so the attacker can simulate the defence exactly (white-box).

**Attacks** (`pipe_attack.py`; CPU):
- Each arm is wrapped so its cut is recomputed for any candidate edge list. The attack's edge mask m multiplies the 0/1 cut.
  - **Hard variant:** coefficient = cut × m.
  - **Soft variant:** the attacker optimises a smooth stand-in, coefficient = σ((score − 0.5)/0.05) × m (score = P(real) for cosN/agN, agreement for ag), which gives it a signal near the threshold. Every resulting graph is scored on the real hard cut. (A straight-through version, with the hard forward pass and a soft backward pass, was dropped before any run: at nodes whose every edge is cut, its gradient divides by about 1e-9.)
- A16's four attacks (PRBCD lr 1, PRBCD lr 10, PRBCD tanh margin, GRBCD) in both variants are aimed at each cut arm.
  - **cosN_cut and agN_cut:** two rounds. Round 0 attacks the cut fitted on the clean graph. Round 1 attacks the cut refit on round 0's most damaging graph, judged by the defence's own refit and the test accuracy the attacker can see. That's 16 attacks each.
  - **ag_cut:** its mask doesn't depend on the graph, so one round of 8 attacks.
  - **plain:** A16's four attacks with A16's seeds.
- Every attack must stay within budget.

**Scoring.** On the clean graph and on every attack graph aimed at any arm (union), each arm runs with the defence refit on that graph. **Worst-node accuracy** = the share of test nodes still right on the clean graph and on every graph, as in A16. Also reported:
- worst_own (only the arm's own attacks);
- clean accuracy;
- accuracy per attack;
- whether the hard or the soft variant was stronger.

**Checks.**
- plain's validation and clean test accuracy, and its accuracy on its own four attack graphs, are compared with A16. Gaps are counted, not fatal.
- Each wrapped cut model must match its trained model on the clean graph (gap < 1e-4).
- The score job's retrained models must match the attack job's validation accuracy.
- The selfcheck tests that the hard variant gives cut edges zero gradient and the soft stand-in a finite, nonzero one.

**Readings (per dataset and cut, paired over cells).** Δ = cut − plain on worst-node accuracy.
- **Ahead:** mean ≥ +2 and lower CI > 0.
- **Behind:** upper CI < 0.
- **Within:** the CI lies inside (−2, +2).
- Otherwise **unclear**.

The learner's prediction is scored per cut and dataset (right if ahead). No cut is named "best" after the fact. Descriptive: Δ on worst_own and on clean accuracy (the A13 guardrail).

**Limits.**
- Evasion only: the model is trained on the clean graph. D3–D10 were poisoning, so the numbers aren't directly comparable.
- Descriptive, with no multiplicity correction. Text references. The settings are borrowed (cosB's), not retuned.
- The refit is outside the attacker's gradient. It enters only through rounds, and two rounds may not be enough.
- PRBCD's relaxation is not a certificate: a stronger attack could exist.
- Pubmed has 9 cells, not 15.

## Diagnostic D12: a fake-edge model learned from the attacked graph, written 2026-12-22 before any run

**Why.** In D8 the cosine cut collapsed (Cora −20.30, Citeseer −16.88 points) against a Metattack that knew the 0.5 rule. Its fake side, f_fake, is a KDE of random non-edge cosines: a fixed curve the attacker can read. D12 replaces it with one learned from the graph the defence receives, and anchors the real side with data the attacker cannot touch.

**Learner decisions (2026-12-22).**
- Learn f_fake from the attacked graph (option A of four), with a per-node cap as a backstop.
- f_real is pinned by **same-label training pairs** (every two training nodes with the same label, linked or not). A count showed same-label training *edges* are too few (Cora 10–22, Citeseer 2–5, Pubmed 0–1 per split).
- f_fake is the **leftover** at the smallest share π that keeps it non-negative, with a **direction rule**: the fake share may not rise with cosine.
- π and the leftover are fitted per training-endpoint group (0, 1, 2), with one pooled f_real.
- The cap is tested both ways: the new cut alone, and with the cap.
- **Prediction:** against a cut-aware attacker that knows and refits the new model, the fix wins back most of the collapse (more than 10 of Cora's 20.3 points).

**Text exception.** Cosine reads node text, as in D3–D11. Every arm is a labelled text reference; no structure-only claim rests on D12.

**The model** (`leftover_cut.py`; it never reads flip records, and reads labels only for training nodes).
- Reference set R: the cosines of all same-label training pairs (i < j). It depends only on text and training labels, so it is identical on every version of a graph.
- For edge group g, pool the group's undirected edge cosines E_g (label 1, weight 1/|E_g|) with R (label 0, weight 1/|R|). Fit c(s) = P(edge | s), non-increasing in s, by weighted pool-adjacent-violators on unique cosines (ties pooled first).
- h(s) = (1 − c)/c, clipped to c ∈ [1e-6, 1 − 1e-6]. With balanced weights, c/(1 − c) = g_g(s)/f_real(s), where g_g = (1 − π_g)·f_real + π_g·f_fake is the density of the group's received edges (real and inserted mixed). So h estimates f_real/g_g, P(real | s) = (1 − π_g)·h(s), and h is non-decreasing (the direction rule: the fake share 1 − P does not rise with cosine). The smallest π_g keeping P ≤ 1 everywhere gives P = h / max h.
- P(real | s) = min(1, h(s) / h_95), where h_95 is h at the 95th percentile of the group's edge cosines. This is the smallest-π estimate with a finite-sample guard: the exact version divides by max h, and a top block holding only a few edges could push every other edge's P toward zero. So the top 5% of edges by cosine get P = 1 by construction. The reported fake share is π_g = mean of 1 − P over the group's edges.
- A group with fewer than 20 edges uses the pooled fit over all edges. Defence and attacker read the same curves, interpolated at a pair's cosine (computed from the same dense cosine matrix). The fit is deterministic: no seeds, no random pairs.
- Expected behaviour, stated before any run: real edges have higher cosine than same-label pairs, so on a clean graph the direction rule should flatten c and cut few edges. Insertions that add mass at low cosine relative to R raise c there and get low P.

**Arms** (0/1 weights, node normalisation, cosB's settings, D3's training seeds, as D6–D10):
- **lpN_cut:** keep an edge if P(real) ≥ 0.5.
- **lpN_cap:** the same, but each node may lose at most ⌊deg/2⌋ of its edges, using degree in the received graph. Its allowed cuts are its lowest-P edges with P < 0.5. An edge is cut only if both endpoints allow it, so no node loses more than half its edges. A node's allowance is consumed in one total order, (P, cosine, pair id), by every candidate whether or not the other endpoint allows it; the attacker's eligibility rule uses the same order.
- **References:** plain SAGE; oracle oNode; cosN_cut (D7 and D8).

**Attacks (Cora, Citeseer; D8's 30 graphs, 20%).**
- **Ordinary:** D7's Metattack graph at 20%, plus the clean graph.
- **Cut-aware (GPU), once against each new arm (60 attacks):** D8's loop. A16's Metattack, restricted only by the survival mask, as in D8 (D8 did not bar training nodes; R is built from pairs, so edits at training nodes cannot change it). Every 100 flips the attacker refits the new model on its current graph (exact: the fit is deterministic) and may insert only pairs that would survive.
  - Against lpN_cut: P ≥ 0.5.
  - Against lpN_cap: P ≥ 0.5, or the cap at either endpoint would restore the pair. That is, its rank among that endpoint's sub-0.5 edges, after insertion, is at or above ⌊(deg + 1)/2⌋.
  - Deletions are always allowed. The mask is stale within each chunk, as in D8.
- **Victims (CPU, 30 jobs):** every arm on the clean graph, the ordinary 20% graph and both cut-aware graphs.

**Checks.**
- Selfcheck on synthetic data: weighted PAVA is non-increasing, ties share a value, and block means are preserved. With f_real ~ N(0.6, 0.1²) and 20% fakes at N(0.2, 0.1²), P is non-decreasing with a maximum of 1, and the fitted fake share is within 0.1 of 0.2.
- On a real graph:
  - The attacker's dense P matches the defence's per-edge P.
  - The cap never removes more than half a node's edges, and keeps a superset of lpN_cut's edges.
  - Single-pair insertions that the cap-aware eligibility rule passes really survive the refit cap.
- Reproduction:
  - plain must match A16 and cosN_cut must match D7 on the ordinary 20% graph.
  - cosN_cut on D8's cut-aware graph must match D8's saved accuracy.
  - Gaps are counted, not fatal.
- Short attacks (200 flips) against both arms must make at least one insertion, each eligible when made.

**Readings (per dataset and new arm, paired over 15 graphs).**
- **Win-back** W = the arm on its own cut-aware graph − cosN_cut on D8's cut-aware graph (same base graph).
  - MOST: mean > +10 and lower CI > 0.
  - SOME: +3 ≤ mean ≤ +10 and lower CI > 0.
  - LITTLE: upper CI < +3.
  - Otherwise UNCLEAR.
- **The learner's prediction** is scored on Cora for each arm: right if MOST.
- **Descriptive:**
  - D8's hold / drop / collapse rule on Δ = ordinary 20% − own cut-aware.
  - The clean guardrail vs plain (mean ≥ −1, lower CI > −2).
  - Each arm − cosN_cut on the ordinary 20% graph.
  - Each arm − plain on its own cut-aware graph.
  - Detection: inserted edges surviving, real edges kept, edges cut.
  - Fitted π per group.
  - The attacker's eligible pair share.

**Limits.**
- Descriptive, with no multiplicity correction. Text references.
- One attack family: meta-gradients on a surrogate GCN, with the cut acting only as a restriction (as D8).
- The cap-aware rule ignores within-chunk interactions (several insertions at one node).
- Fakes that look exactly like same-label pairs are undetectable by design. The direction rule lets high-cosine fakes pass, and this test measures how much that costs.
- R is small on Pubmed (about 570 pairs), and Pubmed is not tested here.
- Metattack on GPU is not bit-deterministic.

### D12 amendment A (2026-12-22, before any full run): a nearest-neighbour anchor for f_real
**Why.** The D12 selfcheck and a read-only check on all 30 graphs (clean and D7's ordinary 20% graphs only, no attacks run) showed the all-pairs anchor sits far below real edges. Median real-edge cosine exceeds the same-label pairs' median by +0.17 (Cora) and +0.29 (Citeseer). On the ordinary 20% graphs, 35% / 48% of insertions survived the cut (cosN about 2%). No cut-aware attack had been run.

**Learner decisions (2026-12-22).**
- Anchor R = for each training node, the cosine to its k most similar same-label training nodes; pairs deduplicated, ties broken by node index. Text and training labels only.
- k ∈ {1, 2, 3, 5} is chosen on **Pubmed's** three clean graphs (Pubmed is not in D12's test): the k with the smallest mean two-sample KS statistic between R's cosines and all real-edge cosines, ties to the smaller k. The learner first chose calibration on attack seed 0, then switched to Pubmed after the leak was raised (all attack seeds of a split share one clean graph).
- The calibration is recomputed deterministically in every job and recorded. One k serves both Cora and Citeseer.
- **Prediction (descriptive, scored per dataset):** on D7's ordinary 20% graphs, 5–20% of inserted edges survive lpN_cut.
- Everything else in D12 is unchanged: model, arms, attacks, readings, and the MOST/SOME/LITTLE win-back prediction.

**Limits.** k is fitted on a different dataset (60 training nodes, 3 classes), so it may not transfer. The anchor still comes from 20 training nodes per class.

## Diagnostic D13: the group-0 anchor for f_real, written 2026-12-22 before any run

**Why.** D12's k-NN anchor (k = 1 same-label training pairs, chosen on Pubmed) made the model believe about 17% of clean Cora edges are fake, so lpN_cut failed the clean guardrail on Cora (−2.02). A read-only check (no training, run before this section was written; script `scratch_checks/g0_check.py`) found that edges with no training endpoint ("group 0") look like the true real edges of groups 1–2 (median gap −0.001..+0.013, mean KS 0.05–0.09 on clean, Metattack, D8 and lpN-aware graphs) and that ordinary attacks put few fakes there (1–2%). A second preview of a pooled curve for group 0 added real-edge loss and caught almost no group-0 fakes on the cut-aware graphs, so the learner chose to run without it.

**Learner decisions.** Anchor = all group-0 edges of the received graph, as received (no trimming). No special curve for group 0. Graphs: reuse D12's clean, Metattack (20%), D8 cut-aware and lpN-aware graphs, plus a new cut-aware attack against the g0 rule. Primary reading: the clean guardrail. Predictions: Cora's clean guardrail passes; the g0-aware attacker puts under 30% of its inserted edges in group 0.

**Model (g0_cut).** On the received graph, R = the text cosines of all undirected edges with 0 training endpoints. Everything else is D12's model unchanged (`leftover_cut.fit_model`: per-group weighted PAVA of P(edge | s) against R, h = (1 − c)/c, P = min(1, h/h_95), groups with fewer than 20 edges use the pooled curve). Keep edges with P ≥ 0.5; 0/1 weights, node normalisation, cosB's settings, D3's seeds. Known by construction: group 0's own curve compares group 0 with itself, so its edges get P ≈ 1 and are essentially never cut (fitted group-0 fake share 0.000 in the check). If a graph has fewer than 20 group-0 edges the job stops.

**Arms.** plain, oNode, cosN_cut, lpN_cut (D12, k-NN anchor; references), g0_cut.

**Graphs.** clean; meta (D7's ordinary 20%); d8aware (D8's cut-aware graph); aware_lpN (D12's attack on lpN_cut); aware_g0 (new): D8's loop against g0_cut: Metattack (DeepRobust, 20% budget, same surrogate and seeds as D12), the attacker refits the g0 model on its current graph every 100 flips and may only insert pairs whose dense P ≥ 0.5 (deletions unrestricted; training nodes not barred, as in D8 and D12). 30 graphs (15 Cora, 15 Citeseer), 30 GPU attack jobs, 30 CPU victim jobs.

**Checks (selfcheck, before submitting).** The anchor equals the group-0 edge cosines; dense P equals per-edge P; the fit is deterministic; on graph 0 the reference arms reproduce D12's saved victim values on clean, meta, d8aware and aware_lpN (within `oc.EXACT`); a 200-flip g0-aware attack makes at least one insertion and every insertion is eligible when made. Full run: the same reproduction on every graph; any non-exact check is printed before the readings.

**Readings.**
- Primary, per dataset: clean guardrail g0_cut − plain on clean graphs, MET if mean ≥ −1 and lower CI > −2 (`be.guardrail`).
- Secondary: win-back = g0_cut on aware_g0 − cosN_cut on d8aware (MOST > +10 with lower CI > 0; SOME +3..+10 with lower CI > 0; LITTLE upper CI < +3; else UNCLEAR); ordinary − own aware with D8's rule (HOLDS hi < 2; COLLAPSES mean > 10; DROPS 2..10 with lo > 0); own aware − plain; g0_cut − lpN_cut on clean and meta.
- Descriptive: detection (edges cut, inserted surviving, real kept) for the cut arms on every graph; share of the attacker's fresh insertions with 0 training endpoints for meta, d8aware, aware_lpN and aware_g0 (prediction scored on aware_g0 per dataset: under 30%).

**Limits.** Text cosine is a reference score (approved exception), not structure-only. Descriptive diagnostic on 15 graphs per dataset; Pubmed not tested. The anchor is computed from the attacked graph, so an attacker can contaminate it; aware_g0 measures that only for a Metattack-style attacker with refits every 100 flips.

## Diagnostic D14: an adaptive attack on the plain/STRG validation switch, written 2026-12-23 before any run

**Question.** Does the validation switch between plain GraphSAGE and STRG survive a Metattack that spares validation?

**Background (read-only checks, scratch_checks/sw_report.txt and par_report.txt).**
- The switch keeps plain or STRG (k chosen on validation from 20/40/80/160/all), whichever has the higher TRUE validation accuracy (tie → plain).
- On ordinary Metattack it picked STRG on 15/15 graphs per dataset; switch with tuned k: Cora 78.71, Citeseer 75.41.
- Ordinary Metattack's objective covers every non-training node, validation included (`metattack_sage.build_attack`, `idx_unlabeled = ~train`).

**Design (script `switch_attack.py`, a wrapper; no hashed file edited).**
- Graphs: D12's 30 (15 Cora, 15 Citeseer); budget `ms.PRIMARY` = 20%; Amendment 16's surrogate, seeds and inner training (training labels only).
- Attacks, each a subclass of the vendored Metattack with only `attack_loss` replaced:
  - **sa1:** loss on test nodes only (surrogate self-training labels).
  - **sa2 (primary, strong attacker):** test-node loss minus MU × validation loss with the TRUE validation labels; MU = 1, fixed.
  - **rand:** random node-pair flips at the same budget (control; seed 47,000,000 + graph index).
- The attacker never sees test labels. SA-3 (no flips at validation nodes), the weak attacker and an MU sweep are not run (learner's choices).
- Victims (CPU, D3-style seeds as in the read-only checks): plain, STRG at every k, k chosen on validation, the switch; on meta, sa1, sa2 and rand graphs of the same graph index. Also recorded: the share of inserted edges touching training, validation and test nodes, and the surrogate's validation/test accuracy at the end of each attack.

**Readings (per dataset, primary = sa2; d = switch on sa2 − switch on ordinary Metattack, paired over 15 graphs, `an.paired`).**
- **FOOLED:** the switch keeps plain on ≥ 8/15 graphs and its mean accuracy is below the text MLP's.
- **STRG HIT:** the switch keeps STRG on ≥ 8/15 and STRG's mean drops by more than 2 points (paired, sa2 − meta).
- **HOLDS:** mean d > −2 and the interval's lower end > −4.
- Checked in that order; otherwise **MIXED**.

**Learner's prediction (2026-12-23, before any run):** Cora HOLDS.

**Limits.** One budget; exact Metattack only (Cora, Citeseer); the attack uses Metattack's linearised GCN surrogate, not the GraphSAGE victims; validation labels are also used for early stopping; descriptive, not a confirmatory test.

## Diagnostic D15: an attack aimed directly at STRG, written 2026-12-23 before any run

**Question.** D14 showed that STRG barely moves when the attack targets the switch. Does STRG hold when the attacker optimises against STRG's own training set?

**Threat model (strong, white-box on the defence).** The attacker knows that STRG trains GraphSAGE only on the text MLP's top-k pseudo-labels per predicted class among test nodes. It can recompute the exact MLP probabilities (`class_cut.class_probs`; text features are public), and so the exact pseudo-labelled set. It never sees test labels.

**Design (script `strg_attack.py`, a wrapper around D14's `switch_attack.py`; no hashed file edited).**
- Graphs: the same 30 (15 Cora, 15 Citeseer). Budget `ms.PRIMARY` = 20%. Amendment 16's surrogate and seeds.
- Each attack is a subclass of the vendored Metattack with `attack_loss` replaced:
  - **Inner training:** the linearised surrogate trains on STRG's set: test nodes selected by the MLP, labelled with the MLP's predictions. Training labels are not used, which matches STRG.
  - **Outer loss:** nll on all test nodes against the clean surrogate's predictions. This is Metattack's self-training label; the surrogate was fit on the true training labels.
  - **st80:** k = 80 per class.
  - **stall (primary):** k = all, i.e. every test node carries its MLP label. Validation picks k = all most often.
- Label vector given to the attack: surrogate predictions everywhere, true labels on training nodes, MLP predictions on the selected nodes. No true test or validation label enters.
- Victims (CPU), each on the meta, st80 and stall graphs of the same graph index, exactly as in D14:
  - the text MLP;
  - plain;
  - STRG at every k;
  - k chosen on validation (strg_kv);
  - the switch.
- Also recorded:
  - the share of insertions that touch training, validation, test and selected nodes;
  - the surrogate's end-of-attack accuracy.

**Readings (per dataset; primary = stall; d = strg_kv on stall − strg_kv on Metattack, paired over 15 graphs).** Checked in this order:
- **BROKEN:** strg_kv's mean is below the text MLP's mean.
- **HIT:** mean d < −2.
- **HOLDS:** mean d > −2 and the lower end of the interval > −4.
- Otherwise **MIXED**.

st80 and the switch are reported but not read.

**Learner's prediction (2026-12-23, given while the selfcheck was queued, before any result):** Cora HOLDS.

**Limits.**
- One budget only.
- The surrogate is Metattack's linear GCN, not GraphSAGE.
- Hard pseudo-labels are fixed during the attack, so the MLP cannot be attacked by edge flips.
- The attacker does not mimic the validation choice of k.
- Descriptive.

## Diagnostic D16: an adaptive attack on the 3-way vote, written 2026-12-24 before any run

**Question.** The 3-way vote has the best worst case among the combination rules on both datasets (Cora 76.60, Citeseer 72.63; worst kind st80/stall). Does it hold against an attacker who knows the vote?

**Threat model (white-box on the defence).**
- The attacker knows the rule: per test node, majority of plain GraphSAGE, STRG and the text MLP; if all three differ, STRG.
- It knows the MLP's exact predictions: text features are public and edge flips cannot change them.
- It never sees test or validation labels. It uses the clean surrogate's predictions (LS) as its guess of the truth, as Metattack does.

**Why this objective.**
- The vote returns STRG's label unless plain and the MLP agree against STRG.
- On a test node where the MLP is wrong, the vote is wrong as soon as STRG is wrong, and no rescue is possible. Making STRG copy the MLP's wrong label also lines it up with plain whenever plain copies the MLP.
- On a node where the MLP is right, the vote fails only if STRG is wrong and plain does not agree with the MLP.

**Design (script `vote_attack.py`, a wrapper around D15's `strg_attack.py`; no hashed file edited).**
- Graphs: the same 30 (15 Cora, 15 Citeseer). Budget `ms.PRIMARY` = 20%. Amendment 16's surrogate and seeds.
- **Inner training:** as D15 stall. The linear surrogate trains on STRG's set: every test node, labelled with the MLP's prediction.
- **Outer loss (maximised):** a sum over test nodes, divided by the number of test nodes.
  - Nodes where MLP = LS (R): + nll against LS, which pushes STRG off the likely truth.
  - Nodes where MLP ≠ LS (W): − nll against the MLP label, which pulls STRG onto the MLP's likely-wrong label.
- **Victims:** computed by the read-only check `scratch_checks/abc_check.py` (kind `vatk`), so the vote and the new A/B/C rules share one code path with the other attack kinds.
  - Members: plain, STRG (k on validation), the MLP, the vote.
  - Also reported: the ensemble votes (B, C) and label-free λ (A) on the same flips.

**Readings (per dataset; d = vote on vatk − vote on stall, paired over 15 graphs).** Checked in this order:
- **BROKEN:** the vote's mean is below the text MLP's mean.
- **HIT:** mean d < −2.
- **HOLDS:** mean d > −2 and the lower end of the interval > −4.
- Otherwise **MIXED**.

The vote against st80, STRG alone and plain are reported but not read.

**Learner's prediction (2026-12-24, given while the selfcheck was queued, before any result):** Cora HOLDS.

**Limits.**
- One budget and one objective.
- The surrogate is Metattack's linear GCN, not GraphSAGE.
- The attacker does not model plain separately: one surrogate, trained on STRG's set.
- LS is only a proxy for the truth.
- Descriptive.

## Diagnostic D17: an adaptive attack on voteD (the 5-seed-MLP vote), written 2026-12-24 before any run

**Question.**
- voteD = vote(joint_ens, strgD_ens, mlpD), where mlpD is the mean of 5 text MLPs.
- It had the best Citeseer worst case in the post-D16 check: vatk 71.33 vs voteC 70.91, +0.42 [+0.03, +0.81].
- That attack was built against the original single MLP. Does the gain survive an attacker who knows mlpD?

**Threat model and design (script `d17_attack.py`, a wrapper around D16's `vote_attack.py`; no hashed file edited).**
- **Same as D16 (vatk), except the MLP is replaced by mlpD everywhere:**
  - mlpD is recomputed exactly as in `scratch_checks/def_check.mlp_ensemble`: `stage2.fit_mlp`, seeds `52_000_000 + ai + 1_000_003 s` for s = 0..4, mean softmax, training nodes one-hot.
  - The inner training labels on every test node are mlpD's predictions.
  - M = mlpD's predictions.
  - R and W are split by mlpD against LS.
- Graphs, budget (`ms.PRIMARY` = 20%) and the surrogate are the same as D16. No true test or validation label enters the attack.
- **Victims:** scored by `scratch_checks/d17_check.py`, which runs `def_check.one_task` unchanged on the new flips (kind `datk`). Every post-D16 arm is therefore scored by the same code.

**Readings (per dataset; d = voteD on datk − voteD on vatk, paired over 15 graphs).** Checked in this order:
- **BROKEN:** voteD's mean is below mlpD's mean.
- **HIT:** mean d < −2.
- **HOLDS:** mean d > −2 and the lower end of the interval > −4.
- Otherwise **MIXED**.

Also reported:
- voteD − voteC on datk;
- the other arms.

**Learner's prediction:** not asked. The learner predicted the abstention check run alongside this one.

**Limits.**
- One budget, one objective, the linear surrogate. These are D16's limits.
- The attack does not target strgD_ens's seed ensemble beyond the shared labels.
- Descriptive.

**D17 amendment, 2026-12-25, before any attack ran.** The first selfcheck (job 35918874) crashed before producing any output: the selfcheck's reference MLP was fitted inside `torch.no_grad()`. The fix fits it (and, defensively, each mlpD member) under `torch.enable_grad()`. The method, seeds and reading are unchanged; the file sha changes from 9e92df17375d7226. The attack outputs carry the runtime hash of the fixed file.

## Finding, 2026-12-25: the text MLP's confidence is not comparable across graphs
On 16 of the 30 graphs the text MLP's softmax is near flat (every test node's top probability is below 0.5) while its argmax stays accurate; the checkpoint picked on validation is an early epoch there. Consequences: abst_check's t = 0.5 selection kept 0 test nodes on those graphs and its STRG trained label-free (that abstention result is void); the post-D16 confidence-bin breakdown and the gate's c* mixed flat and peaked graphs. Shares based on the MLP's argmax (85–90% of net extra errors on MLP-wrong nodes) are unaffected. Rerun with a within-graph confidence rank: scratch_checks/rank_check.py (X = 0.5 fixed; learner's prediction for Cora vatk abstR − voteC, recorded before the run: "Gain > +1").

## Diagnostic D18: an adaptive attack on voteQ (the Qwen-feature vote), written 2026-12-25 before any run
**Question.** abst_check found voteQ (vote(joint_ens, strgQ_ens, mlpQ), with mlpQ the text MLP on [text features, L2-normalised Qwen2.5-1.5B features]) above voteC on Cora under D16's attack. D16 aimed at the plain MLP. Does voteQ's advantage survive an attacker who aims at mlpQ?
**Attack.** `d18_attack.py`: D16's vote-aware Metattack (same surrogate, budget, outer loss) with mlpQ's predictions as the inner labels on every test node and as M; R / W split by mlpQ. No true test or validation label enters. Qwen features enter only through mlpQ; the graph is never built from text. Cora first (15 graphs); Citeseer only if its Qwen features show a non-adaptive gain (qwen_check.py).
**Victims.** `scratch_checks/d18_check.py`: def_check.one_task unchanged plus mlpQ / strgQ_ens on the attacked graph.
**Reading.** d = voteQ(qatk) − voteQ(vatk), paired over the 15 graphs. BROKEN if voteQ(qatk) < mlpQ(qatk); HIT if mean d < −2; HOLDS if mean d > −2 and the lower end > −4; else MIXED. Also reported: voteQ − voteC under qatk.

**Correction, 2026-12-25 (after rank_check).** The finding above said 16 of 30 graphs; the strict count (every test node's top probability below 0.5) is 11 of 30 (5 Cora, 6 Citeseer). Four more graphs have at most 26 test nodes above 0.5, which is why the absolute cutoff failed on about half of them.
**rank_check result.** Cora vatk abstR − voteC +0.47 [−0.57, +1.52], 7/12 wins: the learner's "Gain > +1" is WRONG (band "Small"). No abstention variant beats voteC reliably on either dataset; on Citeseer abstR is below voteC under every kind (only meta's interval excludes zero). The rank gate on Cora (g* 0.4) gives clean +1.22, vatk +0.48, sa2 −1.25; on Citeseer g* = 0 (same as voteC). The vote's net extra errors under vatk vs stall sit in the less-confident half of nodes: 82.9% (Cora), 97.1% (Citeseer). Full report: rank_abstention_analysis.txt.

**D17 result, 2026-12-25.** HOLDS on both datasets: d = voteD(datk) − voteD(vatk) = +0.28 [−0.14, +0.70] (Cora), −0.18 [−0.52, +0.17] (Citeseer). voteD − voteC: Cora +0.47 [+0.10, +0.85] under vatk vs +0.13 [−0.11, +0.37] under datk; Citeseer +0.24 [−0.15, +0.64] vs −0.29 [−0.66, +0.09]. The 5-seed MLP's small edge does not survive an attack aimed at it, but the vote's level does not fall either. Under datk voteC, voteD and voteLP span 76.75–76.95 (Cora) and 70.97–71.26 (Citeseer). Full report: d17_attack_analysis.txt.

**Qwen features, non-adaptive result, 2026-12-25.** Citeseer: mlpQ − mlp +0.95 [−0.23, +2.14] (Cora +2.89 [+1.69, +4.09]). voteQ − voteC crosses zero under every kind except vatk: Citeseer +1.27 [+0.37, +2.16], Cora +1.06 [+0.28, +1.83]. Worst case Citeseer voteQ 72.18 vs voteC 70.91. Hypothesis to be tested by D18, not shown: D16 pulls the GNN toward the plain MLP's mistakes, so a different text member may escape that targeting. Reports: abst_qwen_cora_analysis.txt, qwen_citeseer_analysis.txt.

**D18 result, 2026-12-25 (Cora).** HOLDS: d = voteQ(qatk) − voteQ(vatk) = −0.71 [−1.52, +0.09], 3/15 wins; voteQ(qatk) 76.62 vs mlpQ 72.86. voteQ − voteC falls from +1.21 [+0.49, +1.92] (vatk) to +0.30 [−0.25, +0.84] (qatk); voteC is unchanged (+0.20 [−0.50, +0.89]). Most of the Qwen vote's non-adaptive edge came from the attack not being aimed at mlpQ. In both D17 and D18 the variant's edge over voteC is smaller under the attack aimed at its text member (voteD's level rose 76.61 → 76.88; voteQ's fell 77.34 → 76.62). Citeseer D18 not run. Full report: d18_attack_analysis.txt.

## Checks after D18, written 2026-12-26 before any run (scratch_checks/robust_check.py, budget_check.py)
**Why.** Every vote variant ends at about 76–77 (Cora) and 71 (Citeseer) once attacked; the damage reaches the GNN members through inserted edges on the MLP's least-confident nodes. These checks change how the GNN members use structure, not the combination rule.
- **A. Fixed-share SAGE (structure only).** Each layer h' = W[(1 − B) h_i + B · mean of neighbours] with one shared W, B = 0.5 fixed: neighbours carry at most half of each layer's input however many edges are inserted. The learner chose a structure-only aggregator over Soft Median / trimmed mean, because those set neighbour influence from text-derived embeddings (against the standing no-text-edge-weights rule). Learner's prediction, recorded before the run: the vote's worst case on Cora under an attack built against it → "Gain > +1". Interim reading: vote_fs − voteC under vatk (vatk is not aimed at fs; an fs-aware attack follows only if fs helps).
- **B. Random edge-drop at inference.** Unchanged training and checkpointing (full graph); the k / (k, λ) choice and all reported predictions use the mean softmax over 30 random subgraphs keeping each undirected edge with probability 0.5 (fixed).
- **C. Smoothed pseudo-labels.** On selected test nodes in the MLP's less-confident half (within-graph rank), target (1 − E) one-hot + E / C, E = 0.5 fixed.
- **D. Budget sweep.** def_check victims on the first 5% and 10% of flips of the 20% meta, sa2, stall and vatk attacks. All pick flips greedily one at a time, so these are prefixes of the 20% runs, not separately optimised smaller attacks.
All members are rebuilt as def_check (k and (k, λ) on validation, 5 seeds); reported on the 12 non-seed-0 graphs per dataset. Text is model input only.

**Results, 2026-12-26 (Codex fact-checked).**
- **A fixed-share SAGE:** worse. Cora vote_fs − voteC −0.84 (st80), −0.77 (stall), −0.69 [−1.17, −0.20] (vatk); Citeseer stall −1.31. Learner's prediction "Gain > +1" WRONG (interim reading; no fs-aware attack run since fs does not help).
- **B edge-drop at inference:** better on both, no clean cost. Cora st80 +0.52, stall +0.59, vatk +0.44 (intervals above zero), clean −0.03; worst 76.72 vs 76.29. Citeseer clean +0.28, vatk +1.44 [+0.72, +2.16], stall +1.13; worst 72.35 vs 70.91. Not adaptive: no attack has yet modelled the random edge-drop.
- **C smoothed pseudo-labels:** small; only Cora stall +0.53 and Citeseer vatk +0.79 exclude zero. Worst 76.68 / 71.70.
- **D budget sweep (prefixes):** at 5–10% the stall / vatk prefixes barely move plain GraphSAGE on Cora, and voteC is not reliably above plain there (it costs 1.6 on clean Cora); voteC's large margins at small budgets come from Metattack and sa2. On Citeseer voteC stays about 1 point above plain under stall / vatk at 10%.
Reports: robust_members_analysis.txt, budget_sweep_analysis.txt.

## D19 and the edge-drop follow-up (written before the run, 2026-12-26)

**Why.** Edge-drop at inference (robust_check B) was the only member change that helped (Citeseer vatk +1.44 over
voteC), but no attack so far knew about the random drops. Randomised defences are known to look stronger until the
attacker optimises against their expected output (EOT, Athalye et al. 2018), so B is not counted until it faces one.

**A. D19 attack** (`STEM-GNN/scripts/vgae_weighting/drop_attack.py`, sha256 prefix cb26251971054690 before the selfcheck). D16's
vote-aware Metattack (same M, R, W, LS, stall inner training, 20% budget, linearised GCN surrogate) with one change: the
outer loss uses the mean softmax over 8 random subgraphs of the modified graph, drawn fresh for every flip, each keeping
every node pair with probability 0.5 (symmetric dense mask, so an inserted edge survives as often as a real one).
Inner training stays on the full graph, as in the defence. Kind "eatk"; 30 graphs.
Reading (as D16-D18, all 15 graphs per dataset): d = vote_drop05(eatk) - vote_drop05(vatk); BROKEN if vote_drop05 falls
below the MLP under eatk; HIT if mean d < -2; HOLDS if mean d > -2 and lower end > -4; else MIXED.
Learner's prediction (Citeseer, vote_drop05 - voteC under eatk, 12 evaluation graphs): "Shrinks to 0 to +1".

**B. Edge-drop tuning** and **C. edge-drop + Qwen**, in `scratch_checks/drop_check.py` (30 graphs x 9 kinds, TRUE test
labels, tables on the 12 non-seed-0 graphs):
- drop05: robust_check's drop member, reproduced (the report counts differing predictions; expected 0).
- dropV: same trained models; (k, lam, keep) chosen together on validation, keep in {0.3, 0.5, 0.7}; tie -> 0.5.
- dropTr: DropEdge during training (fresh keep-0.5 subgraph each epoch), checkpoint on full-graph validation,
  smoothed keep-0.5 prediction.
- voteQd = vote(joint_drop05, strgQ_drop, mlpQ), strgQ_drop = STRG on mlpQ pseudo-labels with drop05 inference;
  compared with voteQ and vote_drop05.
Only D19 (eatk) is adaptive, and only to vote_drop05; dropV, dropTr and voteQd under eatk are transfer results.
Text is model input only; no edge weight comes from text.

## Parallel runs during D19 (written before the run, 2026-12-26)

**A. D18 on Citeseer.** d18_attack.py unchanged (hash-checked), selfcheck with --datasets citeseer, attacks on the 15
Citeseer graphs, victims by scratch_checks/d18_check.py, report for cora,citeseer. Same reading rule as D18.

**B. Qwen2.5-7B node features** (text as model input only). qwen_features.py (Cora) and qwen_features_cs.py
(Citeseer) unchanged, run with --model Qwen/Qwen2.5-7B-Instruct, float32 as for 1.5B, smaller batch. Check
scratch_checks/qwen7_check.py: mlpQ7 = d18_attack.qwen_probs with the 7B files (same MLP, same seed), strgQ7_ens,
voteQ7 = vote(joint_ens, strgQ7_ens, mlpQ7); non-adaptive, 8 kinds, 12 evaluation graphs.
Learner's prediction (Citeseer, mlpQ7 - mlpQ): "More than +1".

**C. Prefix check instead of a full small-budget rerun.** Exact Metattack (Cora, Citeseer) picks each flip greedily
from the current graph and nothing in its loop depends on the total budget, so the first 5% of a 20% run should equal
a true 5% run. scratch_checks/prefix_check.py reruns stall and vatk to 5% on 2 evaluation graphs per dataset and
compares order and set with the stored prefixes. If they match (allowing GPU floating-point drift), the budget sweep's
prefix shortcut stands; if not, the full rerun follows.

**D. Third-dataset scoping.** scratch_checks/scope_timing.py: WikiCS fields, and per-flip time and peak memory of
A-Meta-Self and exact Metattack, projected to one 20% and 5% attack. PubMed's earlier gate: about 26 h per 20% attack
(A-Meta-Self, A100), over the 12 h limit without resuming. No protocol for a third dataset until the timings are in.

**B2. Qwen2.5-14B node features** (added 2026-12-26, before the run). Same feature scripts, unchanged, with
--model Qwen/Qwen2.5-14B-Instruct --dtype bfloat16 (float32 does not fit one 40-48 GB GPU; 1.5B and 7B used float32,
disclosed). scratch_checks/qwen14_check.py adds mlpQ14, strgQ14_ens, voteQ14 next to qwen7_check's arms, checks each
feature file's recorded model and hash. Learner's prediction (Citeseer, mlpQ14 - mlpQ7): "More than +1 better".

### Results: parallel runs during D19 (2026-12-26, Codex fact-checked)
- **A. D18 Citeseer: HOLDS.** voteQ qatk - vatk -0.64 [-1.41, +0.13], 15 graphs. voteQ - voteC: +1.00 [+0.21, +1.80]
  under vatk, -0.34 [-0.85, +0.17] under qatk (interval includes zero). Cora: +1.21 -> +0.30 [-0.25, +0.84].
- **B. 7B:** mlpQ7 - mlpQ +1.71 [+0.67, +2.75] Cora, +1.13 [+0.55, +1.71] Citeseer -> learner's prediction RIGHT.
  voteQ7 worst 78.88 (Cora) / 72.72 (Citeseer) vs voteC 76.29 / 70.91. Non-adaptive.
- **B2. 14B (bfloat16):** mlpQ14 - mlpQ7 +0.19 [-0.51, +0.90] Cora, -0.16 [-1.50, +1.19] Citeseer -> learner's
  prediction "More than +1 better" WRONG. voteQ14 - voteQ7 crosses zero under every kind on both datasets. Worst
  78.93 / 71.92. Precision differs with size (bfloat16 vs float32). Non-adaptive.
- **C. Prefix:** in all 8 comparisons (2 graphs per dataset x stall/vatk) the fresh 5% run matched the stored first 5%
  flip for flip; supports the budget sweep's shortcut for the tested cases.
- **D. WikiCS:** 11,701 nodes, 215,603 undirected edges, 10 classes, 384-dim features, texts for all nodes, 20 splits.
  Exact Metattack 1.21 s/flip, 6.6 GB (A100 40 GB): about 14.5 h per 20% attack (2.5 h over the job limit, so it would
  need one resume), 3.6 h per 5% attack. A-Meta-Self is slower here: 3.50 s/flip, about 41.9 h at 20%.

### Results: D19 and the edge-drop follow-up (2026-12-26, Codex fact-checked)
- **D19 HOLDS on both datasets** (15 graphs). vote_drop05 eatk - vatk: Cora -1.26 [-1.98, -0.54]; Citeseer
  +0.88 [+0.58, +1.18]. On Cora eatk is the lowest column for every vote; on Citeseer vatk stays lowest.
- **Edge-drop's edge over voteC under D19** (12 graphs): Cora +0.31 [+0.08, +0.54] (vatk +0.46), Citeseer
  +0.93 [+0.54, +1.31] (vatk +1.43). Learner's prediction ("Shrinks to 0 to +1", Citeseer): RIGHT.
- **B:** dropV and dropTr: among st80/stall/vatk/eatk only Citeseer dropV under stall (+0.31 [+0.02, +0.61]) has an
  interval excluding zero vs drop05. dropV picks mostly 0.5/0.7 on Cora, mostly 0.3 on Citeseer.
- **C:** voteQd worst means 76.84 (Cora) / 72.76 (Citeseer). On Cora voteQd - vote_drop05 excludes zero under st80,
  vatk, eatk (+1.35 under eatk); on Citeseer all four cross zero. Not adaptive to the Qwen MLP.
- **Reproducibility:** drop05 reproduced robust_check's drop on all but 1,516 of 1,112,160 test predictions. A rerun
  of drop_check itself changed one near-tied lambda choice, so CPU training is not bit-reproducible across runs;
  differences are at the level of near-tied validation choices.

## D20 and stronger D19 (written before the run, 2026-12-27)

**Why.** The edge-drop + Qwen vote has the best worst case so far, but no attack has targeted its Qwen MLP, and D18
showed that kind of lead can disappear once one does. D19 used only 8 random subgraphs per flip, which may make it a
weak attack.

**D20 (kind fatk)**, `STEM-GNN/scripts/vgae_weighting/d20_attack.py` (sha256 prefix 507798bbad83faf4 before the selfcheck). The
defence under test is voteQ7d = vote(joint_drop05, strgQ7_drop, mlpQ7): edge-drop members, STRG on Qwen-7B MLP
pseudo-labels, and the Qwen-7B MLP. The attack is D18 with mlpQ7 in place of mlpQ (inner labels, M, R / W split),
plus D19's 8-subgraph average in the outer loss. 30 graphs, 20% budget.
Reading (15 graphs): d = voteQ7d(fatk) - voteQ7d(vatk); BROKEN if voteQ7d falls below mlpQ7 under fatk; HIT if mean
d < -2; HOLDS if mean d > -2 and lower end > -4; else MIXED.
Learner's prediction (Citeseer, voteQ7d - voteC under fatk, 12 graphs): "More than +1".

**D19s (kind e32).** D19 unchanged except 32 subgraphs per flip. Reading: vote_drop05(e32) - vote_drop05(eatk) and
vote_drop05 - voteC under e32. If edge-drop's lead over voteC falls by more than half from D19 to D19s, D19 was too weak
and the stronger number replaces it.

Victims: scratch_checks/d20_check.py, 30 graphs x 11 kinds; edge-drop members as drop_check (keep 0.5), so D19's
numbers are recomputed there too. CPU runs are not bit-reproducible (see the D19 results), so near-tied choices may
differ slightly from earlier reports.

### Results: D20 and D19s (2026-12-28, Codex fact-checked)
- **D20, Cora: HIT.** voteQ7d fatk - vatk -2.25 [-2.81, -1.69], 1/15 wins. voteQ7 drops similarly (-2.27); voteC
  (-0.14) and the edge-drop vote (-0.46) change less. **Citeseer: HOLDS** (+0.35 [-0.25, +0.95]).
- voteQ7d - voteC under fatk (12 graphs): Cora +0.85 [+0.27, +1.43] (+2.90 under vatk); Citeseer -0.20 [-1.14, +0.74]
  (+2.33 under vatk). Learner's prediction ("More than +1", Citeseer): WRONG.
- Worst mean over the 10 attacks: voteQ7d still highest of the four votes (Cora 76.94, Citeseer 73.24; edge-drop vote
  75.51 / 72.34; voteC 75.19 / 70.91).
- Edge-drop vote's lead over voteC stays above zero under fatk: +0.37 [+0.08, +0.65] / +0.46 [+0.10, +0.82].
- **D19s:** 32 subgraphs scored higher for the edge-drop vote than 8 (e32 - eatk +0.83 / +0.82); its lead over voteC
  under e32 is +0.52 / +0.75, so the "D19 too weak" condition is not met.

## WikiCS first round (written before the run, 2026-12-28)

**Design (learner's choices).** GraphSAGE settings tuned on WikiCS validation; 6 graphs (splits 0-2 x attack seeds
0-1, all evaluation graphs); 5% budget; Metattack and D16. Script `STEM-GNN/scripts/vgae_weighting/wikics_attack.py`
(sha256 prefix 842d68fa0f1f7c36 before the selfcheck); victims `scratch_checks/wikics_check.py`.
- **Tuning:** Optuna, 60 trials per split, plain GraphSAGE with uniform edge weights, the same search space, training
  and sampler settings as tune_weights.py's plain arm, clean graph, validation accuracy only. Departures from Cora /
  Citeseer, disclosed: the vote members there used the cosB study's settings (a text-weighted arm); WikiCS uses the
  plain study, so no text-weighted model influences anything. Tuning uses the clean graph only (no injected fake edges).
- **Attacks:** exact Metattack, linearised GCN surrogate as before; D16 exactly as vote_attack (R / W from the text MLP
  vs the clean surrogate, stall inner labels). The text MLP uses WikiCS's 384-dim node features.
- **Victims and arms:** plain, mlp, strg_ens, joint_ens, vote, voteC, vote_drop05; selection on validation as before;
  the STRG pseudo-label grid stays KS = (20, 40, 80, 160, all) although WikiCS has about 5,800 test nodes per split.
- **Readings (6 graphs):** headline 1 = voteC - plain under Metattack. D16: d = voteC(vatk) - voteC(meta); BROKEN if
  voteC falls below the MLP under vatk; HIT if mean d < -2; HOLDS if mean d > -2 and lower end > -4; else MIXED.
  With 6 graphs the intervals will be wide; this round shows direction, not a final answer.

### Results: WikiCS first round (2026-12-29, Codex fact-checked; 6 graphs, direction only)
- Metattack at 5% lowers plain GraphSAGE 9.83 points (80.31 -> 70.48), 0.41 below the text MLP (70.89).
- **Headline 1 carries over:** voteC - plain +7.31 [+5.62, +8.99] under Metattack, +2.92 [+1.17, +4.67] under D16,
  6/6 graphs each. Clean cost -0.98 [-1.41, -0.54].
- **D16 reading: HOLDS.** voteC vatk - meta -0.92 [-1.89, +0.06], 1/6 wins; voteC 76.87 under D16, 5.98 above the MLP.
- Edge-drop vote vs voteC: -0.10 clean, +0.00 meta, +0.18 [+0.00, +0.36] D16; worst mean 77.05 vs 76.87.
- Plain scores higher under D16 (73.94) than under Metattack (70.48) here.

## WikiCS second round and degree-scaled edge-drop (written before the run, 2026-12-29)

**A. WikiCS at 10%.** `STEM-GNN/scripts/vgae_weighting/wikics2_attack.py` (sha256 prefix 41099c301141f77d) reuses
wikics_attack.py unchanged and reruns Metattack and D16 at 10% on the round-1 graphs (splits 0-2 x seeds 0-1). Each
10% run records whether its first 5% equals the round-1 run. Reading: vote_drop05 - voteC under D16 at 10%, 6 graphs.
Learner's prediction: "More than +1". If edge-drop gains there, the budget explains round 1; if not, the denser graph.
**C. More WikiCS graphs.** Seeds 2-4 on splits 0-2 at 5% (9 new graphs, 15 in total); round-1 readings repeated on 15.
**B. Degree-scaled edge-drop** (`scratch_checks/deg_check.py` for Cora / Citeseer, 30 graphs x 9 kinds; also inside
`scratch_checks/wikics2_check.py`). Same members as the edge-drop vote; at prediction each directed edge j -> i is
kept with probability min(1, c / deg_in(i)), so each node keeps about c neighbours; mean over 30 subgraphs.
vote_deg4 (c = 4, fixed) and vote_degV ((k, lam, c) on validation, c in {2, 4, 8}, tie -> 4). Compared with
vote_drop05 and voteC. Structure only. Not adaptive: if it helps, a D19-style attack averaged over degree-scaled drops
follows.
All victims rescored with TRUE test labels; WikiCS round-1 graphs are recomputed (not bit-reproducible).

### Results: degree-scaled edge-drop on Cora / Citeseer (2026-12-29, Codex fact-checked)
- Against the uniform edge-drop vote, both degree-scaled variants have negative paired differences with intervals
  below zero under st80, stall, vatk and eatk on both datasets; largest on Citeseer vatk (-1.48 deg4, -1.30 degV).
- vote_deg4 - voteC: every interval under st80 / stall / vatk / eatk crosses zero on both datasets.
- Worst means: Cora deg4 75.12, degV 75.20 (voteC 75.19, uniform drop 75.50); Citeseer 70.86 / 71.04 (70.91 / 72.34).
- No adaptive attack follows (the variant did not help). WikiCS results come with the second-round report.
