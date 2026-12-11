# Review: reports/structure-only-edge-weighting.md (prior-art brief)

Reviewer: Claude subagent (read-only). Date: 2026-12-09.
Sources checked: the brief; research_notes/structure-only-edge-weighting/prior-art.md; research_notes/Recent GNN robustness methods/edge-structure.md; STEM-GNN/scripts/vgae_weighting/{run.py, followup.py, jaccard_arms.py, mechanism_diag.py}; experiments/vgae-followup/{jaccard_analysis.txt, paper_analysis.txt, protocol.md}.
Web: DefenseVGAE arXiv HTML (read Sec. 3 and Tables 3–4 via fetcher), STABLE arXiv HTML (Table 2, Sec. 2.2 via fetcher), GPR-GAE arXiv HTML 2605.23239v1 (first 100k of 110k characters via fetcher), Gosch et al. 2306.15427 PDF pp. 2–3 (read directly), Geisler et al. 2010.15651 PDF (text extracted; Sec. 3 and 5.2 read). GARNET: abstract page only. One extra WebSearch for structure-only or link-prediction reweighting defenses found nothing closer.

## Scores (1–5)

| Dim | Score | Reason |
|---|---|---|
| D1 Evidence relevance | 3 | DefenseVGAE and STABLE are correctly characterised and their numbers check out. The brief leaves out the closest adaptively evaluated GAE purifier (GPR-GAE, ICML 2025), even though it is in the brief's own source slice. It also leaves out the structure-only purifier SVD-GCN, which Mujkanovic et al. broke under adaptive attack. |
| D2 Falsifiability | 4 | Negatives are labelled "not found in this pass", numbers carry sources, and the search log is explicit. |
| D3 Scope calibration | 3 | The Q2 answer ("for the closest relatives, no") is wrong once GPR-GAE is included. The family P sentence generalises one contrast to the whole family. The +3 headline omits the absolute levels (worst-node accuracy of about 30–34%, versus 70–75% for MLP-M) and the RUNG null result. |
| D4 Coherence | 4 | Clear Q→A structure and consistent terminology. The structural-vs-feature Jaccard note is a good catch. |
| D5 Exploration integrity | 3 | Gosch et al. was read only at abstract level, so the brief missed its transductive-evasion "memorization" result, which bears directly on this repo's setup. Soft Medoid is dismissed as using temperature "not as an explanation", but its Sec. 5.2 measures a temperature–robustness trade-off. |
| D6 Methodological rigor | 3 | The method description matches the code. The brief never says the repo's result is transductive *evasion* with a VGAE trained on the clean graph, while every relative it compares against is poisoning. The baselines list leaves out SVD-GCN, GPR-GAE and a temperature-matched Jaccard. |

## Verification of repo numbers and method description

**Numbers: all correct.**
- jaccard_analysis.txt:5 gives H120 Cora SAGE-VG − SAGE-SJ +2.62 [+2.29, +2.95], 15/15 wins, SUPPORTED.
- Line 6 gives H121 Pubmed +3.04 [+2.39, +3.69], 9/9.
- Line 12 gives H127 Citeseer +2.99 [+2.41, +3.56], 15/15.
- All three are on U_full (the full union), and all clean guardrails are met.

**Omitted from the same file:**
- H122 (Cora RUNG-VG − RUNG-SJ) is +3.54 and SUPPORTED. H123 (Pubmed) is −0.52, INCONCLUSIVE. H128 (Citeseer) is +1.52, INCONCLUSIVE. This gives "Claim C5 (RUNG-lite): NOT MET" (line 16).
- Absolute worst-node@20% on U_full (lines 50–51, 56, 70–71, 76, 90–91, 96):

  | Dataset | SAGE-VG | SAGE-SJ | MLP-M |
  |---|---|---|---|
  | Cora | 33.79 | 31.17 | 69.95 |
  | Pubmed | 30.07 | 27.03 | 74.51 |
  | Citeseer | 32.86 | 29.87 | 68.57 |

**Method description: matches the code. The checks:**
- **Structure only.** `StructVGAE` uses a free learnable node embedding (`self.emb`, run.py:73), so no features or text enter. Correct.
- **Cosine of posterior means.** `scores()` computes the cosine of `mu` at the two endpoints (run.py:81–83). Correct.
- **Re-encoded.** `encode(ei, w)` runs at forward time on whatever graph and weights the model receives (run.py:77–83; WeightedSAGE `_coeff_mass`, run.py:172–174). Correct. Attacks differentiate through this path (protocol.md:58–59).
- **0.8·softmax(score/0.3) + 0.2·uniform.** run.py:58 sets `TAU, EPS = 0.3, 0.2`, and run.py:128–138 computes `(1 - eps) * e / total_e + eps * w / total_w`. Correct. "Uniform" here means w/Σw over the target's neighbors, which is exactly uniform for unit weights.
- **SAGE-SJ.** It uses the same tau, eps and formula with structural Jaccard (jaccard_arms.py:4–7, 115). Correct.

**Missing from the description, and load-bearing:**
- The VGAE is trained once on the **clean** full graph, including test nodes (`train_vgae(n, ei, base + 900)`, run.py:228), and is then frozen (run.py:106–108).
- Part A is **transductive evasion** (protocol.md:38).
- The free per-node embedding is a stored function of the clean graph. Gosch et al. call this the "memorizing the (clean) training graph" degenerate defense (see finding 2).

## Findings

### 1. HIGH: Q2 answer is contradicted by GPR-GAE, which is in the brief's own source slice
- **Quoted text** (brief line 10): "**Q2. Have such learned-score defenses been evaluated against adaptive attacks?** For the closest relatives, no."
- **Problem.** GPR-GAE (Lee and Park) has all of the following:
  - It is a graph *autoencoder* trained self-supervised.
  - It outputs a **continuous** link-probability adjacency, "passed to the GNN classifier ... without discretization".
  - It is evaluated "under adaptive attacks, where the attacker has full knowledge of the model's architecture" (PRBCD/LRBCD).
  - It is the nearest relative on three of the four axes the brief uses. The difference is that its encoder takes node features: H(0) is a linear transform of X.

  The brief mentions GPR-GAE only as an example of adaptive evaluation being standard, and leaves it out of the Q1 table. The venue is also wrong: the published version is **ICML 2025, PMLR 267** (lee25af), not "2026". The 2026 arXiv posting (2605.23239) is a later copy.
- **Evidence.**
  - https://arxiv.org/html/2605.23239v1 (read via fetcher, 0–100k of 110k characters)
  - https://proceedings.mlr.press/v267/lee25af.html (search result, not opened)
  - edge-structure.md:22–27
- **Replacement (Q2).** "Yes, for one close relative. GPR-GAE (Lee and Park, ICML 2025) is a self-supervised graph autoencoder whose continuous reconstructed adjacency feeds the classifier. It was evaluated against adaptive PRBCD/LRBCD in an inductive setting. Its encoder uses node features. DefenseVGAE and STABLE use only non-adaptive poisoning attacks. Mujkanovic et al. adaptively break the structure-only purifier SVD-GCN." Add a GPR-GAE row to the Q1 and results tables: Cora, adaptive PRBCD ε=0.5, GPR-GAE + GCN 61.3±3.6, from edge-structure.md:27.

### 2. HIGH: missing threat-model label and the transductive-memorization confound (Gosch et al. 2023)
- **Quoted text** (line 3): "re-encoded on the possibly attacked graph ... beats SAGE with Jaccard weights by about +3 points of worst-node accuracy under adaptive attack". Line 33: "PRBCD/GRBCD + weight-aware, worst-node@20% (yes)".
- **Problem.** Three gaps:
  - The brief never says the repo setting is **transductive evasion** with the scorer trained on the **clean** graph. Every row it compares against is poisoning: DefenseVGAE trains the VGAE "on the graph Ĝ", the perturbed graph; STABLE is poisoning, Sec. 2.2.
  - Gosch et al. (NeurIPS 2023, Sec. 2.1.1, Proposition 1) prove that in transductive evasion a defense "achieving *perfect robustness* without trading off accuracy through *memorizing* the (clean) training graph" exists trivially. GPR-GAE adopts the inductive setting explicitly "to prevent information leakage (memorizing the graph for defense)".
  - The repo's VGAE stores a free embedding per node, test nodes included, fitted to reconstruct the clean edges. That is partial memorization of the clean graph. It is a third candidate mechanism alongside "detection" and "scale", and it would also inflate Amendment 7's D1 (AUC of retained vs inserted edges).

  The brief cites Gosch et al. only as "adaptive evaluation is the standard", read at abstract level.
- **Evidence.**
  - Gosch et al. arXiv 2306.15427, pp. 2–3, read directly: Contributions (1) and Sec. 2.1.1.
  - DefenseVGAE Sec. 3 (fetcher).
  - run.py:228 and run.py:73, 106–108.
  - protocol.md:38.
- **Replacement.** Add to Purpose: "Setting: transductive evasion. The VGAE (free node embeddings, test nodes included) is fit to the clean graph before the attack and frozen. All literature rows are poisoning or inductive, so they are not directly comparable." Add to Implications: "Gosch et al. (2023, Prop. 1) show that clean-graph memorization trivially defends transductive evasion. Before any method claim, the gain must survive either an inductive split (test nodes and their edges excluded from VGAE training) or poisoning (VGAE fit on the attacked graph, as in DefenseVGAE and the repo's own Part R)."

### 3. HIGH: Q3 "not found" misses a direct temperature–robustness result (Soft Medoid)
- **Quoted text** (line 11): "No paper found tests whether a learned edge weight helps because it ranks attacker edges better, or because its score range makes the softmax sharper." The source note (prior-art.md:35) adds: "SoftMedian's softmax ... uses a temperature as a smooth approximation, not as an explanation".
- **Problem.** The narrow detection-vs-scale decomposition was indeed not found. But Geisler et al. (NeurIPS 2020, "Reliable GNNs via Robust Aggregation", Sec. 5.2, Fig. 3) vary the softmax temperature T of a neighbor-weighting aggregation and report: "Decreasing the temperature comes with increased robustness but at the cost of the accuracy ... maximum around T = 0.2". That is prior evidence that sharpness alone moves robustness. It is a partial answer to Q3 and the obvious citation for the "scale" arm, so the source note's characterisation is inaccurate. Caveat: the measure there is certified robustness via randomized smoothing, not adaptive-attack accuracy.
- **Evidence.** arXiv 2010.15651 PDF, text extracted, Sec. 3 and 5.2.
- **Replacement (Q3).** "Partly. Geisler et al. (NeurIPS 2020, Sec. 5.2) show that a lower softmax temperature in Soft Medoid aggregation increases (certified) robustness at some cost in clean accuracy, so sharpness alone can matter. Not found in this pass: a test that separates ranking quality (detection) from score spread (scale) for learned edge scores under adaptive attack."

### 4. MEDIUM: structure-only purifiers missing from the Q1 table, so "structure-only" is overweighted as a novelty axis
- **Quoted text** (lines 9 and 37–41): "**Not found in this pass:** a defense whose learned edge score is structure-only *and* is applied as continuous softmax neighbor weights"; "A defensible claim has to rest on what differs: structure-only scores; ..."
- **Problem.**
  - SVD-GCN (Entezari et al., WSDM 2020) purifies from structure alone (low-rank A). Mujkanovic et al. classify it as "unsupervised graph improvement" and break it adaptively ("(R)AUC below 0.02", edge-structure.md:78).
  - GARNET is also structure-derived.
  - Structure-only is therefore not new by itself. Only the conjunction (learned + structure-only + continuous in-aggregation weights + adaptive evaluation) is unseen in this pass.
  - BGCN (Zhang et al., AAAI 2019) infers graphs from a structure-only MMSBM. This is the reviewer's recollection and was not opened in this pass.
- **Evidence.** edge-structure.md:78. For SVD-GCN this is a secondary source (Mujkanovic et al. via the notes), not opened here.
- **Replacement.** Add the row "SVD-GCN (WSDM 2020) | low-rank SVD of A (structure only, not learned) | replaced graph | hard replacement; broken adaptively by Mujkanovic et al." In Implications 1, reword the first bullet as "structure-only *learned* scores (structure-only purification exists: SVD-GCN, GARNET)".

### 5. MEDIUM: family P statement over-generalised and protocol mislabelled
- **Quoted text** (line 3): "Gains of +1 or more were ruled out under random edge deletion and degree shift (family P)."
- **Problem.**
  - The statement holds for **SAGE-VG − SAGE-SJ**: AGAINST in all 10 E1/E2 tests (paper_analysis.txt:8, 14, 20, 26, 32, 40, 46, 52, 58, 64).
  - It does not hold for the family. Wiki-CS RUNG-VG − RUNG-lite under 50% deletion is +2.39, SUPPORTED (line 18), and several S-VG tests are INCONCLUSIVE (lines 4, 7, 10, 13, 36, 39, 41, 61–63).
  - "Random edge deletion" is specifically inference-time deletion of test nodes' edges at p = 0.5 (protocol.md:367).
- **Replacement.** "For SAGE-VG − SAGE-SJ, gains of +1 or more were ruled out (all 10 tests) under inference-time 50% edge deletion on test nodes and under degree shift (family P, 5 datasets). Other family-P contrasts were mixed: Wiki-CS RUNG-VG − RUNG-lite was +2.39 under deletion, though RUNG-lite collapses in training on Wiki-CS."

### 6. MEDIUM: headline omits the RUNG null and the absolute levels
- **Quoted text** (line 3): "Scores become neighbor weights ... inside SAGE, STEM-lite or RUNG-lite aggregation. Pre-registered results so far: SAGE with these weights beats SAGE with Jaccard weights by about +3 points".
- **Problem.** Three gaps:
  - Three aggregators are named, but only the favourable one is reported. RUNG-VG − RUNG-SJ failed C5 (H123 −0.52, H128 +1.52, both inconclusive). The S-VG − S-SJ contrast cannot be tested because S-SJ was never attacked (jaccard_analysis.txt:1).
  - Absolute worst-node@20% for SAGE-VG is 30–34%, far below the feature-only MLP-M at 69–75% and below RUNG-lite at 42–49% on Cora and Pubmed. A +3 gain between two collapsed models is a weak basis for "defense".
  - "Under adaptive attack" really means a worst case over a union that also includes transfer and other arms' attacks (U_full, protocol.md:404).
- **Replacement.** Append: "The same comparison inside RUNG-lite was not supported (C5 not met: Pubmed −0.52, Citeseer +1.52, both inconclusive), and STEM-lite's Jaccard arm was never attacked. Absolute worst-node@20% for SAGE-VG is 30–34%, versus 69–75% for a feature-only MLP."

### 7. MEDIUM: baselines list incomplete for the claim the brief proposes
- **Quoted text** (lines 44–46): "DefenseVGAE (or a feature-using VGAE arm ...); GNNGuard and RUNG under the same adaptive suite."
- **Problem.** The list leaves out four baselines:
  - GPR-GAE, the closest adaptively evaluated GAE purifier, with public code.
  - SVD-GCN, the structure-only purifier.
  - An inductive or poisoning control for the memorization confound (finding 2).
  - A temperature-calibrated structural-Jaccard arm (Amendment 7 itself says a scale finding "would motivate a calibrated-Jaccard control", protocol.md:477).

  RUNG-lite is already in the study, so "RUNG" should say whether full RUNG is meant.
- **Replacement.** Use this list:
  - DefenseVGAE or a feature-using VGAE arm;
  - GPR-GAE (code: github.com/woodavid31/GPR-GAE);
  - SVD-GCN;
  - GNNGuard and full RUNG under the same adaptive suite;
  - a structural-Jaccard arm with a matched effective temperature;
  - the VGAE gain re-measured inductively or under poisoning.

### 8. LOW: STABLE number marked "verify", which is now done
- **Quoted text** (line 31): "77.80 vs GCN 60.31 (from a summary; verify)".
- **Evidence.** The arXiv HTML Table 2 for Cora at Meta 20% gives GCN 60.31±1.98 and STABLE 77.80±1.10. Sec. 2.2 confirms gray-box poisoning.
- **Replacement.** "77.80±1.10 vs GCN 60.31±1.98 (Table 2)". Also label the threat as "poisoning, gray-box".

### 9. LOW: DefenseVGAE results row should say "poisoning" and note the loss to Jaccard
- **Quoted text** (line 30): "Metattack 5% (no) | 67.8 vs GCN 67.4, Jaccard-GCN 71.6".
- **Problem.** The numbers are correct (Table 4). Two additions would help:
  - At 5% DefenseVGAE loses to Jaccard-GCN by 3.8 points. This is worth saying, since it is the one relative the repo plans to beat.
  - The threat column should read "poisoning, VGAE fit on perturbed graph", for contrast with this repo's evasion setting.
- **Evidence.** arXiv HTML 2006.08900, Table 4 and Sec. 3 (fetcher).

### 10. LOW: the GARNET 9.6±3.5 figure is secondary
- **Quoted text** (line 20): "in RUNG's adaptive table it falls to 9.6±3.5 at 200% local budget (Cora ML)".
- **Problem.** The number matches edge-structure.md:18, the RUNG Table 1 extraction. The brief should mark it as RUNG's re-run, not GARNET's own result. The GARNET paper itself (abstract read here) mentions no adaptive attack.
- **Replacement.** "(RUNG's re-run, Table 1; GARNET's own paper reports non-adaptive attacks per its abstract)".

### 11. LOW: Amendment 7 is not yet committed
- **Quoted text** (line 41): "if Amendment 7 finds it, a mechanism".
- **Problem.** Amendment 7 exists only in the uncommitted working-tree diff of protocol.md (+41 lines; git status shows it modified). Its "pre-registered before any quantity was computed" status is not timestamp-verifiable until committed.
- **Replacement.** Commit protocol.md before running mechanism_diag.py on the cluster, and cite the commit hash.

## Relevance to STEM-GNN

1. **The memorization confound is the most important open issue.** STEM-GNN's own robustness scripts (`random_edge_drop.py`, degree and homophily shift) are inference-time and transductive. Any structure-trained component fit on the clean graph, whether the VGAE scorer or STEM's pretrained encoder, can partly "remember" clean structure. Gosch et al.'s Proposition 1 implies that evasion gains from such a component must be confirmed inductively or under poisoning before they are called robustness. The repo already has a poisoning arm (Part R, protocol.md:92), which is the cheapest place to check whether SAGE-VG − SAGE-SJ survives.
2. **Scale vs detection.** The cosine scores lie in [−1, 1] and structural Jaccard mostly in [0, 0.3], both under the same τ = 0.3 (run.py:58, 133). The effective temperature therefore differs by up to several-fold between arms by construction. Soft Medoid's temperature result makes "scale" a credible prior, not an exotic alternative. A temperature-matched Jaccard arm is the decisive control and needs a new amendment.
3. **Text-free weights.** STEM-GNN's design goal is text-free edge weights, so a feature-using VGAE or GPR-GAE baseline is a protocol change. Still, GPR-GAE (features + structure, adaptive, inductive, continuous adjacency) is the comparison a reviewer will ask for first.
4. **Where any gain applies.** The gain is SAGE-specific. It does not hold for RUNG-lite, and S-SJ was never attacked. Whether it transfers to the STEM-lite and MoE router path (STEM-GNN's actual model) is untested. A write-up should not say "STEM-GNN with VGAE weights".
5. **Absolute robustness is low.** At about 31–34% worst-node accuracy, the weighted SAGE is not a defense in the RUNG or GPR-GAE sense. The scientifically interesting deliverable is the mechanism (Q3), not a new SOTA defense.

## Prioritized top 10

1. Rewrite Q2: GPR-GAE (ICML 2025) is an adaptively evaluated, continuous-output GAE purifier, though feature-based. Add it to the Q1 and results tables and fix the venue (finding 1).
2. State the threat model (transductive evasion, scorer fit on the clean graph) and add Gosch et al.'s memorization result as a third mechanism and a required control (finding 2).
3. Change Q3 from "not found" to "partly": cite Soft Medoid's temperature–robustness trade-off. Keep "detection vs scale decomposition not found in this pass" (finding 3).
4. Add the RUNG null (C5 RUNG not met) and the absolute worst-node levels versus MLP-M to the Purpose paragraph (finding 6).
5. Restrict the family P sentence to SAGE-VG − SAGE-SJ, mention the Wiki-CS RUNG exception, and say "inference-time 50% deletion on test nodes" (finding 5).
6. Add SVD-GCN (and note GARNET) as structure-only purifiers, and reword the novelty bullet to "structure-only *learned* scores" (finding 4).
7. Extend the baselines: GPR-GAE, SVD-GCN, full RUNG, a temperature-matched structural Jaccard, and an inductive or poisoning re-test (finding 7).
8. Label all literature rows "poisoning" or "inductive" versus the repo's "transductive evasion" in the results table (findings 2 and 9).
9. Update the STABLE row to verified Table 2 values with std, and the GARNET row to "RUNG's re-run" (findings 8 and 10).
10. Commit Amendment 7 before running mechanism_diag.py, and correct prior-art.md:35's description of SoftMedian/Soft Medoid temperature (finding 11; source-note fix).

## Not read in full (marked)
- GPR-GAE: arXiv HTML read up to character 100k of 110k. The PMLR page was seen only in a search result.
- Gosch et al.: pp. 2–3 only.
- Geisler et al. 2020: text search on "temperature" only.
- GARNET and DefenseVGAE: abstract page and fetcher summaries of the HTML.
- SVD-GCN and BGCN: not opened. SVD-GCN comes via edge-structure.md and Mujkanovic et al.; BGCN is the reviewer's recollection only.
