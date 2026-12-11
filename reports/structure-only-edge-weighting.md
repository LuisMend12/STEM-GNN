# Prior art: structure-only learned edge weights as a GNN robustness defense

**Purpose.** Position this repo's VGAE neighbor weighting before deciding whether to develop it into a method.

**The repo's setup:**
- **Scorer.** A VGAE whose only per-node input is a free learned embedding. It never sees node features or text.
- **Fitting.** The VGAE is fitted to the clean graph, test nodes included, then frozen. It is run on each input graph, including attacked ones, with no retraining.
- **Edge score.** The cosine of the two endpoints' posterior means.
- **Weights.** For each target node, the weights over its neighbors are (1 − ε)·softmax(score/τ) + ε·uniform, with τ = 0.3 and ε = 0.2.
- **Downstream models.** The weights feed SAGE, STEM-lite or RUNG-lite aggregation. Those models *do* read the text features, so "structure-only" describes the scorer, not the whole defense.
- **Threat setting.** Transductive evasion. Every literature row below is poisoning or inductive, so none is directly comparable.

**Pre-registered results so far:**
- **SAGE, VGAE vs structural-Jaccard weights (H120, H121, H127).** VGAE weights won by +2.62, +3.04 and +2.99 points on Cora, Pubmed and Citeseer.
  - The endpoint is worst-node accuracy at a 20% budget over the full attack union.
  - Both arms faced the same attack suite. The protocol cautions that attack effort is not matched: Jaccard has no parameters, so the gradient paths differ.
- **RUNG-lite, the same comparison.** Mixed: Cora +3.54 (supported, H122). Pubmed −0.52 and Citeseer +1.52 were inconclusive, so claim C5 for RUNG is not met.
- **Family P (SAGE-VG − SAGE-SJ).** Gains of +1 or more were ruled out only at the registered endpoints: test accuracy under 50% inference-time edge deletion, and the worst degree-shift bucket.
- **Absolute level.** SAGE-VG's absolute worst-node accuracy is about 30–34%, against 69–75% for the feature-only MLP.

Detailed notes: `research_notes/structure-only-edge-weighting/prior-art.md`. Earlier slice: `research_notes/Recent GNN robustness methods/edge-structure.md`. Reviews: `reports/reviews/structure-only-edge-weighting_review_{claude,codex}.md`.

## Questions and short answers

- **Q1. Is there prior work that scores edges with a learned graph autoencoder or embedding and uses the scores to defend a GNN?**

  **Yes. The broad idea is not new.**
  - DefenseVGAE (arXiv 2020) runs a VGAE on features *and* structure and thresholds the reconstruction into a binary graph.
  - GPR-GAE (Lee and Park, arXiv 2605.23239, 2026) feeds a continuous autoencoder reconstruction to the classifier. Its encoder reads node features.
  - STABLE (KDD 2022) and RS-GNN (WSDM 2022) learn edge scores from features.
  - Structure-only purifiers also exist: SVD-GCN (a low-rank adjacency) and GARNET (spectral embeddings). Being structure-only is not a novelty axis by itself.

  **Not identified** among the works reviewed: a learned, structure-only edge score applied as continuous per-target softmax weights inside the aggregation. Several candidates were not opened (see Method and limits), so novelty remains open.

- **Q2. Have such learned-score defenses been evaluated against adaptive attacks?**

  **For some, not all:**
  - **GPR-GAE:** evaluated against adaptive PRBCD and LRBCD in an inductive setting.
  - **SVD-GCN:** collapses under adaptive attack (Mujkanovic et al.).
  - **DefenseVGAE, STABLE:** in the threat descriptions reviewed, evaluated only with non-adaptive poisoning.
  - **RS-GNN, GARNET:** this pass did not verify their threat models.

  Evaluation studies advocate adaptive evaluation (Mujkanovic et al., NeurIPS 2022; Gosch et al., NeurIPS 2023), and recent defenses use it (RUNG, NeurIPS 2024; GPR-GAE). It is not yet universal.

- **Q3. Does the literature explain when such weights help?**

  **Partly.** Geisler et al. (NeurIPS 2020, Sec. 5.2) report that lowering the softmax temperature of Soft Medoid aggregation raises certified robustness, at some cost in clean accuracy. So sharpness alone can matter.
  - This was added in review and I have not read it in full.
  - Their measure is certified robustness, not adaptive-attack accuracy.

  **Not found in this pass:** a test that separates ranking quality (detection) from score spread (scale) for learned edge scores. This repo's family D is such a test. It read "detection" on all three datasets, but see the memorisation confound below.

## Q1: what exists and where each match stops

| Work | Edge score from | How the score is used | Stops short of this repo's setup because |
|---|---|---|---|
| DefenseVGAE (arXiv 2020) | VGAE on features + structure | Binary reconstructed graph (percentile threshold); GCN on it | Uses features; hard replacement; non-adaptive poisoning only |
| GPR-GAE (arXiv 2026) | Self-supervised GAE with Generalized PageRank filters; reads features | Continuous multi-step purified adjacency into the classifier | Uses features; purifies the graph rather than reweighting inside the aggregation; inductive, adaptive |
| STABLE (KDD 2022) | Feature similarity, then cosine of contrastive representations | Hard prune + top-k add; degree-reweighted GCN | Uses features; hard add/remove; gray-box only |
| RS-GNN (WSDM 2022) | MLP link predictor on features | Predicted weighted adjacency into a GCN | Features only (the opposite input choice) |
| SVD-GCN (pre-2022) | Low-rank SVD of the adjacency (structure only) | Replaces the graph | Unsupervised, not learned weights; broken by adaptive attacks (Mujkanovic et al.) |
| GARNET (LoG 2022) | Weighted spectral embeddings (structure-based; feature use unverified) | Base graph + probabilistic pruning | Pruning, not neighbor weights |
| GNNGuard, Jaccard-GCN (pre-2023) | Feature cosine / *feature* Jaccard | Reweight or prune | Feature-based; near undefended GCN under adaptive attack (Mujkanovic et al.; RUNG Table 1) |

This repo's "Jaccard" baseline is *structural* Jaccard (shared neighbors), not the feature Jaccard of Jaccard-GCN. Call it "structural Jaccard" in any write-up.

## Results table (protocols differ: no cross-row ranking)

| Work | Dataset | Threat (adaptive?) | Number |
|---|---|---|---|
| DefenseVGAE | Cora | Nettack poisoning, 3 perturbations/target (no) | 45.2 vs GCN 12.0, Jaccard-GCN 32.8 |
| DefenseVGAE | Cora | Metattack poisoning 5% (no) | 67.8 vs GCN 67.4; *below* Jaccard-GCN 71.6 |
| STABLE | Cora | MetaAttack poisoning 20%, gray-box (no) | 77.80±1.10 vs GCN 60.31±1.98 |
| GPR-GAE + GCN | Cora | PRBCD ε = 0.5, inductive (yes) | 61.3±3.6 (LRBCD 72.5±1.7) |
| GARNET | Cora ML | PGD local, 200% degree, RUNG's re-run in its Table 1 (yes) | 9.6±3.5 vs RUNG 69.3±9.0 |
| This repo: SAGE-VG − SAGE-SJ (points) | Cora / Pubmed / Citeseer | PRBCD/GRBCD + weight-aware, transductive evasion, worst-node@20% full union (yes; attack effort not matched) | +2.62 / +3.04 / +2.99 |

## Implications for STEM-GNN

1. **The memorisation confound comes first.** Gosch et al. (NeurIPS 2023, Sec. 2.1.1, Prop. 1) show that memorising the clean graph trivially defends against transductive evasion. (This was reported in review; the reviewer read pp. 2–3.) GPR-GAE switches to an inductive setting for this reason.

   Our VGAE stores a free embedding per node, fitted with the test nodes' edges included. Part of the +3 could therefore be memory, and memory would also inflate family D's AUC gap.

   Amendment 8 screens for this, transfer-only, with two variants:
   - **VG-ind**, fitted without the test nodes' edges;
   - **VGs-only**, with no per-node parameters.

   A confirmatory version needs an inductive or poisoning adaptive run.
2. **Novelty is narrow.** A defensible claim must rest on all of the following:
   - a structure-only scorer;
   - continuous weights inside the aggregation;
   - an adaptive, weight-aware evaluation against an attackable structural baseline;
   - surviving the memorisation check.

   DefenseVGAE, GPR-GAE, STABLE, RS-GNN and SVD-GCN must be cited as the nearest relatives.
3. **Baselines a reviewer will ask for:**
   - GPR-GAE (feature-using, so a protocol change for us);
   - SVD-GCN;
   - full RUNG;
   - a temperature-matched structural-Jaccard arm, the direct control for "scale" given Geisler et al.
4. **The gain is SAGE-specific.** RUNG-VG did not beat RUNG-SJ, and STEM-lite's Jaccard arm was never attacked. A write-up should not claim the gain for STEM-GNN.

## Method and limits

- **Searches:** WebSearch (standard), 8 queries on 2026-12-09. Topics:
  - VGAE and link-prediction purification;
  - STABLE;
  - adaptive-attack follow-ups to Mujkanovic et al.;
  - structure-only embedding defenses;
  - Gosch et al.;
  - attention temperature and sharpness;
  - link-prediction pruning;
  - GARNET and RS-GNN.
- **Read in primary text:**
  - DefenseVGAE Sec. 3–4 and Tables 2–4 (arXiv HTML);
  - STABLE Sec. 2–3 and Table 2 (arXiv HTML; Table 2 rechecked by the Claude reviewer);
  - GPR-GAE, from the existing notes (`edge-structure.md`). The Claude reviewer also read about 100k of its 110k characters.
- **Venue:** GPR-GAE has no printed venue. A reviewer's claim of "ICML 2025" was rejected, because arXiv ID 2605.23239 dates the preprint to May 2026.
- **Added in review, not read in full by me:**
  - Gosch et al. Prop. 1 (the reviewer read pp. 2–3);
  - Geisler et al. 2020 Sec. 5.2 (the reviewer ran a text search on "temperature").
- **Abstract level only:** RS-GNN, GARNET.
- **SVD-GCN:** known only through Mujkanovic et al., as recorded in the existing notes.
- **Not opened:**
  - GRCN;
  - SimP-GCN;
  - Weighted-Laplacian GNN (arXiv 2208.01853);
  - EdgePruner (arXiv 2312.07022);
  - Self-Guided Robust GSR;
  - GRIMM;
  - LLM4RGNN;
  - Talos.
- **Not queried:** Semantic Scholar, OpenAlex, CrossRef.
- **Scope of negatives:** every "not found" or "not identified" refers only to the searches and documents listed here.
