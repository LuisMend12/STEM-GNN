# Prior-art brief: training GraphSAGE from the clean region with text-MLP pseudo-labels

Date: 2026-12-22 (revised after a dual rigor review; reviews in `reports/reviews/pseudo_label_defence_review_*.md`). Notes: `research_notes/pseudo_label_defence/prior-art.md`. Papers (local, gitignored): `papers/pseudo_label_defence/`.

## Purpose and short answers

The idea (this repo's read-only check `pl_g0`, script `scratch_checks/pl_check.py` on the cluster): remove every edge with a training-node endpoint (`g0 = graph[:, ~train_mask[graph[0]] & ~train_mask[graph[1]]]`), and train and predict with GraphSAGE on that graph, using the true training labels plus text-MLP pseudo-labels (MLP-confidence cutoff 0.5/0.7/0.9 chosen on validation). Motivation from this repo's runs: on our ordinary Metattack graphs (20%), 98.8% (Cora) and 98.3% (Citeseer) of inserted edges touch a training node (`.vibe-wise/progress.md`, node benchmark entry); the text MLP is not changed by edge attacks; and edge cuts lost 17–20 points against D8's cut-aware Metattack.

- **Q1. Self-training as a defence against structure poisoning: yes, and STRG is the nearest relative.** STRG (Li et al., ICLR 2023) has the same motivation and pseudo-label source (an MLP, because training-node structure is contaminated). Its code does the opposite of `pl_g0` on two choices: it drops the training labels from the GNN's loss and keeps every edge. `pl_g0` keeps the labels and drops the training nodes' edges.
- **Q2. Treating training-node edges specially: partly.** Where Metattack puts its flips is well documented (Li et al.; Metacon; Zhan and Pei). Li et al.'s Tip 6 refines only training nodes' local structure with Jaccard or GNNGuard. Removing all training-node edges while keeping their labels was not identified in the sources read in this pass.
- **Q3. Feature-only MLP with a GNN: yes, globally.** β-GNN mixes the two with one learned weight; PROSPECT distils between them (full text not read). SimP-GCN (WSDM 2021) uses a learned per-node score to mix the original graph with a feature-kNN graph (added in review, not read in full). A per-node gate between a GNN and a feature-only MLP was not identified in the sources read.
- **Q4. Adaptive attacks: none identified.** No attack aware of the defence was identified in the reviewed sections of STRG, Tip 6, Flip-GCN or β-GNN. STRG's appendix argues that an attacker bypassing it would lose effect, but it runs no such attack.

## Q1. Self-training as a defence

**STRG (Li et al. 2023).** Paper (App. A.8): an MLP trained on the labels gives the top m = 80 most confident predictions per class; a new GCN is trained "by computing cross-entropy loss on V_psu". Code (github.com/likuanppd/STRG, default branch, fetched 2026-12-22):
- `STRG.py` line 67 calls `get_psu_labels(..., append_idx=False)`, which starts from an empty index (`utils.py` lines 109–112): **the true training labels are not in the GCN's loss.**
- Pseudo-labels are taken from **test nodes only** (`utils.py` line 116: `idx_label = idx_test[...]`).
- The GCN uses the **full perturbed adjacency** (`STRG.py` lines 70–79): **no edges are removed.**
- **Evaluation caveat:** `STRG.py` passes `pseudo_labels` as the labels to `utils.train`, which scores `evaluate(..., labels, idx_test)` (`utils.py` line 30). Test nodes that received pseudo-labels are therefore scored against the MLP's guesses, not their true labels. Whether Table 13 was produced with this exact script was not confirmed. A reimplementation must score against the true labels.

**Gosch et al., NeurIPS 2023** show that self-training explains most of the robustness gains of adversarial training in their transductive setting ("Self-training is the (main) cause for robustness in transductive learning"), where pseudo-labels come from a model trained on the clean graph and the attack happens at test time. They call these gains "leakage" of clean test-node information. Our setting is poisoning, and our pseudo-labels come from a text MLP, not a model of the clean graph. So their specific leakage mechanism does not apply, but `pl_g0` remains transductive: test nodes receive pseudo-labels, and validation nodes choose the cutoff and the early-stopping point.

**ST-GPA (Gosch et al., ICML 2026)** uses self-training and label propagation inside a partition-and-vote certificate: certified robustness, no empirical Metattack evaluation.

**Our check fills in a 2×2 that the literature leaves partly open** (in-repo, 15 graphs per dataset, mean test accuracy under ordinary Metattack 20%, Cora / Citeseer):

| | Keep training-node edges | Remove training-node edges |
|---|---|---|
| True labels + MLP pseudo-labels | `pl_full`: 61.65 / 62.74 | `pl_g0`: 75.46 / 73.84 |
| True labels only | plain: 48.60 / 47.69 | `g0_only`: 72.63 / 72.37 |
| Pseudo-labels only (STRG-style) | STRG: not yet run in this repo | not run |

## Q2. Training-node edges

- **Where flips land.** Li et al. Fig. 1 (Cora, 20%, split 10/10/80): train-train / train-test / test-test = 79 / 919 / 15, so 98.5% touch the training set. Metacon Table 1 (Citeseer, 5%): labelled-labelled / labelled-unlabelled / unlabelled-unlabelled = 4.5 / 177.5 / 0.5. The skew comes from the surrogate's loss using only labelled nodes; PGD attacks in the same table do not show it. Zhan and Pei (arXiv version): Cora's local perturbation rate inside the training set exceeds 100% at a 20% global rate.
- **Defences built on it.** Tip 6 (Li et al. Table 2, Metattack, not adaptive): Jaccard and GNNGuard refining only training nodes' local structure beat the full versions (Cora 20%: 74.60 vs 73.11; 75.88 vs 72.03). Flip-GCN (Zhan and Pei, arXiv v2 Table 1; Metattack run without its log-likelihood constraint; dataset not named in the visible text) swaps the training and validation sets: GCN 55.88 → 80.50 at 20%.
- **Where the match stops.** Removing all training-node edges for both training and prediction, while keeping their labels, was not identified in the sources read. Metacon shows how an attacker can be pushed toward unlabelled-unlabelled edges, which is where `pl_g0` is exposed.

## Q3. MLP with GNN

- β-GNN: ŷ = β·GNN + (1 − β)·MLP with one global learned β; Cora, Metattack 20% (pre-generated graphs): GCN 58.73 → 68.56, MLP 63.30.
- PROSPECT (CIKM 2024): online GNN–MLP distillation; abstract-level only (full text not read).
- SimP-GCN (Jin et al., WSDM 2021; added in review, not read in full): per-node learned balance between the original graph and a feature-kNN graph; appears as a baseline in Li et al. Table 13 (Cora 20%: 68.90 ± 3.22).
- In this repo, a validation-chosen global GNN/MLP mix (scratchpad `gmix_check.py`) changed nothing on clean graphs and lifted cut arms to at or above the MLP on cut-aware graphs (Cora lpN_cut on the lpN-aware graph 63.49 → 71.02), below `pl_g0` (75.27).

## Results

**Published (each row is its own protocol; not comparable with each other or with the in-repo results):**

| Method | Source | Backbone, setting | Dataset, attack, budget | Accuracy (%), mean ± sd |
|---|---|---|---|---|
| STRG | Li et al. 2023, Table 13 | GCN, 10/10/80, poisoning, not adaptive; test scoring caveat above | Cora, Metattack, 20% | 77.72 ± 0.27 (GCN 60.31 ± 1.98) |
| STRG | same | same | Citeseer, Metattack, 20% | 76.14 ± 0.40 (GCN 56.26 ± 0.99) |
| STRG, clean | same | same | Cora / Citeseer, 0% | 82.59 ± 0.65 / 76.46 ± 0.67 (GCN 83.56 ± 0.25 / 74.63 ± 0.66) |
| GNNGuard(*) training-node only | Li et al. 2023, Table 2 | GCN, same split | Cora, Metattack, 20% | 75.88 (full GNNGuard 72.03) |
| Flip-GCN | Zhan and Pei, arXiv v2, Table 1 | GCN, 10/10/80 | dataset not named, Metattack (no log-likelihood constraint), 20% | 80.50 ± 0.69 (GCN 55.88 ± 5.03) |
| β-GNN (GCN) | Aslan et al. 2025, Table 3 | GCN, pre-generated graphs | Cora, Metattack, 20% | 68.56 (MLP 63.30) |

**In-repo read-only check** (GraphSAGE, cosB settings, sentence-embedding text features, D12's 15 graphs per dataset = 3 splits × 5 attack seeds, 20% budget; no attack knew `pl_g0`; mean test accuracy, Cora / Citeseer):

| Graph | plain | oracle | cosN_cut | lpN_cut | MLP | `pl_g0` |
|---|---|---|---|---|---|---|
| Clean | 81.78 / 75.89 | 81.78 / 75.89 | 81.54 / 75.53 | 79.76 / 75.37 | 70.04 / 68.62 | 75.63 / 73.96 |
| Ordinary Metattack | 48.60 / 47.69 | 76.51 / 75.75 | 76.65 / 74.94 | 76.00 / 74.62 | same | 75.46 / 73.84 |
| D8's cut-aware graph | 51.45 / 56.87 | 73.91 / 74.82 | 56.44 / 58.05 | 72.75 / 72.12 | same | 75.45 / 73.64 |
| lpN-aware graph | 54.21 / 59.75 | 69.21 / 71.31 | 55.62 / 60.95 | 63.49 / 68.49 | same | 75.27 / 73.61 |

`pl_g0` does not win under ordinary Metattack (paired differences with the cuts cross zero); it leads only on the cut-aware graphs, and it costs 6.15 (Cora) / 1.93 (Citeseer) points on clean graphs. These results hold for these attacker implementations only.

## Implications for STEM-GNN

1. **Run STRG inside the repo before any comparison.** Add to `pl_check.py`: `strg` (exact replica: no training labels, top-80 per class among test nodes, full graph), `strg_g0` (same on the group-0 graph) and `pl_g0_topm` (true labels plus top-80 per class on the group-0 graph). Score every arm against the **true** test labels.
2. **Add an inductive variant** that excludes test nodes from pseudo-label candidates, and report it beside the transductive one.
3. **Attack it with existing tools before writing a new attacker:** PGD/PR-BCD (which spread flips beyond training nodes) and a Metacon-style debiased Metattack; then an attacker that knows the group-0 rule.
4. **Narrow any novelty claim** to "removing training-node edges while keeping their labels, on text-attributed graphs, tested against attacks that know the rule", and only if it beats STRG under matched conditions.
5. **Report clean cost within one protocol.** Cross-protocol clean costs (our −6.15 vs STRG's −0.97 on Cora, +1.83 on Citeseer) are not comparable.

## Method and limits

- Sources, 2026-12-22: WebSearch (standard and extended); primary texts via web-fetch agents (arXiv HTML: Metacon, β-GNN, ST-GPA, Gosch et al. 2023, Zhan and Pei v2; first ~40k characters verbatim, the rest via summaries, marked in the notes); Li et al.'s author PDF extracted with pdftotext; STRG's code read via the GitHub API (`STRG.py`, `utils.py`).
- Not read: PROSPECT full text (author PDF 404; ACM DL not tried); the journal version of Zhan and Pei (login); SimP-GCN, RGMoE, GLNN, NOSMOG, the self-supervision GCN paper (2006.09136) beyond snippets or reviews; STRG's other files.
- arXiv API, OpenAlex, Semantic Scholar and CrossRef were not queried. Venue confirmations come from paper headers or proceedings pages as listed in the notes.
- Every "not identified" or "not found" statement is limited to the queries and sources listed here; none is a claim that no such work exists.
- Rigor review: two independent reviewers (Claude, Codex). Both flagged the STRG mechanism, the 95% figure and the mixed-protocol table; Claude's reviewer also found the STRG test-scoring caveat, SimP-GCN and the missing 2×2. Each was checked against the code, the PDF text or the repo before revision.
