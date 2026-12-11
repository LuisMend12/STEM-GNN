# Structure-only learned edge weights as a GNN defense: prior art (pass of 2026-12-09)

Scope: defenses that score edges and reweight or purify the graph before or inside message passing, with attention to (a) whether the score uses node features or structure only, (b) whether the defense was evaluated with adaptive attacks, (c) any explanation of when such weights help. Builds on `research_notes/Recent GNN robustness methods/edge-structure.md` (4 Oct 2026), which already covers GNNGuard, Jaccard-GCN, ProGNN, RGCN, SoftMedian, RUNG, GPR-GAE, TAGR, GJDNet and Mujkanovic et al.; those entries are not repeated here.

## Closest relatives: learned or embedding-based edge scores

- **DefenseVGAE.** "DefenseVGAE: Defending against Adversarial Attacks on Graph Data via a Variational Graph Autoencoder." Ao Zhang, Jinwen Ma (Peking University). arXiv:2006.08900, v1 16 Jun 2020. No venue found (abs page comment: "11 pages, 2 figures").
  - Mechanism (read in the arXiv HTML, Sec. 3.1–3.2): VGAE encoder is a two-layer GCN on **(A, X), features and structure**; inner-product decoder; the reconstructed adjacency is **thresholded to a binary graph** at a percentile set by a density ratio (Eq. 11), and a GCN is trained on it. Not continuous neighbor weights.
  - Threat: Nettack (targeted, structure, poisoning, 1–5 perturbations per target, 500 targets) and Metattack (untargeted, poisoning, 1–5% of edges); Cora, Citeseer, Polblogs (identity features). **No adaptive attack** (attacker never differentiates through the VGAE).
  - Numbers (verbatim tables): Nettack, Cora, targeted accuracy at 1/2/3 perturbations: GCN 54.8/24.0/12.0, Jaccard 68.6/46.8/32.8, DefenseVGAE 81.8/62.4/45.2 (Table 3). Metattack 5%: Citeseer GCN 53.5, Jaccard 62.1, DefenseVGAE 64.6; Cora GCN 67.4, Jaccard 71.6, RGCN 70.0, DefenseVGAE 67.8 (Table 4). Clean Cora: GCN 80.4, DefenseVGAE 78.6 (Table 2).
  - URL: https://arxiv.org/abs/2006.08900
- **STABLE.** "Reliable Representations Make A Stronger Defender: Unsupervised Structure Refinement for Robust GNN." Kuan Li, Yang Liu, Xiang Ao, Jianfeng Chi, Jinghua Feng, Hao Yang, Qing He. KDD 2022 (arXiv comment "Accepted in KDD2022"; DOI 10.1145/3534678.3539484). arXiv:2207.00012.
  - Mechanism (Sec. 3.2–3.4): prune by raw **feature** similarity (Jaccard/cosine, threshold t1), learn contrastive (DGI-style) representations with a one-layer GCN on (X, A^P), prune edges whose **cosine of learned representations** ≤ t2, add top-k similar nodes; downstream GCN with degree-based reweighting. Hard add/remove, uses features.
  - Threat: gray-box ("the defense model is unknown", Sec. 2.2): MetaAttack, DICE, Random. **No adaptive attack.**
  - Numbers: Cora MetaAttack 20%, STABLE 77.80±1.10 vs GCN 60.31±1.98 (Table 2, from a summary of the HTML; verify before citing).
  - URL: https://arxiv.org/abs/2207.00012
- **RS-GNN.** "Towards Robust Graph Neural Networks for Noisy Graphs with Sparse Labels." Enyan Dai, Wei Jin, Hui Liu, Suhang Wang. WSDM 2022. arXiv:2201.00232.
  - Mechanism (abstract/summary only; equations not opened): an MLP link predictor on **node features only**, trained with a feature-similarity-weighted edge-reconstruction loss on the observed edges; predicted weights down-weight noisy edges and add missing ones; GCN downstream. Explicitly avoids a GNN on the noisy graph so message passing does not amplify noisy edges.
  - Threat in the abstract: noisy graphs with sparse labels; adaptive-attack evaluation not checked.
  - URL: https://arxiv.org/abs/2201.00232
- **GARNET.** "GARNET: Reduced-Rank Topology Learning for Robust and Scalable Graph Neural Networks." Chenhui Deng, Xiuyu Li, Zhuo Feng, Zhiru Zhang. LoG 2022, PMLR 198. arXiv:2201.12741.
  - Mechanism (abstract only): base graph from **weighted spectral embeddings** (structure-derived), then prune uncritical edges with a probabilistic graphical model. Whether node features enter the kNN/base graph was **not verified** in this pass.
  - Numbers (abstract): up to 13.27% adversarial-accuracy gain and up to 14.7× speedup over prior defenses; threat details not opened. RUNG's Table 1 (adaptive local, Cora ML, 200% degree) lists GARNET at 9.6±3.5 (from `edge-structure.md`).
  - URL: https://proceedings.mlr.press/v198/deng22a.html

## Adaptive-attack evaluation after Mujkanovic et al. (NeurIPS 2022)

- **Gosch et al.** "Adversarial Training for Graph Neural Networks: Pitfalls, Solutions, and New Directions." Lukas Gosch, Simon Geisler, Daniel Sturm, Bertrand Charpentier, Daniel Zügner, Stephan Günnemann. NeurIPS 2023 (proceedings page found). arXiv:2306.15427.
  - Mechanism (abstract/project page): adversarial training with learnable graph diffusion; new LR-BCD attack with local and global constraints; argue earlier adversarial-training evaluations were flawed. Numbers not extracted.
  - URL: https://proceedings.neurips.cc/paper_files/paper/2023/hash/b5a801e6bc4f4ffa3e6786518a324488-Abstract.html
- **RUNG** (Hou et al., NeurIPS 2024) and **GPR-GAE** (Lee and Park, 2026) report adaptive numbers; see `edge-structure.md`. Lee and Park note non-differentiable purifiers (Jaccard-GCN, SVD-GCN) can only be transfer-attacked.

## Score scale / temperature as an explanation

- Not found in this pass. Searches for softmax temperature, attention sharpness or score scale as the reason a learned edge weight helps under attack returned only attention-penalty and robust-aggregation papers (RoGAT-style attention revision; SoftMedian's softmax over distances to the median, which uses a temperature as a smooth approximation, not as an explanation). Search scope: two WebSearch queries on 2026-12-09.

## Method and limits

- Sources: WebSearch (standard) × 8 on 2026-12-09; arXiv HTML for DefenseVGAE (verbatim) and STABLE (first ~40k characters verbatim, rest summarized) via a fetch agent. Both arXiv PDFs returned unreadable binary through the fetcher.
- Not opened: RS-GNN method section, GARNET full text, Gosch et al. full text, GRCN, SimP-GCN, Weighted-Laplacian GNN (arXiv 2208.01853), EdgePruner, GRIMM, Self-Guided Robust GSR, LLM4RGNN, Talos. Semantic Scholar/OpenAlex were not queried in this pass.
