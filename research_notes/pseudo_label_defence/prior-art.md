# Prior art: training from the clean region with MLP pseudo-labels (notes, 2026-12-22)

Scope: the idea in `reports/pseudo_label_defence.md` (drop every edge at a labelled training node; train GraphSAGE on the rest with true training labels plus confident text-MLP pseudo-labels). One bullet per paper. "Read" means the primary text was opened in this pass; anything else is marked.

## Q1. Self-training / pseudo-labels as a defence against structure poisoning

- **STRG, in "Revisiting Graph Adversarial Attack and Defense from a Data Distribution Perspective."** Kuan Li, Yang Liu, Xiang Ao, Qing He. ICLR 2023 (confirmed: "Published as a conference paper at ICLR 2023" header and ICLR virtual page). Read: author PDF, extracted to text (scratchpad `papers_li2023/li2023.txt`).
  - Mechanism (App. A.8, Algorithm 2): train an MLP on the given labels; for each class add the top-m most confident MLP predictions (m = 80) to a pseudo-label set V_psu; train a new GCN "by computing cross-entropy loss on V_psu". Reason given: "the local structure of training nodes is contaminated", while the local structure of test nodes is "nearly clean". The MLP is used instead of a GNN for the pseudo-labels for that reason.
  - Code (github.com/likuanppd/STRG, default branch, read via the GitHub API 2026-12-22): `STRG.py` line 67 `get_psu_labels(..., append_idx=False)` starts from an empty index (`utils.py` 109–112), so **true training labels are not in the GCN loss**; pseudo-labels come from **test nodes only** (`utils.py` 116); the GCN uses the **full perturbed adjacency** (`STRG.py` 70–79), **no edge removal**. `utils.train` scores `evaluate(..., labels, idx_test)` with `labels = pseudo_labels` (`utils.py` 30), so pseudo-labelled test nodes are scored against MLP guesses; not confirmed that Table 13 used this script.
  - Numbers (Table 13; GCN backbone, 10/10/80 split, Metattack poisoning, not adaptive): Cora 20%: GCN 60.31, STRG 77.72, STABLE 77.80; Citeseer 20%: GCN 56.26, STRG 76.14 (clean 76.46). Cora clean: GCN 83.56, STRG 82.59.
  - Adaptive attack: none run. The authors argue that an attacker spreading edges beyond the training nodes "will drop considerably" in effect (App. A.8, A.9), but A.9 studies attacks without split information, not attacks aimed at STRG.
- **ST-GPA, "Certifying Graph Neural Networks Against Label and Structure Poisoning."** Lukas Gosch, Xichuan Chen, Yan Scholten, Stephan Günnemann. ICML 2026, PMLR 306 (confirmed on proceedings.mlr.press). arXiv:2611.03350. Read via a web-fetch agent (verbatim for Secs. 1–5.2, 6–9; App. G from a summary only).
  - Mechanism: partition-and-vote certificate (DPA generalised to graphs; edges and labels hashed to partitions by node features). Inside each partition: label propagation (co-training), then GNN self-training with the most confident predictions as pseudo-labels, plus GNN-guided pseudo-edges for the structure certificate.
  - Certified, not empirical robustness. No Metattack or PR-BCD evaluation; only a transfer attack (App. G, summary only). Adaptive attacks on partition ensembles are called an open problem.
- **Gosch et al., "Adversarial Training for Graph Neural Networks: Pitfalls, Solutions, and New Directions."** Lukas Gosch, Simon Geisler, Daniel Sturm, Bertrand Charpentier, Daniel Zügner, Stephan Günnemann. NeurIPS 2023 (proceedings page found in an earlier pass). arXiv:2306.15427. Read: arXiv HTML v2, first ~40k characters verbatim, the rest via summary.
  - Sec. 2.1.2 heading: "Self-training is the (main) cause for robustness in transductive learning." Fig. 2 (GCN, Cora, PGD, 10% edges): "Most robustness gains are due to self-training."
  - Their self-training: pseudo-labels from a model trained on the **clean graph**, on all unlabelled nodes including test nodes. They call the gains "the 'leakage' of information on the clean test nodes through pseudo-labeling" and say transductive evaluation where clean test nodes are seen in training gives "a false impression of robustness". They propose a fully inductive setting.
  - Whether the Fig. 2/3 attacks are adaptive was not confirmed in the verbatim text.
- **Metattack itself** (Zügner and Günnemann, ICLR 2019) uses self-training pseudo-labels inside the attack's loss (cited in Li et al. Sec. 2 and the Metacon paper); this is on the attack side, not a defence.
- **Self-supervision for GCNs** (arXiv:2006.09136, "When Does Self-Supervision Help Graph Convolutional Networks?"): pseudo-labels on unlabelled nodes inside adversarial training. Seen in search snippets only; not opened.

## Q2. Where Metattack puts its edges, and defences that treat training-node edges specially

- **Li et al. (ICLR 2023), Fig. 1 (read).** Cora, Metattack: train-train / train-test / test-test flips = 13 / 238 / 2 at 5%; 79 / 919 / 15 at 20%. (PGD: 70 / 172 / 3 at 5%; 241 / 755 / 12 at 20%.) Split 10/10/80.
  - **Tip 6 "Defend the vulnerable part of the graph" (Table 2, read):** Jaccard and GNNGuard applied **only to the local structure of the training nodes** beat the full versions under Metattack. Cora 20%: GCN 60.31, Jaccard 73.11 vs Jaccard(*) 74.60, GNNGuard 72.03 vs GNNGuard(*) 75.88. Citeseer 20%: GNNGuard(*) 70.36. Not adaptive.
  - Tip 4 (read): attackers should not "waste the limited bullets on the training nodes" in evasion; Tip 5: poisoning can replicate evasion by perturbing around test nodes.
- **Metacon, "Debiased Graph Poisoning Attack via Contrastive Surrogate Objective."** Kanghoon Yoon, Yeonjun In, Namkyeong Lee, Kibum Kim, Chanyoung Park. CIKM 2024 (DOI 10.1145/3627673.3679686, from the paper's front matter). arXiv:2407.19155. Read (Secs. 1–4.2 verbatim).
  - Table 1 (Citeseer, 5%, 10% training): Metattack flips L-L / L-U / U-U = 4.5 / 177.5 / 0.5 (about 97% touch a labelled node). Cause: the surrogate's training loss uses only labelled nodes (Eq. 3 term ii). PGD attacks do not show the skew (PGD-CE 4.0 / 54.0 / 121.5).
  - Attack paper: proposes a debiased attack (Metacon) that flips more U-U edges. No defence exploiting the bias.
- **Zhan and Pei, "Dealing with the Unevenness: Deeper Insights in Graph-Based Attack and Defense."** Machine Learning (journal) 2024, DOI 10.1007/s10994-022-06234-4 (journal version behind login, not read). Read: arXiv:2104.15061v2 ("Black-box Gradient Attack on Graph Neural Networks…"), Secs. 1–5.1 verbatim.
  - Cora: the local perturbation rate inside the training set exceeds 100% at a 20% global rate.
  - Defence "Flip-GCN" (Sec. 3.3): swap the training and validation sets. GCN 55.88 → Flip-GCN 80.50 at 20% (Table 1; dataset not named in the visible text). No edge removal, no pseudo-labels, no adaptive attack.
- **Not found in this pass:** a defence that removes **all** edges at training nodes for training and prediction while keeping the true labels.

## Q3. Feature-only MLP combined with a GNN against structure attacks

- **β-GNN, "β-GNN: A Robust Ensemble Approach Against Graph Structure Perturbation."** Haci Ismail Aslan, Philipp Wiesner, Ping Xiong, Odej Kao. EuroMLSys '25 workshop (paper-claimed header, DOI 10.1145/3721146.3721949; not checked in the ACM DL). arXiv:2503.20630. Read (Secs. 1–4 verbatim).
  - ŷ = β·GNN + (1 − β)·MLP with one learned global β (no per-node index). Metattack 20% (pre-generated graphs from prior work), Cora: MLP 63.30, GCN 58.73 → β-GNN(GCN) 68.56; GPRGNN 69.15 → 74.75. No adaptive attack.
- **PROSPECT, "Learn MLPs on Graphs Robust against Adversarial Structure Attacks."** Bowen Deng, Jialong Chen. CIKM 2024 (DOI 10.1145/3627673.3679857 via CrossRef link in search). **Full text not read** (author PDF returned 404). From search snippets only: online GNN–MLP mutual distillation; robust MLP and GNN under structure attacks; works with GraphSAGE. Numbers and adaptive status unknown.
- **RGMoE, "Backdoor or Manipulation? Graph Mixture of Experts Can Defend Against Various Graph Adversarial Attacks"** (arXiv:2510.15333). Search snippet only: GNN experts with a robustness-aware router; experts are GNNs, not MLPs.
- **GLNN** (Zhang et al., ICLR 2022) and **NOSMOG** (Tian et al., ICLR 2023): GNN-to-MLP distillation; NOSMOG's robustness is to feature noise. Search snippets only; no structure-attack evaluation found.
- **SimP-GCN** (Jin et al., WSDM 2021): per-node learned score mixing the original graph and a feature-kNN graph; evaluated under Metattack; baseline in Li et al. Table 13 (Cora 20%: 68.90 ± 3.22). Added in review; not read in full.
- **Not identified in the sources read:** a per-node gate between a GNN and a feature-only MLP against structure attacks.

## Q4. Adaptive-attack evaluation

- **Mujkanovic et al., "Are Defenses for Graph Neural Networks Robust?"** NeurIPS 2022, arXiv:2301.13694 (covered in `research_notes/Recent GNN robustness methods/edge-structure.md`). Seven defences attacked adaptively; STRG, β-GNN and PROSPECT postdate or are not among them.
- None of STRG, Tip 6's training-node-only Jaccard/GNNGuard, Flip-GCN or β-GNN is evaluated against an attacker that knows the defence (read texts above). ST-GPA calls adaptive attacks on its ensembles open.
- Gosch et al. (NeurIPS 2023) is the main warning that self-training gains in transductive evaluation can be "leakage" of clean test-node information.
