# Rigor review: `reports/pseudo_label_defence.md` (prior-art brief, 2026-12-22)

Reviewer: Claude subagent. Read-only on the repo. Sources checked: the brief, `research_notes/pseudo_label_defence/prior-art.md`, `pl_check.py` + `pl_report.txt` (scratchpad), `papers_li2023/li2023.txt`, `pdftotext -layout` extractions of the other six PDFs in `papers/pseudo_label_defence/` (written to scratchpad `rr_txt/`), the STRG GitHub repo (via `gh api`, HEAD `eea528b`), SimP-GCN (ar5iv 2011.09643), and repo scripts `metattack_sage.py`, `leftover_cut.py`, `class_cut.py`, `node_prior.py`, `.vibe-wise/progress.md`.

## Scores

| Dim | Score | Reason |
|---|---|---|
| D1 Evidence relevance | 4 | Right papers, mostly primary texts, most numbers trace exactly. |
| D2 Falsifiability | 3 | Absence claims are scoped, but the decisive STRG mechanism question was left open although the code was public and answers it. |
| D3 Scope calibration | 3 | "Per-node gate not found" misses SimP-GCN (in a table the brief itself read); Gosch et al. warning is transplanted from evasion/adversarial training to poisoning without saying so; motivation "about 95%" is the wrong statistic. |
| D4 Coherence | 3 | STRG described as training "where the structure is clean" but it uses the full attacked graph; the brief's own `pl_full` result (61.65) is the most informative STRG contrast and is never mentioned. |
| D5 Exploration integrity | 3 | `pl_g0`'s unfavourable comparisons (below `oNode`/`cosN_cut`/`lpN_cut` on ordinary Metattack; 6.15-point clean cost) are partly reported; `g0_only` ablation and Citeseer row omitted from the table. |
| D6 Methodological rigor | 3 | Table caveats protocols, but the clean-cost comparison in Implication 5 crosses protocols; STRG's public code has an evaluation flaw that the brief would inherit if it reproduced STRG naively. |

## Verified correct (no action)

- Li et al. Table 13: Cora 20% GCN 60.31, STABLE 77.80, STRG 77.72; Citeseer 20% GCN 56.26, STRG 76.14; Cora clean GCN 83.56, STRG 82.59 (li2023.txt:1477-1487). m = 80 (li2023.txt:1454).
- Li et al. Fig. 1 Metattack 20%: 79 / 919 / 15 (li2023.txt:67). Table 2: Jaccard 73.11 (74.60), GNNGuard 72.03 (75.88), Citeseer GNNGuard(*) 70.36 (li2023.txt:594, 603).
- STRG quotes "local structure of training nodes is contaminated" and "nearly clean" (li2023.txt:1430, 1436).
- Metacon Table 1: 4.5 / 177.5 / 0.5; PGD-CE 4.0 / 54.0 / 121.5 (Yoon2024.txt:81, 89).
- β-GNN Table 3, Cora-0.2: MLP 63.30, GCN 58.73, β-GNN(GCN) 68.56; GPRGNN 69.15 → 74.75; graphs taken from prior work (Aslan2025.txt:242, 332).
- Zhan and Pei: Flip-GCN 55.88 → 80.50 at 20% (ZhanPei.txt:160); "local perturbation rate inside the training set exceeds 100% when the global perturbation rate reaches 20%" (ZhanPei.txt:206-207).
- Gosch 2023 quotes: "(main) cause for robustness in transductive learning", "'leakage' of information on the clean test nodes through pseudo-labeling", "false impression of robustness" (Gosch2023.txt:55, 234, 239). ST-GPA header "PMLR 306, 2026" (Gosch2026.txt:50-51).
- `pl_report.txt`: 75.46 / 75.45 / 75.27, clean 75.63, plain 81.78 (lines 5-8); clean costs 6.15 Cora, 1.93 Citeseer (lines 12, 40). Budget is 20% (`leftover_cut.BUDGET = ms.PRIMARY = 0.20`); 15 graphs = 3 splits × 5 seeds.
- `pl_check.py` evaluates test accuracy against true labels (`fit(..., y_true)` → `fx.acc(..., y_true, te)`, lines 23-29). Good; STRG's code does not (finding 2).

## Findings

### F1 (HIGH) STRG mechanism is now determinable, and the brief's description is wrong in two places
- Quoted: "a new GCN is trained with cross-entropy on that pseudo-labelled set" / "STRG trains only where the structure is clean through its *loss* … whether the true training labels also enter its loss could not be confirmed (Algorithm 2 extracted badly; code not opened)" / Q1: "and a GCN trained where the structure is clean".
- Problem: the paper's code (linked in li2023.txt:103, 636) settles it. `STRG.py` line 67: `get_psu_labels(logits, pseudo_labels, idx_train, idx_test, k=args.k, append_idx=False)`; in `utils.py` `get_psu_labels`, `append_idx=False` sets `idx_train = np.array([], dtype='int64')`, then adds, for each class, the top-k **test** nodes (`idx_label = idx_test[pred_labels_test==label]`) by MLP logit. So: (a) the true training labels are **excluded** from the GCN loss; (b) candidates are **test nodes only**, top-80 per MLP-predicted class (not a confidence threshold); (c) the GCN propagates over the **full perturbed adjacency** (`perturbed_adj = normalize_adj_tensor(perturbed_adj, ...)`, no edge removal). The paper text agrees: "assign pseudo-labels to the testing nodes" (li2023.txt:1432-1433).
- Evidence: github.com/likuanppd/STRG, `STRG.py` L65-80, `utils.py` L107-125 (commit eea528b).
- Replacement for brief line 22: "STRG (code, `STRG.py` L67 with `append_idx=False`) drops the true training labels from the GCN's loss and trains only on MLP pseudo-labels for the top-80 test nodes per predicted class; the GCN still propagates over the full attacked graph (no edges removed). `pl_g0` is the reverse on both axes: it keeps the true training labels and removes the training nodes' edges." Replace "a GCN trained where the structure is clean" in Q1 with "a GCN whose loss uses only test-node pseudo-labels (training labels dropped), on the full attacked graph". Update the notes (prior-art.md:9) accordingly.

### F2 (HIGH) STRG's public code scores the test set against pseudo-labels, not true labels
- Quoted: table row "STRG | Li et al. 2023, Table 13 | … | 77.72 (GCN 60.31)" and Implication 1 "Implement it as described".
- Problem: in `STRG.py` L79 `train(..., pseudo_labels, idx_train, idx_val, idx_test, ...)` passes `pseudo_labels` as `labels`; `utils.train` ends with `evaluate(model, adj, features, labels, idx_test)` (utils.py L30). `pseudo_labels` holds MLP guesses at the ~560 pseudo-labelled test nodes (80 × 7 on Cora, ~28% of a 10/10/80 test set on the 2,485-node LCC), and the GCN was trained to fit exactly those labels. Reported accuracy can therefore be inflated by up to (share of test nodes pseudo-labelled) × (pseudo-label error rate the GCN reproduces); with ~10-15% error on those nodes that is a few points. Whether Table 13 was produced with this script is not confirmed. Validation is scored on true labels (only test nodes are overwritten).
- Evidence: `STRG.py` L65-80; `utils.py` L6-32 (`train`), L128-136 (`evaluate`).
- Replacement: add to the STRG table row and Q1: "Caution: the public STRG script evaluates test accuracy against the pseudo-labels on pseudo-labelled test nodes (`utils.train` → `evaluate(..., labels=pseudo_labels, idx_test)`); Table 13 may be optimistic. Our reimplementation must score against true labels." Add to Implication 1: "Re-score STRG with true labels; do not copy its evaluation."

### F3 (MEDIUM) The brief's own `pl_full` result is the most direct STRG contrast and is omitted
- Quoted: Implication 1 "compare `pl_g0` against it on the same graphs"; table row lists only `pl_g0`.
- Problem: `pl_full` (true labels + pseudo-labels, full attacked graph) collapses to 61.65 on Cora Metattack and 62.74 on Citeseer (pl_report.txt:6, 34) vs `pl_g0` 75.46 / 73.84. Combined with F1, the open question is whether the gain comes from removing training-node *edges* (pl_g0) or removing training-node *labels* (STRG). That is a 2×2: {train labels in loss: yes/no} × {graph: full/g0}. Two cells exist (`pl_full`, `pl_g0`); STRG is (no, full); (no, g0) is untested. The `g0_only` ablation (72.63 Cora meta, pl_report.txt:6) also shows pseudo-labels add only ~2.8 points over just cutting.
- Replacement: add a sentence under Q1 "Where the match stops": "Our check already shows that adding pseudo-labels on the full attacked graph while keeping the training labels fails (`pl_full` 61.65 Cora / 62.74 Citeseer at Metattack 20%), and that cutting alone gives 72.6; STRG's choice (drop training labels, keep edges) is the untested third cell." Add `g0_only` and `pl_full` columns to the repo row of the table.

### F4 (MEDIUM) Motivation statistic "about 95%" is the wrong number
- Quoted: "about 95% of Metattack's insertions touch training nodes".
- Problem: the repo's measured figure is 98.8% (Cora) / 98.3% (Citeseer) of inserted edges touching a training node; "about 95%" is the share with *exactly one* training endpoint (`.vibe-wise/progress.md:291`). `pl_report.txt` agrees: Cora meta inserted edges ≈ 6221 − 5278 = 943, of which ≈ 0.003 × 4733 ≈ 14 survive in group 0, i.e. ~98.5% touch a training node; Li Fig. 1 gives (79+919)/1013 = 98.5%.
- Replacement: "about 98-99% of Metattack's insertions touch a training node (98.8% Cora, 98.3% Citeseer; `.vibe-wise/progress.md`), consistent with Li et al. Fig. 1 (998 of 1,013 at 20%)."

### F5 (MEDIUM) "Per-node gate not found" overlooks SimP-GCN, which is in Table 13 of the paper the brief read
- Quoted: "A per-node GNN/MLP gate against structure attacks was not found in this pass." (Q3, also Purpose Q3.)
- Problem: SimP-GCN (Jin et al., WSDM 2021) mixes the original-graph propagation and a feature-kNN-graph propagation with a learned **per-node** score, P = s ∗ Â + (1 − s) ∗ Â_f, s = σ(H W_s + b_s), plus a learned self-loop term γ D_K; evaluated against Metattack 0-25% (ar5iv 2011.09643, Eqs. 9-11, Sec. 5.3). It is a per-node structure-vs-features gate, not a pure MLP gate, but it is the nearest relative and appears in li2023.txt:1446-1447, 1475. (GraphSAGE's own root weight is also a fixed feature-only path.)
- Replacement: "A per-node gate between a GNN and a feature-only MLP was not found in this pass; the nearest relative is SimP-GCN (WSDM 2021), whose learned per-node score mixes the original graph with a feature-kNN graph and is tested against Metattack."

### F6 (MEDIUM) Gosch et al. 2023 is transplanted from evasion/adversarial training to poisoning without saying so
- Quoted: Q4 "Gosch et al. (NeurIPS 2023) warn that self-training gains in transductive evaluation can come from leakage of clean test-node information." Implication 3 "answering Gosch et al.'s leakage concern".
- Problem: their setting is adversarial training against test-time (evasion) perturbation where the clean graph is seen in training (Gosch2023.txt:50-56, 232-236). In poisoning, the model never sees the clean graph, so their specific leakage mechanism does not apply (the brief half-says this in Q1). What does carry over is the general point that pseudo-labelling test nodes makes the gain transductive.
- Replacement for Q4 last sentence: "Gosch et al. (NeurIPS 2023) show that, under evasion with a clean training graph, self-training's pseudo-labels on test nodes explain most of the 'robustness' of adversarial training; the analogous risk here is transductive (pseudo-labels cover test nodes), not leakage of a clean graph."

### F7 (MEDIUM) Implication 5 compares clean cost across protocols
- Quoted: "In our check `pl_g0` loses 6.15 points on clean Cora (1.93 on Citeseer); STRG reports about 1 point on clean Cora with a GCN."
- Problem: different backbone (SAGE vs GCN), features (text embeddings vs BoW), split (this repo's Cora splits with ~140-label scale, inferable from 557 train-incident edges, vs 10/10/80 LCC), and STRG's number may be inflated (F2). STRG on clean Citeseer *gains* 1.83 (74.63 → 76.46), not mentioned. The brief's table header warns "do not rank across rows" and then ranks across rows here.
- Replacement: "Clean cost differs across protocols (ours 6.15 Cora / 1.93 Citeseer, GraphSAGE on our splits; STRG −0.97 Cora / +1.83 Citeseer, GCN at 10/10/80, public-code evaluation caveat F2). Measure both on the same graphs before comparing."

### F8 (MEDIUM) The repo row hides that `pl_g0` does not beat existing arms on ordinary Metattack
- Quoted: table row "`pl_g0` … 75.46 / 75.45 / 75.27 (clean 75.63; plain 81.78)".
- Problem: on Cora Metattack, `oNode` 76.51, `cosN_cut` 76.65, `lpN_cut` 76.00 are all above `pl_g0` 75.46 (differences −1.19, −0.54 n.s.; pl_report.txt:6, 15-16); its advantage appears only on cut-aware graphs (D8, lpN-aware). Citeseer is omitted from the row. "plain 81.78" is clean plain, which a reader may misread as attacked.
- Replacement: two rows (Cora, Citeseer) with columns: clean / meta / d8aware / aware_lpN for `pl_g0`, plus the best existing arm per column (`oNode` or a cut) and plain clean, e.g. Cora: pl_g0 75.63 / 75.46 / 75.45 / 75.27; best other 81.78 (plain) / 76.65 (cosN_cut) / 73.91 (oNode) / 69.21 (oNode). Add the sentence "On ordinary Metattack `pl_g0` is level with or below the current cuts; it leads only on attacks aware of the cuts."

### F9 (LOW) Q4/Implication 4 under-use known non-adaptive attacks that already hit `pl_g0`'s blind spot
- Quoted: "The adaptive test is the gap in the literature. Build an attacker aware of `pl_g0`".
- Problem: before a bespoke attacker, two off-the-shelf attacks spread flips to unlabelled-unlabelled pairs: PGD-CE (Metacon Table 1: 121.5 of 179.5 flips U-U on Citeseer 5%) and Metacon itself (code github.com/KanghoonYoon/torch-metacon; Fig. 5 shows more U-U flips). Note Li et al. Fig. 1 shows PGD concentrated at train-test on Cora 10/10/80, so the PGD skew is protocol-dependent. The repo already has PR-BCD/greedy attack configs (`metattack_sage.py` `OWN_ATTACKS`).
- Replacement: "First test `pl_g0` on attacks that do not concentrate on training nodes (PR-BCD/PGD, Metacon), then build a `pl_g0`-aware attack."

### F10 (LOW) Smaller accuracy/wording items
- "Flip-GCN … dataset not named in the visible text": the text says the study follows [10] with 10/10/80 and the attack is Mettack "without the log-likelihood restraint" (ZhanPei.txt:196-214, partly lost at a page break); add "Metattack variant without the log-likelihood constraint" to the protocol column.
- "Metacon shows an attacker can be built to flip unlabelled-unlabelled edges instead, which is exactly what an attacker aware of `pl_g0` would do": Metacon increases U-U flips but is not shown to concentrate there; soften to "shifts flips toward unlabelled-unlabelled pairs".
- Q1 bullet: "The stated reasons are ours" overstates; say "match ours".
- Table row path `scratch_checks/pl_check.py` is on the cluster; say so (local copy is in the session scratchpad only).
- The aware_lpN graphs put 5.9% inserted edges inside group 0 (pl_report.txt:28) and `pl_g0` still holds (75.27); worth one line as evidence of tolerance to some leakage into group 0.

## Relevance to STEM-GNN (concrete script implications)

1. `pl_check.py`: add the missing 2×2 cells. New arms: `strg` = pseudo-labels only (no true training labels), candidates = test nodes, top-80 per MLP-predicted class, full attacked graph (exact STRG); `strg_g0` = same on `g0`; and `pl_g0_topm` (true labels + top-80 per class, g0) to separate threshold-vs-top-m. Score all against true labels (already done by `fit`); add an assert that the evaluation label tensor equals `y` at test nodes.
2. Inductive variant (Implication 3): set `cand = ~tr & ~va & ~te` and report how many nodes remain; if the Cora/Citeseer splits leave few non-test unlabelled nodes, use a held-out-test protocol (remove test nodes from pseudo-labelling and from `g0` training, then add them back for prediction).
3. Report `g0_only` and `pl_full` alongside `pl_g0` in any write-up; they show cutting alone gives ~72.6 and pseudo-labels on the attacked full graph collapse.
4. Attacks: run the existing check on PR-BCD / greedy graphs (`OWN_ATTACKS`) and, if feasible, Metacon (torch-metacon) before writing a `pl_g0`-aware attack; the aware attack's natural form is Metattack restricted to non-training pairs with a surrogate trained on `g0` plus pseudo-labels.
5. Fix the motivation statistic to 98.8% / 98.3% in the brief and any deck slide.
6. Any novelty claim should read: "keeping true training labels while isolating training nodes (vs STRG's dropping the labels and keeping the edges), with an evaluation against attacks that do not target training nodes". Without (1) and (4), no claim over STRG is supported.

## Prioritized top 10

1. F1 (HIGH): correct STRG's mechanism from its code: training labels excluded (`append_idx=False`), test-node top-80 pseudo-labels, full attacked graph, no edge removal.
2. F2 (HIGH): flag that STRG's public code evaluates test accuracy against pseudo-labels; reimplement with true-label scoring.
3. F3 (MEDIUM): report `pl_full` (61.65 / 62.74) and `g0_only` (72.6); frame the 2×2 {labels} × {edges} and add the missing cells.
4. F8 (MEDIUM): show that `pl_g0` is below `oNode`/cuts on ordinary Metattack and add the Citeseer row.
5. F5 (MEDIUM): name SimP-GCN as the nearest per-node structure/feature gate.
6. F7 (MEDIUM): remove the cross-protocol clean-cost comparison; add STRG's Citeseer clean gain.
7. F4 (MEDIUM): 95% → 98.8% / 98.3% (95% is "exactly one training endpoint").
8. F6 (MEDIUM): scope Gosch et al. to evasion/adversarial training; restate the transductive concern for poisoning.
9. F9 (LOW): test PR-BCD/PGD and Metacon before a bespoke `pl_g0`-aware attack.
10. F10 (LOW): Flip-GCN attack variant, Metacon wording, cluster path, aware_lpN group-0 leakage note.
