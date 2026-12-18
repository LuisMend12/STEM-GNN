# Experiments index

One row per study, oldest first. For the story in date order, see [TIMELINE.md](../TIMELINE.md).

Each folder usually holds a `protocol.md` (the plan, written before the results), an analysis, and `results/`. Scripts are in `STEM-GNN/scripts/`.

**Do not move or rename these folders.** Scripts and the cluster copy use these paths, and VGAE result files record a hash of the script that made them. To change a finished script, write a wrapper instead.

## Studies

| Folder | Question | Outcome | Scripts |
|---|---|---|---|
| [stem-vq-robustness](stem-vq-robustness/analysis.md) | Does the quantizer add robustness? | No. It hides gradients from naive attacks | `stem_vq_robustness/` |
| [llm-robustness](llm-robustness/analysis.md) | Does trust from language-model signals help? | Against camouflaged edges only, not adaptive attacks | `llm_robustness/` |
| [certified-token-voting](certified-token-voting/analysis.md) | Can a voting head certify predictions? | Certificate is valid; accuracy falls under a strong attack | `certified_token_voting/` |
| [message-collapse](message-collapse/analysis.md) | Can an energy floor rescue deep models? | No | `message_collapse/` |
| [moe-depth](moe-depth/analysis.md) | Why do mixture models lose accuracy with depth? | Unresolved | `moe_depth/` |
| [architecture-review](architecture-review/analysis.md) | Does edge text help? | Not on Cora | `architecture_review/` |
| [stem-fixes](stem-fixes/analysis.md) | Do two component fixes help? | Expert start-up: much worse at depth 16. Codebook update: +2.15 points | `stem_fixes/` |
| [code-robustness](code-robustness/protocol.md) | Do code-level penalties help? | Plan and smoke run only | `code_robustness/` |
| [llm-anchor](llm-anchor/protocol.md) | Does anchoring to Qwen's predictions help? | Plan only | `llm_anchor/` |
| [llm-stem](llm-stem/analysis_stage2.md) | Where can Qwen help STEM-lite? | No robustness gain established; +6.98 points with few labels ([controls](llm-stem/analysis_lowlabel_controls.md)) | `llm_stem/` |
| [capped-correction](capped-correction/analysis.md) | Does limiting the graph's influence help? | Claim not met; two settings beat the [baselines](capped-correction/analysis_baselines.md) | `capped/` |
| [generalization-frontiers](generalization-frontiers/proposal.md) | What could improve generalisation? | Proposal, not a result | none |
| [vgae-weighting](vgae-weighting/analysis.md) | Do structure-only edge weights help STEM-lite? | Under adaptive attack, +3.09 points; not under random noise | `vgae_weighting/` |
| [vgae-followup](vgae-followup/protocol.md) | Is that gain real, and can a Bayesian weight do better? | The advantage over Jaccard depended on seeing test-node edges; see below | `vgae_weighting/` |

Also here: [findings.md](findings.md) (summary as of 2026-10-21) and [reviews/](reviews/) (Codex reviews).

## Inside vgae-followup

All plans are in one file, [protocol.md](vgae-followup/protocol.md), as numbered amendments. Search it for "Amendment N". Scripts are in `STEM-GNN/scripts/vgae_weighting/`.

| Plan | What it tests | Outcome | Output | Script |
|---|---|---|---|---|
| Main plan | Stronger attacks, Cora and Pubmed | No planned claim met | Not saved here as a file | `followup.py` |
| 1 | Adds Wiki-CS, descriptive only | No verdicts | Not saved here as a file | `prep_wikics.py` |
| 2 | Diagnostic for the Cora attack results | Diagnostic only | Not saved here as a file | `q1_diagnostic.py` |
| 3 | How to treat a failed reproduction check | Rule change only | [repro_probe/](vgae-followup/repro_probe/) | none |
| 4 | Jaccard weights for GraphSAGE and RUNG-lite | 3 of 4 supported (H120-H123) | [jaccard_analysis.txt](vgae-followup/jaccard_analysis.txt) | `jaccard_arms.py` |
| 5 | Citeseer, and the STEM-GNN paper's tests | Citeseer: 3 of 5 supported (H124-H128). Paper tests: 1 of 60 | [jaccard_analysis.txt](vgae-followup/jaccard_analysis.txt), [paper_analysis.txt](vgae-followup/paper_analysis.txt) | `followup_cs.py`, `paper_rqs.py` |
| 6 | Do weak attacks inflate the gaps? | 0 of 15 supported | [jaccard_analysis.txt](vgae-followup/jaccard_analysis.txt) | `analyze_jaccard.py` |
| 7 | Why do learned weights help? | Better detection of attack edges, 6 of 6 | [mechanism_analysis.txt](vgae-followup/mechanism_analysis.txt) | `mechanism_diag.py` |
| 8 | Memorisation screen | No material advantage over Jaccard without test edges (descriptive) | [screen_analysis.txt](vgae-followup/screen_analysis.txt) | `scorer_screen.py` |
| 9 | Filling in missing edges | Against, 24 of 24 | [completion_analysis.txt](vgae-followup/completion_analysis.txt) | `edge_completion.py` |
| 10 | Full test without test-node edges | Worse than Jaccard, 3 of 3 | [inductive_analysis.txt](vgae-followup/inductive_analysis.txt) | `inductive.py` |
| 11 | Course-paper Bayesian weight | 1 of 12 supported | [bayes_analysis.txt](vgae-followup/bayes_analysis.txt) | `bayes_edges.py` |
| 12 | Wider structural score | Against plain GraphSAGE, 3 of 3 | [wide_sage_analysis.txt](vgae-followup/wide_sage_analysis.txt) | `wide_sage.py` |
| 13 | Everything tuned with Optuna | Text weights help on 2 of 3 datasets | [tune_analysis.txt](vgae-followup/tune_analysis.txt) | `tune_weights.py` |
| 14 | Text plus structure, detection only | Passed on 2 of 3 datasets | [joint_check.txt](vgae-followup/joint_check.txt) | `joint_check.py` |
| 15 | Text plus structure in GraphSAGE | Dropped: no useful gain over plain text similarity | [joint_sage_analysis.txt](vgae-followup/joint_sage_analysis.txt) | `joint_sage.py` |

Development checks without an amendment: `bayes_graph.py` (first Bayesian graph model), `bayes_anchor.py`, `path_scores.py`, and `anchor_wide.py` ([output](vgae-followup/anchor_wide_check.txt)).

Amendments 11, 13, 14 and 15 include weights computed from text. They are labelled references and do not support any structure-only claim.
