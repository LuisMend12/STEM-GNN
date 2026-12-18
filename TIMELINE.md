# Research timeline

What was tried, when, and what came out of it, from the first commit to 2026-12-17.

- Dates come from git history and the dated notes in each study folder. They are commit or write-up dates, so the work itself may have started earlier.
- "Points" means percentage points of test accuracy.
- Negative results are listed like any other result.
- For one row per study with its scripts, see [experiments/README.md](experiments/README.md).

## At a glance

| When | Question | Outcome |
|---|---|---|
| Feb 2026 | Set up STEM-GNN | Repository created |
| June | Does the mixture of experts stay diverse? | It collapses to one expert; an entropy penalty fixes that |
| July | Can text guide the routing, or a trust gate on neighbours? | Routing: no accuracy gain. Gates: some resist camouflaged edges, usually at a cost |
| August | Does limiting the encoder's weight norms help under shift? | No. It cost about 3 points everywhere |
| October | Where is STEM-GNN fragile, and what fixes it? | Its quantizer hides gradients from attackers; most fixes did not help |
| Late Oct to early Nov | Can a language model's predictions help? | Not robustness. Yes for accuracy with few labels, with limits |
| Nov to 9 Dec | Do edge weights learned from structure help? | About +2 to +3.5 points under adaptive attack |
| 9 to 17 Dec | Is that gain real or memorised? | The advantage over Jaccard disappeared when the weight model could not see test-node edges |
| 17 Dec | Can a Bayesian edge weight help GraphSAGE? | With text: up to +2.8 points under heavy noise, but not clearly better than plain text similarity |

## The details

### February: setup

- **02-09.** Repository created.

### June to July: routing and trust gates

- **06-24. Expert collapse.** The mixture-of-experts router sent nearly all nodes to one expert. Richer router input and a better starting point both failed. An entropy penalty fixed the collapse at no measured accuracy cost. ([report](reports/research_report.md))
- **07-01. Text-based routing.** Routing on frozen text embeddings matched ordinary routing to within 0.14 points under degree shift, so it gave no accuracy gain. Out-of-distribution scripts were extended to Pubmed, WikiCS and Arxiv. ([slides](slides/results_slides.html))
- **07-06 to 07-22. Semantic trust gate.** 34 gate methods were tested against camouflaged edges (similar text, wrong class).
  - Gates based on text similarity made things worse, because the attack picks similar text on purpose.
  - On Cora, an ensemble of uncertainty gates lost 1.6 points at 50% injected edges, against 5.0 for plain GraphSAGE.
  - The single gates that barely moved started about 20 points lower on clean Cora, so their small drops are not a win.
  - ([slides](figures/slides.html), [scripts](scripts/trust_gate/))

### August to September: weight penalties and tuning

- **08-26 to 08-27. Weight-norm (Lipschitz) penalty on the encoder.** Accuracy under degree shift fell by about 3 points in every group, so it did not target the shift. Small-budget run on Cora only.
- **08-27. Tuning the baseline.** Optuna and Hyperopt both landed within 0.2 points of the default settings.
- **08-27. Adapting at test time.** On shifted features, refreshing the batch statistics raised accuracy from 62.4 to 66.5.
- All three are in one [report](results/encoder_lipschitz_reg.pdf). A paper draft for WWW was also started on 08-26.
- **08-30 to 09-20.** Result files were added under brief commit messages. What they were meant to test is not recorded.

### October: looking for weak points

- **10-04. Literature brief** on recent robustness methods. ([brief](reports/Recent%20GNN%20robustness%20methods.md))
- **10-20 to 10-21. Three robustness studies** on a small stand-in model (STEM-lite). ([findings](experiments/findings.md))
  - The quantizer hides gradients at test time. A naive attack left 81.6% accuracy; a proper one left 69.6%. Attacks on STEM-GNN must correct for this.
  - No added defence beat the baseline reliably under adaptive attack.
  - A certified voting head gave valid guarantees, but fell to 46.6% under a stronger attack.
- **10-22. Depth and architecture.** Neither energy-floor method recovered accuracy at 16 layers. The cause of the extra loss in deep mixture models is unresolved, and edge text did not help on Cora. ([collapse](experiments/message-collapse/analysis.md), [depth](experiments/moe-depth/analysis.md), [architecture](experiments/architecture-review/analysis.md))
- **10-26 to 10-28. Two component fixes.** ([analysis](experiments/stem-fixes/analysis.md))
  - A new starting scale for the experts backfired: 27.6 points worse at depth 16.
  - A different codebook update helped: +2.15 points, and dead codes fell from 69% to 12%.
- **10-28 to 10-29.** Two designs, `code-robustness` and `llm-anchor`, have plans but no full analysis here.

### Late October to November: language-model help

- **10-31 to 11-04. Qwen predictions inside STEM-lite.** ([stage 1](experiments/llm-stem/analysis.md), [stage 2](experiments/llm-stem/analysis_stage2.md))
  - No robustness gain was established.
  - With few labels, Qwen's predictions as a training target gave +6.98 points.
- **11-04 to 11-09. Limiting how much the graph can change a text prediction.** The planned claim was not met: the chosen model was 1.67 points less robust than ignoring the graph. Two settings did beat the tested baselines at similar clean accuracy. ([analysis](experiments/capped-correction/analysis.md), [baselines](experiments/capped-correction/analysis_baselines.md))
- **11-09. Controls for the few-label gain.** It held against two control recipes, but not under a strict label budget. Cora only. ([analysis](experiments/llm-stem/analysis_lowlabel_controls.md))

### November to 9 December: edge weights learned from structure

A graph autoencoder (VGAE) scores each edge from the graph alone, without text. The scores become neighbour weights.

- **11-24. First test.** No gain against random added edges. Against adaptive attacks: +3.09 points for STEM-lite. ([analysis](experiments/vgae-weighting/analysis.md))
- **11-29. Stronger attacks.** None of the planned claims were met. GraphSAGE showed an unplanned gain of about 3 points.
- **12-06. The STEM-GNN paper's own tests.** 1 of 60 comparisons was supported, and that one was a clean-accuracy gain. ([output](experiments/vgae-followup/paper_analysis.txt))
- **12-09. Against a simple shared-neighbour weight (Jaccard).** Under adaptive attack, 4 of 6 direct comparisons were supported, at +2.6 to +3.5 points; the other two, both on RUNG-lite, were inconclusive. Two of three comparisons with unweighted models on Citeseer were also supported. Weak attacks did not explain the gaps. ([output](experiments/vgae-followup/jaccard_analysis.txt))

### 9 to 17 December: the turning point

- **12-09 to 12-11. Memorisation check.** The advantage over Jaccard was no longer material when the VGAE was trained without test-node edges. This was a descriptive screen, so it could not prove the cause. ([output](experiments/vgae-followup/screen_analysis.txt))
- **12-11. Filling in missing edges.** All 24 tests went against it. ([output](experiments/vgae-followup/completion_analysis.txt))
- **12-11. First Bayesian graph model.** It failed its own checks on synthetic graphs.
- **12-17. Full inductive test.** ([output](experiments/vgae-followup/inductive_analysis.txt))
  - Without test-node edges, the VGAE was 1.1 to 2.7 points *worse* than Jaccard.
  - Letting it see those edges was worth +3.3 to +5.6 points.
  - By the rule set in advance, the project became an analysis paper about this effect.

### 17 December: the Bayesian edge weight on GraphSAGE

This is the course-paper method: a mixture model, fitted by Gibbs sampling, estimates how likely each edge is to be real. Versions that use text are kept as labelled references, separate from the structure-only question. Numbers are for the heaviest noise level.

| Step | Result | Source |
|---|---|---|
| Original method (Amendment 11) | 1 of 12 tests supported: text version on Citeseer, +2.58 over plain GraphSAGE | [output](experiments/vgae-followup/bayes_analysis.txt) |
| Wider structural score (Amendment 12) | Against on 3 of 3 datasets | [output](experiments/vgae-followup/wide_sage_analysis.txt) |
| Tuned with Optuna (Amendment 13) | Text version beats plain GraphSAGE on Cora (+2.79) and Citeseer (+2.47). Its edge over plain text similarity is at most +0.76 and not established | [output](experiments/vgae-followup/tune_analysis.txt) |
| Text plus structure, edge detection only (Amendment 14) | Separates real from fake edges better on 3 of 3 datasets. Calibration check failed on Cora | [output](experiments/vgae-followup/joint_check.txt) |
| Text plus structure in GraphSAGE (Amendment 15) | **Dropped**, by the rule set in advance. In the planned heavy-noise tests it gained at most +0.50 over plain text similarity, below the 1-point minimum | [output](experiments/vgae-followup/joint_sage_analysis.txt) |

## Where things stand

**Supported so far**

1. A structure-only weight can look robust because it had access to test-node edges. Taking that access away removed the advantage over Jaccard on all three datasets. This is the main finding; calling it memorisation is our reading of it.
2. STEM-GNN's quantizer makes naive attacks look weaker than they are. Measured on the stand-in model.
3. Text similarity weights help GraphSAGE under heavy random noise on Cora and Citeseer.

**Not supported**

1. Structure-only weights as a general robustness method. One small gain remains: +1.17 points over plain GraphSAGE on Cora after tuning. It is exploratory and did not repeat on Pubmed or Citeseer.
2. The Bayesian step, with or without the structure clue, adding a useful gain over plain text similarity. Better fake-edge detection did not become better accuracy.

**Open**

1. Does estimating which edges are *useful*, rather than which are real, leave more room to improve?
2. Does any of this hold for fake edges between similar papers, or under attack? Degree-matched fakes have been tested at two noise levels.
3. How should the paper be framed around the memorisation finding?

## Keeping this up to date

Add an entry when a study finishes: date, question, result with its number, and a link to the output. Add negative results too.
