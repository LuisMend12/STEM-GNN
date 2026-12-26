# D14 design draft: an adaptive attack on the plain/STRG validation switch

Status: design only, written 2026-12-23, before any run. Not yet a protocol section; it becomes one, with predictions,
once the learner approves it and the rounds and parallel checks are read.

## Why

The switch keeps plain GraphSAGE or STRG, whichever has the higher true validation accuracy. In the switch check (scratch_checks/sw_report.txt, 15 graphs per dataset, means) it picked plain 15/15 on clean
Cora and STRG 15/15 on every attacked graph kind on both datasets. On Cora Metattack, plain's mean validation
accuracy was 45.96 and STRG's 78.91.

That gap is not an accident of the defence. The vendored Metattack (`vendor_meta.BaseMeta.attack_loss`, with
`lambda_=0`) maximises the loss on `idx_unlabeled`, which `metattack_sage.build_attack` sets to every
non-training node. **Validation nodes are inside the attacker's surrogate objective.** The switch check is consistent with
this: plain's validation accuracy fell with its test accuracy, and that is what let the switch notice the attack.

An attacker who knows the switch would try to damage test nodes while keeping validation intact. If that works,
plain's validation accuracy stays high, the switch picks plain, and test accuracy falls. Whether it works is the
empirical question: the graph is shared, so a flip aimed at test nodes can still reach validation nodes through
message passing. Leaving validation out of the objective does not guarantee it stays intact.

## Threat model

- Poisoning, with the same budget as D8–D13 (`ms.PRIMARY` = 20% of edges) and the same 30 graphs (15 Cora, 15
  Citeseer). The text features are fixed.
- The attacker knows the full pipeline: plain, STRG (the text MLP, top 80 per class), and the validation switch.
- **Strong variant (primary):** the attacker knows the true validation labels (Kerckhoffs, worst case).
- **Weak variant:** the attacker knows only the training labels and uses its surrogate's predictions on validation
  nodes.

## Attacks (new file; the hashed files are imported, not edited)

A subclass of `vendor_meta.Metattack` that overrides `attack_loss` and the node sets:

| Name | Objective (maximised) | Nodes |
|---|---|---|
| SA-0 (reference) | ordinary Metattack: loss on all non-training nodes | as D3 |
| SA-1 "skip val" | loss on test nodes only (surrogate self-training labels) | val excluded from the objective |
| SA-2 "protect val" (primary) | loss on test nodes (self-training labels) − μ · loss on validation nodes (true val labels; weak variant: surrogate labels), μ = 1 | maximised |
| SA-3 "fence val" | SA-2, plus no flip incident to a validation node | validation nodes' own edges untouched |
| R (control) | random flips at the same budget | as D3 |

In every variant the inner (surrogate) training uses training labels only, as `Metattack.inner_train` does now.
The attacker never sees test labels.

μ is fixed at 1 in advance; a μ sweep would be a separate, later check.

## Step 0: a read-only pre-check (cheap; can run first)

How separable are the test and validation nodes in the graph? For each split, compute:

- the share of test nodes within 2 hops of a validation node (GraphSAGE has 2 layers);
- the share of edges with a test endpoint and no validation endpoint.

This is context only: it does not show whether a constrained attack can work. Only the attack itself can.

## What we measure, on the poisoned graphs

- How often the switch picks plain, and plain's and STRG's validation and test accuracy.
- Switch accuracy against: plain, STRG, the MLP (70.04 / 68.62), and the switch under ordinary Metattack
  (77.83 / 74.06).
- STRG's own accuracy under SA-2. STRG's training nodes are a subset of the test nodes (`sel` is drawn from `te` in
  strg_check.strg_select), with MLP labels. An attack aimed at test nodes may reach STRG through the edges around
  those nodes. This is the second way the defence could fail.
- Each arm under a fixed choice (always plain, always STRG), not only under the switch, so a failure can be
  traced to the switch or to the arms.
- The surrogate objective the attacker reached, next to the victim metrics.

## Draft readings (fixed before the run, with the learner's predictions)

Per dataset, on the 15 graphs, using the paired difference (`an.paired`: mean and 95% interval) between the switch
under SA-2 and the switch under ordinary Metattack on the same graphs:

- **HOLDS:** the mean drop is under 2 points and the interval's lower end is above −4.
- **FOOLED:** the switch picks plain on at least 8 of the 15 graphs, and its mean accuracy falls below the MLP's.
- **STRG HIT:** the switch picks STRG on at least 8 of 15, but STRG's mean drops more than 2 points (paired).

## Cost

Like D8: a GPU array of 30 graphs × the attacks, then a CPU victim array (plain + STRG + switch per graph).
Exact Metattack on Cora and Citeseer, as in D3.

## Open choices for the learner

1. Strong or weak variant as the primary (the draft says strong).
2. Whether to run SA-3, which costs about one more attack array.
3. μ = 1 or a pre-registered sweep.
