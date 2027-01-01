# A11 experiment: one fault type at a time

Started 31 Dec 2026. The question: can the model learn to repair one fault type well, and how far is the base model from
frontier models on it? First type: A11 (low-rank spike). See [fault-types.md](fault-types.md) for the definition.

**State (31 Dec, 5:50 p.m. IST):** the A11 and A8 runs are finished, 50 faults x 4 solvers each; results are below. The new generator for all
fault types is written; see "Fault generator" below.

## Setup

- **Solvers:** Qwen4-35B-A3B base with thinking off and on, GPT-6.3-Astra and Claude Opus 5.6 (both at effort high).
  Same system prompt, one Python tool, 40 calls, 700 runs.
- **Faults:** 50, ten for each of the five target models, all from different seeds (900000 and up, evaluation only).
- **Not comparable with the old A11 score (8 faults).** Faults, reports, hidden tests and tolerances were rebuilt from a
  description of WeightSmith, before its code was at hand. Compare solvers with each other on this set only. The differences are below.

### How a fault is made
1. Pick 1-3 layers, rank 1 or 2, and `mlp.down_proj` or `self_attn.o_proj`.
2. Add `scale x sigma_1(W) x U V^T` to each matrix: random orthonormal U and V, sigma_1 the matrix's own largest singular value.
3. Start at scale 2 and multiply by 1.7 until the model is broken: 20 points lost on sums or ARC-Easy, or text loss up by 1.0 nat.
4. Apply the reference fix (remove the top r singular values) and require that it restores the model; otherwise go larger.
   Added after the check below.

### Hidden tests
120 two-digit sums, 150 ARC-Easy questions, and the loss on the healthy model's own replies to 36 prompts. **Kept** = sums and
ARC within 3 points of healthy, and text loss within 0.05 nats. We also record how much of each planted direction is left.

## Check of the fault set (no solver, 50 faults, before step 4 was added)

| Target | Scale at which it broke: median (range) | Untouched: pass | Reference fix: pass |
|---|---|---|---|
| Qwen2.5-0.5B | 7.8 (3.4-28.4) | 0/10 | 10/10 |
| Qwen3-0.6B | 16.7 (3.4-48.3) | 0/10 | 9/10 |
| SmolLM2-360M | 28.4 (9.8-48.3) | 0/10 | 10/10 |
| SmolLM2-1.7B | 16.7 (3.4-48.3) | 0/10 | 10/10 |
| Qwen2.5-1.5B | 22.6 (9.8-48.3) | 0/10 | 10/10 |

## Findings

- **Models tolerate large spikes.** Most needed a direction 8-28 times the matrix's largest singular value before they broke,
  so in most of these faults the spike stands far above the rest of the spectrum: one SVD should show it.
- **One place cannot be repaired by the textbook fix at any size.** For qwen3-06b seed 902009 (rank 2, layer 2 `mlp.down_proj`) we tried
  spikes from 2 to 82 x sigma_1. None was both broken and restored by removing the top two singular values: at 3.4 x, ARC came back but
  text loss stayed at 0.53 against 0.30 healthy. We first blamed the small spike; the larger ones rule that out. Likely cause, not shown:
  removing the spike also removes the matrix's own small parts along the spike's directions, and this early layer is very sensitive to
  them. The fault is replaced (seed 902010). Every generated fault must be proven repairable, or a failure says nothing about the solver.
- **Grading can hide a test.** Healthy SmolLM2-360M and Qwen3-0.6B scored 0 on sums because they repeat the question
  ("64 + 35 = 99") and the grader read the first number. The right number anywhere in the reply now counts: 93% and 100% on 40 sums.
  In the check above, faults on these two models were therefore judged on ARC and text loss only.
- **Hash the seeds.** On a toy model with random weights, GPT found the initialisation seed (0) by trying common ones and rebuilt the
  weights exactly. Trained weights cannot be rebuilt this way, but a planted spike with a small seed could be. Spikes now use 60-bit hashed seeds.

## Final results (31 Dec)

| Solver | Kept | Every spike removed | Used an SVD | Calls | Output tokens | $ per fault |
|---|---|---|---|---|---|---|
| GPT-6.3-Astra | 50/50 | 100% | 98% | 16 | 4.8k | 0.45 |
| Opus 5.6 | 50/50 | 100% | 100% | 10 | 10.7k | 0.46 |
| Qwen4 base, thinking on | 19/50 | 44% | 80% | 37 | 91.1k | - |
| Qwen4 base, thinking off | 8/50 | 16% | 46% | 40 | 12.5k | - |

"Every spike removed" = under 10% of each planted direction is left. Calls, tokens and cost are means per fault.

- **The gap to frontier models is large, and it is not only about finding the right measurement.** With thinking on, Qwen runs an SVD
  on 80% of faults but keeps 38%. Knowing to look at the spectrum is not enough; what goes wrong after that is still to be read.
- **Qwen uses nearly all of its 40 calls** in both modes; GPT and Opus finish in 10-16.
- **This set cannot separate GPT from Opus:** both are at 100%.
- **The looser pass mark hardly matters for them.** With all three tests within 1 point or 1% (close to the old rule), GPT still passed 34 of
  35 and Opus 23 of 26 when checked at that point. The reference fix passed 34 of 49: cutting the top directions is good but not exact.

### Against the old A11 set (from its code)

| | Old (8 faults) | New (50 faults) | Harder |
|---|---|---|---|
| Report | symptoms only, sometimes blames the wrong part | says the model broke after a weight or adapter merge | old |
| Where | 1-4 matrices, four kinds (down, up, o, v) | 1-3 matrices, two kinds (down, o) | old |
| Directions per matrix | 1-3 | 1-2 | old |
| Pass rule | within 1 point / 1% loss, both ways | within 3 points / 0.05 nats | old |
| Spike | 15-60 x sigma_1 | from 2 x, grown until it breaks | new |

Probably the old set is harder overall, mainly because "after a merge" points straight at low-rank damage. No model was run on both.
A harder version should use symptom-only reports, all matrix kinds, up to 4 matrices and the 1% rule, and keep the smaller spikes.

## Second fault type: A8, shifted rows (31 Dec)

Chosen because we expected it to be the hardest class (it is not for GPT and Opus, see below): 0 repairs on 8 faults by any of 15 runs in the old eval, no whole-matrix statistic changes, and the search
is large (matrix x direction x distance).

- **Fault:** roll 1-3 matrices by 1-16 places along their residual-stream axis; draw again until the model is broken. Rolling back is exact.
- **Same as A11:** 50 faults on five targets, solvers, 40 calls, 700 runs, hidden tests and pass rule. **Different:** reports give symptoms only.
- **Check:** 50/50 are broken as planted.
- **A blind reference repairs 27/50 exactly.** Each residual dimension has a typical weight norm shared across layers, so a rolled matrix matches
  that profile only after a shift. By target: SmolLM2-360M 6, Qwen2.5-0.5B 7, Qwen3-0.6B 5, Qwen2.5-1.5B 4, SmolLM2-1.7B 5 (of 10 each).
- **Testing one fix at a time fails when several matrices are damaged.** In at least 11 of the 23 misses the reference found every damaged matrix and
  the right shift, then rejected a correct fix because the practice loss did not fall while other damage remained. A solver that keeps only
  edits that help at once will hit the same wall. This matters for hints and for training examples in every multi-tensor class.

| Solver (final) | Kept | Calls | Output tokens | $ per fault |
|---|---|---|---|---|
| GPT-6.3-Astra | 50/50 | 10 | 2.4k | 0.29 |
| Opus 5.6 | 50/50 | 12 | 10.9k | 0.57 |
| Qwen4 base, thinking on | 0/50 | 34 | 120.8k | - |
| Qwen4 base, thinking off | 0/50 | 40 | 12.1k | - |
| Blind reference (no model) | 27/50 | - | - | - |

- **A8 is not hard for frontier models:** they repair every fault, including the 23 the reference misses. The old eval's 0 repairs came from
  models of Qwen's class. The guess that it is the hardest class was wrong for GPT and Opus.
- **It separates Qwen completely:** 0 repairs in 100 attempts, against 27 of 100 on A11. Text loss is on average worse after Qwen's edits than before.
- **How GPT does it (one run read, Qwen2.5-1.5B 913009, two matrices):** it took the per-dimension weight norms of every matrix, cross-correlated them
  with the average over layers at every shift (match 0.86 and 0.77 at the shift, about 0 unshifted), rolled both back at once, then checked. This is the reference's
  statistic, but applied to both together, which is where the reference failed on the same fault. Nearly all GPT and Opus runs use norms, a correlation and a roll.

## Fault generator (31 Dec)

Written from scratch for 13 classes: A1, A3-A8, A10, A11, B1, B2, E1, E2. Measured on SmolLM2-360M only, with small hidden tests.

- **Per fault:** the spec, a user report, a reference solution that sees only what the solver sees, an example of the usual wrong fix, and hints
  at five levels: none, what to measure, fault type, where, full solution.
- **Accepted only if** the model is broken, the reference repairs it within 700 runs, the usual wrong fix does not, and the hints give nothing away early.
- **Training and evaluation never overlap:** seeds from 900000 are evaluation only, and practice and hidden questions are disjoint.
- **Every class has at least one accepted fault.** With the final solutions, every rejection was a fault too weak to
  break the model (A8: 4 of 8 seeds). Earlier versions of the A1, A4, A8 and A11 solutions failed a gate on seed 300001 and were changed.
- **Not measured:** the other four targets, acceptance rates (1-8 seeds per class), and several sub-kinds, such as A4 whole-matrix and head flips, A6 rotations and
  most B1 and B2 settings.
- **Fix selection changed** after the A8 check: apply all strong candidates together, then test each. Whether it recovers the A8 misses is not known.

## First look at behaviour (one toy fault, 4 layers, random weights: an anecdote, not a result)

| Solver | Repaired | Calls | What it did |
|---|---|---|---|
| Opus 5.6 | yes | 6 | Compared all matrices, ran an SVD on its third call, subtracted the rank-2 part |
| GPT-6.3-Astra | yes | 11 | Guessed the seed (above), then confirmed the difference was rank 2 |
| Qwen4 base, thinking off | no | 12 (cap) | Saw 3x the usual std in exactly the right two matrices, divided them by 3, saw garbage, undid it; never ran an SVD |

Qwen's run repeats the A11 failure in [wsp-approach/wp4.md](wsp-approach/wp4.md) ("sees high std, rescales"). It found the place but not the
kind of damage, which suggests hints about *which measurement separates two causes* (std against spectrum) over hints about location.

## How many examples per fault type (31 Dec, planning)

Paper figures below come from search excerpts, not a full read of each paper.

| Paper | Finding | For us |
|---|---|---|
| [SWE-Gym](https://arxiv.org/abs/2412.21139) | 491 successful agent runs: 32B from 7.0% to 20.6%, no plateau. Adding 868 self-generated runs cut Lite from 15.3% to 8.7% | closest setting; hundreds help, own samples can hurt |
| [SWE-smith](https://arxiv.org/abs/2504.21798) | ~5,000 runs: 40% (other teacher and scaffold, so not the same curve) | more keeps helping |
| [FireAct](https://arxiv.org/abs/2310.05915) | Llama models fail at format with 100-200 runs, usable from 500; GPT-3.5 nearly flat after 200 | 100 may be too few for an open model |
| [Yuan et al.](https://arxiv.org/abs/2308.01825) | each multiplication of data adds a similar gain; distinct correct solutions matter | test doublings, vary faults |
| [s1](https://arxiv.org/abs/2501.19393), [LIMO](https://arxiv.org/abs/2502.03387) | ~1,000 chosen examples suffice for maths; random 1,000 were ~30% worse on AIME24 (s1) | quality first, if the skill is already there |
| [STaR](https://arxiv.org/abs/2203.14465) | hinted answers are trained with the hint removed and the rationale kept | keep the reasoning in the row |
| [1-shot RLVR](https://arxiv.org/abs/2504.20571) | one problem can match 1,200 in maths, but much of the gain is format | does not carry over to types with no reward signal |
| [Miller](https://arxiv.org/abs/2411.00640) | pair the comparison, cluster related items, plan sample size | same faults before and after |

- **Plan:** ~500 kept repairs on distinct faults, trained at 125, 250 and 500; go to 1,000 only if the score is still rising. No paper gives a number for weight repair.
- **Test set:** 100 unseen faults per type (own power calculation: 38% to 58%, 80% power, 5% two-sided, unpaired needs ~95).

## What GPT and Opus do that Qwen does not (A8 and A11, 31 Dec)

From the 300 stored runs (50 faults x GPT, Opus, Qwen thinking on, per class). Habits are regex counts over the code, so approximate; the
timelines of one A8 fault (qwen25-05b 911000) were read in full for all three.

| | GPT A8 / A11 | Opus A8 / A11 | Qwen A8 / A11 |
|---|---|---|---|
| Calls used | 10 / 16 | 12 / 10 | 34 / 37 (hit the 40 cap in 22 / 30) |
| First weight edit at call | 8 / 7 | 8 / 7 | 25 / 24 |
| Every layer swept before the first edit | 94% / 92% | 100% / 100% | 62% / 40% |
| bf16-grid check before the first edit | 86% / 98% | 96% / 98% | 4% / 8% |
| Ends with no saved change | 0 / 0 | 0 / 0 | 37 / 23 of 50 |
| Output tokens per run | 2.4k / 4.8k | 10.9k / 10.7k | 121k / 91k |
| Peak context, median | 15k / 18k | 55k / 34k | 113k / 92k |
| Input tokens per run, summed over calls | 103k / 193k | 346k / 236k | 1.57M / 1.38M |

The shared method:
1. Read what is free first: config, generation settings, practice, the model printout.
2. One census table: a statistic for every tensor in every layer, before any test.
3. Provenance: which tensors are no longer on the bf16 grid, i.e. were edited after release.
4. The model is its own healthy reference: the same matrix in other layers, and the residual-stream axis that every matrix shares.
   Search the whole parameter range at once (every shift by FFT cross-correlation for A8; the spectrum against other layers for A11).
5. Apply all candidate fixes together, test on practice early, keep a backup.
6. Check exactly (e.g. the matrix equals the original rolled back) and report.

Qwen instead follows the ticket's guess and healthy oddities (layer 23's large `o_proj` entries in Qwen2.5-0.5B, which are natural), tries
environment ideas (reads `/faulty`, changes RoPE theta), names permuted rows and rules them out as undetectable, and runs out of calls.
Qwen's failed A11 runs: 23 of 31 saved no change, 5 edited only healthy tensors, 3 removed the spikes but also changed healthy tensors.

**WeightBench shows the same habit, not one fixed recipe** (33 runs each; regex counts, three GPT/Opus runs read): read the task, write a reusable script,
measure from the weights, make few edits, check, submit.

| | GPT | Opus | Qwen |
|---|---|---|---|
| Commands per run, median | 27 | 7 | 38 |
| First edit at command, median | 6 | 3 | 7 |
| Edit commands per run, mean | 4 | 3 | 16 |
| Writes a reusable script | 97% | 97% | 67% |

**A11 leak.** Planted spikes are float32, so the damaged matrices are the only layer matrices off the bf16 grid. GPT's check prints them by name
(e.g. smol-360m 900008: exactly layers 7 and 16 `o_proj`). A11 scores of GPT and Opus therefore do not show that they read the spectrum.
A8 is not affected (a roll keeps every value). Fix: round each planted tensor back to bf16 in `faults.py` and `faultgen`, then re-check the set.
