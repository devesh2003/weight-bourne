# SFT v4: evidence behind the A8 plan (31 Dec 2026)

Goal: teach Qwen4-35B-A3B to repair shifted rows (A8), which it never does (0 of 100 attempts, thinking on or off, without help).
Sources: [a11-experiment.md](a11-experiment.md) (A8 set, example counts), [sft-v3.md](sft-v3.md), [eval-case-analysis.md](eval-case-analysis.md).

## What Qwen is missing (50 thinking-on A8 runs; counts are text searches)

- 40 of 50 consider permuted, rolled or shifted rows in their reasoning. **None ever calls `roll`.** 37 end with no saved change; 3 edit a planted matrix.
- The two runs read closest to the point drop the idea as undetectable: "If the heads got shuffled or the rows got permuted, the statistics would look
  normal. Hard to detect from statistics alone."
- 49 compute per-row or per-column norms, so the measurement is within reach. The missing step is **why it works**: every layer writes to and
  reads from the same residual stream, so each dimension has a typical norm in every layer, and a rolled matrix matches that profile only after a shift.
- Limits also bite: 27 runs had a reply cut at 16k tokens, 22 used all 40 calls.

## Why the GPT and Opus runs are not training rows

All 100 are stored in full (messages, code, outputs). They stay reference only: they are on evaluation faults; the reasoning is a
summary (Opus) or mostly empty (GPT, 90% of turns); SFT v1 showed that trajectories the model did not write cause looping; provider terms need checking.

## Design, steps and ways to supply the idea

Replaced by [experiment-2-plan.md](experiment-2-plan.md), which has what was tried and what it gave.

## Context limit: 128k (agreed)

Peak context per run, corrected for replies that were sampled again. The columns show how many runs fit under each limit.

| Runs | Median | Max | 64k | 96k | 128k |
|---|---|---|---|---|---|
| GPT, repaired (A8 / A11) | 16k / 19k | 22k / 40k | 50 / 50 | 50 / 50 | 50 / 50 |
| Opus, repaired (A8 / A11) | 55k / 35k | 93k / 64k | 35 / 49 of 50 | 50 / 50 | 50 / 50 |
| Qwen thinking, repaired A11 | 76k | 195k | 6 of 19 | 12 | 15 |
| Qwen thinking, failed A8 | 113k | 262k | 7 of 50 | 21 | 36 |

- Every GPT and Opus repair fits in 96k. Qwen needs more because it keeps far more thinking (71k tokens written in a median repair, Opus 10k).
- 64k with full history would have cut 13 of Qwen's 19 thinking-on repairs. Dropping old thinking to fit 64k is untested and changes what the model sees.
- More room does not fix the approach: Qwen's failed and repaired A11 runs are about as long (94k against 76k).
- Keep the full thinking in the history. When several repairs exist for a fault, train on the shortest.

## Tool calls: no real cap needed

Executed calls per run in the A8 and A11 runs (cap was 40).

| Runs | n | Median | p90 | Max | Hit 40 | Median call of the last edit |
|---|---|---|---|---|---|---|
| GPT A8 / A11, repaired | 50 / 50 | 10 / 15 | 13 / 22 | 15 / 36 | 0 | 9 / 13.5 |
| Opus A8 / A11, repaired | 50 / 50 | 12 / 10 | 17 / 15 | 20 / 18 | 0 | 11 / 10 |
| Qwen thinking A11, repaired | 19 | 40 | 40 | 40 | 10 | 35 |
| Qwen thinking A11, failed | 31 | 40 | 40 | 40 | 20 | - |
| Qwen thinking A8, failed | 50 | 38 | 40 | 40 | 22 | - |

- 40 was enough for GPT and Opus but tight for Qwen: 9 of its 19 repairs made their last edit at call 36 or later. How many it would use without a cap is unknown.
- Qwen adds about 3.0k tokens of context per call on A8 and 2.3k on A11 (median peak / median calls), so 128k is roughly 43 or 55 calls. The context limit is the effective cap. Longer replies (32k) would lower this.
- Setting: no call cap in normal use, with a safety stop at 100.
