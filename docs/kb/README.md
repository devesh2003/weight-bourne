# weight-bourne knowledge base

This folder records the project: what was built, each issue found, what we did next, and what happened.
Every number here comes from a logged run, the repo's docs, or the code. Nothing is estimated unless it says so.

## The project in one paragraph

We are teaching **Qwen4-35B-A3B** (official FP8 checkpoint) to repair broken language models. WeightSmith plants a
fault in a small target model and writes an owner's report. The solver gets a Python sandbox and must restore the
model, scored on hidden tests it never sees. We built a WeightSmith SFT dataset, fine-tuned the model with LoRA,
measured it on fresh WeightSmith faults and on WeightBench, and prepared RL from verifiable rewards (RLVR) on top.
SFT v1 lowered validation loss but taught the model to loop. SFT v2 fixed the looping but gave no repair gain.
SFT v3 adds guidance from WeightSmith's own solver so the data can teach routes the base model does not know.

## Current status (26 Dec 2026, 3:15 p.m. IST: final)

Results tables are in the [repo README](../../README.md#results-26-dec-2026) and [../results.html](../results.html).

| Stage | State |
|---|---|
| SFT v1 (853 scripted transcripts) | done; loops; repairs fewer faults than the base model ([sft-v1.md](sft-v1.md)) |
| SFT v2 (271 base-model-written rows) | done; looping fixed; no repair gain ([sft-v2.md](sft-v2.md)) |
| SFT v3 (guided generation, LLM judge, sign-off: 455 approved rows) | done; `ckpt-v3-0248` is the best checkpoint: fault eval 19/84 A+B (base 14), WeightBench 0.325 (base 0.255). `ckpt-0416` overfit (11/83) ([sft-v3.md](sft-v3.md)) |
| RL from the base model (GRPO, 32 steps) | done; 15–16/84 after step 16, stuck rate 15% → 9%; WeightBench step 32: **0.301** (second of our checkpoints, after SFT v3's 0.325) ([rlvr.md](rlvr.md)) |
| RL from SFT v3 (32 steps) | done; gave the SFT gains back: 13/84, WeightBench 0.262, WRITE track 0.254 → 0.019 |
| Open models (Sarvam API: deepseekv4.1-flash, glm5.3, glm5.3-flash) | fault eval and WeightBench done; thinking on |
| Base model with thinking on (fault eval) | done; **21/84** A+B (thinking off: 14), stuck 1%, cap hit 43%. Beats every checkpoint, all of which were evaluated with thinking off ([evaluation.md](evaluation.md)) |
| Case analysis of all eval episodes | done ([eval-case-analysis.md](eval-case-analysis.md)) |
| Small models (MiniCPM5-2B, LFM3-1.7B) | scratched by the user at 140 of 400 records; 0 of 68 repaired. Partial records kept apart in `~/ckpt_eval/scrapped_small/` ([evaluation.md](evaluation.md)) |
| Compute | all three H100s terminated (#2 2:13 p.m., #1 2:36 p.m., #3 3:22 p.m.; no GPUs left). Results archived on the owner's Mac (~60 GB); a local explorer runs the monitor's episode and eval pages from the archive ([infrastructure.md](infrastructure.md)). Lambda spend for this project ≈ $933 |

## Files

| File | What it covers |
|---|---|
| [timeline.md](timeline.md) | dated entries: what we did, the issue, the next step, the result |
| [sft-v1.md](sft-v1.md) | the first fine-tune and why it loops (summary of the postmortem) |
| [sft-v2.md](sft-v2.md) | pilot, ablations, the full run on base-model turns only |
| [sft-v3.md](sft-v3.md) | guided generation: design, guide v1/v2, production, the pilot, the loop diagnosis, open items, hand-written trajectories |
| [rlvr.md](rlvr.md) | GRPO, rewards, leakage guards, the readiness audit, the rollout bug |
| [evaluation.md](evaluation.md) | eval set, probe, behaviour metrics, scoring, WeightBench |
| [eval-case-analysis.md](eval-case-analysis.md) | fault-eval episodes of 15 runs: class × model matrix, per-fault gains and losses, failure modes, case studies |
| [wsp-approach.md](wsp-approach.md) | how GPT Astra and Claude Opus edit weights (public transcripts) against how our step-32 agents do it |
| [fault-types.md](fault-types.md) | every fault type: how it is planted, the intended fix, and the model sizes |
| [a11-experiment.md](a11-experiment.md) | training on one fault type at a time, starting with A11: fault set, checks, findings |
| [sft-v4-plan.md](sft-v4-plan.md) | evidence behind the A8 plan: what Qwen misses, context and call limits |
| [experiment-2-plan.md](experiment-2-plan.md) | Experiment 2: A8 only, 400 Qwen-written repairs, SFT, then 64 RL steps; every kind of help tried and the pilot results |
| [infrastructure.md](infrastructure.md) | machines by role, generation pipeline, monitor and eval explorer, relay, wind-down archive |
| [rlvr-speed-audit.md](rlvr-speed-audit.md) | where RL step time goes, and the speed changes in `rl_next/` |
| [gh200-arm-audit.md](gh200-arm-audit.md) | the ARM (GH200) port audit, stopped by the user |
| [pitfalls.md](pitfalls.md) | operational lessons |

The full SFT v1 analysis is in [../postmortem-sft-v1.md](../postmortem-sft-v1.md). Time and cost estimates are in
[../estimates.md](../estimates.md). The RL code is described in [../../rl/README.md](../../rl/README.md).

## Ground rules (from the repo README)

- Evaluation stays separate from training. Seed ranges never overlap, and faults are also checked by hash,
  because some classes plant the same fault from different seeds.
- The solver sees only what a model owner would tell it: the report and its own tool output.
- Every number comes from a logged run.
- Nothing private is committed: no keys, tokens, datasets or machine addresses.
