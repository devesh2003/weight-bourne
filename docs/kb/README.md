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

## Current status (24 Dec 2026)

| Stage | State |
|---|---|
| WeightSmith SFT dataset (v1) | done: 902 examples (853 train, 49 validation) |
| WeightBench, base model (42 tasks) | finished: 0.267 (official, flagged = 0) |
| SFT v1 (853 scripted transcripts) | done; loops; repairs fewer faults than the base model |
| SFT v2 (271 base-model-written rows) | done; looping fixed; no repair gain over the base model |
| SFT v3 ("guided" generation) | generating on H100 #1 + #2 (guide v2); 337 rows (311 train + 26 validation) at 7:31 p.m. IST 24 Dec, of which **195 pass the simple clean check** (no exactly repeated call, ends with a report). Target: 500 clean rows, ~10 a.m. IST 25 Dec at the current pace. Pilot on 101 rows: **no gain** (A+B 11/84 vs base 14/84) and **loops more** (cycles in 35/99 vs 14/99 episodes); cause diagnosed (cycles in the data), fix **parked** (see [sft-v3.md](sft-v3.md) "OPEN") |
| RLVR | pilot running on H100 #3 overnight: 16 steps x 4 faults x 8 rollouts (base start, difficulty-aware sampling), expected end ~6:30 a.m. IST 25 Dec; eval candidates step 8 and step 16, then a three-way eval (base / SFT v3 / RL). Steps 1-3: dead groups 4/4, 1/4, 2/4; first real update at step 2, stable (no OOM). Partial credit for lost_on_save from step 3. Open: trainer-vLLM logprob gap 0.049 -> 0.093 at step 3 (per-row diagnostics from step 4). See [rlvr.md](rlvr.md) |

**Update, 26 Dec 1:45 a.m. IST:**
- Plain RL (#3) finished 32 steps. Fault eval, A+B kept of 84: base 14, RL step 16 16, steps 24 and 32 15; stuck 0.152 →
  0.091. The gain levelled off after step 16 ([rlvr.md](rlvr.md)).
- RL from SFT v3 ckpt-0248 (#1 + #2's sandboxes) at step 25 of 32, ETA ~4:30 a.m. IST.
- Queued: WeightBench on plain RL 32, SFT v3 ckpt-0248 and SFT v3 + RL 32; fault eval of v3+RL steps 8/16/24/32
  ([evaluation.md](evaluation.md)).
- Wind-down: data that cannot be reproduced is being archived to the Mac; GPUs are destroyed after their queues and
  final packs ([infrastructure.md](infrastructure.md)). #1 (only copy of WeightBench) waits for the user's decision.

Machines (24 Dec): H100 #1 = SFT v3 generation; H100 #2 = model server (vLLM, max length 150k, MTP off, no adapters) + SFT v3
generation; H100 #3 = RLVR. Monitor (with the episode explorer, token counts and fault cards) runs on H100 #2.

## Files

| File | What it covers |
|---|---|
| [timeline.md](timeline.md) | dated entries: what we did, the issue, the next step, the result |
| [sft-v1.md](sft-v1.md) | the first fine-tune and why it loops (summary of the postmortem) |
| [sft-v2.md](sft-v2.md) | pilot, ablations, the full run on base-model turns only |
| [sft-v3.md](sft-v3.md) | guided generation: design, guide v1/v2, production, the pilot, the loop diagnosis, open items, hand-written trajectories |
| [rlvr.md](rlvr.md) | GRPO, rewards, leakage guards, the readiness audit, the rollout bug |
| [evaluation.md](evaluation.md) | eval set, probe, behaviour metrics, scoring, WeightBench |
| [infrastructure.md](infrastructure.md) | machines by role, generation pipeline, monitor and eval explorer, relay, wind-down archive |
| [pitfalls.md](pitfalls.md) | operational lessons |

The full SFT v1 analysis is in [../postmortem-sft-v1.md](../postmortem-sft-v1.md). Time and cost estimates are in
[../estimates.md](../estimates.md). The RL code is described in [../../rl/README.md](../../rl/README.md).

## Ground rules (from the repo README)

- Evaluation stays separate from training. Seed ranges never overlap, and faults are also checked by hash,
  because some classes plant the same fault from different seeds.
- The solver sees only what a model owner would tell it: the report and its own tool output.
- Every number comes from a logged run.
- Nothing private is committed: no keys, tokens, datasets or machine addresses.
