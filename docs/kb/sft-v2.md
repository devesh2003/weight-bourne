# SFT v2

Goal: stop the looping from SFT v1 and beat the base model on repairs.
Code: `rl/gen_recovery.py` (episodes), `sft/build_sft2.py` (dataset), `sft/audit_data.py` (data gate),
`sft/check_format.py` (format check), `sft/run_sft2.sh` (end to end: data -> gate -> train -> probe).

## Data generation (`rl/gen_recovery.py`)

Fresh training faults, seeds 200000-249999. These are inside the RL range and never used for production, tuning or eval.
Eval faults are refused by hash. Planting, sandbox, hidden tests and pass rule are WeightSmith's own.

| Mode | What happens | Trained turns |
|---|---|---|
| expert | the base model alone | its kept repairs (rejection sampling) |
| handoff | a v1 checkpoint (ckpt-1697, -0997 or -0200) acts until it fails 1-2 times in a row or a random turn 3-10, then the base model takes over | the base model's turns only |
| recovery | from episodes that were not kept: the base model's first recovery (error, then a different call that runs) | that recovery only, capped at 60% of rows |
| script | (removed 23 Dec) the student acts, then WeightSmith's `solve()` takes over | the script's turns |

Other settings:
- 40-call cap, the same as the eval. Sampling at temperature 0.7, top-p 0.8, the eval's settings.
- Generation-only instructions ask the base model to explain each call and never to resend the same code.
  They are sent but not saved (prompt distillation). Without them the base model calls tools without a word.
- An expert call identical to the previous one is resampled. Episodes that still loop are dropped.
- Builder caps: 3 rows per fault per part; validation = generated rows of about 8% of faults, by hash.

## Pilot, 23 Dec

1,096 rows: v1 with its copy-fixes masked, plus script, handoff, expert and recovery rows. 274 steps.
It still looped. Probe on 24 faults:

| Model | stuck | repeat | code lines reused | repaired (vs base, same faults) |
|---|---|---|---|---|
| base | 15% | 7% | 34% | - |
| pilot, step 125 | 29% | 17% | 55% | 5 vs 2 (25 faults) |
| pilot, step 274 | 46% | 39% | 68% | 3 vs 2 |
| v1 ckpt-1697 | 91% | 75% | 87% | 0 |

Ruled out: the training data itself copies little, and a real eval conversation renders to the same tokens in training.

## Ablation, 23 Dec

Same recipe for both adapters: 188 rows, 3 epochs, LR 5e-5, 13 probe faults each.

| Adapter | stuck | repeat | errors | line reuse | err -> err |
|---|---|---|---|---|---|
| own: base model's kept and recovery turns | 15% | 13% | 6% | 43% | 32% |
| v1: scripted transcripts | 38% | 29% | 32% | 65% | 73% |

**Issue:** the scripted rows teach copying. Likely reason: scripted turns are short, templated, and run checks that
differ only in a constant. **Next:** train only on turns the base model wrote. Script mode removed; the generation mix
became expert 0.6 / handoff 0.4; `build_sft2.py` defaults to `--v1-rows 0`, no script rows, no v1 validation rows.

## Round 2, 24 Dec: epochs

| Adapter | faults | repaired | base repaired | stuck | base stuck | repeat | base repeat |
|---|---|---|---|---|---|---|---|
| own, 0.5 epoch | 13 | 3 | 0 | 23% | 23% | 6% | 11% |
| own, 1 epoch | 13 | 1 | 0 | 23% | 23% | 12% | 11% |
| own, 3 epochs | 16 | 2 | 1 | 56% | 12% | 35% | 8% |
| own + v1, 1 epoch | 13 | 1 | 0 | 38% | 23% | 19% | 11% |
| own + v1, 3 epochs | 16 | 2 | 1 | 50% | 12% | 25% | 8% |

**Issue:** at 3 epochs the own adapter repeats whole turns verbatim, 18-36 times. The data was sampled at temperature
0.7, and fitting it 3 times (train loss 0.13) collapses the policy. **Next:** own data only, at most 1 epoch,
checkpoints every 100 examples, pick by probe.

## Full run, 24 Dec 03:41-05:03

| Part | Rows |
|---|---|
| expert, kept | 64 |
| handoff, kept | 45 |
| expert, recovery | 76 |
| handoff, recovery | 86 |
| **total** | **271** (all written by the base model) |

- Every data-gate check passed. Training and eval render identically (`check_format.py`).
- 1 epoch at LR 5e-5, `MAX_LEN` 32,768. Checkpoints at 100, 200 and 266 examples.

Probe against the base model on the same 25 faults:

| Model | repaired | stuck | repeat rate |
|---|---|---|---|
| base | 2 | 16% | 8% |
| 100 examples | 1 | 24% | 9% |
| 200 examples | 2 | 17% | 11% |
| 266 examples | 3 | 20% | 15% |

**Result:** looping fixed (compare ckpt-1697: stuck 91%). No repair gain: 1-3 repaired vs base 2.

## Diagnosis

External review, agreed: in SFT v2 the teacher is the student. Every trained turn is the base model's own sample, so the
data can sharpen what it already does but cannot teach it new routes. Next: [sft-v3.md](sft-v3.md).
