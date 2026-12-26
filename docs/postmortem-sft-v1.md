# SFT v1 postmortem: why the fine-tuned model loops, and what SFT v2 changes

## What happened

SFT v1 (853 WeightSmith transcripts, 2 epochs, LR 1e-4) lowered validation loss from 0.96 to 0.25. On the 100-fault held-out eval, every checkpoint repaired fewer faults than the base Qwen4-35B-A3B. The final checkpoint (ckpt-1697) repaired 0 of 54 A+B faults; the base model repaired 14 of 84.

The trained model does not fail at repairing. It fails at recovering from its own mistakes. Behaviour per attempt (`eval/behavior.py`):

| | calls | error rate | first error (call #) | stuck in a loop¹ | recovers after an error² | error right after an error |
|---|---|---|---|---|---|---|
| base | 41.9 | 7% | 12 | 15% | 71% | 29% |
| ckpt-0200 | 35.7 | 44% | 3 | 47% | 18% | 82% |
| ckpt-0400 | 31.1 | 51% | 2 | 47% | 19% | 81% |
| ckpt-1697 | 38.8 | 88% | 3 | 91% | 4% | 96% |
| SFT v1 data | 11.0 | 2% | 2 | 0% | 100% | **0%** |

¹ the same code 3 times in a row (SWE-Gym's definition). ² after an error, the next call is different and runs.

A typical ckpt-1697 attempt: two good calls, then a hook that raises `AttributeError`. Then it sends *"The hook needs the decoder's own output, not the model's. I'll hook the layers instead."* with byte-identical code 37 times, until the 40-call cap.

## Root cause: the data never showed a failed fix

`sft/audit_data.py` on v1's train.jsonl:

- All 853 transcripts are scripted. 192 contain an error, each exactly one, and every one is fixed on the very next call. **0 of 192 errors are followed by a second error.** The model never saw what to do when a fix fails.
- Recoveries use 38 distinct openings for 192 recoveries ("My cell failed, which says nothing…" ×21).
- No transcript goes past 26 calls (median 11). The eval allows 40, and the base model uses all 40 in 83% of attempts.
- Every state in the data is a state the script reached. None is a state the trained model reaches itself.

**The mechanism: every fix in v1 is a copy of the failed call.** WeightSmith plants a coding error by running the correct code with one substring replaced (`good.replace(old, new, 1)`), then the correct code. So every trained turn after a traceback copies the failed call: median similarity 1.00, 198 of 198 pairs share at least 80% of their tokens. The cheap rule this teaches is "after an error, say a sentence about fixing it, then resend the code". The eval logs show exactly that (`loop_origin.py`, all eval attempts):

| Model | Loops that start right after an error | Calls after an error that are identical to the failed one |
|---|---|---|
| Base model | 2 of 18 | 11% |
| ckpt-0200 | 52 of 68 | 66% |
| ckpt-0400 | 49 of 63 | 58% |
| ckpt-0997 | 17 of 17 | 85% |
| ckpt-1697 | 51 of 51 | 84% |

The model's own errors are not one-substring typos, so the copy fails again, and it is now in a state the data never contains. ckpt-0100 is different: only 1 of its 25 loops starts after an error. It repeats calls that ran. This fits the second finding below, the train/eval format mismatch, which was largest before the model had adapted.

**A format mismatch made it worse.** Training rendered the tool definition with sorted JSON keys; vLLM at eval renders `type, function{name, description, parameters}`. About 80 tokens of every prompt differed (positions 51–129). Everything else was byte-identical, and thinking was off in both. `sft/check_format.py` now compares training tokens with vLLM's `/tokenize` before any training.

The trained model writes the teacher's code patterns but gets details wrong, so it errs much sooner (call 2–3 against the base model's 12). It then lands in a state it was never trained on: a fix that failed. In that state a language model copies its own last turn; a repeated sentence in context makes repeating it again more likely (self-reinforcement, Xu et al., NeurIPS 2022). Loops already appeared after 100 training examples (ckpt-0100: 46% of calls repeat the previous one), so this comes from the data, not from overtraining.

The literature calls this covariate shift, or exposure bias, in behaviour cloning. A cloned policy is trained only on expert states and fails on the states its own errors create (DAgger; On-Policy Expert Corrections, arXiv 2512.14895). Loops after agent SFT are a known, measured failure: SWE-Gym's "stuck in loop", MobileWeave's recovery-SFT stage, ReTerm's filtering of "meaningless action loops", DeLoop.

## Why we missed it

1. **Only teacher-forced loss was monitored during training.** Validation loss scores the model on the expert's states, so it cannot see covariate shift. It kept improving while behaviour got worse.
2. **The data audit checked correctness, not coverage.** We checked leakage, formatting, masking (errored turns were correctly not trained on) and duplicates. We never asked what the data teaches about a *second* error, or about attempts as long as the eval allows.
3. **The first behavioural eval came after training ended.** One probe of ckpt-0100 at 15 minutes into training would have shown 46% repeated calls.
4. **The eval reported outcomes, not behaviour.** "0 repaired" looked like "not good enough yet". Without loop and error-streak numbers it was not obvious that something was structurally broken.

## What changed, so this is caught next time

| Guard | Where | What it does |
|---|---|---|
| Behaviour metrics | `eval/behavior.py` | calls, error rate, first error, repeat rate, stuck, recovery, error→error, cap hit, from any transcript |
| Eval table + monitor | `eval/score.py`, monitor page | a behaviour table next to repair rates for every model; values worse than thresholds shown in amber |
| Data gate | `sft/audit_data.py` | must pass before training: no trained error or repeat turns, ≥15% rows train a fix after an error, ≥5% after 2+ errors in a row, ≥10% rows with ≥20 calls, max ≥30 calls, recovery wording diversity ≥0.3, ≥25% model-generated, no eval faults, no duplicates. SFT v1 fails 5 of these checks. |
| Checkpoint probe | `ws_eval.py all --probe 2`, `sft/run_sft2.sh` | checkpoints are compared on repair rate and behaviour (26 select-half faults), not on validation loss |
| Self-play filter | `rl/filter_selfplay.py` | drops episodes that loop, and never trains on a turn that errored or repeats the previous call |

## Pilot and ablation, 23 Dec: scripted transcripts cause the copying

The first SFT v2 pilot (1,096 rows: v1 with fixes masked, plus script, handoff, expert and recovery rows; 274 steps) still looped.
Masking the copy-fixes was not enough. Probe on 24 faults, same metrics as the eval:

| Model | stuck | repeat | code lines reused from earlier calls | repaired, on the same faults as base |
|---|---|---|---|---|
| base | 15% | 7% | 34% | — |
| pilot, step 125 | 29% | 17% | 55% | 5 vs base 2 (25 faults) |
| pilot, step 274 | 46% | 39% | 68% | 3 vs base 2 |
| v1 ckpt-1697 | 91% | 75% | 87% | 0 |

Ruled out: the training data copies little (trained calls reuse 14% of their lines in v1, 25–40% in generated rows, both
below the base model's own 34%); a real eval conversation, including the model's own earlier turns, renders to the same
tokens in training and eval, and the generation prompt is a prefix of the trained render.

Ablation: two adapters, same recipe (188 rows, 3 epochs, LR 5e-5), 13 probe faults each.

| Adapter | stuck | repeat | errors | line reuse | err → err |
|---|---|---|---|---|---|
| own: base model's kept and recovery turns | 15% | 13% | 6% | 43% | 32% |
| v1: scripted transcripts | 38% | 29% | 32% | 65% | 73% |

The scripted rows, not the training setup, teach the copying. A likely reason: scripted turns are short, templated,
and run checks that differ only in a constant, so the model learns "next call ≈ an earlier call" as a style.
Change: SFT v2 trains only on turns the base model wrote (expert, handoff, recovery). Script mode is off, v1 rows are
out by default (`--v1-rows N` and `--script` put them back for comparisons).

### Round 2, 24 Dec: epochs matter too

Two adapters on 23 Dec's data: own (178 rows, base-model turns only) and own + 150 v1 rows, 3 epochs each, plus their
early checkpoints. Probe faults compared with the base model on the same faults:

| Adapter | faults | repaired | base repaired | stuck | base stuck | repeat | base repeat |
|---|---|---|---|---|---|---|---|
| own, 0.5 epoch | 13 | 3 | 0 | 23% | 23% | 6% | 11% |
| own, 1 epoch | 13 | 1 | 0 | 23% | 23% | 12% | 11% |
| own, 3 epochs | 16 | 2 | 1 | 56% | 12% | 35% | 8% |
| own + v1, 1 epoch | 13 | 1 | 0 | 38% | 23% | 19% | 11% |
| own + v1, 3 epochs | 16 | 2 | 1 | 50% | 12% | 25% | 8% |

At 3 epochs the own adapter repeats whole turns (text and code) verbatim after calls that ran, 18-36 times: the data was
sampled at temperature 0.7 / top-p 0.8, and fitting it 3 times (train loss 0.13) collapses the policy. Recipe: own data
only, 1 epoch at most (`run_sft2.sh` default), checkpoints every 100 examples, pick by probe. Samples are small: confirm
on the full eval before trusting the repair numbers.

## SFT v2 data (`sft/build_sft2.py`, `rl/gen_recovery.py`)

**Superseded on 23 Dec by the ablation above: the v1 and script rows below are no longer used by default.**

| Part | What | Why (source) |
|---|---|---|
| v1 | the 853 scripted transcripts, but the 198 fix turns after planted coding errors are **not trained** | correct demonstrations stay useful as the base (OEC follow-up: start from BC, add corrections); the copy-fixes are the cause above |
| repeat | off by default: its trained turn was v1's copy-fix | (DITTO) |
| script | a v1 checkpoint acts, then WeightSmith's own `solve()` takes over in the same sandbox. If the model was changed, a reload turn comes first, checked to restore the faulty model exactly. Trained: the script's turns, without its wrong turns and without fixes after its planted errors | verified repairs from states the student reaches, cheaply (no language model as teacher); teaches "this isn't working: reset and restart" |
| handoff | a v1 checkpoint acts until its calls fail once or twice in a row (or a random turn 3–10), then the base model takes over in the same sandbox; only the base model's turns are trained | On-Policy Expert Corrections: states the student reaches, actions from an expert; breadth of errors over depth |
| expert | the base model alone; kept repairs only, loop-free | rejection sampling in the model's own words. Its fixes after errors are rewrites, not copies: 0% identical, 64–73% share less than 60% of the failed code, 67–83% start with an explanation |
| recovery | from failed episodes, only the first expert recovery (error → different call that runs), capped at 60% | Step-RFT: recovery steps inside failed trajectories |

Generation details: seeds 200000–249999 (never production, tuning or eval), eval faults refused by hash, the eval's 40-call cap, temperature 0.7. Generation-only instructions ask the expert to explain each call and never to resend the same code. They are not saved in the transcript (prompt distillation), because the base model otherwise calls tools without a word. An expert call identical to the previous one is resampled. Episodes where the expert still loops are dropped.

Recipe: 1 epoch at LR 5e-5 (v1: 2 epochs at 1e-4), MAX_LEN 32768 so long attempts are trained rather than dropped. Checkpoints are picked by repair rate with behaviour no worse than the base model's.

## Sources

- Xu et al., *Learning to Break the Loop* (DITTO), NeurIPS 2022: https://arxiv.org/abs/2206.02369
- *On-Policy Expert Corrections* for multi-turn agents: https://arxiv.org/abs/2512.14895 · Scale write-up: https://labs.scale.com/blog/training-robust-multi-turn-lm-agents-with-on-policy-expert-corrections
- *The Challenge of Compounding Errors in Agent Post-Training* (breadth of corrections): https://www.alphaxiv.org/overview/2607.04574
- SWE-Gym ("stuck in loop" metric): https://arxiv.org/abs/2412.21139
- ReTerm, recovery training for terminal agents: https://arxiv.org/html/2610.18484v1
- MobileWeave (loops after SFT, recovery-SFT stage): https://arxiv.org/pdf/2611.23860
- DeLoop (repeated actions as self-supervision): https://arxiv.org/pdf/2610.19376
- Agent-R (MCTS revision trajectories): https://arxiv.org/abs/2501.11425
- Step Rejection Fine-Tuning (JetBrains): https://blog.jetbrains.com/research/2026/06/step-rejection-fine-tuning/
- SciAgentGym (repetitive tool-calling loops): https://arxiv.org/pdf/2602.12984
