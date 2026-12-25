# SFT v1

Short version of [../postmortem-sft-v1.md](../postmortem-sft-v1.md). Read that file for the full tables and sources.

## What was built

**Data.** The WeightSmith SFT dataset: scripted repair transcripts from seeds 100-199,999.
Production made 1,383 attempts and kept 1,089; the packed dataset has 902 examples.

| Split | Examples | Tokens | Trained tokens | Median / max tokens per example |
|---|---|---|---|---|
| Train | 853 | 5,135,774 | 2,803,775 (54.6%) | 5,827 / 14,589 |
| Validation | 49 | 309,733 | 165,285 (53.4%) | 5,831 / 11,655 |

**Training** (`sft/train_qwen4.py`, `sft/run_train.sh`):
- LoRA r16, alpha 16, on the frozen FP8 base, with Unsloth.
- Targets: attention and Gated DeltaNet projections. Routed experts stay frozen, because vLLM cannot load fused-expert LoRA
  for this model.
- 4 examples per optimizer step (batch 1, gradient accumulation 4), 2 epochs, LR 1e-4, 10 warmup steps.
- `MAX_LEN` 16,384: no example was dropped. Thinking off, to match the transcripts.
- An adapter and per-class validation loss every 100 examples (ckpt-0100 ... ckpt-1697).
- `sft/verify_mask.py` checked the loss mask on all 902 examples.

## Result

| | value |
|---|---|
| Validation loss | 0.96 -> 0.25 |
| ckpt-1697, A+B faults repaired | 0 of 54 |
| Base model, A+B faults repaired | 14 of 84 |

Every checkpoint repaired fewer faults than the base model. Behaviour per attempt (`eval/behavior.py`):

| | calls | error rate | first error (call #) | stuck | recovers after an error | error right after an error |
|---|---|---|---|---|---|---|
| base | 41.9 | 7% | 12 | 15% | 71% | 29% |
| ckpt-0200 | 35.7 | 44% | 3 | 47% | 18% | 82% |
| ckpt-0400 | 31.1 | 51% | 2 | 47% | 19% | 81% |
| ckpt-1697 | 38.8 | 88% | 3 | 91% | 4% | 96% |
| SFT v1 data | 11.0 | 2% | 2 | 0% | 100% | 0% |

A typical ckpt-1697 attempt: two good calls, then an error, then the same code resent 37 times until the 40-call cap.

## Issues found

1. **The data never showed a failed fix.** 192 transcripts contain an error, each exactly one, and each is fixed on the
   next call. 0 of 192 errors are followed by a second error. No transcript goes past 26 calls (median 11). The eval allows 40.
2. **Every fix copies the failed call.** WeightSmith plants a coding error by swapping one substring in the correct code.
   So the "fix" after each traceback is the failed call with one change: median similarity 1.00. The model learned
   "after an error, say a sentence, then resend the code". ckpt-1697: 84% of calls after an error are identical to the
   failed one (base: 11%), and 51 of 51 loops start right after an error.
3. **Train/eval format mismatch.** Training rendered the tool definition with sorted JSON keys; vLLM renders
   `type, function{name, description, parameters}`. About 80 tokens of every prompt differed.
4. **Loops appear early.** ckpt-0100 already repeats 46% of calls. So the data causes it, not overtraining.

## Why we missed it

- Only teacher-forced validation loss was watched. It scores the model on the expert's states, so it cannot see
  covariate shift.
- The data audit checked correctness (leakage, masking, duplicates), not coverage (second errors, long attempts).
- The first behavioural eval came only after training ended.
- The eval reported outcomes ("0 repaired"), not behaviour (loops, error streaks).

## What changed

| Guard | Where | What it does |
|---|---|---|
| Behaviour metrics | `eval/behavior.py` | calls, error rate, first error, repeat rate, stuck, recovery, error -> error, cap hit |
| Eval table + monitor | `eval/score.py`, monitor page | behaviour next to repair rate for every model |
| Data gate | `sft/audit_data.py` | must pass before training; SFT v1 fails 5 of its checks |
| Format check | `sft/check_format.py` | training tokens must equal vLLM's `/tokenize` for the eval |
| Checkpoint probe | `ws_eval.py all --probe 2` | pick checkpoints by repairs and behaviour, not by validation loss |
| Self-play filter | `rl/filter_selfplay.py` | drops looping episodes; never trains an errored or repeated turn |

The tool-definition order is fixed in `sft/build_sft2.py` (`vllm_tools`).

Next: [sft-v2.md](sft-v2.md).
