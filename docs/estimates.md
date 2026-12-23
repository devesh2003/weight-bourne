# Time and cost estimates

Every figure below is labeled **measured** (from a logged run) or **assumed**. The assumed figures get replaced as runs land.

## Data (measured, real Qwen4 tokenizer)

| | Examples | Tokens | Trained tokens | Median / max tokens per example |
|---|---|---|---|---|
| Train | 853 | 5,135,774 | 2,803,775 (54.6%) | 5,827 / 14,589 |
| Validation | 49 | 309,733 | 165,285 (53.4%) | 5,831 / 11,655 |

No example is longer than `MAX_LEN` = 16,384, so none is dropped or cut. The loss mask was checked on all 902 examples.

## SFT on one H100

| Step | Estimate | Basis |
|---|---|---|
| Load and compile | about 10 min | 60 GB of weights (assumed) |
| 2 epochs, 10.3M tokens | 35–90 min | 2,000–5,000 tokens/s (assumed; the first steps will give the real number) |
| Validation loss at 19 points | 8–15 min | 310k tokens each, forward only |
| **Total** | **about 1–2 h** | |

## Checkpoint benchmark

- **One WeightSmith repair attempt:** 1.5–5 min (measured on the base model while the GPU was shared with WeightBench).
- **One checkpoint:** 26 faults, 2 per class across 13 classes, run 6 at a time, so about 20 min.
- **Default sweep:** the base model plus 9 checkpoints, 2 checkpoints at a time, about 1.5–2 h.

## RLVR on WeightSmith faults

- **One rollout, thinking off:** about 2–4 min, split roughly evenly between generation and the environment (sandbox runs and hidden-test scoring). With thinking on it's about 5–10 min (assumed).
- **Throughput on one H100:** about 200–400 rollouts an hour. The environment is the limit: each rollout loads its own target model, and about 12 fit on the GPU at once. Generation alone could handle about 50 rollouts a minute (measured: 2,700 tokens/s with 32 requests at once).

| Run | Faults × attempts × steps | Rollouts | 1 H100 |
|---|---|---|---|
| Pilot | 16 × 8 × 50 | 6,400 | about 1–1.5 days |
| First full run | 32 × 8 × 150 | about 38,000 | about 6–10 days |

Ways to cut that time:
- **Two GPUs, so the trainer and vLLM don't take turns:** about 2× faster.
- **An 8-GPU node:** about 8× faster.
- **Cap turns at about 25.**
- **Give partial credit for the share of hidden tests restored.**
- **Train only on fault classes the SFT model solves between about 20% and 80% of the time.**
