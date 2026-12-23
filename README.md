# weight-bourne

Teaching **Qwen4-35B-A3B** to repair broken language models: fine-tune it on WeightSmith repair transcripts, measure it on WeightBench and on fresh WeightSmith faults, then improve it further with RL from verifiable rewards.

![model](https://img.shields.io/badge/model-Qwen4--35B--A3B%20FP8-6f42c1)
![method](https://img.shields.io/badge/SFT-LoRA%20r16%20%C2%B7%20Unsloth-blue)
![serving](https://img.shields.io/badge/serving-vLLM%200.36%20nightly-green)
![hardware](https://img.shields.io/badge/hardware-2%C3%97%20H100%2080GB-orange)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

## Status

| Stage | State | Where |
|---|---|---|
| WeightSmith SFT dataset | ✅ done: 853 train + 49 validation transcripts | private, not in this repo |
| Qwen4 base on WeightBench (42 tasks) | 🟡 running | `serve/` |
| SFT training (2 epochs, checkpoint every 100 examples) | 🟡 starting on the second H100 | `sft/` |
| Checkpoint benchmark (WeightSmith faults the model never trained on) | ✅ built and smoke-tested; base model repairs 0/4 | `eval/` |
| RLVR + self-play | 🔨 being built and tested | `rl/` (coming) |

## How the pieces fit

```
WeightSmith transcripts ──► sft/train_qwen4.py ──► LoRA adapters (ckpt-0100 … ckpt-1706)
                                   │                          │
                       val loss per fault class               ▼
                       (~/train/out/metrics.jsonl)      serve/serve_qwen4.sh  (vLLM, adapters hot-loaded)
                                                              │
                              ┌───────────────────────────────┴──────────────────────┐
                              ▼                                                      ▼
                eval/ws_eval.py: the model repairs               serve/start_qwen4_bench.sh:
                fresh planted faults, scored on hidden tests     WeightBench, 42 tasks
                              │
                              ▼
                eval/progress.py: val loss + repair rate per checkpoint
```

## Folders

| Folder | What it holds |
|---|---|
| `sft/` | `train_qwen4.py` (LoRA SFT, resumable, adapters and per-class val loss at every checkpoint), `run_train.sh` (tmux launcher), `install.sh` + `requirements.lock` (reproducible env), `verify_mask.py` (checks the loss mask on every example) |
| `eval/` | `ws_eval.py` (a vLLM-served model as the WeightSmith solver, on a fixed set of faults from seeds ≥ 900000), `eval_ckpts.sh` (serves every adapter and benchmarks them coarse to fine), `progress.py` (one table: loss and repair rate per checkpoint) |
| `serve/` | `serve_qwen4.sh` (vLLM tuned for throughput: NVFP4 KV cache, MTP speculative decoding, CPU KV offload, optional LoRA adapters), `start_qwen4_bench.sh` (WeightBench against the local server) |
| `monitor/` | live status page for both machines: `python3 monitor/monitor.py`, then open http://127.0.0.1:8787 |
| `docs/` | time and cost estimates, decisions |

## Quick start

```bash
# 1. train (needs a free 80 GB GPU)
cd sft && ./install.sh && env/bin/python train_qwen4.py --check-data && ./run_train.sh

# 2. benchmark every checkpoint on fresh WeightSmith faults
eval/eval_ckpts.sh            # EVERY=2 PER_CLASS=2 by default
python3 eval/progress.py

# 3. serve a model for WeightBench
serve/serve_qwen4.sh          # LORA_DIR=~/train/out/adapters to add the checkpoints
serve/start_qwen4_bench.sh
```

On a machine, the scripts live at `~/train` (from `sft/`), `~/ckpt_eval` (from `eval/`) and `~/` (from `serve/`). They expect the WeightSmith code at `~/weightsmith_qwen/ds`, the data at `~/dataset_final`, the model at `~/models/Qwen4-35B-A3B-FP8` and WeightBench at `~/weightbench`. None of those are part of this repo.

## Ground rules

- **Evaluation stays separate from training.** SFT data came from WeightSmith seeds 100–199,999. RL uses seeds 200,000–899,999. Checkpoint evaluation uses seeds ≥ 900,000. Seeds alone aren't enough, because some classes plant the same fault from different seeds (B1, A7, A4, B2, A10, A6 and E2 repeat). So `ws_eval.py screen` plants every candidate first and keeps only faults that appear in neither the SFT train nor the validation set. RL then skips every fault in the eval set (`eval_faults.txt`).
- **The solver sees only what a model owner would tell it**: the report and its own tool output. It never sees the original weights, the planted fault or the hidden tests.
- **Every number in this repo comes from a logged run.**
- **Nothing private is committed**: no keys, tokens, datasets or machine addresses.

See [docs/estimates.md](docs/estimates.md) for timing and cost.
