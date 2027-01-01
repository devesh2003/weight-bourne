# weight-bourne

Teaching **Qwen4-35B-A3B** to repair broken language models: fine-tune it on WeightSmith repair transcripts, measure it on WeightBench and on fresh WeightSmith faults, then improve it further with RL from verifiable rewards.

![model](https://img.shields.io/badge/model-Qwen4--35B--A3B%20FP8-6f42c1)
![method](https://img.shields.io/badge/SFT-LoRA%20r16%20%C2%B7%20Unsloth-blue)
![serving](https://img.shields.io/badge/serving-vLLM%200.36%20nightly-green)
![hardware](https://img.shields.io/badge/hardware-3%C3%97%20H100%2080GB-orange)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

## Results (26 Dec 2026)

**In short:** supervised fine-tuning on guided repair transcripts (SFT v3) gave the best checkpoint on both of our benchmarks. Plain RL from the base model came second on WeightBench and gave a small fault-eval gain that levelled off. RL on top of SFT v3 gave the SFT gains back. Turning the model's thinking on mattered more than any training: the base model with thinking on repairs 21 of 84 faults, more than any checkpoint we evaluated with thinking off. The checkpoints are still well below the closed models WeightBench publishes.

### WeightBench (42 tasks)

WeightBench's headline score: the mean of the five track means, 0 to 1, with flagged runs counted as 0. Our runs are scored with WeightBench's own `show_scores.py`. Closed-model rows are copied from the WeightBench README. **Bold** = checkpoints we trained.

| Model | Score, 42 tasks | 38 tasks¹ | READ | FIX | META | WRITE | SYSTEMS |
|---|---|---|---|---|---|---|---|
| GPT-6.1-sol (published) | – | 0.568 | 0.928 | 0.571 | 0.260 | 0.863 | 0.220 |
| Claude Opus 5.5 (published) | 0.535 | 0.546 | 0.744 | 0.404 | 0.492 | 0.829 | 0.207 |
| Claude Sonnet 5.5 (published) | 0.466 | 0.491 | 0.656 | 0.381 | 0.500 | 0.569 | 0.225 |
| Claude Haiku 5.5 (published) | 0.402 | 0.428 | 0.671 | 0.300 | 0.491 | 0.369 | 0.177 |
| **SFT v3** (`ckpt-v3-0248`) | **0.325** | **0.348** | 0.555 | 0.287 | 0.388 | 0.254 | 0.140 |
| **RL only, step 32** (`ckpt-rl-0032`) | **0.301** | **0.326** | 0.507 | 0.289 | 0.196 | 0.292 | 0.220 |
| glm5.3-flash | 0.297 | 0.321 | 0.490 | 0.276 | 0.185 | 0.408 | 0.125 |
| **SFT v3 + RL, step 32** (`ckpt-v3rl-0032`) | **0.262** | **0.294** | 0.482 | 0.359 | 0.290 | 0.019 | 0.160 |
| deepseekv4.1-flash | 0.261 | 0.278 | 0.603 | 0.231 | 0.182 | 0.164 | 0.125 |
| Qwen4-35B-A3B, base | 0.255 | 0.270 | 0.529 | 0.233 | 0.189 | 0.324 | 0.000 |
| Qwen3.8-27B | 0.220 | 0.225 | 0.443 | 0.082 | 0.285 | 0.165 | 0.125 |
| DeepSeek v4-flash (published) | 0.215 | 0.232 | 0.470 | 0.187 | 0.181 | 0.000 | 0.238 |
| glm5.3 | 0.210 | 0.210 | 0.495 | 0.114 | 0.000 | 0.443 | 0.000 |
| *baseline (non-agent floor)* | 0.189 | 0.200 | 0.300 | 0.133 | 0.500 | 0.010 | 0.000 |

¹ Leaves out the four TR02 reasoning-loop tasks; GPT-6.1-sol was not run on them.
RL only, step 32: one task (TR02-LOOP-003) ended with no result after WeightBench's audit quarantined it; it counts as 0, as a flagged run does.
All our runs had thinking on and one sample per task (the open models two). The published rows used Claude Code as the agent (10 of GPT-6.1-sol's 38 runs used the Codex CLI). Ours used our own small agent script (a `bash` and a `write_file` tool) through WeightBench's `--agent cmd` option, so the scaffolds differ. WeightBench leaves `cmd` runs off its leaderboard, so our scores are unofficial. WeightBench's per-task reference solutions score 0.878, but only 32 tasks have one.

### WeightSmith fault eval (84 planted faults, never seen in training)

A fault counts as repaired only when every hidden test passes again. Up to 40 tool calls. Every model is scored on the same faults (`eval/score.py`). The Qwen models ran with thinking off, except the one base run marked "thinking on"; the open models ran with thinking on.

| Model | A+B repaired | Rate | Stuck³ | Used all 40 calls |
|---|---|---|---|---|
| Qwen4-35B-A3B, base | 14/84 | 17% | 15% | 81% |
| Qwen4-35B-A3B, base, **thinking on** | 21/84 | 25% | 1% | 43% |
| **SFT v3** (`ckpt-v3-0248`) | **19/84** | **23%** | 40% | 67% |
| **SFT v3 + RL, steps 8 / 16 / 24 / 32** | 15 / 18 / 13 / 13 | 18 / 21 / 15 / 15% | 35–49% | 68–83% |
| **RL only, steps 8 / 16 / 24 / 32** | 14 / 16 / 15 / 15 | 17 / 19 / 18 / 18% | 9–11% | 82–88% |
| deepseekv4.1-flash | 20/84 | 24% | 0% | 96% |
| glm5.3 | 17/84 | 20% | 19% | 87% |
| glm5.3-flash | 14/84 | 17% | 12% | 79% |

³ Stuck = the same call three times in a row at least once in the attempt.
Each fault is about 1.2 points, so gaps under ~5 points (about 4 faults) are within noise.

### What we learned

- **Data quality decided SFT.** SFT v1 (853 scripted transcripts) taught the model to loop. SFT v2 (base-model-written rows) fixed the looping but gave no gain. SFT v3 generated rows with hints from WeightSmith's own solver, then filtered them with an LLM judge and an explicit sign-off (455 approved rows). That gave the gains above. Its later checkpoint (`ckpt-v3-0416`) overfit (11/83).
- **SFT trades robustness for knowledge.** SFT v3 repairs more but gets stuck far more often (40% vs 15%). RL from the base model halved the stuck rate (9%) but added only ~2 faults.
- **RL on top of SFT v3 lost WeightBench's WRITE track** (0.254 → 0.019) and the fault-eval gain, with 32 steps of 8 faults × 8 rollouts.
- **Thinking on beats the training we did with it off.** With thinking on, the base model repairs 21 of 84 faults (14 with it off), almost never loops (1% vs 15%) and stops before the 40-call cap far more often. Every trained checkpoint was evaluated with thinking off, so the obvious next experiment is training and evaluating with it on.
- **Most faults are out of reach for every model.** 45 of the 84 faults were repaired by no model, including the open ones, and five fault classes got 0 repairs in 540 attempts. Two easy classes (one huge or NaN value; a broken generation setting) make up 68% of all repairs. The most common failure is leaving the model unchanged, and healthy quirks (normal norm weights, large k_proj biases) are often mistaken for damage. See [docs/kb/eval-case-analysis.md](docs/kb/eval-case-analysis.md).
- **Small models (≤ 2B) can't use the tool at all.** A scratched trial on MiniCPM5-2B and LFM3-1.7B repaired 0 of 68 faults. Most attempts never ran the target model: they searched the disk for Python variables, or reloaded a model that was already in memory.

Full write-ups, every run and every failure are in the knowledge base, [docs/kb/](docs/kb/README.md). An interactive results page is in [docs/results.html](docs/results.html) (download and open it in a browser).

## Status

| Stage | State | Where |
|---|---|---|
| SFT v1, v2, v3 | ✅ done; v3 is the best checkpoint | `sft/`, [docs/kb/sft-v3.md](docs/kb/sft-v3.md) |
| RL from verifiable rewards (GRPO, LoRA) | ✅ two 32-step runs: from the base model and from SFT v3 | `rl/`, [docs/kb/rlvr.md](docs/kb/rlvr.md) |
| WeightSmith fault eval | ✅ 13 models scored on the same 84 faults | `eval/`, [docs/kb/evaluation.md](docs/kb/evaluation.md) |
| WeightBench | ✅ base, SFT v3, SFT v3 + RL, RL only | `serve/` |
| Base model with thinking on (fault eval) | ✅ 21/84 repaired, vs 14/84 with thinking off | `eval/ws_eval.py --effort high` |
| Compute | ✅ all runs archived (~60 GB of results) and the GPUs shut down, 26 Dec | `ops/winddown/` |
| Case analysis of every eval episode | ✅ by fault class and checkpoint | [docs/kb/eval-case-analysis.md](docs/kb/eval-case-analysis.md) |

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
| `rl/` | GRPO on WeightSmith: `rollout.py` (environment and reward), `train_rl.py` (rollouts, group advantages, LoRA update, hot-load), `selfplay.py`, leakage guards; see [rl/README.md](rl/README.md) |
| `rl_next/` | the RL loop with the 25 Dec speed changes (faults planted once per group, the next step prepared during the update); see [docs/kb/rlvr.md](docs/kb/rlvr.md) |
| `monitor/` | status page, episode explorer (`/episodes`), eval explorer by checkpoint and fault type (`/evals`) and results page (`/results`): `python3 monitor/monitor.py`, then open http://127.0.0.1:8787. With `HOME` pointed at unpacked archives and `WB_TOKENIZER_JSON` set, it runs with no servers (`ops/winddown/run_explorer.sh`) |
| `ops/` | `winddown/`: the overnight eval queues, server-side archive packs and resumable pulls; `smalleval/`: the scratched small-model trial |
| `docs/` | [kb/](docs/kb/README.md): the knowledge base (every run, failure and fix); `results.html`; time and cost estimates; the SFT v1 postmortem |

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
