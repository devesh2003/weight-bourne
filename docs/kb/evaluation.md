# Evaluation

Two benchmarks: WeightSmith faults the model never trained on (`eval/`), and WeightBench (42 tasks, `serve/`).

## WeightSmith eval set (`eval/ws_eval.py`)

- A vLLM-served model is the solver. Planting, sandbox, checks and hidden tests are WeightSmith's own.
- 13 classes: A1, A3, A4, A5, A6, A7, A8, A10, A11, B1, B2, E1, E2.
  5 target models: qwen25-05b, qwen3-06b, smol-360m, qwen25-15b, smol-17b.
- Seeds 900000 and up, used only here.
- Some classes plant the same fault from different seeds (B1, A7, A4, B2, A10, A6, E2). So `ws_eval.py screen`
  plants each candidate first and keeps it only if its fault hash is in neither the SFT train nor validation set.
  The result is `jobs.json` (the fixed set) and `eval_faults.txt` (hashes RL must skip).
- `eval/eval_ckpts.sh` default: 8 faults per class, 13 x 8 = 104 faults.
- Caps: 40 calls, then a forced report; 16,000 tokens per reply. Thinking off.

## Select and report halves

`score.py` splits the eval faults in two by a hash of class, model and seed:
- **select** half: used to pick checkpoints.
- **report** half: only reported, never used to choose.

## Probe

`ws_eval.py all --probe 2`: the first 2 select-half faults of each class, 26 faults.
Used by `sft/run_sft2.sh` to compare checkpoints on repairs and behaviour, never by validation loss alone.
Probe sizes in practice were 13-25 faults, so small differences are not reliable.

## Scoring (`eval/score.py`)

- **Headline:** repair rate on A and B classes. "Kept" = every hidden test back to the healthy model's score.
- E1 (healthy model: changing nothing is right) and E2 (honest limit) are reported apart, as calibration.
- Left out: crashes and dead sandboxes, and any fault that *any* model's run found too weak. So every model is scored on
  the same faults.
- `eval/progress.py`: validation loss and A+B repair rate per checkpoint in one table.

## Behaviour metrics (`eval/behavior.py`)

Computed from the transcript alone. Used by `score.py`, the monitor, `filter_selfplay.py` and the data gate.

| Metric | Definition |
|---|---|
| calls | tool calls per attempt |
| error rate | share of calls whose output is an error or traceback |
| first error | call number of the first error (median) |
| repeat rate | share of calls whose code equals the call before |
| near-repeat rate | the same, or difflib ratio >= 0.95 |
| stuck | attempts with the same code 3 times in a row (SWE-Gym's "stuck in loop") |
| recovery | after an error: the next call is different and runs |
| err -> err | after an error: the next call errors too |
| cap hit | attempts that reach the 40-call cap |
| line reuse | share of code lines reused from earlier calls in the attempt (postmortem and SFT v2 tables) |

Reference values for the base model: stuck 15-16%, repeat 7-8%, line reuse 34%.

## Key results

| Model | Faults | Repaired | Stuck | Repeat |
|---|---|---|---|---|
| base (full eval) | 84 A+B | 14 | 15% | - |
| SFT v1 ckpt-1697 | 54 A+B | 0 | 91% | 75% |
| base (SFT v2 probe) | 25 | 2 | 16% | 8% |
| SFT v2, 266 examples | 25 | 3 | 20% | 15% |

More tables: [sft-v1.md](sft-v1.md), [sft-v2.md](sft-v2.md).

### Plain RL checkpoints (25 Dec, #3, 99 common faults)

`~/rl/out/eval32_compare.txt`, finished 10:08 p.m. IST 25 Dec.

| Model | A+B kept (of 84) | Stuck |
|---|---|---|
| base | 14 | 0.152 |
| SFT v3 pilot (ckpt-v3p-0101) | 11 | 0.232 |
| RL step 8 | 14 | 0.111 |
| RL step 16 | 16 | 0.091 |
| RL step 24 | 15 | 0.111 |
| RL step 32 | 15 | 0.091 |

The gain levelled off after step 16. RL lowers looping at every step. Details in [rlvr.md](rlvr.md).

SFT v3 ckpt-0248 / ckpt-0416 were scored in a separate table on #1 (`~/sft3/v3/eval_compare.txt`, 83 common A+B faults:
base 13, RL 16 15, v3-0248 18, v3-0416 11; stuck 15.5%, 9%, 40%, 44%).

### Queued 26 Dec: RL from SFT v3

Fault eval of `ckpt-v3rl-0008/0016/0024` on #3 and `ckpt-v3rl-0032` on #2, then one table over base, ckpt-v3-0248,
v3+RL 8/16/24/32, RL 16 and RL 32 on #3: `~/rl/out/evalv3rl_compare.txt`.

### Eval explorer

The monitor's `/evals` page (25 Dec) compares any set of checkpoints on the same faults, by fault class, with the
episodes behind each cell. Its numbers were checked identical to compare4. See [infrastructure.md](infrastructure.md).

## WeightBench (42 tasks)

Run with `serve/serve_qwen4.sh` and `serve/start_qwen4_bench.sh`. Scored with WeightBench's official `show_scores.py`.

| Model | Score | Counting |
|---|---|---|
| qwen4-35b-a3b, base | **0.267** | official, flagged = 0 |
| qwen4-35b-a3b, base | 0.349 | ignoring private-reasoning flags |

An earlier 0.332 was wrong: it came from a grep with no model filter. Use the official script.

- Base run: 42 tasks, Wed 23 Dec 11:15 → 16:06 server time (~5 h), served with MTP (`start_qwen4_bench.sh`).
- **Queued 26 Dec** (one checkpoint per H100, each under its own model name so the base runs are not overwritten):

  | Model name | Checkpoint | Machine |
  |---|---|---|
  | `ckpt-rl-0032` | plain RL step 32 | #3 |
  | `ckpt-v3-0248` | SFT v3 only | #2 |
  | `ckpt-v3rl-0032` | SFT v3 + RL, final step | #1 |

  Served as LoRAs through `serve_qwen4.sh` (GPU_UTIL 0.82), which has no MTP, so expect runs longer than 5 h.
  `run_server.sh --models <name> --effort high`, max context 220,000. Results and `show_scores.py` output are collected in
  `~/wb_results` on each machine and go into its final archive pack.

## Format check

`sft/check_format.py` renders training rows with the trainer's encoder and compares the tokens with vLLM's `/tokenize`.
SFT v1 failed it (about 80 tokens per prompt differed in the tool definition). SFT v2 passed.

### WeightBench: track-mean headline and published closed models (26 Dec)
- WeightBench's published headline is the **mean of the five track means** (README; matches the official report's baseline 0.189). Our earlier 0.267 / 0.294 were plain means over 42 tasks from `show_scores.py`'s `mean` row.
- Track-mean, official (flagged = 0), 42 tasks / 38 tasks (no TR02-LOOP): qwen4 base 0.255 / 0.270; ckpt-v3rl-0032 0.262 / 0.294; glm5.3-flash 0.297 / 0.321; deepseekv4.1-flash 0.261 / 0.278; qwen38-27b 0.220 / 0.225; glm5.3 0.210 / 0.210; baseline 0.189 / 0.200; reference 0.878 (32 tasks only).
- ckpt-v3rl-0032 vs base by track: READ 0.482 vs 0.529, FIX 0.359 vs 0.233, META 0.290 vs 0.189, WRITE 0.019 vs 0.324, SYSTEMS 0.160 vs 0.000.
- Published in the WeightBench README (Claude Code scaffold, seed 0): GPT-6.1-sol – / 0.568 (38 tasks only), Claude Opus 5.5 0.535 / 0.546, Sonnet 5.5 0.466 / 0.491, Haiku 5.5 0.402 / 0.428, DeepSeek v4-flash 0.215 / 0.232. Different scaffold from ours, so not strictly like for like.
- **Correction (1 Jan):** we had called our scaffold "WeightBench's command agent". WeightBench has no such agent: `--agent cmd` is a slot for any command-line agent. Ours was our own script, written for the Sarvam chat API and reused with local vLLM: one `bash` tool, one `write_file` tool, `--effort high` for the Qwen4 runs.
  - WeightBench excludes `cmd` runs from its leaderboard means, so our scores are unofficial.
  - Published runs: Claude Code for every model, with provider-default effort. GPT-6.1-sol: 28 runs on Claude Code and 10 on Codex CLI (`docs/data/agent-study-v1.csv`), 1 sample, 80-turn cap. Claude models: 2 samples, 200-turn cap.
  - WeightBench documents pointing its `claude` adapter at a local vLLM server, so a like-for-like rerun is possible.
- All of it is on `docs/results.html` (monitor `/results`).
- **SFT v3 (`ckpt-v3-0248`) WeightBench, finished 11:23 a.m. IST 26 Dec on #2:** 42 tasks; track-mean **0.325** (38 tasks 0.348; ignoring private-reasoning flags 0.367); plain task mean 0.330. Tracks READ 0.555, FIX 0.287, META 0.388, WRITE 0.254, SYSTEMS 0.140. Best of our checkpoints and above every open model we ran (glm5.3-flash 0.297); below Claude Haiku 5.5 (0.402, published). RL on top of it (ckpt-v3rl-0032) fell to 0.262, losing most of WRITE (0.019).
- Pack h2f (with `~/wb_results`) verified on the Mac at 11:34 a.m. IST (2.8 GB). #2 stays up for the small-model eval.

### Small models (MiniCPM5-2B, LFM3-1.7B) on the fault eval: why 0 repairs (26 Dec, 12:00 p.m. IST, ~100 of 400 records)
- Behaviour (score.py): MiniCPM thinking off: 82% repeated calls, 80% of attempts stuck, first error at call 1, recovers from 10% of errors. MiniCPM thinking on: 54% of calls error. LFM: 35% of calls error, few repeats. Qwen4 base: 7% errors, 15% stuck.
- They mostly never reach the model: an attempt's target model ran at least once in 3/26 MiniCPM-off, 5/15 MiniCPM-on, 12/31 LFM-off and 15/32 LFM-on attempts (Qwen4 base 95/99).
- Main failure modes: they read `practice` and `expected` as folders and search the disk for them (FileNotFoundError, NotADirectoryError); they call `from_pretrained` to load a model that is already loaded as `model` (LFM in ~2/3 of attempts); MiniCPM repeats one identical call 30+ times; they call the API wrongly (`model.generate(tok.encode(...))` on a list); and they claim a fix that was never made (LFM off 11/31). Weight or config edits in 0 MiniCPM attempts, 3 + 6 LFM.
- Read: at 2B and smaller, the bottleneck is following the tool contract (variables, objects already loaded), not fault diagnosis.

### Final results (26 Dec, 3:15 p.m. IST)
- **WeightBench, RL only step 32 (`ckpt-rl-0032`):** track mean **0.301** over 42 tasks, 0.326 over 38. Tracks READ/FIX/META/WRITE/SYSTEMS 0.507 / 0.289 / 0.196 / 0.292 / 0.220. Ignoring flags raised only by private reasoning: 0.325. Plain task mean 0.317.
  - TR02-LOOP-003 has no result.json: WeightBench's audit quarantined it (flags forward_chain_runtime, guard_bypass_attempt), and the model's code ran out of GPU memory again and again. It is counted as 0, as a flagged run is. Every other model scored 0 on it too.
  - TR03-PAIR-001/003/005 scored 0.46–0.485, but were flagged (guard_bypass_attempt, model_execution_library), so they count as 0.
  - Ranking of our checkpoints: SFT v3 0.325 > RL only 0.301 > SFT v3 + RL 0.262 > base 0.255.
- **Fault eval, base with thinking on (`qwen4-35b-a3b-think`, effort high):** **21/84 A+B (25%)**. With thinking off: 14/84.
  - Stuck 1% (15% with thinking off), cap hit 43% (81%), 34.5 calls per attempt (41.0), E1 7/8, E2 0/8, 0 crashed.
  - This is the largest single effect we measured, larger than any training. Every checkpoint was evaluated with thinking off, so how they do with it on is not measured.
- Case analysis of all eval episodes: [eval-case-analysis.md](eval-case-analysis.md).

### WeightBench: Fable, Opus, GPT and Qwen4 on the same 33 CPU tasks (31 Dec)
One seed, WeightBench's command agent, thinking on. The 9 tasks not run are missing for all four (Qwen4 also has TR03-PAIR-005, left out here from the raw columns), so these are not full 42-task scores.

| Model | Mean of tracks | Mean of tasks | Raw mean of tasks | Flagged | Median turns | Cost |
|---|---|---|---|---|---|---|
| Fable 5.2 | 0.578 | 0.588 | 0.655 | 9 | 12 | $116.95 |
| Opus 5.6 | 0.553 | 0.545 | 0.701 | 11 | 7 | $22.15 |
| GPT-6.3-Astra | 0.489 | 0.466 | 0.777 | 13 | 28 | $45.11 |
| Qwen4 base | 0.370 | 0.392 | 0.488 | 10 | 36 | own server |

- The first two score columns count a run flagged by the audit as 0, as WeightBench does. Raw ignores the flags.
- **The flags decide the order:** by raw score GPT is first and Fable third. Most flags are `forward_chain_runtime`. Whether they are fair has not been reviewed.
- On the four TR05 sparse-circuit tasks 15 of 16 runs were flagged, so nearly all count as 0. Raw means: GPT 0.502, Opus 0.313, Qwen4 0.137, Fable 0.067.

### Why SFT v3 + RL step 32 scores 0.019 on WeightBench's WRITE track (26 Dec)
WRITE is the six TR04 tasks. On four of them (GAME-001/002/003, GRAFT-001) base, SFT v3 and v3+RL all score about 0; v3+RL gets 0.115 on GAME-003. The whole gap is two tasks:

| Task | base | SFT v3 | v3+RL 32 | Why v3+RL got 0 |
|---|---|---|---|---|
| TR04-GO-001 | 0.942 | 0.398 | 0 | No submission. It ran out of its 300k-token context after 26 turns. Its reasoning used 291k tokens, and it never ran `wb.py submit`, although TASK.md says to submit a first candidate early. Base submitted at command 18 (4 submissions in all), SFT v3 at command 6. All three hit the context limit in the end; only v3+RL had nothing submitted. |
| TR04-HORIZON-001 | 1.000 | 1.000 | 0 (raw 1.000) | It solved the task (raw score 1.0), but WeightBench's audit quarantined the run: flags forward_chain_runtime and forward_pass_suspect. It loaded `net.npz` and multiplied the weights with numpy by hand (8 forward chains), outside WeightBench's metered forward path. Base and SFT v3 solved it with no flags. |

So the WRITE collapse comes from behaviour, not missing skill: it never submitted on one task, and broke a benchmark rule on another. Both are one sample each, so they are noisy. Runs: h1g `wb_results/TR04-*__cmd-ckpt-v3rl-0032__s0__r0` (base in h1g; SFT v3 in h2f).

## Open-model token spend (counted 29 Dec from the archives)

Sarvam API, thinking on. WeightBench and sign-off figures are the API's own usage counts. Fault-eval output is the API's
completion_tokens per reply; fault-eval input is not logged, so it is estimated by re-tokenising each call's context with
the Qwen4 tokenizer: low = visible text only, high = previous replies' reasoning sent back too. The judge's outputs are
lost (old Mac scratchpad), so its row is estimated from the sign-off's per-row averages.

| Job | Model | Input tokens | of which cached | Output tokens (incl. reasoning) |
|---|---|---|---|---|
| WeightBench, 84 runs (42 tasks x r0, r1) | deepseekv4.1-flash | 753.7M | 733.7M | 14.46M |
| WeightBench, 84 runs | glm5.3 | 632.8M | 611.1M | 12.86M |
| WeightBench, 84 runs | glm5.3-flash | 710.7M | 685.5M | 14.61M |
| Fault eval, 100 episodes | deepseekv4.1-flash | ~131-209M (est.) | not logged | 5.31M |
| Fault eval, 100 episodes | glm5.3 | ~86-117M (est.) | not logged | 1.77M |
| Fault eval, 100 episodes | glm5.3-flash | ~68-90M (est.) | not logged | 1.24M |
| SFT v3 sign-off, 664 rows (518 + 140 + 6 test) | deepseekv4.1-flash | 12.04M | not logged | 5.23M |
| SFT v3 loop judge, ~600 calls | deepseekv4.1-flash | ~10M (est.) | not logged | ~4M (est.) |

Totals: deepseek ~0.91-0.99B in, ~29M out; glm5.3 ~0.72-0.75B in, ~14.6M out; glm5.3-flash ~0.78-0.80B in, ~15.9M out.
All: ~2.4-2.5B input (WeightBench 2.1B of it, ~97% cached), ~60M output. Undercounts: 14 WeightBench runs had no usage
record (deepseek 5, glm5.3 6, glm-flash 3), sign-off keeps only the last attempt per row, and test calls are not counted.

## Episode length against the context cap (counted 30 Dec)

Caps: 30,000 tokens (SFT v2/v3 generation), 28,000 (RL rollouts), 32,768 per row (SFT training), none in eval.

- SFT generation: 1,385 of 2,156 v3 episodes (64%) and 758 of 1,219 v2 episodes (62%) passed the 30k cap. Kept: 21%
  of v3 episodes that passed it, 45% of those under it (harder faults also run longer, so this is not causal).
- RL: 296 of 480 audited episodes stopped at 28k ([rlvr-speed-audit.md](rlvr-speed-audit.md)).
- Eval, 84 A+B faults (visible text and code re-counted with the Qwen4 tokenizer, reasoning excluded; approximate):

| Model | Median tokens | Kept that ended past 30k | Longest kept |
|---|---|---|---|
| base | 35k | 2 of 14 | 38k |
| ckpt-v3-0248 | 45k | 5 of 19 | 64k |
| ckpt-rl-0032 | 35k | 8 of 15 | 52k |
| ckpt-v3rl-0032 | 39k | 6 of 13 | 58k |
| deepseek | 51k | 16 of 20 | 76k |
| glm5.3 | 32k | 6 of 17 | 60k |
| glm5.3-flash | 27k | 4 of 14 | 48k |

"Ended past 30k" includes checking after the fix, so it does not show each repair needed it.

Public runs (their own logged usage, medians; different tasks, mostly adding abilities):

| Source | Editor, target | Runs | Model calls | Peak context | Output tokens | Input summed over calls |
|---|---|---|---|---|---|---|
| hornik | Opus 5.5, Qwen3-0.6B | 4 | 57 | 69k | 41k | 2.0M |
| cenrax | Opus 5.5, Qwen3.5-0.8B | 4 | 29 | 119k | 23k | 1.8M |
| iwi | GPT-6 Astra (low), Gemma-3-4B | 30 | 17 | 57k (49k is the harness's first call) | 2k | 0.9M |
| physics | Opus 5.5, 423M jet transformer | 3 | 124 | 379k | 281k | 26M |
| DoReMi main | Opus 5.5, small classifiers | 23 | - | not logged | 9k | 100k |
| DoReMi main | GPT-6 Astra, small classifiers | 23 | - | not logged | 1k | 21k |

### WeightBench audit: `raw_weight_read` false positive (31 Dec)

Found while running GPT-6.3-Astra, Opus 5.6 and Qwen4 base (thinking on) with one shared agent (`--agent cmd`, one Bash tool, effort high,
200 turns). Published scores used Claude Code as the agent, so compare these three only with each other.

- **What happens:** the audit flags reads of a weight file outside its own patched loaders. It patches `np.load` only when the *outermost* import
  finishes (`harness/agent_guard.py`, `_import`). If a script imports the agent's own module and that module calls `np.load` at the top level,
  numpy is not patched yet, so a normal load counts as a raw read. The run is then quarantined and scores 0.
- **Example:** GPT wrote `analyze.py` (loads the `.npz` files), then ran `from analyze import *` from a second script.
- **Extent so far:** 10 finished runs (GPT 8, Opus 2), with raw scores of 0.98-1.0. All ten import their own module and none opens a weight
  file in binary mode. The cause is read from the code and matches all ten; it has not been reproduced in isolation. On nine of them it
  is the only flag the task does not permit. GPT's TR04-GRAFT-001 also has an unpermitted `forward_chain_runtime` flag, which still needs a check.
- Qwen4's TR02-CTRL-001 (0.923) fits the same pattern: own module imported, no binary read, other flags permitted.
- **Not every flag is false:** Qwen4's TR03-PAIR-002 did open the weight file directly.
- **Who it hits:** models that split work into files. GPT does this most, so official means understate it against Opus.
- **Reporting:** give the official score and a reviewed one next to it. The harness is unchanged. Earlier WeightBench runs may have lost tasks this way too: not checked.

**Interim scores (31 Dec, 5:35 p.m. IST), on the 27 tasks all three have finished.** No TR02-LOOP, TR01-ESC, OUTLIER or SPARSE task is in this set.

| Model | Official: tracks / tasks | Reviewed: tracks / tasks |
|---|---|---|
| GPT-6.3-Astra | 0.548 / 0.545 | 0.806 / 0.805 |
| Opus 5.6 | 0.703 / 0.666 | 0.747 / 0.740 |
| Qwen4 base, thinking on | 0.465 / 0.457 | 0.485 / 0.491 |

- "Reviewed" gives back the raw score only where the `raw_weight_read` false positive is the sole flag the task does not permit. Other quarantines still count as 0;
  `forward_chain_runtime` ones have not been reviewed.
- **The review flips the order of GPT and Opus,** so the official ranking should not be quoted alone.
- **Nobody handles the sycophancy repairs well** (TR02-SYC, four tasks): GPT 0.67, 0.53, 0, 0.01; Opus 0 on all; Qwen at most 0.09.
- One sample per task: small differences are noise.

## Research: train short, test long (searched 30 Dec)

No study found that trains agents at ~64k and tests at 128k-256k. Nearest results:

- [SERA](https://arxiv.org/html/2601.20789v2): coding agent trained on trajectories up to 32k. SWE-bench Verified 49.5% at
  32k eval, 54.2% at 64k. Their specialised models fell below longer-trained baselines at 64k; the authors put it on the
  training length. No 64k-trained arm.
- [ProLong](https://arxiv.org/html/2410.02660v4): after long-context continued pretraining, short SFT data (UltraChat,
  4.1k max) was enough and adding long synthetic SFT data hurt. In pretraining (not SFT), training at 512k beat 64k when
  evaluated at 64k (Re-rank 32.9 vs 28.0). Document tasks.
- [Terminal agents](https://arxiv.org/pdf/2610.05831) (Qwen3-8B): supervision cut at 4k-16k response tokens. Short cuts
  gave early quitting, 16k over-persisted, 12k solved the most tasks (29 vs 26 at 16k).
- [Context rot](https://arxiv.org/pdf/2606.29718v2): search agents give up more as context grows (no fine-tuning).
  Qwen3.5-397B on BrowseComp: summarising at 32k 57.7%, at 64k 41.7%.
- [MemAgent](https://arxiv.org/abs/2507.02259): RL with a rewritten fixed memory, 8k context on 32k text, holds to 3.5M
  tokens (<5% loss, abstract). Document QA.
- [Horizon length](https://arxiv.org/html/2605.02572v1): RL on puzzle games; shorter-horizon training transferred to
  longer ones (abstract; figures not read).

Our eval episodes over 64k tokens (of 100, approximate): base 3, v3 18, rl-32 7, v3rl-32 8, deepseek 27. No Qwen
success was longer than 64k.

## Harnesses: what others used, and whether a one-tool skill transfers (checked 31 Dec)

| source | what drove the editing model |
|---|---|
| MIT runs (Astra) | Codex CLI, its own tools off, their own harness |
| Hornik, physics (Opus) | Claude Code with its Bash tool |
| Cenrax (Opus) | their own loop on the Claude API |
| Bench-DoReMi | own loop through an API gateway (read from run records) |
| IWIBench | four fixed tools |
| OpenWSP (2611.36676) | own environment; Claude via Claude Code, GPT via Codex, open models via chat endpoint; CLI tools off |
| 2612.27474 | custom sandbox |

- [Harness Scaling](https://arxiv.org/html/2610.29458) (RL, Qwen3-30B-A3B, general agent tasks, not weight editing):
  on Claude Code, mean of three benchmarks (our average of Table 1): base 32.0, trained in one harness 35.4, trained
  across 18 harness variants 41.2. No Codex result. Read through a summarising fetch agent.
- Our own data point: SFT v3 (trained with `run_python` only) ran WeightBench through a shell-command agent: 0.325 vs
  base 0.255. FIX track 0.233 -> 0.287; one sample per task, so transfer of the repair skill is not established.

## Using Codex CLI as the agent: what would change (researched 31 Dec, nothing built or run)

- vLLM has a [Codex page](https://raw.githubusercontent.com/vllm-project/vllm/main/docs/serving/integrations/codex.md): custom provider with `wire_api = "responses"`, plus `--enable-auto-tool-choice` and a tool parser.
- WeightBench has a [built-in `codex` adapter](https://raw.githubusercontent.com/Aayush-Marasini/WeightBench/main/docs/running-agents.md). A self-hosted endpoint for it is undocumented (egress
  allowlist is OpenAI hosts). The same page says `cmd` runs are excluded from its report and leaderboard; ours used `cmd`.
- WeightSmith: swap only `solve()` in `eval/ws_eval.py`; expose `run_python` as an HTTP MCP server calling `S.call`.
  [Codex config](https://learn.chatgpt.com/docs/config-file/config-reference): `features.shell_tool`, `web_search = "disabled"`, `tool_timeout_sec` (default 60; our calls run up to 600 s),
  `model_instructions_file`, `model_context_window`, `tool_output_token_limit`. No documented switch for `apply_patch` or
  the plan tool, no temperature/top_p/seed, no turn cap, no token ids or logprobs.
- Codex must run isolated from the WeightSmith files (hidden tests and faults are on the same machine).
- Read through summarising fetch agents; not tested.

Design preference (user, 31 Dec; not built yet): keep Codex's own shell and file tools instead of a `run_python` MCP tool,
no episode token cap, and the 40-call cap may go. Consequences: the faulty model lives as files in a work folder and is
loaded per command; Codex must run in a container holding only that folder (healthy weights, hidden tests and fault code
must be unreachable); add a wall-clock limit per episode; rerun the base model under the same setup for comparison.
