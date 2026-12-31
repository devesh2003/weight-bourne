# Infrastructure

Machines are named by role here. Addresses, keys and instance names are kept out of the repo on purpose.

## Machines

| Machine | Role over time |
|---|---|
| 2 x RTX 6000 | earlier WeightSmith dataset production. Home folders backed up to H100 #1, then terminated on 23 Dec |
| H100 #1 | dataset production (until 09:00 UTC 23 Dec), WeightBench for the base model (from 11:16 UTC), SFT v2 pilot, episode generation; planned for RL |
| H100 #2 (PCIe) | SFT v1 training, checkpoint evaluation on the same GPU, vLLM for generation |
| H100 #3 (PCIe, the RL box) | plain RL pilot (24-25 Dec), its fault evals; from 26 Dec: v3+RL fault evals and WeightBench on plain RL 32 |
| Mac | the repo, the monitor page, the relay between the H100s, a permanent local backup, the final archive |

From 25 Dec: #1 = SFT v3 evals, then RL from SFT v3 (with #2's sandboxes); #2 = sandboxes for both RL runs + the monitor.

Notes:
- The RTX backup folder on H100 #1 is the only copy of WeightBench. Ask before terminating that machine.
- Both H100s generated SFT v2 episodes at the same time (12 + 14 workers).

## Layout on a machine

| Path | From this repo | What |
|---|---|---|
| `~/train` | `sft/` | training env and `train_qwen4.py` |
| `~/ckpt_eval` | `eval/` | `ws_eval.py`, `score.py`, `jobs.json`, `eval_faults.txt`, `runs/` |
| `~/` | `serve/` | `serve_qwen4.sh`, `start_qwen4_bench.sh` |
| `~/rl` | `rl/` | rollouts, generation, GRPO |
| `~/sft2`, `~/sft3` | `sft/` | SFT v2 runs and generation (`~/sft2/gen*`), SFT v3 generation (`~/sft3/gen`) |

Not in the repo: WeightSmith code (`~/weightsmith_qwen/ds`), the dataset (`~/dataset_final`), the model
(`~/models/Qwen4-35B-A3B-FP8`), WeightBench (`~/weightbench`).

## Serving

- vLLM nightly, model served as `qwen4-35b-a3b`. Tuned for throughput: NVFP4 KV cache, MTP speculative decoding,
  CPU KV offload, optional LoRA adapters (`LORA_DIR`).
- Since 24 Dec 09:23 H100 #2 serves generation with `NO_SPEC=1 MAX_LEN=150000 GPU_UTIL=0.56` (no adapters, no MTP):
  KV cache 609,574 tokens. At 0.56, MTP costs ~3.3 GiB (weights 36.56 vs 35.5 GiB, CUDA graphs 1.53 vs 0.83 GiB): KV
  falls to ~181k tokens at 150k max length (and does not fit 300k at all), the server then runs only ~3 requests at a
  time and half of each request's time is queueing. With sandboxes sharing the GPU, keep MTP off at this utilisation.
- Generation HTTP: `rl/gen_recovery.py` sends `rollout.chat`'s requests on one keep-alive connection per episode
  (vLLM closes idle connections after ~5-6 s; on the relayed machine a background thread keeps a fresh one open).
  `RL_HTTP_KEEPALIVE=0` turns it off.
- Episode metadata has throughput fields (24 Dec): `reserve_wait_s`, `llm_requests`, `cell_seconds` (per sandbox
  call), `route_cell_seconds`, `route_seconds`, `route_pre`, `http`.
- `~/sft3/restart_gen.sh` (both H100s) stops generation and its episodes, clears dead reservation files and dead
  episodes' model copies in `/dev/shm` (`{rl,ds}_<class>_<model>_<seed>_<pid>`, only if the pid is gone and nothing
  has the folder mounted, open or mapped), then starts generation again. `NO_START=1`: stop and clean only.
- During probes vLLM takes 0.56 of the GPU; the rest holds WeightSmith's target models.
- Adapters are served by name (`ckpt-v2-NNNN` for v2, so they never mix with v1's `ckpt-NNNN` records).

## Generation pipeline (SFT v2 / v3)

1. `rl/gen_recovery.py run` draws a mode per episode (expert, handoff, guided, gtakeover) and writes episodes.
2. `sft/build_sft2.py` turns episodes into rows: only trainable turns, caps per fault, eval faults dropped by hash.
3. `sft/audit_data.py` (data gate) must pass; `sft/check_format.py` must show identical tokens.
4. `sft/run_train.sh` trains in tmux (it refuses if the GPU is busy).
5. vLLM serves the adapters; `ws_eval.py all --probe 2` probes them; `score.py` prints the table.

`sft/run_sft2.sh` runs steps 2-5 end to end and is resumable stage by stage (`*.done` markers).

## Relay

During generation H100 #1 had no vLLM of its own. Its model calls went to H100 #2's vLLM through a relay on the Mac:
a local port on #1 is forwarded to the Mac, and the Mac forwards it to #2. The key that #2 uses to reach #1 (for
monitoring) is restricted and allows no port forwarding. That is deliberate: do not loosen it; relay through the Mac instead.

## Monitor (`monitor/`)

- `python3 monitor/monitor.py` on the Mac, then open the local page. It binds to localhost only by default.
- Every 30 s it pipes `status.py` to each server over ssh. Nothing is installed on the servers; `status.py` is read-only.
- Shows GPU, SFT training (step, loss, adapters), WeightBench, checkpoint eval with the behaviour table, RL.
- Host list lives in `monitor/hosts.json`, which is not committed.
- 24 Dec fix: H100 #1 was still labelled "(WeightBench)". Relabelled. The finished WeightBench card now says
  "finished, not running".
- 25 Dec: the monitor runs on #2 (tmux `monitor`). One merged checkpoint table for all machines (base, SFT v3 pilot,
  SFT v3, RL by step; SFT v1/v2 in a collapsed "Older runs" block). The RL card lists every run on a machine (plain RL,
  RL from SFT v3) with the step in progress and the last 60 steps.
- **Episodes explorer** (`#ds=eval`, "Evals by checkpoint"): reads `~/ckpt_eval/runs/<model>/*.json` on every machine;
  the checkpoint is the episode's "mode". 1,235 eval episodes on 25 Dec.
- **Eval explorer** (`/evals`, `~/monitor/evals.html`, 25 Dec): checkpoint picker by run, "same faults only" scoring
  (as score.py), results by fault class (tiles + class x checkpoint matrix), episodes by fault or by episode with filters
  (outcome, behaviour, solved by none/some/all, newly solved or lost vs base, transcript search), and a fault-types legend
  read at runtime from WeightSmith's classes. State lives in the URL hash. Details in [timeline.md](timeline.md),
  25 Dec 9:00 p.m. Backups `~/monitor/bak-2412/`.

## Backups

- Permanent local backup on the Mac: `~/Desktop/Pinewheel/weightsmith_backup/` (runs, code, logs, the final dataset,
  H100 run records).
- The dataset is private and not in this repo.

## Wind-down and final archive (25-26 Dec)

User's request (25 Dec ~9:15 p.m. IST): save what cannot be reproduced to the Mac, then destroy idle GPUs.

- Archive: `~/Desktop/Pinewheel/weight-bourne-archive/` on the Mac (packs in `packs/`).
- Kept: trajectories (SFT v2/v3 episodes, eval runs, RL rollouts), training data, adapters and checkpoints including
  optimizer files, metrics, logs, scripts, the monitor.
- Dropped as reproducible: base models, venvs, sandbox scratch (`ds/tmp`: 262 / 102 / 51 GB on #1 / #2 / #3),
  WeightSmith core/classes, caches, dotfiles and keys.
- Method (after two failed ones, see [pitfalls.md](pitfalls.md)): `pack.sh` on each server writes `~/arch_<name>.tar.zst`,
  lists it back with `tar t`, and writes `.sha` and `.done`. `getpack.sh` on the Mac waits for `.done`, pulls with
  byte-offset resume, and checks the sha256.
- First packs: #1 13.8 GB raw → 11.4 GB, #2 3.3 → 2.8 GB, #3 6.8 → 5.5 GB. #2's pack verified on the Mac 26 Dec 1:30 a.m.
- Final packs (h1f, h2f, h3f) are made at the end of each machine's 26 Dec queue (WeightBench + fault evals).
- **#1 holds `~/weightbench` (97 GB) and `~/rtx_backup` (105 GB): the only copy of WeightBench, too big for the Mac.** #1 is
  not destroyed without the user's decision on them.
- No server is destroyed until its queue and final archive pack are done and verified. Destroying needs the Lambda
  console on the Mac.

## Estimates

See [../estimates.md](../estimates.md). Measured there: one WeightSmith repair attempt takes 1.5-5 min; generation
reached 2,700 tokens/s with 32 requests at once.

## RL box (dedicated 1 x H100 PCIe 80 GB, from 24 Dec)

Set up from scratch in about 4 minutes by a setup script (kept outside the repo, with the copy script): public pieces from
Hugging Face / PyPI / the vLLM wheel index on the box, non-public ones (WeightSmith `ds` incl. core/classes/cache,
`eval_faults.txt`, the dataset) copied from H100 #2 through the Mac.

| Stage | Time | Notes |
|---|---|---|
| uv, bubblewrap, AppArmor bwrap profile | 2 s | bwrap and tmux already on Lambda Stack 24.04 |
| Qwen4-35B-A3B-FP8 from HF | 88 s | |
| WeightSmith env (pinned `req.txt`) + 5 target models (pinned revisions) | 116 s | refs/main must be written by hand: offline loading by repo name needs it |
| Unsloth train env (`install.sh`) | 166 s | lock = production except regex / httpx2 / httpcore2 patch versions |
| vLLM env (exact production freeze) | 193 s | freeze identical |
| `core.selftest` (qwen25-05b, smol-17b) | | 28/28 PASS |

Pitfall (Mac side): in zsh, `rsync ... $H:weightsmith_qwen/` is read as `$H` with the `:w` history modifier and
silently copies to a local folder. Write `"${H}:path"`.

### Long-context training memory (24 Dec)

Setup as SFT: Qwen4-35B-A3B FP8 base, LoRA r16/alpha16 on the SFT targets, `use_gradient_checkpointing="unsloth"`, bf16,
8-bit AdamW (bitsandbytes `AdamW8bit`), one row = real SFT v2 transcripts concatenated and cut to the length, loss on the
assistant tokens (about 30%). vLLM asleep (1.5 GB left on the card). Second forward+backward+step (the first includes
compilation, 60-300 s).

| Tokens | Trained tokens | Mode | max allocated | max reserved | nvidia-smi peak | s / fwd+bwd |
|---|---|---|---|---|---|---|
| 32,768 | 9,296 | SFT loss | 48.2 GB | 49.2 GB | 51.6 GB | 10.0 |
| 32,768 | 9,296 | RL logprobs | 47.7 GB | 48.4 GB | 50.8 GB | 10.2 |
| 65,536 | 19,738 | SFT loss | 55.2 GB | 58.1 GB | 60.4 GB | 30.5 |
| 65,536 | 19,738 | RL logprobs | 56.7 GB | 57.9 GB | 60.2 GB | 30.7 |
| 98,304 | 34,010 | SFT loss | 50.1 GB | 54.2 GB | 56.6 GB | 47.8 |
| 98,304 | 34,010 | RL logprobs | 50.9 GB | 52.5 GB | 54.9 GB | 48.3 |
| 131,072 | 44,113 | SFT loss | 54.3 GB | 62.5 GB | 64.9 GB | 67.0 |
| 131,072 | 44,113 | RL logprobs | 54.3 GB | 57.4 GB | 59.9 GB | 67.6 |

No OOM up to 128k. Memory does not grow with length past 64k because `offload_layers="auto"` (set from
`max_seq_length`) moves layers to host RAM: at 32k nothing is offloaded; at 64k the input embedding + 5 of 40 decoder
layers; at 128k the embedding + 32 of 40 layers (block swap). SFT/RL at `MAX_LEN` 32768 offload nothing.
- (a) Loss: Unsloth returns empty logits ("Logits are empty from 2024.11"): its cross-entropy is fused/chunked, no
  tokens x 248,320 logits tensor. The RL trainer's own path (hidden states -> lm_head on the trained positions only, in
  chunks of 1024) costs the same memory and time. On a 4k row the two losses agree to 4e-4 (0.2188 vs 0.2192; bf16 head).
- (b) Attention: `attn_implementation = sdpa`; the profiler shows cuDNN's flash SDPA kernel (sm90 wgmma fprop) for the
  10 full-attention layers, FLA's chunked Gated DeltaNet kernels for the 30 linear-attention layers, a Triton causal
  conv1d. flash-attn is not installed (hence "FA2 = False"); xformers is installed but unused. transformers warns that
  `causal_conv1d` falls back to its PyTorch reference (the CUDA package is not installed, as on the production trainers).

### 26 Dec, 11:15 a.m. IST: #2 and #3 stay up for the small-model eval
- The small-model fault eval (MiniCPM5-2B, LFM3-1.7B, thinking off and on), started from another session, runs on #3 (tmux `small`, ends with SMALLEVAL_DONE). It also joins #2 after chain2b's QUEUE2_DONE (`~/smalleval/join2.sh`, ends with SMALLEVAL2_DONE), sharing #3's fault list.
- Neither #2 nor #3 is destroyed when its final pack verifies; they stay up until the user decides. #1 is still destroyed after pack h1g is verified on the Mac.

### 26 Dec, 11:55 a.m. IST: small-model eval scratched; finishing the stopped runs
- The user scratched the small-model eval. It was stopped on #2 and #3 (tmux small, smallhelp, smallsync, sv-*). Its partial records (140 of 400) were moved from `~/ckpt_eval/runs` to `~/ckpt_eval/scrapped_small/` on both, so `score.py`'s weak-fault rule doesn't read them.
- #3: `ops/winddown/chain3b.sh` resumes WeightBench on `ckpt-rl-0032`. `run_server.sh` skips the 37 finished runs and does the other 5 (TR02-LOOP-003/004, TR03-PAIR-001/003/005). Then collect, then pack h3g.
- #2: `ops/winddown/think2.sh` joins the thinking-on base fault eval from the other end of the job list (`~/ckpt_eval/reverse`), served the same way as on #1 (base, no MTP, util 0.56). `ops/winddown/thinksync.sh` on #1 copies records both ways every 45 s. Records are written as `.tmp` and renamed, so only whole files move. #1 had 51 of 100 at the start.
- Lesson again: `pkill -f <word>` inside `ssh '...'` kills the ssh's own shell when the word is in the command line (exit 255).

## Precision used, and whether it matters (checked 31 Dec)

- Qwen4-35B-A3B FP8 is used everywhere: generation, evals, RL rollouts, and as the frozen base for SFT and RL (adapters train
  in bf16). The small target models run in fp32. So data, training and evals share the same FP8 weights.
- The server's KV cache is `nvfp4` (4-bit), in both `serve/serve_qwen4.sh` and `rl/serve_rl.sh`.
- Trainer vs server logprob gap over the 32 RL steps: median 0.048 nats/token (RL only), 0.039 (v3+RL). Both sides use FP8
  weights, so this does not measure FP8 against full precision. That was never measured, nor was the 4-bit cache.
- Published: FP8 weights are essentially lossless on Llama 3.1 (arXiv 2411.02355). 4-bit KV: NVIDIA says <1% loss; SGLang's
  SWE-bench Verified 76.2% vs 77.8% with FP8 KV; other tests find drops of about 8 points on long-context retrieval (search
  summaries, pages not read in full).
- Suggestion (not decided): keep FP8 weights; test `--kv-cache-dtype fp8` before raising the token cap to 64k+.

## Note (31 Dec)

This repository is public. WeightSmith core, fault classes and test data are on branch `add-weightsmith` (public, pull
request to main). Its hidden tests and reference solutions are therefore public.

## Backup (31 Dec)

Episodes, the three final adapters and the SFT rows are backed up to a private Hugging Face repo (15,309 files, hashes
checked). The WeightSmith fault generator and core were added to it the same day; earlier checkpoints are not in it.
The episodes there are packed as one `episodes.tar.gz` (510 MB, 15,284 files).
