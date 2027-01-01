# Pitfalls

Operational and method lessons from this project. Each one cost us time at least once.

## Machines and processes

**`pkill -f` over ssh kills the session.**
`ssh host "pkill -f PATTERN"` matches the remote shell that runs the command, because the pattern is in its own
command line. Never `pkill -f` a pattern that appears in the ssh command. Use a bracket trick (`'[v]llm serve'`,
as in `rl/pipeline.sh`), a pid file, or `tmux kill-session`.

**Dead-process GPU reservation files stall every job.**
WeightSmith reserves GPU room through files in `/dev/shm/ds_gpu_reservations`. If a process dies, its file stays and
all later jobs wait for room that is never freed. `check.sh` now removes files of dead processes.

**Start vLLM only after the GPU is clear.**
Killed sandboxes can hold GPU memory for a while. vLLM started too early runs out of memory. Wait until
`nvidia-smi --query-compute-apps=pid` is empty (`stop_vllm()` in `sft/run_sft2.sh` and `rl/pipeline.sh` does this).

**MTP needs GPU memory that the KV cache then lacks.**
At `GPU_UTIL=0.56` on an 80 GB H100, MTP speculative decoding leaves 1.65 GiB of KV (startup fails at max length
300k; 181k tokens at 150k) against ~6 GiB without it. Measured 24 Dec: the server then runs ~3 requests at once,
queueing takes half of each request, and episodes per hour drop. Acceptance length was fine (3.3). Check
"GPU KV cache size" after any serving change, not only whether the server starts.

**A restart first reruns the out-of-memory backlog.**
Episodes that exited with out-of-memory leave no file, so a restarted generator runs them first. They are mostly
the 1.5B/1.7B models (9-9.5 GB reservations), so for ~20-30 min fewer episodes fit on the GPU and episodes per hour
look low. Judge throughput after that backlog.

**Killed episodes leave model copies in `/dev/shm`.**
`rollout.attempt` removes its folder only on a normal exit. 27-32 GB per machine had piled up by 24 Dec.
`~/sft3/restart_gen.sh` now removes copies whose process is gone.

**An out-of-memory retry inside the same process deadlocks.**
Do not retry an out-of-memory error in-process. Let the process exit and restart it from disk.
(`train_rl.py` already runs each update in a fresh process, which frees the GPU fully between phases.)

**SSH between cloud regions can hang.**
Use `-o KexAlgorithms=curve25519-sha256 -o IPQoS=none`.

**Scores differ across GPU types.**
fp16 hidden-test scores differ by 1-3 counts between RTX 6000 and H100. Records replay identically, but an exact-match
verify fails. Keep one score cache per GPU type.

## Data and training

**Run the data audit at the training `MAX_LEN`.**
The gate's `too_long` check (at most 2% of rows over the length) is only meaningful with the real limit.
`run_sft2.sh` passes `--max-tokens $MAX_LEN` (32,768 for SFT v2). Rows over `MAX_LEN` are dropped, not cut.

**Validation loss is not a behaviour metric.**
SFT v1: loss 0.96 -> 0.25 while repairs fell to 0. Probe checkpoints on repairs *and* behaviour, early.

**Scripted fixes teach copying.**
A fix made by swapping one substring trains "resend the failed code". In the 23 Dec ablation, scripted rows gave stuck 38%; the base model's own turns gave 15%.

**More epochs on own samples collapse the policy.**
3 epochs on data sampled at temperature 0.7: whole turns repeated verbatim, stuck 56%. Use at most 1 epoch.

**Training and eval must render the same tokens.**
Sorted JSON keys in the tool definition changed about 80 tokens of every v1 prompt. Run `check_format.py` before training.

**A comment can eat arguments.**
On the servers, `tool_choice` and `max_tokens` in `rollout.py` `chat()` ended up inside a comment: no length cap, and
forced reports could become tool calls. After any hand edit on a server, check the request body that is actually sent.

**The audit's length check estimates; the trainer counts.**
SFT v3 pilot (24 Dec): `audit_data.py --max-tokens 32768` reported too_long 0.0 (chars x 0.3), but the trainer dropped
5 of 106 rows over 32,768 tokens. Check the trainer's "dropped N longer than" line, not only the gate.

**A download by revision writes no refs/main.**
WeightSmith loads the small models by repo name with `HF_HUB_OFFLINE=1`, which resolves `refs/main`. After
`snapshot_download(..., revision=...)` on a new machine, write `refs/main` with that revision or every load fails.

**A sleeping Mac breaks long copies.**
25 Dec: three tar streams from the servers into the Mac dropped at the same three moments, every retry. The Mac was on
battery at 5% and slept (`pmset -g log` shows it). For anything that takes more than a few minutes, pack on the server
(`tar | zstd` to a file, read it back, write a sha256), then pull with a resumable copy (`rsync --partial --append-verify`)
and check the sha256 on the Mac. Keep the Mac on power, or run the work where it does not need the Mac.

**The Mac's rsync is openrsync, slow on many small files.**
openrsync (protocol 29) averaged ~0.1 MB/s on folders of small files; one `tar | zstd` stream over ssh got ~23 MB/s.
Copy many small files as one stream or one packed file, not with the Mac's rsync.

**zsh reads `$H:word` as a history modifier.**
`rsync src $H:weightsmith_qwen/` on the Mac copied to a local folder (`:w`, `:c` modifiers) without an error.
Write `"${H}:path"`.

## Reporting

**Filter by model before you count.**
A WeightBench score of 0.332 came from a grep with no model filter. The official `show_scores.py` gives 0.267.
Use the benchmark's own scorer.

**Know what a fault hash means.**
Some WeightSmith classes plant the same fault from different seeds. Seed ranges alone do not keep eval and training
apart; check fault hashes too (`eval_faults.txt`).

- **A glob over a step folder picks up every new file.** `train_rl.episodes()` globbed `step-N/*.json` with an exclude
  list; difficulty sampling later added `weights.json`, which crashed the loop after 36 min of rollouts. Prefer a
  positive pattern (`<cls>_<key>_<seed>_<g>.json`) to an exclude list.
- **Resume with the same environment, not just the same command.** Settings that live in env vars
  (`RL_WEIGHTING`, `RL_PTABLE`) are not in the launch script; a resume without them silently changes the sampler. Put
  every setting in the launch script or log it at start.
- **Briefs that ask agents to write "reasoning" text for training data can trip Anthropic's safeguards**
  (`reasoning_extraction`): all three hand-writing agents were stopped. Frame such work as diagnostic notes and code.
- **The sandbox lets the model print the harness source (`/worker.py`)** (found 30 Dec in the eval records): 20 of 100
  base thinking-on runs, 2 base, 3 rl-32, 1 v3rl-32. It holds no hidden tests, fault or pass rule, and no sign it
  inflated any kept count, but two runs removed the run-counting hook. Hide it before the next eval
  ([wsp-approach.md](wsp-approach.md)).

## Bug (found 31 Dec): the episode explorer merges thinking-on runs into "Base"

`monitor/eps_remote.py` (line 106) names an eval run by the record's `llm` field before its folder. The thinking-on base
records say `llm = qwen4-35b-a3b`, so they land in the "Base" column and overwrite the thinking-off records fault by fault.
The class table then shows Base 20/83 with 1% stuck (thinking on) instead of 14/84 with 15% (thinking off), and "last vs
base" compares against the wrong run. Scores from `eval/score.py`, the README and `eval-case-analysis.md` are unaffected.
Not fixed yet.
