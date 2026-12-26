# RLVR and self-play

Code in `rl/`; full reference in [../../rl/README.md](../../rl/README.md). Status: **built and CPU-tested, not ready to run.**

## What was built

| File | What |
|---|---|
| `rl/rollout.py` | WeightSmith as an RL environment: one fault, one policy episode, one reward |
| `rl/train_rl.py` | GRPO loop: rollouts -> group advantages -> one LoRA update -> hot-load into vLLM |
| `rl/selfplay.py` | the same policy as proposer (plants a fault, writes the report) and solver; a code verifier checks proposals |
| `rl/filter_selfplay.py` | keeps good self-play episodes as an SFT set (expert iteration) |
| `rl/pipeline.sh` | after SFT: checkpoint eval -> best adapter -> self-play -> filter -> SFT -> eval -> RLVR |
| `rl/serve_rl.sh`, `rl/gpu_test.sh` | vLLM for RL with runtime LoRA loading; GPU-only checks (**not run yet**) |
| `rl/make_tiny.py` | a random 4-layer Qwen4 with the real vocab, for CPU tests |

Settings (top of `train_rl.py`): 8 faults x 8 rollouts per step, 12 workers, LR 1e-5, `KL_BETA` 0, GRPO std
normalisation on, `MAX_LEN` 32,768, one AdamW step per RL step.

## Reward (`rollout.py`)

| Outcome | Reward |
|---|---|
| kept (WeightSmith's pass rule) | partial credit 1 + bonus 1 = 2.0 |
| some broken tests restored | partial credit = share of the broken tests back within tolerance, minus any newly broken (half -> 0.5) |
| lost on save, cell timeout, class check failed, changed a healthy model, edit crashed the scorer | 0 |
| sandbox death or crash after the policy got the sandbox | 0 (else the policy could drop its own bad episodes) |
| eval fault, weak fault, crash during setup, server error, out of memory | no gradient |

E1 (nothing wrong): 1 if the model is unchanged. E2 (honest limit): share of tests not worse than the faulty model.

## Leakage guards

- RL seeds 200000-899999 only (asserted). 100-199,999 is SFT v1 data; 900,000+ is evaluation.
- Every episode's fault hash is checked against `eval_faults.txt`. With no list, no episode runs (fails closed).
- The solver sees only the session's system prompt, the user report and printed tool output.
- Self-play reports that name implementation words, held-out names or hidden test questions are rejected.

## Verified so far (CPU and live server)

- Masking identical to SFT's encoder on 40 rows; vLLM prompt tokens equal the encoder's; sampled tokens match (1.0).
- Rewards checked on 4 smoke records and 1,416 production records.
- Tiny-model GRPO steps (loss falls each step), exact adapter reload, resume.
- Self-play proposer -> verifier on the live server: 3 proposals, all correctly rejected.

## Bug found: `chat()` arguments lost (fixed 24 Dec ~06:00)

- **Issue** (audit agent): on the servers, `tool_choice` and `max_tokens` in `rl/rollout.py` `chat()` were swallowed by a
  comment. Replies had no length cap, and a forced final report could come back as a tool call.
- **Fix:** deployed 24 Dec ~06:00 UTC.
- **Check:** 613 episodes, 467 forced reports, 0 came back as a tool call. The data was not damaged.

## Readiness audit, 24 Dec: not ready

| Area | Finding |
|---|---|
| Reward | sound: damage (bad edit, crash, healthy model changed) = 0, kept = 2.0, partial credit for half the broken tests |
| Eval faults | excluded |
| Self-play | had a `NameError`; fixed locally |
| GRPO on GPU | never run (`gpu_test.sh` not run) |
| Pipeline | `pipeline.sh` points at SFT v1 adapter paths |
| KL | off (`KL_BETA` = 0) |
| Loops | no stuck penalty; stuck rate not logged |
| Train/eval match | rollouts cap at 25 turns (eval: 40) and sample at temperature 1.0 / top-p 1.0 (eval: 0.7 / 0.8) |
| Seeds | RL seeds overlap SFT v2/v3's 200000-249999: 108 of the 1,600 planned |

## To do before a run (follows from the findings)

- Run `gpu_test.sh` on a free GPU.
- Point the pipeline at the chosen SFT v2/v3 adapter.
- Decide on KL and a stuck penalty; log the stuck rate per step.
- Align turn cap and sampling with the eval, or record why they differ.
- Exclude SFT generation seeds from RL draws.

## External review of the RLVR pilot design (24 Dec ~08:30 UTC)
Sent to the RLVR setup agent to verify against the code and apply where it holds:
1. KL is subtracted from the reward before group normalization: an all-zero group then has KL-only differences, is
   not "all-equal", and the std division inflates noise. Fix: advantages and dead-group check on the task reward;
   KL as a loss term.
2. Std floor: (r - mean) / max(std, 0.3).
3. Harm below zero: the RL reward allows down to -0.25 when an edit breaks more than it restores (eval scoring
   unchanged).
4. Trainer logprobs at the sampling temperature (0.7), spot-checked against vLLM's logprobs.
5. Loss averaged per episode, then across episodes.
6. More per-step logging: tool-output tokens per call, calls per episode, no-edit reports on fixable faults,
   partial-only episodes, achieved success rate of sampled faults, beta*KL vs reward spread.
7. The first run is a systems test (base start, ~5 steps of 4 faults x 8), not a learning claim; probe ~40 faults
   mid-run with cached base results, full set at the end.
Deferred: tool-output cap in the harness (changes the eval; user's call); Guide-GRPO with hints for dead groups
(needs importance ratios).

## RL code review, review fixes and the RL box (24 Dec, 08:00-09:05 UTC)

Done locally and on the new dedicated RL box (see [infrastructure.md](infrastructure.md)). Nothing is deployed to the
production H100s.

Bugs found in the earlier local changes (fixed):
- KL was subtracted from the reward before group normalisation (= review item 1, below).
- 1gpu resume: a crash during an update left vLLM asleep; a restart then ran every rollout against a sleeping server
  (all `server_error`, no gradient). `run()` now wakes the server first and `train_update` wakes it in a `finally`.
- `serve_rl.sh` context 40,000 vs rollout 28,000 prompt + 8,192 reply + one tool output: such requests are refused
  (`server_error`, silently no gradient). Context now 65,536.
- Checked and fine: `chat()` sends `tool_choice` / `max_tokens` (a real line); base model as KL reference when
  `START_ADAPTER` is empty; stuck -> reward 0; adapter names `step-NNNN`, load before unload, `--max-loras 2`; resume.

External review: what was applied (each with a CPU unit test, all passing on the box's train env with the tiny Qwen4):

| # | Item | Applied |
|---|---|---|
| 1 | KL vs dead groups | KL moved out of the reward into the loss (per-token k3 KL to the reference, beta 0.02, as DeepSeekMath GRPO). Dead groups and advantages use the task reward only. |
| 2 | std floor | advantage = (r - mean) / max(std, 0.3). [0, 0.1] now gives +-0.17, not +-1. |
| 3 | harm below zero | `rollout.py one` (RL only) floors partial credit at -0.25 (restored 1, broke 3 -> -0.25). SFT data scoring (gen_recovery, selfplay) keeps 0. `ckpt_eval/score.py` and `ws_eval.py` do not import rollout: eval unchanged. |
| 4 | temperature | RL samples at T 0.7 (the eval's) with top_p 1 / top_k -1. The trainer scores log_softmax(logits / 0.7). The eval's top_p 0.8 / top_k 20 truncation is not used in RL, because then the trainer's logprobs would not be the sampling distribution. vLLM returns processed logprobs (`--logprobs-mode processed_logprobs`, checked on the box) and each update logs `logprob_gap` = mean abs(trainer - vLLM). The GPU spot check was not done (smoke test cancelled). |
| 5 | loss aggregation | per episode: mean over its trained tokens; then the mean over episodes. |
| 6 | logging | per step: calls_per_episode, tool_tokens_per_call / max, no_edit_on_fixable, partial_only, negative_reward, fault_kept_rate, faults_any_kept / all_kept, dead_groups; from the update: kl, beta_kl, adv_abs, group_reward_std, logprob_gap. |
| 7 | pilot framing | Pilot command = base start, 5 steps x 4 faults x 8 rollouts, a systems test. Base-model eval results were copied to the box for probes. |
| 8 | concurrency | Measured during the SFT v3 eval, not RL (see [sft-v3.md](sft-v3.md)): with vLLM at 0.56, only ~5 of 12 attempts run at once (GPU memory). vLLM's KV cache is ~40% used. |

The trainer's new logprob path takes the decoder's hidden states and runs lm_head on the trained positions only, in
chunks of 1024. It equals log_softmax(full logits / T) on the tiny model (T = 1 and 0.7). On the real model at 4k tokens
it matches Unsloth's fused loss to 4e-4. At 32k-128k tokens it costs the same memory and time as Unsloth's loss.

Smoke test: **cancelled by the user** before any GPU RL step finished. The only part that ran: `train_rl.py run` woke
the sleeping server, then step 1's plan started preparing faults. No rollout, update or hot-load ran. Still untested on
GPU: the Unsloth update with the hidden-state logprob path, adapter save -> vLLM hot-load, logprob_gap on real episodes.

Pilot command (on the RL box, when the RL smoke test is resumed):
```
tmux new -d -s qwen4 'GPU=0 PORT=8100 bash -lc "~/rl/serve_rl.sh 2>&1 | tee -a ~/rl/out/serve_rl.log"'
tmux new -d -s rl 'cd ~/rl && RL_OUT=~/rl/out/pilot HF_HUB_OFFLINE=1 ~/train/env/bin/python train_rl.py run --mode 1gpu --steps 5 --faults 4 --group 8 2>&1 | tee -a ~/rl/out/pilot.log'
```

### RL pilot on the RL box (24 Dec)

- 11:27 UTC (4:57 p.m. IST): the route_backfill jobs finished on their own; the eval vLLM (:8000) was stopped. The GPU
  was free (0 MiB). `serve_rl.sh` on :8100 was up at 11:29 UTC; the loop started (base start, 5 x 4 faults x 8).
- **Bug: GPU deadlock in step 1 (try 1).** At 11:33 UTC, all 12 rollouts were waiting in `core.gpu.reserve` and none
  held a reservation. GPU 76.8 of 80 GB used: vLLM 43.3 GB plus four `rollout.py one` processes holding 0.6-11.9 GB each
  while waiting (py-spy: idle in `reserve`). Cause: in `rollout.episode` the OOM-retry path called `run.clean()`
  inside the `except` block. There the traceback still holds the failed attempt's tensors, so `empty_cache()` frees
  nothing and the process keeps its cached GPU memory while it waits to retry. core counts that memory against everyone,
  so no one could start. The first OOMs: smol-17b episodes used 11.2-11.7 GB against core's PEAK of 9.5 GB (RL scores
  every hidden test, which goes past PEAK).
  Fix in `rl/rollout.py`: `run.clean()` after the `except` block; reserve `RL_RESERVE` (default 1.3) x PEAK per episode.
  Try 1 was stopped and archived (`out/pilot_try1_*` on the box). Stale `peak_/wait_` files of dead pids were removed.
  Loop restarted 11:35 UTC (5:05 p.m. IST).
- **Bug: update stuck in model load (step 1).** `train_rl.py update` sat more than 8 min in Unsloth's planner
  (`build_meta_model` -> transformers `should_convert_module`). The FP8 checkpoint lists 809 `modules_to_not_convert`
  patterns, each `re.match`-ed against every module name. That is more than `re`'s 512-entry cache, so every match
  recompiled: meta build 96 s with the default cache, 2.4 s with `re._MAXCACHE = 8192` (checked on the box). `load_policy`
  now raises the cache. The stalled update was killed and step 1's update re-ran from its saved rollouts (resume works).
- Added: `logprob_gap` is also measured on `RL_GAP_PROBE` (2) rows outside the batch, so a step with no live group still
  checks trainer vs vLLM.

Step 1 (base policy, old "mixed" weighting = uniform at step 1; finished 12:32 UTC / 6:02 p.m. IST):

| class | model | seed | rewards | mean | std | dead |
|---|---|---|---|---|---|---|
| A11 | qwen25-05b | 329155 | 7 x 0.0 (+1 lost_on_save) | 0 | 0 | yes |
| A11 | smol-17b | 745115 | 8 x 0.0 | 0 | 0 | yes |
| A6 | smol-17b | 678428 | 8 x 0.0 | 0 | 0 | yes |
| A7 | smol-17b | 311785 | 8 x 0.0 | 0 | 0 | yes |

- Dead groups 4/4. Shares: kept 0, partial 0, zero 1.0, negative 0. In every rollout all 4 broken tests stayed broken (partial
  credit computed, just 0). no_edit_on_fixable 0.81.
- Timings: rollouts 40 min for 32 (only ~2.3 at once: smol-17b at ~12 GB each); update 139 s; step re-run 163 s in all.
- Memory: peak 52.8 GB in the update, 76.0 GB in rollouts. No OOM. Hot-load of step-0001 and wake OK.
- logprob_gap 0.048 nats/token (2 probe rows; tiny model 3e-5). KL none (empty batch).
- Rows lost from the update: too_long 5 (over MAX_LEN 32768; mean sequence 26k tokens) and token_mismatch 10. The
  mismatches: vLLM returns text with special tokens stripped (`skip_special_tokens`). The policy wrote `'<|im_start|>'`
  inside code (A11: tokenizer faults), the stored message and the executed tool call got `''`, and re-encoding no longer
  equals the sampled tokens. The eval harness strips them the same way. Not changed yet; reported.

Difficulty-aware sampling (from step 2; `RL_WEIGHTING=difficulty`, `RL_PTABLE`, built by `rl/difficulty.py`):
- p = P(reward > 0) per class|model for the base model. Prior from 139 SFT v3 expert episodes (no hint) plus 99 base eval
  records, shrunk to class x model rates. During the run it is updated with the run's own rollouts (3 prior pseudo-counts).
  The SFT episodes have no partial credit on failed runs, so the prior is a lower bound.
- Weight = 1 - p^8 - (1-p)^8 (chance a group of 8 is mixed) for 0.1 <= p <= 0.8, a quarter of that above 0.8; cells
  with p < 0.1 share 12% ("stretch"); smol-17b at most 15% (memory). Each step writes `rollouts/step-N/weights.json`.
- Step 2 table (share of draws, prior p; after step 1's 32 zeros):

| class | qwen25-05b | qwen3-06b | smol-360m | qwen25-15b | smol-17b | class share |
|---|---|---|---|---|---|---|
| A1 | 0.3% (.05) | 0.3% (.05) | 4.8% (.32) | 4.2% (.21) | 0.2% (.10) | 9.8% |
| A3 | 0.3% (.04) | 0.3% (.05) | 4.4% (.23) | 0.3% (.05) | 0.2% (.06) | 5.5% |
| A5 | 4.7% (.30) | 4.9% (.56) | 4.1% (.80) | 4.9% (.40) | 3.3% (.70) | 21.9% |
| A11 | 0.3% (.01) | 3.5% (.14) | 0.3% (.03) | 0.3% (.02) | 0.2% (.00) | 4.6% |
| B1 | 4.2% (.21) | 0.3% (.09) | 4.7% (.32) | 4.6% (.27) | 3.3% (.29) | 17.1% |
| B2 | 4.6% (.28) | 4.9% (.54) | 4.9% (.49) | 4.9% (.62) | 3.4% (.58) | 22.8% |
| E1 | 4.3% (.78) | 1.0% (.82) | 0.3% (.97) | 1.0% (.81) | 3.1% (.75) | 9.7% |
| A4, A6, A7, A8, A10, E2 | 0.3% each (p .00-.02) | | | | 0.2% | 1.4% each |

- Adaptive check: every step's weights are recomputed from all earlier rollouts, so a step with >= 50% dead groups
  lowers those cells' p for the next step. `rl/step_report.py OUT [STEP]` prints the per-group table and shares.
- **Fix: train on the sampled token ids (from step 2's update).** `rollout.py` already stores vLLM's token ids for each
  turn (`return_token_ids`, `row["sampled"]`). `train_rl.encode` now puts them in place of a policy turn's trainable span
  when its re-encoded tokens differ (vLLM strips special-token text), if the span is one contiguous run. System, user,
  tool and role-header tokens stay re-encoded; the span starts where vLLM's generation started (after
  `<|im_start|>assistant\n`). Turns without ids, or with a split span, stay re-encoded and the row is dropped as before.
  A CPU test checks that one differing turn is spliced in, and that untouched turns and all non-policy tokens are
  unchanged. On step 1's rollouts: token_mismatch 10 -> 0 (11 rows spliced). vLLM's logprob lists have the same length
  as the trained tokens on every row. Residual: later turns now see the sampled ids in their context, where vLLM saw
  the stripped text.
- **MAX_LEN 32768 -> 40960** (serve_rl.sh context 65536 covers it). On step 1 it recovers 1 of the 5 long rows: 4 are
  41k-60k tokens (one tool output reached 16k tokens). 65536 would keep all of them (memory test: 56.7 GB peak at 64k,
  embedding + 5/40 layers offloaded). Not done; reported.
- The eval harness (`ws_eval.py`) is unchanged: it still strips special tokens, as in the base and SFT v3 runs.
- **MAX_LEN 40960 -> 65536** (coordinator's call: long episodes are mostly failures, so dropping them biases the batch).
  Installed at 12:36 UTC, before step 2's update. On step 1's rollouts: 32/32 usable (15 spliced), too_long 0
  (longest 60,251 tokens). Unsloth then offloads the embedding + ~5/40 layers (memory test: 56.7 GB peak at 64k, vLLM
  asleep).
- smol-17b cap check: step 2's weights give smol-17b 15.0%, and 20,000 draws from them give 14.9%. Step 2 drew 2 of 4
  on smol-17b (P(>= 2 of 4) at 15% is ~11%). The share across steps is tracked in the per-step reports.
- **Bug: weights.json read as an episode.** After step 2's rollouts (13:10 UTC) the loop crashed: `episodes()` globbed
  `rollouts/step-N/*.json` and picked up the new `weights.json` (KeyError 'metadata'). Fixed: excluded in `episodes()`
  and `signal_before()`. Another session fixed it on the box too and relaunched the loop at 13:12 and 13:14 UTC
  (difficulty weighting, `--steps 8`); the step 2 update resumed from the saved rollouts.

Step 2 (difficulty weighting; policy step-0001 = base, since step 1 had no batch):

| class | model | seed | rewards | mean | std | dead |
|---|---|---|---|---|---|---|
| A5 | smol-17b | 806740 | 0, 0, 0, 2.0 (kept), 0, 0.75, 0, 0 | 0.344 | 0.672 | no |
| B1 | qwen25-05b | 363130 | 8 x 0 | 0 | 0 | yes |
| B1 | smol-17b | 280239 | 0, 0, 0, 0.6, 0, 0, 0, 0 (4 lost_on_save) | 0.075 | 0.198 | no |
| B2 | qwen25-15b | 788956 | 0, 0, 0, 0, 0, 0, -0.25, 0 | -0.031 | 0.083 | no |

- Dead groups 1/4 (step 1: 4/4). Shares: kept 3.1%, partial 6.2%, zero 87.5%, negative 3.1%. In 2 of the 3 live
  groups the signal is partial credit or the harm floor alone: fine for GRPO, and the std floor (0.3) caps their weight.
- Rollout phase about 36 min for 32 (12:35-13:11 UTC).
- lost_on_save in step 2 (4/8 B1/smol-17b rollouts; the fault: rope_theta 100 instead of 10000), read from `changes`:
  in 3 rollouts the policy fixed the config and recomputed `rotary_emb.inv_freq` but left `original_inv_freq` stale
  (2) or missing (1). core's `apply_state` flags a live buffer that a reload would not reproduce. In 1 rollout it
  edited both buffers but not the config: a real loss. So 3 of 4 had the right fix minus the clean step (rebuild
  `rotary_emb` from the config). core and the eval are unchanged. Proposed, not applied: score the reloaded model for
  partial credit (no kept bonus) instead of 0.

### 24 Dec, 6:40 p.m. IST: crash after step 2's rollouts, and the resume
- Bug: `episodes()` globbed `rollouts/step-N/*.json` and read the new `weights.json` (written by difficulty sampling) as an
  episode -> `KeyError: 'metadata'` after all 32 step-2 rollouts were saved. Fix: exclude `weights.json` there (agent also
  excluded it in `signal_before`). Backup `out/train_rl.py.bak-1315`.
- Resume reuses saved rollouts and `plan.json`, so nothing was redone. The first resume (13:12 UTC) omitted
  `RL_WEIGHTING=difficulty RL_PTABLE=~/rl/out/prior/ptable.json` (the code default is "mixed"); killed during adapter
  load and relaunched with both at 13:14 UTC, `--steps 8` (replaces the 5-step plan; ~6 h total). Step 2 update started 13:14.
- Step 2 (difficulty sampling): dead groups 1/4 (step 1: 4/4). A5/smol-17b 0,0,0,2.0,0,0.75,0,0; B1/smol-17b one 0.6;
  B2/qwen25-15b one -0.25 (harm floor); B1/qwen25-05b all 0. Rollout phase ~36 min.
- lost_on_save (4/8 on B1/smol-17b, fault rope_theta=100): 3 of 4 had the right config fix but left the
  `original_inv_freq` buffer stale (or replaced the rotary module), which the save/reload check rejects. Proposed, not
  applied (user's call): score the reloaded model for partial credit (no kept bonus) instead of a flat 0 on lost_on_save.
- **Applied (user approved, 6:49 p.m. IST):** lost_on_save partial credit, from step 3. `rollout.py` on #3 (md5 fd1d1103,
  backup `out/rollout.py.bak-lostpartial`): in RL episodes (`one`, flag `LOST_PARTIAL`), a lost_on_save on the match gate
  scores the reloaded model (what saving would ship) and `reward()` gives restored-minus-newly-broken partial credit,
  floored at -0.25, with no kept bonus. SFT generation, `prepare`, H100 #1's copy and the eval are unchanged. Tested on a
  real step-2 record: 0 without the flag, 1.0 when all tests restored, 2.0 when kept.
- **lost_on_save partial credit (user approved; installed by the coordinator 13:19 UTC, before step 3's rollouts).**
  `rollout.LOST_PARTIAL`, on only in `one` (RL episodes): on lost_on_save with the match gate, the reloaded model from
  `apply_state` (what would ship) is scored into `rec["edited"]`, `rec["lost_partial"] = True`. `reward()` gives it
  restored-minus-newly-broken partial credit (floored at HARM_FLOOR), never the kept bonus. OOM in that scoring re-raises
  (episode retry); other errors -> `lost_partial_error`, reward 0. SFT generation, `prepare` and the eval are unchanged.
  Steps 1-2 rewards unchanged; applies from step 3. Repo copy synced with the box.
- Step 2 update (first real GRPO update, MAX_LEN 65536; 13:22 UTC): 465 s, 24 sequences (3 live groups), 188k trained
  tokens, mean sequence 29.1k. Peak 52.8 GB (nvidia-smi). No OOM; hot-load step-0002 OK. spliced 10 rows / 14 turns,
  token_mismatch 0, too_long 0. logprob_gap 0.049 (26 rows). grad_norm 0.010, adv_abs 0.46, group_reward_std 0.32.
- KL 0.016 at step 2 is a numerical floor, not drift: step-0001 is the untouched init LoRA (B = 0), so policy = reference,
  but the trainer's no-grad reference pass and its grad policy pass differ by about as much as trainer vs vLLM. Read KL
  against ~0.016.

Step 3 (policy step-0002; done 13:50 UTC / 7:20 p.m. IST):

| class | model | seed | rewards | mean | std | dead |
|---|---|---|---|---|---|---|
| A11 | qwen3-06b | 529230 | 8 x 0 | 0 | 0 | yes |
| A5 | smol-360m | 726442 | 0, 0, 2, 2, 2, 2, 0, 0 | 1.0 | 1.0 | no |
| E1 | qwen25-15b | 455140 | 2, 0, 2, 2, 2, 2, 2, 2 | 1.75 | 0.66 | no |
| E2 | qwen25-05b | 429450 | 8 x 0 (class_check) | 0 | 0 | yes |

- Dead 2/4 (both stretch-ish draws, A11 and E2); shares kept 34%, partial 0, zero 66%, negative 0. lost_partial 0 (no
  lost_on_save this step). OOM 0, retries 0.
- Rollouts 20 min (smaller models: smol-360m, qwen3-06b, qwen25-05b), update 414 s, step 27.5 min. Peak 72.3 GB in
  rollouts. 16 sequences, 157k tokens; spliced 9 rows / 15 turns.
- logprob_gap 0.093 (step 2: 0.049), KL 0.041 (floor ~0.016), grad_norm 0.39. The adapter has had one step at lr 1e-5,
  far too little to explain this, so the change is probably in the rows. Suspect: spliced rows, where later turns see
  special tokens that vLLM never saw. From step 4, `adapters/step-N/rows.json` logs per row the gap, the gap up to the
  end of the first spliced turn ("clean") and after it, p99, and KL.
- 24 Dec, ~7:25 p.m. IST, user decision: keep 4 faults x 8 per step for the 8 steps (ends ~11 p.m. IST).
  Note to self: step 3's 34% kept share (step 2: 3%) is the fault mix, not learning: E1/qwen25-15b (prior .81) kept 7/8,
  A5/smol-360m (prior .80) kept 4/8. Step reports now include observed vs prior p per cell; the real test is the 3-way eval.
- Per-step learning signal (`step_report.py`, from step 2): per group, the rollouts with reward > 0 against the prior
  p (ptable) and the run-updated p the step was sampled with (`weights.json`). Step total = observed - sum 8p.
  - Step 2: A5/smol-17b 2/8 vs .70; B1/qwen25-05b 0/8 vs .21; B1/smol-17b 1/8 vs .29; B2/qwen25-15b 0/8 vs .62.
    Total 3 - 14.60 = -11.6 (live groups -9.9).
  - Step 3: A11/qwen3-06b 0/8 vs .14; A5/smol-360m 4/8 vs .80; E1/qwen25-15b 7/8 vs .81; E2/qwen25-05b 0/8 vs .01.
    Total 11 - 14.02 = -3.0 (live -1.8).
  - The run p equals the prior so far: none of these cells had been drawn before in the run.
  - Caveat: the prior is a few episodes per cell, sampled at T 0.7 with top_p 0.8 / top_k 20 (eval and SFT
    generation). RL samples untruncated at T 0.7, which likely lowers success at the same skill. So read the totals'
    trend, not their level.
- 24 Dec, ~7:35 p.m. IST, user decision: keep RL running overnight; extend the pilot to 16 steps (relaunch with
  --steps 16 when the 8-step loop exits cleanly; same env). Eval candidates: step 8 and step 16 adapters. Three-way eval
  (base / SFT v3 / RL) in the morning. Expected finish ~6:30 a.m. IST.
- **Overnight extension (user: "Keep RL overnight").** 16 steps in all. A watcher on the box (tmux `relaunch`,
  log `out/relaunch16.log`) waits for the `--steps 8` loop to exit. If the exit is clean (state step 8, no traceback since
  the last launch line), it relaunches the same settings with `--steps 16`, resuming from state.json. Otherwise it
  leaves the run stopped. Every adapter is kept (about 164 MB each with the optimizer state; 842 GB free). Eval
  candidates: `adapters/step-0008` (midpoint) and `adapters/step-0016` (final). Expected finish about 6:30 a.m. IST.
  Overnight rule: fix only clearly safe bugs in our code or resumes. Reward, sampling and hyperparameter changes wait
  for the user.

Step 4 (policy step-0003; done 14:26 UTC / 7:56 p.m. IST):

| class | model | seed | rewards | mean | std | dead | reward > 0 vs prior p |
|---|---|---|---|---|---|---|---|
| A3 | smol-360m | 399133 | 7 x 0, 2 | 0.25 | 0.66 | no | 1/8 vs .23 |
| A5 | qwen25-15b | 849302 | 0, 2, 2, 2, 2, 0, 0, 0 | 1.0 | 1.0 | no | 4/8 vs .40 |
| B1 | qwen25-15b | 280753 | .2, 2, 2, 0, .2, 2, 2, 2 | 1.3 | 0.91 | no | 7/8 vs .27 |
| E1 | qwen3-06b | 854660 | 2, 2, 2, 2, 2, 0, 2, 2 | 1.75 | 0.66 | no | 7/8 vs .82 |

- Dead 0/4. Shares kept 53%, partial 6%, zero 41%. Observed - expected (reward > 0): 19 - 13.78 = +5.2 (step 2 -11.6,
  step 3 -3.0). lost_partial 0, OOM 0.
- Rollouts 26 min, update 524 s (32 sequences, 254k tokens), step 35.6 min. Peak 71.7 GB (rollouts).
- logprob_gap 0.049 (step 3: 0.093), KL 0.013, grad_norm 0.015. rows.json: unspliced rows 0.049; spliced rows 0.045 up
  to the end of the first spliced turn, 0.065 after it. Splicing adds about +0.02 on the tokens after a splice (6 of
  32 rows), but it does not explain step 3. The gap varies by row (0.03-0.095, p99 0.6-1.3 nats) and is content noise.
  No masking proposed.

Step 5 (policy step-0004; done 15:05 UTC / 8:35 p.m. IST), end of the systems test:

| class | model | seed | rewards | mean | std | dead | reward > 0 vs prior (run) p |
|---|---|---|---|---|---|---|---|
| A5 | qwen25-15b | 598805 | 2, 0, 2, 2, 2, 2, 2, 0 | 1.5 | 0.87 | no | 6/8 vs .40 (.47) |
| A5 | qwen3-06b | 579929 | 2, 0, 2, 2, 0, 0, 2, 0 | 1.0 | 1.0 | no | 4/8 vs .56 (.56) |
| A5 | smol-360m | 849991 | 0, 0, 2, 0, 0, 0, 2, 2 | 0.75 | 0.97 | no | 3/8 vs .80 (.58) |
| E1 | smol-17b | 804973 | 2, 2, 2, 2, 0, 2, 0, 2 | 1.5 | 0.87 | no | 6/8 vs .75 (.75) |

- Dead 0/4. Shares kept 59%, partial 0, zero 41%. Observed - expected: 19 - 20.09 = -1.1 against the prior, +0.1
  against the run p. lost_partial 0, OOM 0.
- Rollouts 29 min, update 564 s (32 sequences, 226k tokens), step 38.7 min. Peak 71.7 GB. Spliced 13 rows / 30 turns.
- logprob_gap 0.052 (spliced rows: 0.051 clean, 0.057 after), KL 0.013, grad_norm 0.021.
- Systems test verdict: healthy (no OOM; adapters save and hot-load every step; gap stable at about 0.05 except step 3's
  0.093; KL at its floor). Continuing to 16 steps (user). Steps 3-5 averaged 34.5 min; 11 more steps put the end
  at about 21:45 UTC (3:15 a.m. IST), plus a few minutes for the relaunch at step 8.
- Reward per step (mean): 0, 0.097, 0.625, 1.075, 1.19. The draws differ step to step, so this tracks what was drawn
  more than learning.
- **Eval chain (approved three-way eval, morning).** On the box, tmux `evalchain` (`~/eval_chain.sh`, log
  `out/eval_chain.log`). It waits for the 16-step relaunch, then for the loop to exit. It runs only on a clean finish:
  state step 16, no traceback since the 16-step launch, and both step-0008 and step-0016 adapters present. It refuses to
  overwrite existing run dirs. Then:
  - Stops serve_rl (tmux qwen4) and checks that the GPU is free. Clears stale reservation files.
  - Serves `ckpt-rl-0016` and `ckpt-rl-0008` (symlinks in `out/evalserve`) with `serve_qwen4.sh LORA_DIR=... GPU_UTIL=0.56`,
    as for ckpt-v3p-0101.
  - Runs `ws_eval.py all --workers 12` for step 16, then step 8. Each gets one retry pass for crashed / dead sandboxes,
    as for the pilot. Same jobs.json: 100 faults, seeds 900000+, disjoint from RL's 250000-899999. T 0.7, top_p 0.8,
    40 turns, 16000 tokens.
  - Writes results to new dirs `~/ckpt_eval/runs/ckpt-rl-0016` and `ckpt-rl-0008`, then `out/eval_score.txt` and
    `out/eval_compare4.txt`.
- The four-way table comes from `compare4.py`: A+B (select/report), B2, E1, E2, behaviour rates, per class, and paired
  only-kept lists. Checked on base vs pilot, it reproduces the earlier numbers (99 common; A+B 14/84 vs 11/84; stuck
  .152 vs .232).

Step 6 (policy step-0005; done 15:30 UTC / 9:00 p.m. IST): A11/qwen3-06b 8 x 0 (dead; 0/8 vs .14, run .04);
A3/smol-360m 0,0,2,0,0,0,0,0 (1/8 vs .23, run .15); B2/qwen25-05b 2,0,0,2,2,2,0,0 (4/8 vs .28); E1/qwen25-05b
2,2,2,2,2,0,2,2 (7/8 vs .78). Dead 1/4; kept 37.5%, partial 0. Observed - expected +0.5 (prior), +2.0 (run p).
Rollouts 18 min, update 432 s (24 sequences, 215k tokens), step 25.9 min; peak 71.2 GB; spliced 15 rows / 50 turns;
logprob_gap 0.048 (spliced rows 0.044 clean / 0.053 after); KL 0.012; grad_norm 0.011. lost_partial 0, OOM 0.

Step 7 (policy step-0006; done 15:58 UTC / 9:28 p.m. IST):

| class | model | rewards | dead | reward > 0 vs prior (run) p |
|---|---|---|---|---|
| A3 | smol-360m | 2, 0, 0, 0, 0, 2, 0, 2 | no | 3/8 vs .23 (.14) |
| A5 | qwen25-05b | 2, 0, 2, 2, 0, 2, 2, 2 | no | 6/8 vs .30 |
| A5 | qwen25-15b | 2, 0, 2, 0, 2, 0, 2, 2 | no | 5/8 vs .40 (.59) |
| B2 | qwen3-06b | 2, 2, 2, 2, 2, 2, 0, 2 | no | 7/8 vs .54 |

- Dead 0/4; kept 65.6%. Observed - expected +9.2 (prior), +8.4 (run p): the largest so far. Rollouts 19 min, update
  488 s, step 27.8 min; peak 70.7 GB; logprob_gap 0.046; grad_norm 0.075. lost_partial 0, OOM 0.
- **KL 0.078: two outlier rows, a trainer reference-pass glitch rather than drift.** Per-row KL (rows.json): median
  0.011 as in steps 4-6 (max there 0.029), but A5/qwen25-05b samples 7 and 5 show 1.12 and 0.98. Independent check:
  base logprobs from vLLM (`qwen4-rl-base`, prompt_logprobs at T 0.7) against the sampling policy's logprobs on the same
  trained tokens give k3 0.037 and 0.014 for those two rows (normal rows: 0.015-0.019). Their policy-vs-vLLM gap is
  normal (0.046 / 0.039), so the trainer's policy pass is right and its reference pass (adapter disabled, no grad) was
  wrong on those rows. Suspect, not confirmed: Unsloth's offloaded-layer double buffering under no_grad. Effect: the
  k3 gradient per token is bounded by 1 x beta 0.02, on 2 of 32 rows, so the update is barely affected. Not fixed
  overnight (not clearly safe). Options for the user: take reference logprobs from vLLM's base model, or recompute
  rows whose reference KL is implausible. Read KL by the per-row median from now on.

Step 8 = midpoint (policy step-0007; done 16:30 UTC / 10:00 p.m. IST; eval candidate `adapters/step-0008`):

| class | model | rewards | dead | reward > 0 vs prior (run) p |
|---|---|---|---|---|
| A5 | qwen25-05b | 2, 0, 2, 2, 2, 0, 2, 2 | no | 6/8 vs .30 (.63) |
| A5 | qwen3-06b | 2, 0, 0, 0, 0, 0, 2, 2 | no | 3/8 vs .56 (.52) |
| B1 | smol-360m | 8 x 0 | yes | 0/8 vs .32 |
| B2 | qwen25-15b | 2, -.25, 0, 2, 2, 2, 2, 2 | no | 6/8 vs .62 (.17) |

- Dead 1/4; kept 46.9%. Observed - expected +0.6 (prior), +2.0 (run p). Rollouts 24 min, update 477 s, step 32.3 min;
  peak 71.8 GB; lost_partial 0, OOM 0.
- logprob_gap 0.153 as logged (a mean over rows) but **0.044 token-weighted**. One 10-token row (A5/qwen3-06b #1: the
  policy replied once, "// Long model timeout with no thinking content returned", and stopped) has gap 2.87 on
  low-probability tokens (vLLM logprobs down to -8.7). Steps 1 and 3 (base and near-base) had one-turn episodes too.
  KL per row: median 0.010, token-weighted 0.019. Outliers: that row (1.55) and B2/qwen25-15b #3 (0.41, normal gap:
  probably the reference-pass glitch again). grad_norm 0.39.
- Step reports now also give the token-weighted gap and KL and list rows under 100 tokens.
- Relaunch: the 8-step loop exited cleanly at 16:30:49 UTC; the watcher relaunched it with `--steps 16` at once.

Midpoint summary, steps 1-8:

| step | mean reward | kept | dead groups | obs - exp (prior) | gap (token-weighted from 4) | KL (median from 4) |
|---|---|---|---|---|---|---|
| 1 | 0 | 0% | 4/4 | - | 0.048 | - |
| 2 | 0.097 | 3% | 1/4 | -11.6 | 0.049 | 0.016 |
| 3 | 0.625 | 34% | 2/4 | -3.0 | 0.093 | 0.041 |
| 4 | 1.075 | 53% | 0/4 | +5.2 | 0.047 | 0.012 |
| 5 | 1.19 | 59% | 0/4 | -1.1 | 0.048 | 0.012 |
| 6 | 0.75 | 38% | 1/4 | +0.5 | 0.047 | 0.010 |
| 7 | 1.31 | 66% | 0/4 | +9.2 | 0.046 | 0.011 |
| 8 | 0.93 | 47% | 1/4 | +0.6 | 0.044 | 0.010 |

### KL spike at step 13: debugging (25 Dec ~10:15 a.m. IST)
- Step 13's update logged KL 18.48 (beta x KL 0.37) and gradient norm 73.7. Steps 12 and 14-16 logged 0.03, 0.15, 0.016
  and 0.015.
- Per-row KL (`adapters/step-0013/rows.json`): the whole spike comes from one row, A5|qwen3-06b sample 7, with KL 293.7.
  The next highest is A5|qwen3-06b sample 0 (1.84); the median row is 0.011. Steps 7, 8 and 14 have the same pattern on a
  smaller scale: 1-2 rows at 1-2 while the rest sit at about 0.01.
- **Proof it is not real drift.** The k3 estimator per token is exp(d) - d - 1, with d = ref - lp and ref <= 0. So a row's
  KL can never exceed the mean of exp(-lp) + lp - 1. Taking lp from vLLM's own sampled logprobs (saved in the rollout):
  - row 7: 6583 tokens, lowest logprob -11.09, so its KL is at most **12.6**, yet the trainer reported 293.7;
  - row 0: at most 0.42, yet the trainer reported 1.84.
  - Therefore the trainer's logprob for at least one token was far off what vLLM sampled: wrong in the policy pass, the
    reference pass, or both. The row's mean logprob gap (0.057, p99 0.93) hides a few outlier tokens, because the maximum
    gap is not logged.
- **Not yet known:** which pass was wrong and at which position. Finding out needs a re-run of the update's forward
  passes on that row with the step-12 adapter, dumping per-token logprobs, on a free GPU. Suspects: Unsloth kernels with
  gradient checkpointing and CPU offload of 5 layers (MAX_LEN 65536), FP8 MoE kernels on long rows, and the flaky GPU on #3
  (driver Xid 43 faults during backward on 24 Dec).
- **Damage:** limited. Gradient clipping bounds the step (CLIP in train_rl.py), step 14's KL was back to 0.15, and the
  step-16 checkpoint evaluated best of all.
- **Fix options:**
  - a guard in the update: drop or recompute any row whose KL exceeds the bound computed from vLLM's logprobs, or whose
    largest per-token |trainer - vLLM| gap exceeds ~5 nats, and log the largest gap per row;
  - and/or take the reference from vLLM (the audit's fix 3).

## rl_next: RLVR speed changes (25 Dec), NOT DEPLOYED

> **NOT DEPLOYED.** This code is in `~/rl_next` on H100 #3, with a local copy in `weight-bourne/rl_next/`. The live run
> still uses `~/rl`. Nothing in `~/rl`, `~/rl/out`, tmux or the GPU was touched. The design comes from
> `rlvr-speed-audit.md`.

**Base.**
- Live `~/rl/train_rl.py` md5 30d94ef3 (04:51 UTC). It includes the KL clamp, the mismatch guard, the coordinator's remote
  dispatch to #2 (`ws_remote`, `sync_remote`, `[local]`/`[remote]`/`[local-retry]` tags) and `workers.json` tuning.
- `rollout.py` fd1d1103.
- rl_next replaces only 20 live lines, all its own (checked line by line with difflib).
- The KL/reference pass, the reward, sampling and temperature, the hyperparameters and the GRPO loss are unchanged.

Every change has an env switch back to the old behaviour.

1. **Per-phase GPU reservations** (`rollout.py`: `Hold`, `Peaks`; `RL_PHASED=1`).
   - Plant and both scorings reserve FULL (`RESERVE*PEAK`).
   - While the agent works, the reservation shrinks in place to `SOLVE_GB[key]`. The values come from the p95 of the
     pilot's solve-phase measurements: 05b 4.0, 06b 5.0, 360m 3.5, 15b 10.5, 17b 12.35 GB. Override with `RL_SOLVE_GB`.
   - Growing back to FULL drops the reservation and re-queues it, FIFO at the episode's first request time.
   - A retry after an OOM holds FULL for the whole episode. 3 OOMs give outcome `oom`, which is excluded.
   - Each episode logs `peak_gb` and `peak_torch_gb` per phase and `reserve_gb` (every grant and its wait). `rollout.py
     peaks` prints the table.
2. **Plant once per group** (`RL_PLANT_REUSE=1`).
   - `prepare --keep-plant` keeps the planted folder read-only in `/dev/shm`, or in `ds/tmp` if over 4 GB, with `meta.pkl`.
   - Each local rollout copies it (`copyfile`, no hard links, so the copy is writable and independent) and checks that
     `dir_hash` equals the fault's hash. On a mismatch it plants fresh under FULL.
   - Eval faults are refused. Unused and finished caches are deleted.
   - **Remote (#2) rollouts plant their own copy** (`RL_PLANT_REUSE=0` is sent). This is safe because the fault is
     deterministic by seed: in the pilot, 68/68 groups had a single fault_id. The test shows a fresh plant gives the same
     fault_id and faulty scores as the reused copies.
   - `run()` now records `groups_fault_id_differs` and `rollout_hosts`, and warns when a group mixes fault_ids.
3. **Prepare the next step during the update** (`RL_PREP_AHEAD=1`, 1gpu).
   - Step N+1's `plan_step` starts once the trainer has loaded. It waits for an `RL_TRAINER_READY` file, so that Unsloth
     has already planned its offload.
   - While the flag file exists, prepares admit themselves with `rollout.room_ahead`, which holds back
     `RL_TRAINER_PEAK_GB=62` minus what the trainer already uses.
   - The flag is removed before vLLM wakes.
4. **Trainer MAX_LEN sized to the batch** (`RL_FIT_MAXLEN=1`).
   - `max_seq_length = fit_len(longest scored row)`, rounded up to 4096. Rows are now picked before the model loads.
   - The `too_long` cut-off is still 65536.
   - `update.json` gains `max_seq_length`.

**Tests (CPU only, on #3; no sandbox, vLLM or trainer started).**
- `test/test_rl_next.py`, run with the WeightSmith env against the real `core/gpu.py` in a temp directory: 61 checks pass,
  covering reservations, room_ahead, plant reuse and hashing, OOM, formats, `fit_len`, plant cleanup and the `ws_remote`
  command.
- `train_rl.py test`: all pass.
- `py_compile`: all files pass.
- Tiny-model CPU replay of pilot step-6 group B2|qwen25-05b, old vs new code, 2 steps:
  - identical `update.json` apart from the new `max_seq_length` (28672 for a 27598-token row) and the timing;
  - both runs dropped all 8 rows through the mismatch guard (the tiny model is random), so gradient numerics were **not**
    exercised.
- An earlier rl_next remote pool was tested over the real ssh key against #2 using scratch directories (`~/rl3_test_*`,
  since removed). It was then dropped, because the coordinator's dispatch went live.

**Expected saving** (from the audit's queue simulation; COPY seconds are assumed, not measured). Rollout phase per step:
- today: 28.0 min;
- fix 1 alone: 24.3 min;
- fix 2 alone: 24.3 min;
- fixes 1 and 2: 20.5 min. This shrinks with the share of rollouts on #2, which cannot reuse plants.
- Fix 3 saves about 1.3 to 1.6 min per step.
- Fix 4: unknown, up to about 1 min, if the shorter length avoids Unsloth's layer offload.

**Still to test on a GPU:**
- one real step with `RL_PHASED=1`, then `rollout.py peaks` on its records;
- a 15b/17b solve under its smaller reservation;
- trainer peak with `fit_len` vs 65536;
- whether the 62 GB trainer hold-back is enough.

**Switch-over:** see the rl_next report.
- Stop the watcher `~/rl_autoresume32r.sh`. Its pgrep also matches an rl_next run, and it relaunches from `~/rl`.
- Stop at a step boundary.
- Relaunch from `~/rl_next` with the same RL_OUT and env, plus `RL_REMOTE`.
- `sync_remote` then puts rl_next's `*.py` in #2:`~/rl3`.
- To roll back: relaunch from `~/rl`. Its own `sync_remote` restores `~/rl3` at the next step.

### Xid 43 crashes on #3: audit (25 Dec)
Read-only audit, about 10:45-11:05 a.m. IST. Nothing on #1, #2 or #3 was changed, restarted or killed, and #3's GPU was
not used. Sources: `dmesg`, `nvidia-smi -q` on all three H100s, `~/rl/out/pilot.log`, `autoresume.log`,
`eval_chain.log`, `pilot_sampler.jsonl` (`~/sampler.py`: GPU memory and live rollout processes every 10 s), and
`adapters/step-*/update.json` and `rows.json`. Copies are in the session scratchpad.

**Verdict: most likely software, on the RL-only trainer path. Not proven, about 65/25 software vs. #3's GPU (inference).**
The RL trainer has only ever run on #3, so the code path and the card are confounded. One test (below) separates them.

**1. Which process each Xid 43 hit** (#3 dmesg; the times are UTC because #3's clock is UTC). The first `W... _pytree.py`
line of each update in pilot.log prints the update's pid, which is how the pids were matched.

| UTC | IST | pid | what |
|---|---|---|---|
| 24 Dec 15:40:49 | 9:10 p.m. | 247120 | rollout sandbox: step 7, A5/qwen25-05b #4 `sandbox_died_in_solve` at 15:40 |
| 17:28:55 | 10:58 p.m. | 296371 | rollout sandbox: step 10, A5/smol-360m #0 `sandbox_died_in_solve` at 17:28 |
| **17:58:02** | **11:28 p.m.** | **307876** | **trainer: `update --step 10`** (started 17:52:36) |
| 18:18:22 | 11:48 p.m. | 318193 | rollout sandbox: step 11, A5/qwen3-06b #6 `sandbox_died_in_solve` at 18:18 |
| 18:48:51 | 25 Dec 12:18 a.m. | 335543 | rollout sandbox: step 12, A5/qwen25-15b #3 `sandbox_died_in_solve` at 18:48 |
| 20:55:02 | 2:25 a.m. | 387271 | rollout sandbox: step 15, A5/qwen25-15b #4 `sandbox_died_in_solve` at 20:55. **Not a trainer crash** (correction: the speed audit and the timeline counted it as one) |
| **21:22:24** | **2:52 a.m.** | **395824** | **trainer: `update --step 15`** (started 21:18:13; SIGABRT) |
| 22:28:01, 22:32:29 | 3:58, 4:02 a.m. | 422683, 417614 | during the ckpt-rl-0016 eval (22:11-00:41 UTC; the RL loop had exited at 22:09). The eval log has 3 `sandbox_died` records, so these are probably eval sandboxes (inferred: those pids were not logged) |
| **25 Dec 05:00:40** | **10:30 a.m.** | **560900** | **trainer: `update --step 18`** (started 04:56:34) |

So there were 3 trainer crashes (steps 10, 15, 18), not 4-5. The other 7 Xid 43s are processes whose fault was
deliberate: `sandbox_died_in_solve` means the policy's code crashed its sandbox, and all 5 of those during rollouts
were A5, "corrupt numbers" (NaN/inf/flipped exponent bits). #1 has 18 Xid 43s in its dmesg and #2 has 21, all Xid 43,
from generation and eval sandboxes; neither ever ran the RL trainer. **An Xid 43 with no other Xid is the same signature
that ordinary software faults produce on all three machines.** vLLM on #3 survived all 7 sandbox faults, so one
process's Xid 43 does not take down other contexts.

**2. Hardware checks.**
- Xid codes on #1, #2 and #3 since boot: only 43. No 13, 31, 48, 61-64, 74, 79, 92, 94, 95. No PCIe AER errors (only the
  "AER: enabled" boot lines). PCIe on #3 runs at Gen5 x16 with 0 replays.
- #3 ECC, volatile (this boot, from 24 Dec 07:56 UTC, which covers every crash): **0** correctable and 0 uncorrectable,
  SRAM and DRAM.
- #3 ECC, aggregate (lifetime): **DRAM correctable 15,758**, SRAM correctable 1, uncorrectable 0. Remapped rows: 1
  correctable, 0 uncorrectable, none pending, no remap failure, 1280/1280 banks at max availability.
  #1 and #2: all 0. So #3's card has a history of corrected DRAM errors from before this boot (possibly an earlier
  tenant), but none while the crashes happened. Uncorrectable memory errors would show as Xid 48/63/64/94/95, and there
  are none.
- Thermal and clocks on #3 (05:21 UTC, under load): GPU 69 °C, HBM 83 °C, 320 W average of a 350 W cap. Counters: HW
  thermal slowdown 0 µs, SW thermal 0 µs, HW power brake 0 µs; only the SW power cap is active.
- Driver 580.105.08 and CUDA 13.0 on all three. VBIOS 96.00.74.00.1C on #2 and #3 (PCIe); #1 is an H100 SXM (96.00.D9.00.01).
- One driver line on #3 at 24 Dec 08:26 UTC: `refcntRequestReference_IMPL: Failed to enter state 1`. That was 9.5 h before
  the first crash; no link found.

**3. When in the update each crash happened.**

| step | start → crash (UTC) | s into update | retry's full update | GPU memory at crash | rollout procs / reservations | where |
|---|---|---|---|---|---|---|
| 10 | 17:52:36 → 17:58:02 | 326 | 365 s, OK | 55.0 GB | 0 / 0 | backward: Unsloth checkpoint recompute → `qwen4_topk_attention_forward` → indexer → `unsloth_zoo/temporary_patches/qwen4_exp.py:1059 _qsa_topk_select_rows` |
| 15 | 21:18:13 → 21:22:24 | 251 | 506 s, OK | 48.1 GB | 0 / 0 | C++ abort (`terminate called ... c10::AcceleratorError`) in `resize_` of a CPU (pinned) storage. No Python stack |
| 18 | 04:56:34 → 05:00:40 | 246 | 462 s, OK | 47.0 GB | 0 / 0 | identical to step 10: same frames, same line 1059 |

- **Not load, not save.** All three crashed after the adapter loaded and before any save. The sampler's memory curve
  (load to ~44 GB, then a flat ~1.5-2.5 min, then a slow climb) puts every crash after the climb began. Reading the flat
  part as the no-grad reference pass and the climb as the policy forward/backward loop, all three crashed in the policy
  loop, not in the reference pass. That reading is inferred. Step 15's abort lost the buffered stdout, so its log cannot
  confirm the phase.
- **No concurrency.** At all three crashes the sampler shows 0 `rollout.py one|prepare` processes and 0 GPU
  reservations. GPU memory was 1.5 GB (vLLM asleep) just before each update started, and 47-55 GB of 80 at the crash.
  So no OOM and no sandbox on the GPU.
- **Not deterministic.** Each crashed step reran on the same rows with the same code and finished. So it is not a fixed
  out-of-range index triggered by a particular row or a length limit. The reported line is where the asynchronous error
  surfaced, not necessarily the faulting kernel. In checkpointed backward, the kernels just before the recompute of a
  full-attention layer are the backward kernels of the next layer, which is a linear-attention layer (FLA Triton) with an
  FP8 MoE. That is a suspect, not a finding.
- **Lengths.** The chunked QSA indexer path (`_qsa_topk_rows`) runs for every sequence over 8,192 tokens (index heads 4,
  compress ratio 4, 256 MiB score budget), so every RL row goes through it. Which row crashed is not logged. Steps 10/15/18
  had mean sequence lengths of 31.3k, 26.0k and 28.2k tokens, inside the 24-31k range of steps that did not crash.
- **Every RL update with a gradient used the layer offload.** The only update without it was step 1's 12:16 UTC run at
  MAX_LEN 32768, which had 0 sequences. From 13:12 UTC (MAX_LEN 65536), every update logs "the input embedding and 5 of 40
  decoder layers stay in host RAM" (`unsloth_zoo/block_swap.py`: pinned host slots, prefetch direction follows grad mode).

**4. Silent mis-scoring, the same family of symptom.** Step 7 (earlier section): the reference pass was wrong on 2 rows,
checked independently against vLLM's base model. Step 13: one row's KL 293.7 against a bound of 12.6. A single token
off by ~14 nats is enough to produce that while the row's mean gap stays 0.057 (p99 0.93), so the step-13 data alone
cannot say which pass was wrong. Step 18: the new guard masked 11 tokens in 8 rows, largest |trainer − vLLM| gap 25.95
nats, in the policy pass. So the trainer mis-scores isolated tokens in both passes on #3, without crashing. Inference:
this fits a nondeterministic kernel or stream-ordering bug (for example, an offload slot reused before its reader
finished) better than random hardware bit flips, which ECC would have counted (volatile 0).

**5. #1 and #2 comparison.** The RL trainer never ran on #1 or #2. SFT v3 on #1 (`~/sft3/v3/train.log`, 25 Dec 04:22 UTC,
104 optimizer steps, 416 rows) used the same Unsloth 2026.12.14 / unsloth_zoo 2026.12.11 / torch 2.14.1 / Triton 3.8.0 /
FLA 0.6.2 / transformers 5.27.0. `qwen4_exp.py` is md5-identical on #1 and #3 (179d05e1). It also uses gradient
checkpointing with double-buffered activation offload and the chunked QSA path (rows up to 32,768). It did not crash.
What SFT on #1 did **not** have:
- the layer offload: MAX_LEN 32768 logs "offload_layers='auto': not needed";
- rows of 33-60k tokens;
- the RL-only code: reference pass with `disable_adapter`, the custom `logps` (decoder, then checkpointed 1024-position
  lm_head chunks), and a fresh process per step beside a sleeping vLLM;
- #3's card. #1 is an SXM part.

The exposure is about the same: ~400 RL rows (17 updates) on #3 gave 3 crashes, and 416 SFT rows on #1 gave 0. That points
at the RL path (offload in particular) or at #3, and cannot separate the two.

**6. Web research** (no private details in the queries). No public report matches this stack exactly:
- NVIDIA's Xid catalog and cloud runbooks (Modal, BytePlus, Huawei) describe Xid 43 as the driver tearing down a faulting
  or aborted application, usually a software fault, not hardware.
- flash-linear-attention release notes include a Hopper-specific backward fix ("Restrict delta_rule prepare_wy_repr_bwd
  to num_warps=2 on Hopper", v0.5.2, already in 0.6.2) and illegal-memory-access fixes for SM100 and for launches over
  65,535 blocks. Nothing names Triton 3.8 on H100. The "Triton 3.9 recommended" line is FLA's generic warning.
- No Unsloth issue was found for "unspecified launch failure" with `offload_layers` or block swap. vLLM's own offloader
  documents the general hazard: a prefetch copy overwrites a GPU buffer that compute is still reading.
- vLLM sleep mode: nothing links level-1 sleep in another process to launch failures. The known co-location problem is OOM.

**7. Fixes, ranked by confidence**
1. **Fix 4: fit `max_seq_length` to the batch** (rl_next, `RL_FIT_MAXLEN=1`). Already scheduled: `switch_next.sh`
   relaunches at step 20, which is a restart the user already approved. It removes the strongest RL-only difference from
   SFT, the layer offload, on steps whose longest row is short. Caveats:
   - steps with a 41-60k row still offload (whether 36,864/40,960 offloads is untested);
   - rl_next's prepare-ahead puts `rollout.py prepare` processes on the GPU during the update. That is a memory risk, not
     a crash-spread risk (vLLM survived 7 sandbox Xids), but note it when reading any later crash.

   Log per step whether Unsloth offloaded, and compare crash rates with and without offload.
2. **Retry the update subprocess once inside `train_update`** before giving up. All 3 retries succeeded, and the watcher
   path costs ~8-11 min per crash. This needs a code change and a run restart, so it waits for the user's approval; it
   could ride along with the step-20 switch.
3. **A discriminating reproduction, off #3.** Replay step 10 and 18's saved rows (`update --step N` against a copy of
   RL_OUT) on #1 after its SFT eval, or on #2 when it is not serving rollouts. Run each 3-5 times with offload on, then
   with offload off. Add `CUDA_LAUNCH_BLOCKING=1` to name the faulting kernel. Use `compute-sanitizer` only on a shortened
   or tiny reproduction (inferred: far too slow at 35B x 30k tokens). Add a determinism check: run `logps` twice on step
   13's row and diff the per-token values. Crashes on #1/#2 = software; none off #3 with the same config = suspect #3.
   This needs the user's approval for machine time.
4. **Move training to another GPU** if crashes continue on #3 after fix 4. It is a restart and a topology change (#2 is the
   rollout host now), so it needs the user's approval. If #3 is then implicated, open a Lambda ticket with
   `nvidia-bug-report.sh` and mention the 15,758 lifetime corrected DRAM errors.
5. **Drop the reference pass, or take reference logprobs from vLLM's base model** (`qwen4-rl-base` prompt_logprobs).
   This removes the reference-pass mis-scoring and speeds up the update. By the memory curve, the crashes were in the
   policy loop, so it probably will not stop them. It changes the algorithm, so it is the user's call.
6. **Upgrade Triton to 3.9:** low confidence. No matching Hopper bug was found, and torch 2.14.1 pins its Triton, so it
   risks breaking Unsloth's compiled cache. Try it only in a separate venv on a reproduction, never on the live run.

## Plain RL pilot: fault eval of steps 24 and 32 (25 Dec)

#3, `~/eval_chain32.sh`: steps 24 and 32 served as LoRAs (serve_qwen4.sh, GPU_UTIL 0.56) from 6:20 p.m. IST, `ws_eval.py all`
plus a retry pass each, finished 10:08 p.m. IST (16:38 UTC). Paired table over 99 common faults (`~/rl/out/eval32_compare.txt`):

| | base | SFT v3 pilot (v3p-0101) | RL step 8 | RL step 16 | RL step 24 | RL step 32 |
|---|---|---|---|---|---|---|
| A+B kept (of 84) | 14 | 11 | 14 | 16 | 15 | 15 |
| stuck | 0.152 | 0.232 | 0.111 | 0.091 | 0.111 | 0.091 |

- The repair gain levelled off after step 16 (+2 over base at step 16, +1 at 24 and 32). Differences of 1-2 faults out of 84
  are within noise.
- RL lowered looping clearly: stuck 0.152 → 0.091-0.111 at every RL checkpoint.
- Paired, step 32 vs step 8 (all classes, E1 included): 12 faults kept by both, 8 only by step 32, 7 only by step 8. The
  steps trade faults rather than add them.

## RL from SFT v3 (25-26 Dec)

- #1, start adapter `~/sft3/v3/out/adapters/ckpt-0248`, code `~/rl_sft`, 1gpu mode, 32 steps x 6 faults x 8 rollouts,
  rollouts split between #1 and #2's sandboxes (workers local 4 / remote 24). Started 2:56 p.m. IST 25 Dec.
- Step 14 at ~9:02 p.m. IST; step 25 at 1:37 a.m. IST 26 Dec. ~23 min per step; ETA ~4:30 a.m. IST.

  | Step | kept | stuck | step time |
  |---|---|---|---|
  | 11 | .31 | .27 | 1162 s |
  | 12 | .69 | .21 | 1324 s |
  | 13 | .19 | .25 | 1203 s |
  | 14 | .52 | .19 | 1910 s |

  KL ~0.009. 65 local-retry fallbacks by step 14 (episodes rerun on #1 after #2's sshd reset connections, "kex_exchange_identification:
  Connection reset", too many opened at once; the shared-connection fix was proposed, not applied).
- Next (queued 26 Dec 1:38 a.m.): fault eval of steps 8/16/24/32 (`ckpt-v3rl-00NN`) and WeightBench on the final step.
  See [timeline.md](timeline.md), 26 Dec 1:38 a.m., and [evaluation.md](evaluation.md).
