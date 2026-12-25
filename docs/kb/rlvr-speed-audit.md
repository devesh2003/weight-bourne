# RLVR speed audit (25 Dec 2026)

A read-only audit of where the time goes in a GRPO step on H100 #3, and how to make steps faster. Nothing was changed on
any machine. The server code (`train_rl.py`, `rollout.py`, `serve_rl.sh`) is byte-identical to `rl/` in this repo.

**Data used.** All data comes from the pilot run, steps 1-16 (24 Dec ~12:00-22:10 UTC = 5:30 p.m. 24 Dec to 3:40 a.m.
25 Dec IST). The 32-step continuation started at 04:01 UTC (9:31 a.m. IST) and had no finished step 17 when this was
written. The sources were:
- `metrics.jsonl` and `pilot.log`;
- the metadata of 514 rollout files (mtimes, `seconds`, `llm_seconds`, `turns`, tokens);
- `plan.json` / `weights.json` / `adapters/step-N/*` mtimes;
- `pilot_sampler.jsonl`, the 10-s sampler of reservations, GPU memory and vLLM metrics (5,859 rows);
- 2,192 active `serve_rl.log` engine-stat lines;
- `core/gpu.py` and `core/sandbox.py`;
- live `nvidia-smi` and `/proc` reads.

"Clean steps" means steps 3-9, 11-14 and 16. Step 1 had no batch, step 2 crashed, and steps 10 and 15 were resumed after
Xid 43 crashes.

Every figure below was measured, unless it is marked **inferred** (read from a memory timeline or reconstructed) or
**sim** (from the queue simulation described in section 3).

## 1. Where a step goes (clean steps, n = 12)

| Phase | Mean | Median | Range | Share |
|---|---|---|---|---|
| Fault preparation (`plan_step`: 8 x `rollout.py prepare`) | 1.56 min | 1.34 | 0.97-2.65 | 4.4% |
| **Rollouts (32 episodes)** | **25.8 min** | 21.1 | 17.2-44.1 | **73.0%** |
| Update subprocess (`update_seconds`) | 7.47 min | 7.23 | 5.72-9.40 | 21.1% |
| Sleep + process spawn + Unsloth import + wake | 0.47 min | 0.48 | 0.39-0.58 | 1.3% |
| Hot-load + step metrics | 0.26 min | 0.25 | 0.21-0.33 | 0.7% |
| **Step** | **35.4 min** | 31.3 | 25.9-54.6 | |

- vLLM sleep and wake are negligible. Over 22 events each, the median time to sleep was 0.76 s (max 14.6 s, the first
  one) and the median time to wake was 0.87 s.
- Two Xid 43 crashes in update subprocesses (steps 10 and 15) each cost about 11 min of dead time. That comes to about
  1.4 min per step over 16 steps. Steps 1-16 took 9.6 h of wall time in all.

### 1a. The rollout phase is limited by GPU-memory reservations, not by the LLM or by stragglers

Per episode (steps 2-16, 480 episodes):
- `total_seconds` (from the start of the reservation to the end): median 144 s, p90 205 s, max 727 s, mean 152 s.
- Time spent **waiting before it starts** (reconstructed from the 12-worker FIFO order and file mtimes): median
  **304 s**, mean **353 s**, p90 716 s. Process startup accounts for only ~3 s of that (the fastest starters). The rest
  is the wait in `core.gpu.reserve`.
- So an episode spends about 70% of its wall time (mean wall 505 s) queued for GPU memory.

Sampler during the rollout windows of clean steps:

| Metric | Mean |
|---|---|
| Episodes holding a reservation | **3.05** (histogram: 2 holders in 52% of samples, 5 in 15%, 7 in 0.7%) |
| Episodes waiting in `reserve` | **6.84** |
| Reserved GB | 25.0 (max 32.5) |
| GPU memory actually used | 58.7 GB of 79.6, so about **21 GB physically free** while ~7 episodes wait |
| vLLM requests running | **1.41**; zero requests running 28% of the time |
| vLLM KV-cache usage | 6.9% (max 36.5%) of 429,624 tokens |
| vLLM requests waiting | 0 throughout |

A live snapshot taken during step 17 shows the gap between reserved and used memory per episode. 4 holders had reserved
32.5 GB, but their processes (each rollout process plus its bwrap sandbox) used about 19.7 GB. The admission rule
`room()` = total - non-ds use - Σ max(reserved, used) - 2 GB came to about 0.7 GB, while nvidia-smi showed
15.5 GB free. Sandboxes in the solve phase used:
- 2.0 GB for smol-360m (reserved 4.55 GB);
- 6.5 GB for qwen25-15b (reserved 11.7 GB).

**The rollout phase is a bin-packing of reserved GB-seconds into ~33 GB.**
- Each episode reserves `RL_RESERVE` 1.3 x `core.models.PEAK` and holds it for its whole life: 5.2 / 6.5 / 4.55 / 11.7 /
  12.35 GB for qwen25-05b / qwen3-06b / smol-360m / qwen25-15b / smol-17b.
- Room for sandboxes = 79.65 - 44.4 (vLLM) - 2 = 33.2 GB.
- Per clean step, the rollout time is 1.30-1.40 x (reserved GB-hours / 33.2 GB):

| Plan | Reserved GB-hours | Lower bound at 33.2 GB | Actual |
|---|---|---|---|
| Step 9 (2 x qwen25-15b + smol-17b) | 17.4 | 31.5 min | 44.1 min |
| Step 13 (3 x qwen25-15b) | 15.4 | 27.9 min | 39.8 min |
| Step 6 (small models only) | 8.0 | 14.5 min | 17.2 min |

That is why steps take 17-44 min: the spread comes from the fault mix the sampler draws.

**Stragglers are a queueing effect, not long episodes.**
- In all 15 steps, the last rollout to finish was an ordinary episode (82-250 s) that was queued last: sample 5, 6 or 7
  of the last group in plan order.
- Only 7 of 480 episodes ran longer than 400 s, and 4 of those were `cell_timeout`s (WeightSmith's 600 s per-cell
  limit).
- The last 4 rollouts (28th to 32nd finish) take 3.2 min on average (0.9-7.6). The last 8 take 6.5 min (2.9-14.2).

**Per-episode time split** (means over 480 episodes; the reservation is held through all of it):

| Part | Mean | Share |
|---|---|---|
| plant | 12.8 s | 8.4% |
| case | 4.6 s | 3.0% |
| score_faulty (cached from `prepare`) | 0.2 s | 0.1% |
| **solve** | 100.1 s | 65.8% |
| - LLM time inside solve (23.9 calls x 3.14 s) | 75.1 s | 49.4% |
| - tool execution + harness (27.0 calls x 0.93 s) | 25.0 s | 16.4% |
| score_edited | 26.6 s | 17.5% |

**LLM throughput.**
- Engine log, pilot window: aggregate generation 160 tok/s mean (p90 295, max 510), prompt 953 tok/s, prefix-cache hit
  rate 86.9%.
- Per request: 96.6 tok/s (7,253 generated tokens per episode, 303 per call).
- Aggregate generation by number of running requests:

| Requests running | 1 | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|---|
| Generation tok/s | 126 | 196 | 253 | 302 | 374 | 446 |

  Fit: 126 x n^0.64. Throughput was still rising at 7 requests (a separate measurement in the KB recorded 2,700 tok/s at
  32 requests, without LoRA). The LLM is starved of requests, not saturated.

**Episode length.**
- 344 of 480 episodes ended with a forced report.
- 296 of those stopped at `CTX_LIMIT` (28k prompt tokens) and 57 at the 40-turn cap.
- Mean context 26.6k tokens. Tool output 670-805 tokens per call, up to 23.6k.
- So episode length, and with it both the LLM time and the update tokens, is set mostly by the context limit.

### 1b. The update

- **Update time vs batch** (steps 2-16): update ≈ **255 s + 7.8 s per sequence** + 0.02 s per 1k context tokens
  (residual ±46 s). The fixed part covers imports, weight load, compile, encoding and save; it is about 4.2 of the
  ~7.5 min. Including the fixed part, the cost is 0.46-0.85 s per 1k batch context tokens. The trained tokens per step
  were 92k-260k.
- **Phases inferred from the 10-s GPU-memory trace:**

| Phase | Step 16 (32 rows, 510 s) | Step 13 (16 rows, 344 s) |
|---|---|---|
| Spawn + imports | ~10-45 s | ~30 s |
| Weight load (GPU 2→42 GB) | ~35 s | ~60 s |
| Flat stretch: encode + reference pass (no grad) | ~140 s (~4.4 s/row) | ~80 s (~5 s/row) |
| Policy forward+backward with checkpointing, probes, save | ~290 s (~9.2 s/row) | ~185 s (~11.5 s/row) |

  The reference pass is about 30% of the per-row compute.
- **Offload.** `MAX_LEN` 65536 makes Unsloth `offload_layers="auto"` keep the embedding and 5 of 40 decoder layers in
  host RAM on every row (the log line repeats every step), although the mean row is 24-31k tokens. At 32k nothing is
  offloaded (KB long-context table).
- **Memory.** The trainer peaked at 51.5 GB (step 16) with vLLM asleep at 1.5 GB, so ~26 GB of the card sits idle
  during the update.
- **Reference-pass glitch.** Step 13 logged KL 18.48 and grad_norm 73.7 (clipped to 1.0). This is the same no-grad
  reference-pass glitch seen at steps 7-8 (rlvr.md), now on a whole step. It is a correctness issue, and it also bears on
  recommendation R3.

### 1c. GPU memory split (80 GB H100 PCIe)

| Owner | Rollout phase | Update phase |
|---|---|---|
| vLLM (`GPU_UTIL` 0.56) | 44.3 GiB: weights 35.5, KV 429,624 tokens (~6-7 GB, nvfp4), graphs 0.49 | 1.5 GB asleep |
| Sandboxes + rollout processes | reserved 25.0 GB mean; **used ~14.3 GB mean** (58.7 - 44.4) | 0 |
| Trainer | 0 | up to 51.5 GB |
| Free | ~21 GB mean (yet ~7 episodes wait) | ~26 GB |

## 2. Code-path bottlenecks

| # | Where | What |
|---|---|---|
| B1 | `rollout.episode` → `core.gpu.reserve(RESERVE * PEAK)` | One reservation of 1.3 x PEAK held for the whole episode, including the 66% of time in solve, when the sandbox uses about half of it, and the 49% spent waiting on the LLM |
| B2 | `core.gpu.room()` | Counts max(reserved, used) per holder plus a 2 GB margin. Used memory is ignored when it is below the reservation |
| B3 | `core.gpu._older()` | Strict FIFO: a small job never jumps a big waiting job. The simulation shows this matters little here (see 3), because memory itself is the binding constraint |
| B4 | `rollout.attempt` | Every `one` episode re-plants the fault and rebuilds the case: 17.4 s of full reservation, 8 times per group. `prepare` already did this in `plan_step` and then deleted the folder (`shutil.rmtree` in `finally`) |
| B5 | `train_rl.update` → `ref_logps` | A full no-grad forward per batch row with the adapter swapped out. ~30% of per-row compute (inferred), and the source of the KL glitches |
| B6 | `train_rl.train_update` / `load_policy` | A fresh process per step: imports, an FP8 load of 35B weights, Unsloth patching/compile and get_peft_model every step. Part of the 255 s fixed cost |
| B7 | `load_policy(max_seq_length=MAX_LEN)` | Layer offload decided by the 65,536 maximum, not by the batch's longest row |
| B8 | `train_rl.run` | Strictly serial: plan → rollouts → sleep → update → wake. Prep (1.6 min) waits for the update, and in `1gpu` mode the update cannot overlap anything |
| B9 | `rollout.CTX_LIMIT` / harness tool output | Episodes mostly run until 28k tokens, which drives the LLM time and the update tokens. Changing it changes the task (train/eval mismatch) |

Checked and not a bottleneck:
- vLLM queueing (0 waiting requests) and KV size;
- prefix caching (87% hit rate);
- sleep/wake (about 1 s);
- per-episode stragglers and the cell timeout;
- signal_before() rescanning the rollouts: prep time does not grow with the step number (272 MB of rollouts).

## 3. Queue simulation (how the savings were estimated)

A 1-s time-step model of the rollout phase:
- 12 workers in plan order, the FIFO admission of `core.gpu`, and 33.2 GB of room;
- each episode holds its reservation for its measured `total_seconds` + 3 s;
- the LLM share of each episode slows with concurrency, following the measured 126 x n^0.64 curve.

It reproduces the actual rollout phase: sim mean 26.3 min vs 26.7 min actual over 13 steps, each step within ~2 min.
The numbers below are means over the 13 steps. The baseline is about 26-28 min; it differs slightly between the two
variants of the model, so compare within a row.

| Scenario (1 GPU unless stated) | Rollout phase | Mean holders |
|---|---|---|
| Today: 1.3 x PEAK, whole episode, FIFO | 26.4 (28.1 in the phase model) | 3.4 |
| Interleave the plan order (big models first) | 26.6 | 3.4 |
| Backfill (any waiting job that fits may start) | 25.8 | 3.6 |
| 1.0 x PEAK (core's production setting; OOMs seen on 24 Dec) | 20.2 | 4.7 |
| 0.8 x PEAK | 16.7 | 5.9 |
| **Per-phase reservations**: 1.3 x PEAK for plant/case and scoring, 1.3 x (fp32 GB + 0.5) for solve | **21.6** (vs 28.1) | 4.8 |
| Per-phase, solve margin 1.6 x | 24.2 (vs 28.1) | 4.2 |
| Fault planted once per group (whole-episode reservation) | 24.5 (vs 28.1) | |
| **Per-phase + fault planted once per group** | **18.7** (vs 28.1) | |
| No memory limit, 12 workers (LLM-bound) | 10.9 | 9.7 |
| 2 GPUs: sandboxes get a whole H100 (77.6 GB), 1.3 x PEAK, 12 workers | 13.2 | 7.8 |
| 2 GPUs, 16-32 workers, with backfill | 13.0-13.8 | 7.6-8.0 |

## 4. Recommendations, ranked by saving per unit of effort and risk

Savings are per step, against the 35.4 min clean-step mean.

**R0. Measure peak memory per phase first.** Effort: low. Risk: none. This is a prerequisite for R1.
- Log in `rollout.attempt` the max of `torch.cuda.max_memory_reserved()` in the parent for each phase (plant/case,
  score_edited).
- Have a thread poll `nvidia-smi --query-compute-apps` for the sandbox pid during solve.
- Store the values in `rec["peak_gb"]`.
- This replaces the 1.3 x fudge with per-class, per-model numbers. It changes no behaviour.

**R1. Reserve per phase in `rollout.attempt` instead of once in `rollout.episode`.** Estimated **−6.5 min per step
(sim, −23% of rollouts)**. Effort: medium. Risk: medium.
- What to change:
  - plant/case: 1.3 x PEAK, then release;
  - solve: a reservation sized from R0, roughly 1.3 x (fp32 weights + 0.5 GB);
  - before scoring: 1.3 x PEAK again.
- The sandbox is already closed before scoring (`S.box.close()`), so releasing and re-acquiring cannot deadlock.
- `core.gpu.reserve` keys the reservation file by pid and orders waiters by the time the wait file was written. It
  needs a backward-compatible optional `t=` argument, so that a re-request keeps its original place in the queue instead
  of going to the back. `core` is shared WeightSmith code: keep the default unchanged and turn the new behaviour on only
  from `rollout.py`.
- Risks:
  - Policy code during solve can spike memory (deep copies, batched generation). An OOM is then a `SandboxOOM`, the whole
    attempt is retried, and after 3 tries the episode is `oom` and excluded.
  - Excluded episodes shrink groups and can bias them if OOMs correlate with behaviour.
  - Mitigation: a larger solve margin, or a hard cap per sandbox. A cap such as `set_per_process_memory_fraction` in
    `worker.py` changes the environment, so it is the user's call.
- No other effect on GRPO: the episodes are the same.

**R2. Plant each fault once per group and reuse it.** Estimated **−3.6 min per step alone (sim); −9.4 min together with
R1 (rollouts 28.1 → 18.7, −33%)**. Effort: low to medium. Risk: low.
- In `plan_step`, have `prepare` keep its faulty-model folder and its case: `report`, `vars`, `budget`, `private`,
  `spec`, the faulty scores.
- Keep them keyed by (cls, key, seed) under `~/weightsmith_qwen/ds/tmp` or `/dev/shm`. RAM is 221 GB, and a step needs
  at most 4 x 7 GB.
- In `rollout.attempt`, `one` copies the folder instead of calling `C.plant` / `C.case`. Delete the cache after the
  step's rollouts.
- Planting is seeded (`torch.manual_seed(ss)`, `rng("spec")`). Check `scoring.dir_hash(md)` against the cached hash to
  make sure nothing drifts.
- Effect on GRPO: none, if the hash matches.

**R3. Stop computing the reference pass in the trainer.** Estimated **−1.3 to −2.3 min per step** (inferred: ~4.4-5 s
per row, ~80-140 s per update). Effort: low (A) or medium (B). Risk: low.
- **(A)** `RL_KL_BETA=0`, as in DAPO. The measured KL has sat at its ~0.010-0.016 floor (beta·KL ≈ 2-3e-4) except for
  the glitch steps, so it barely regularises today. It is an objective change: the user decides.
- **(B)** Keep KL but take the reference logprobs from vLLM's base model (`qwen4-rl-base`, prompt_logprobs at T 0.7).
  The KB already used this path to check steps 7-8. Request them as each episode finishes, during the rollout tail when
  vLLM is mostly idle, and store them in the row.
  - Caveat: the ~0.05-nat vLLM-vs-trainer gap then enters the k3 estimate as a bias.
- Both options also remove the reference-pass glitch: step 13 logged KL 18.5 and grad_norm 73.7.

**R4. Prepare step N+1's faults during step N's update.** Estimated **−1.3 to −1.6 min per step**. Effort: low. Risk:
low to medium.
- In `run()`, start `plan_step(step + 1, ...)` in a thread right after `summarize(step)`. Step N's rollouts are already
  on disk, so `stats_before` / `signal_before` are complete.
- The trainer leaves ~26 GB free, and `core.gpu` tracks the trainer at its observed peak.
- Risk: memory contention while the trainer's memory grows. Safer variant: allow `prepare` only while the trainer is
  below a threshold, or run `prepare` during the last ~4 rollouts of step N, using one-step-stale weights.

**R5. Size `max_seq_length` to the batch in `load_policy`.** Estimated: unknown, up to ~1 min per step. Needs a
measurement. Effort: low. Risk: low.
- Pass `max(len(input_ids))` of the step's batch, rounded up, instead of 65,536. Steps whose longest row is under ~40k
  then skip the layer offload.
- Measure the per-row time on one step's rows offline (vLLM asleep, or on another GPU).
- Unverified idea: the Xid 43 crashes all happened during double-buffered offload updates or other GPU processes, so
  fewer offloaded layers might also reduce them. There is no evidence either way.

**R6. Keep the trainer resident between steps.** Estimated **−1 to −2 min per step** (inferred: imports + 35-60 s
weight load + compile, inside the 255 s fixed cost). Effort: medium to high. Risk: medium.
- A long-lived update worker that moves its weights to CPU between updates, as vLLM's sleep does: 35.6 GB in about
  1 s. It receives "update step N" over a pipe.
- It loses the guarantee that a fresh process frees the GPU completely, which mattered for the OOM-deadlock lessons.
  An Xid crash kills it, so the autoresume must restart it.

**R7. Faster decoding via MTP (`SPEC=1`).** Estimated: up to −15-25% of rollouts (estimate). Effort: low to try. Risk:
medium.
- The reservation is held while the episode waits on the LLM (49% of episode time), so faster decoding at low
  concurrency shortens reservations directly. The measured acceptance length was 3.3.
- But:
  - MTP with LoRA is untested on this vLLM nightly;
  - KV shrinks to ~1.65 GiB at 0.56 utilisation (pitfalls.md), which may break the 87% prefix reuse;
  - `processed_logprobs` and `return_token_ids` must be re-checked (`logprob_gap`).
- Trial it offline only.

**R8 (optional). Drop the last k queued rollouts.** Up to −3.2 min (k = 4) or −6.5 min (k = 8) per step (measured
tails). Effort: low. Risk: medium.
- Stop when 32 - k are done and kill the rest by queue position, not by duration, so slow and failing episodes are not
  selected against.
- The last group then has 8 - k samples: noisier advantages. With R1 and R2 the tail shrinks anyway.

**Not recommended:**
- Shorter per-cell or per-episode timeouts: 4 of 480 cell timeouts, under 1 min per step to gain, and a different
  environment from the eval.
- Backfill or reordering alone: under 1 min in the simulation.
- Lowering `GPU_UTIL` to give sandboxes memory: KV would drop to ~1/4 just when concurrency should rise.
- Shortening `CTX_LIMIT` or capping tool output: it would cut both phases roughly in proportion, but it changes the task
  against the 40-turn eval. Record it as a lever, not a speed fix.

**Expected result.** On one H100, R0-R4 together come to about −12 to −14 min per step (estimate: rollouts ~18.7 instead
of ~26-28 sim, update −1.5 to −2.3, prep overlapped). That takes a step from ~35 min to **~21-24 min** (1.5-1.7x). R5-R7
could add a few more minutes.

## 5. Frameworks: adopt one, or fix the current loop?

**Targeted fixes are better on one H100.**
- The main bottleneck is a WeightSmith-specific constraint: GPU memory for fp32 target-model sandboxes on the card that
  also serves the policy. No RL framework addresses it.
- The main gains of verl (async agent loop, one-step and fully async trainers), AReaL (decoupled generation, staleness
  control, interruptible rollouts), slime (fully async agentic rollouts), SkyRL-Agent (async dispatcher overlapping CPU
  and GPU work, 1.55x) and ART (client/server, LoRA hot-load into vLLM: the same design as here) come from two things:
  overlapping training with generation, and keeping a large inference batch full. Both need separate inference and
  training GPU pools, or spare inference concurrency, which this setup does not have.
- TRL's colocate mode and Unsloth Standby share one GPU by keeping training and inference in one process. Standby shares
  the vLLM weights with the trainer, which would also remove B6. But that path:
  - moves sampling into the trainer process, losing the separate server's processed logprobs and token-id checks;
  - does not touch the sandbox-memory limit.
- Porting would mean rebuilding the reward/sandbox environment, the FP8 MoE LoRA path through Unsloth, the
  sampled-token splicing and the logprob-gap checks.
- What to borrow instead:
  - **Bounded staleness with truncated importance sampling** (AReaL, verl fully-async, the "rollout-training mismatch"
    TIS line of work), once there is a second GPU.
  - **Over-provisioning with early termination** (APRIL / tail batching): R8 is its simplest form.
  - Dropping KL (DAPO): R3A.

## 6. What more H100s would buy

**A second H100 (the code's `2gpu` mode already exists).**
- vLLM alone on GPU 1 at 0.90: a large KV cache, so it is no longer a constraint. Sandboxes and the trainer go on GPU 0.
- Sandbox room grows from 33 to ~78 GB. Rollouts fall from ~26 to **~13 min** (sim, 12 workers, even without R1/R2).
- With R1/R2 the bound becomes the LLM: ~11 min (sim, "no memory limit").
- The update stays serial (~8 min), because it uses GPU 0 while sandboxes are idle. The step is ~23 min, about **1.5x**.
  Stacked with R1-R4, the step is ~19-21 min (estimate).
- Alternative use: put the trainer on the second GPU (`2machine` / `--overlap`) and overlap the update with the next
  step's rollouts. The step is then about max(rollouts, update) = ~26 min. That is a smaller gain than giving the
  sandboxes the memory.
- `--overlap` makes samples one step stale, and `episode_loss` has no importance ratio. Add per-token truncated IS,
  w = min(exp(lp_trainer - lp_vllm), C), from the stored `sampled_logprobs`, before using it.

**A third H100.**
- vLLM, sandboxes and trainer each get a GPU, and `--overlap` with TIS pipelines the update under the rollouts.
- The step is about max(~11-13 min rollouts, ~8 min update) + ~1 min, so **~13-15 min** (estimate): ~2.4x today's
  35 min, at one step of policy lag.
- A framework's async trainer (verl, AReaL-style staleness 1-2) starts to pay off here, but the existing loop plus TIS
  covers the same ground.

**Keep scoring on one GPU type.** WeightSmith's fp16 hidden-test scores differ by 1-3 counts between GPU types. Score
caches must stay per GPU type, so keep sandboxes on H100s.

## Sources (web research; generic queries only)

- AReaL, asynchronous RL with staleness control and interruptible rollouts: https://arxiv.org/html/2505.24298v4
- SkyRL-Agent, multi-turn agent RL with an async pipeline dispatcher: https://arxiv.org/html/2511.16108v1 ; SkyRL project: https://sky.cs.berkeley.edu/project/skyrl/
- verl agentic RL (agent loop, server-mode rollout): https://verl.readthedocs.io/en/latest/start/agentic_rl.html ; verl 0.7 (one-step off-policy, fully async): https://verl.readthedocs.io/en/latest/blog/v0.7.html ; async walkthrough: https://rocm.blogs.amd.com/artificial-intelligence/verl/README.html
- slime (fully async agentic rollouts): https://github.com/THUDM/slime ; https://www.lmsys.org/blog/2025-07-09-slime
- TRL co-located vLLM: https://huggingface.co/blog/vllm-colocate ; vLLM + TRL docs: https://docs.vllm.ai/en/latest/training/trl/ ; Axolotl vLLM serving for GRPO: https://docs.axolotl.ai/docs/vllm_serving.html
- Unsloth memory-efficient RL (Standby, shared vLLM weights): https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl ; FP8 RL: https://docs.unsloth.ai/new/fp8-reinforcement-learning
- OpenPipe ART: https://github.com/OpenPipe/ART
- rLLM: https://rllm-project.readthedocs.io/
- DAPO (no KL term, dynamic sampling): https://arxiv.org/pdf/2503.14476v2 ; NeMo RL DAPO guide: https://docs.nvidia.com/nemo/rl/guides/dapo
- Rollout-training mismatch and truncated importance sampling: https://neurips.cc/virtual/2025/124259 ; https://arxiv.org/html/2605.14220
- Long-tail rollouts (APRIL over-provisioning, tail batching, Heddle, TAILROLL): https://arxiv.org/pdf/2509.18521v3 ; https://arxiv.org/html/2603.28101v1 ; https://arxiv.org/pdf/2611.22206
