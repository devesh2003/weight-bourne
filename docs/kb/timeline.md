# Timeline

All times UTC, December 2026. Each entry: what we did, the issue (if any), the next step, the result.

## 23 Dec

**Before ~05:00. Move dataset production to one H100.**
- Did: backed up both RTX 6000 machines (full home folders) to H100 #1, then terminated them on the user's instruction.
- Issue: fp16 hidden-test scores differ by 1-3 counts between RTX 6000 and H100. RTX-made records replay identically,
  but WeightSmith's `core.verify` refuses them on the H100 because it needs an exact score match.
- Next: H100 #1 uses its own score cache; the packer excludes records that `core.verify` refused on the H100.

**Until 09:00. WeightSmith production ends.**
- Result: 1,383 attempts, 1,089 kept. Packed into the final SFT dataset: 902 examples (853 train, 49 validation).

**11:16. WeightBench for the base model starts on H100 #1.** 42 tasks against a local vLLM server.

**~13:15. Second H100 added.** H100 #2 runs SFT training, then checkpoint evaluation on the same GPU.

**SFT v1 trained and evaluated.**
- Did: LoRA on the 853 transcripts, 2 epochs, LR 1e-4. Validation loss fell from 0.96 to 0.25.
- Issue: every checkpoint repaired fewer faults than the base model. The final checkpoint (ckpt-1697) repaired 0 of 54
  A+B faults; the base model repaired 14 of 84. ckpt-1697 was stuck in a loop in 91% of attempts.
- Next: postmortem ([../postmortem-sft-v1.md](../postmortem-sft-v1.md)). Root cause: every fix in v1 copies the failed
  call, and no transcript shows a failed fix. Guards added: behaviour metrics, data gate, format check, checkpoint probe.
  Details: [sft-v1.md](sft-v1.md).

**By ~19:00. WeightBench score corrected.**
- Issue: a score of 0.332 had been reported. It came from a grep with no model filter, so it was wrong.
- Result: official `show_scores.py`: 0.267 with flagged = 0; 0.349 if private-reasoning flags are ignored.

**~19:00. Overnight plan for SFT v2.**
- Plan (user): build basic SFT v2 data, train a pilot, compare it with the base model on repairs and looping. If
  promising, run full SFT v2 generation, training and checkpoint evals, then self-play, then RLVR.

**SFT v2 pilot.**
- Did: 1,096 rows (v1 with copy-fixes masked, plus script, handoff, expert and recovery rows), 274 steps.
- Issue: it still looped. Step 274: stuck 46%, repeat 39% (base: 15%, 7%).
- Next: ablation, same recipe, two adapters.

**~22:40. Ablation result.**
- Result: base-model turns behave like the base model (stuck 15%). Scripted v1 rows teach copying (stuck 38%).
- Decision: SFT v2 trains only on turns the base model wrote. Script mode removed from generation.
- Issue on the machines: dead-process GPU reservation files stalled all jobs. `check.sh` now removes them.
- Issue: a `pkill -f` over ssh killed the ssh session itself. See [pitfalls.md](pitfalls.md).

## 24 Dec

**~02:25. Round 2: epochs.**
- Result: own data at 3 epochs collapses into verbatim whole-turn repetition (stuck 56%). At 0.5 epoch: stuck equal to
  the base model, 3 repaired vs base 0 on 13 faults. Own + v1 rows loop even at 1 epoch.
- Decision: own data only, at most 1 epoch.
- Issue: vLLM ran out of memory when started while killed sandboxes still held the GPU. Start it only after the GPU is clear.

**03:41-05:03. Full SFT v2 run.**
- Did: 271 rows, all written by the base model. Every data-gate check passed. Train and eval render identically.
  1 epoch at LR 5e-5, checkpoints at 100, 200 and 266 examples.
- Result: looping fixed, no repair gain. Repaired 1 / 2 / 3 vs base 2 on the same 25 faults. Details: [sft-v2.md](sft-v2.md).

**Diagnosis and SFT v3 design.**
- Issue (external review, agreed): in SFT v2 the teacher is the student. The data can sharpen the base model but cannot
  teach it routes it does not already know.
- Next: SFT v3 "guided" generation. WeightSmith's `solve()` repairs the same fault in a scratch sandbox, and its steps
  become private hints. The base model still writes every turn. Details: [sft-v3.md](sft-v3.md).

**First guided test (3 episodes).**
- Result: mechanics worked (routes of 7-10 steps, escalation fired, transcripts clean). 0 of 3 repaired.
- Next: hints moved from the system prompt to the end of the latest message; a leak lint was added.

**~06:00. Rollout bug fixed and deployed.**
- Issue (found by an audit agent): in `rl/rollout.py` `chat()` on the servers, `tool_choice` and `max_tokens` were
  swallowed by a comment. There was no length cap, and a forced report could come back as a tool call.
- Check: 613 episodes, 467 forced reports, 0 came back as a tool call. The data was not damaged.

**Monitor page fixed.**
- Issue: H100 #1 was still labelled "(WeightBench)". Relabelled. The finished WeightBench card now says
  "finished, not running".

**RLVR readiness audit.**
- Result: not ready. Reward is sound; several gaps remain (self-play NameError fixed locally, GPU path never run, v1
  adapter paths, no KL, no stuck penalty, caps and sampling differ from eval, seed overlap with SFT v2).
  Details: [rlvr.md](rlvr.md).

**SFT v3 generation started (24 Dec ~06:00 UTC).**
- What: both H100s switched from SFT v2 to guided generation (episodes 2400-4799, `~/sft3/gen`).
- Changes before the switch: hint at the end of the latest message, leak lint, ticket in the scratch session, warning
  that hint findings are another run's.
- Next: watch kept rate by mode (guided vs expert), then train on SFT v2 + v3 rows and probe against base.

**Monitor updated (24 Dec ~06:10 UTC).**
- New SFT v3 card at the top: episodes, kept repairs and kept rate per mode (guided / gtakeover / expert), hints used
  and escalated, leak resamples, abandoned. The question it answers: do hinted modes keep more repairs than the base
  model alone?
- Finished cards (SFT training, SFT v2 data, WeightBench) move into a collapsed "Done" section at the bottom.
- The training card shows the most recent run on the machine (SFT v3, v2 or v1).
- Pilot plan (user, 06:10): an SFT v3 pilot at about 500 rows (one row per episode at most: a kept repair, or a
  recovery step from a failed episode; about half of the episodes give none). Estimate: about 8 hours of generation.

**Lint fixes (24 Dec ~06:35 UTC).**
- Issue 1: the leak check abandoned 3 hinted episodes (WeightSmith records an exception inside solving as
  "edit_crashed"). The bare word "hint" also matched ordinary English ("this hints at a swap"). Now only "the/a/your/my
  hint", "the note", "guidance", "engineer", "I was told" and similar match, and leaked text is saved in the episode.
- Issue 2: the number lint dropped 48 of ~60 hinted episodes. Nearly all flagged numbers had been printed, only
  rounded (14.5 for 14.53) or shortened (49 for 49152), or came from arithmetic or model knowledge. Hints never carry
  numbers (they are replaced by N), so the risk is a leap to an unseen place in the model. The lint now flags only
  locations (layer / row / column / head / position / index N) that no earlier output or the turn's own code shows,
  accepts rounded and shortened forms, and reads numbers inside dotted names (layers.26.mlp). Result: 0 of 38
  hinted episodes flagged; SFT v3 rows went from 4 to 25.

**Do the hints help? Diagnosis and guide v2 (deployed 24 Dec ~07:01 UTC).**
- Measured on the first 125 episodes (eval and weak faults left out): kept guided 12/53 (23%), gtakeover 7/47 (15%),
  expert 5/25 (20%); all differences within noise (Fisher p 0.44-1.0). On A classes: guided 8/41, gtakeover 1/32,
  expert 1/15.
- Why (9 failed guided transcripts read, plus counts): step names alone (level 1) were ignored: 2 of 23 kept, and
  nearly every repair came after the full route (level 2), which arrived about turn 13 of ~21. 77% of episodes end on
  the 30k-token context limit, not on the 40-call cap: the model prints whole configs and per-tensor tables. It also
  restarted the step list from step 1, and in 3 of 9 it had found the fix but ran out of room before applying it.
  gtakeover started at median turn 6 with level 2 another 11 turns later: too late.
- Guide v2 (`rec["guide"]["version"] == 2`): the full route from the first hinted turn; gtakeover hands over by turn
  3-5; the note adds "skip the steps you have done", "print compact summaries", "change weights in place" and "if
  not repaired, say so in the report". The leak check now ignores words that appear in the user's own ticket
  ("colleague"). Episodes started before ~07:01 are guide v1 (the episode records `guide.version`, so the split is exact).

**External review of the SFT v3 design (24 Dec ~07:35 UTC) and what we took from it.**
- Taken now: standalone recovery rows capped at 20% (was 60%; in SFT v2 they fixed looping and nothing else).
  SFT v3 rows at that point: 63 (56 train + 7 val), 46 of them kept repairs.
- Planned for the probe: at least 100 held-out faults, 2 attempts per fault, paired with the base model on the same
  faults, reported per class.
- Waiting on guide v2 data: milestone hints ("done: 1-3, next: 4"), stopping doomed episodes early, a shared triage
  block before class-specific steps (the route reveals the fault class), a lint for the fix type named too early.
- Not taken yet: a lower tool-output cap. The sandbox cap is 24,000 characters (WeightSmith core); lowering it
  changes the eval harness, so the base model would need re-running on the 100-fault eval. Guide v2 asks for compact
  output instead; check first whether fewer v2 episodes end on the context limit.
- Corrected: generation plants a fresh fault per episode; the builder's "3 per fault" cap rarely applies. Reusing a
  planted fault for 3 attempts would save the plant and scoring time (~15-20% of an episode) at the cost of variety.
- Held out from generation entirely (2-3 classes) for an out-of-distribution claim: not done; open decision.

**First guide v2 numbers (07:31 UTC).** Hinted episodes kept: guide v2 16/35 (46%) vs guide v1 28/138 (20%),
Fisher p = 0.004. Unhinted (expert) episodes in the same window: 1/9 after 07:20 vs 8/38 before (window approximate: v2 went live ~07:01, not 07:20 as first logged), so not a drift in
fault difficulty. Caveat: the first v2 episodes to finish are the faster ones; re-check once the window fills.

**Throughput with guide v2 (07:35 UTC, first ~30 min).** ~140 episodes/h and ~45 kept repairs/h across both
machines (v1: ~34 kept/h), about 55 rows/h with the 20% recovery cap. Correction: guide v2 went live at ~07:01 UTC
(the first v2 episode finished 07:07), not 07:20.

**Throughput audit (24 Dec ~08:00 UTC, read-only agent).**
- Real rate ~35 kept/h (not ~45: that was a 30-min window); ~140-147 episodes/h. Both machines are bound by GPU
  memory for sandboxes; each reservation spends over half its time waiting on the LLM. H100 #2: episodes wait
  ~475 s each for a reservation (vLLM holds 45 GB). H100 #1: the Mac relay adds ~1.1-1.5 s per model call.
- Found: MTP speculative decoding has been off on H100 #2 since 23 Dec 16:19, because vLLM was started with LORA_DIR
  (18 unused v1 adapters) and serve_qwen4.sh then sets NO_SPEC. Leak-filter abandons were recorded as edit_crashed
  (rollout.attempt catches the exception). OOM'd episodes (9% of launches, mostly hinted, 1.5B/1.7B models) were never
  rerun, skewing the mix. ~28 GB of dead-episode model copies in H100 #2's /dev/shm. Cell timeouts (600 s) cost 8.9%
  of reserved time and kept 0. A7/A8 use 13.8% of GPU memory-time and kept 0 of 42.
- Fixed and deployed at once: abandoned episodes recorded as "abandoned" (builder skips them); leak resamples 3 -> 5;
  hint note adds "only parameters are saved; buffer edits (rotary inv_freq) and module attributes are lost" (6
  lost_on_save in 20 min, mostly B1) and "never refer to a note, map, list or plan"; OOM exits rerun up to 3 times
  (parent process: active from the next generation restart).
- User approved (08:15) working through the audit items with an agent: vLLM restart on H100 #2 without adapters (MTP
  on), dead /dev/shm cleanup, reservation-wait logging, route() memory, HTTP keep-alive, cell-timeout measurement.

**Third H100 for RLVR (24 Dec ~08:15 UTC).** The user launched a 1x H100 PCIe (80 GB, 26 CPUs, 221 GB RAM, 968 GB
disk) dedicated to RLVR. An agent reviews the RLVR code, sets the machine up from H100 #2's setup scripts, and runs a
GPU smoke test. Estimate (not measured): setup 1-1.5 h, first full step (4 faults x 8 rollouts) ~40 min, trends
after 10-15 steps (~7-10 h).

**Monitor: third machine added (24 Dec ~08:50 UTC).** "H100 #3 (RLVR)" is polled like the others: the monitor's
restricted key (only runs `python3 -`, no forwarding) was added to its authorized_keys, the same line as on H100 #1.
A trajectory-explorer page (/episodes: filters, per-episode timeline, "cut off by context" tags) is being built by an
agent.

**Monitor: episode explorer live (24 Dec ~08:45 UTC).** New page `/episodes?t=<token>` (linked from the status page
header and the SFT v3 / SFT v2 cards) to browse SFT v3 and SFT v2 generation episodes from every machine. Server
(monitor.py, still standard library only): `/api/eps/index?ds=sft3|sft2` keeps per-episode summaries, refreshed every
2 min by piping monitor/eps_remote.py to `python3 -` on each machine (the restricted key is unchanged; only files whose
mtime changed are re-read); `/api/eps/one?ds=&host=&id=` returns one episode (ids digits only, hosts from the
configured list, dataset dirs from a fixed list); `/api/eps/search?ds=&q=&scope=` greps the messages on all machines.
Responses are gzipped; the token check now compares the `t` parameter exactly. SFT v2 reads `~/sft2/gen/eps` on #1
and #2 (#1's `gen2` is a subset copy of #2's `gen`, so it is left out). Tags: "cut off (context)" = metadata.forced_report
with fewer than 40 tool-calling turns (the loop broke on ctx_tokens > CTX_LIMIT); "call cap" = forced_report with
40; "own report" = ended on an assistant message without tool calls; "crashed/timeout" = ended mid-call; "no
transcript" = skipped before the first turn (eval_fault etc.); metadata.finish is always null, so it is not used.
At deploy time SFT v3 (331 attempts): 69% cut off by context, 5% call cap, 16% own report, 25% kept. Page: faceted
filter chips with counts, server-side text search, sorts, summary strip (overall vs filter, by mode), and an episode
reader with all metadata, hidden-test table (faulty vs edited), context sparkline with the 30k line, turn strip,
hand-off / hint / forced-report markers (hint text is not saved), syntax-coloured code, collapsible outputs, deep
links (#ep=h1-002401&turn=7), j/k prev/next within the filter. Episode files containing NaN are served with NaN as a
string. Old files kept in ~/monitor/bak-2412/ on H100 #2.

**24 Dec, 08:40-09:20 UTC (2:10-2:50 p.m. IST): decisions and findings from the call with the user.**
- Episode explorer live on the monitor (/episodes): filters, per-episode timeline, "ended by" tags. Of 362 SFT v3
  episodes: 25% kept, 68% cut off by the 30k context limit, 6% at the 40-call cap, 17% ended on the model's report.
- What fills the context (220 episodes): tool output 53%, the model's code 33%, its text 13%; median tool output
  629 chars, p95 5,101, 1% hit the 24k cut. A 6k-char output cap would shrink context use by only 13%. The lever is the
  context cut-off, not the output cap (both external reviews assumed otherwise).
- Five cut-off failures read by hand (2487, 2885, 2597, 2499, 2909): none looped. 3 of 5 found the decisive clue
  (per-layer hidden-state blow-up) in their last 1-2 calls; all 5 had an output of 7k+ chars (4 hit 24k); 3 of 5
  reset norm weights on the false belief they should be ~1.0, making it worse; 2487 restarted the guide-v1 list.
- Long-context training memory (H100 #3, Unsloth LoRA r16, one row): 32k, 64k and 96k fit (96k: 50 GB allocated,
  54 GB reserved, 57 GB nvidia-smi, 48-73 s forward+backward). Logits are never materialized (Unsloth chunked loss),
  so the 33 GB logits concern does not apply. 128k test stopped at the user's request.
- CPU vs GPU for sandbox work (H100 #1, under load): loss passes 76-257x slower on CPU (4-16 threads), short
  generation about equal for 0.5B, 3x slower for 1.7B. Sandboxes stay on the GPU.
- vLLM on H100 #2 restarted (user-approved) with max length 150k, MTP on, no LoRA adapters: MTP accepts ~2.3 tokens
  per draft, but its extra ~3 GB came out of the KV cache: 554,545 -> 181,132 tokens. With ~50 episodes in flight
  the cache hit 94% with 3 running / 5 waiting. The throughput agent measures and reverts MTP if it is slower. Lesson:
  at a fixed GPU share, MTP trades KV cache for decode speed; with many concurrent long episodes KV wins.
- Slowdown after the first restart explained: the restarted parents first re-ran the backlog of episodes that had
  OOM'd since 06:00 (~15 per machine, mostly 1.5B/1.7B models with 9-9.5 GB reservations). Temporary.
- Early SFT v3 adapter (user request): on H100 #3, snapshot of 399 episodes -> 106 train / 12 val rows (SFT v3 only,
  recovery cap 20%), all gate checks pass, 101 trained (5 over 32k dropped), 26 steps, val loss at start 0.173.
  Then the 100-fault eval vs the base model's saved results (same settings, 1 attempt per fault). RL smoke test and
  the 128k test cancelled; H100 #3 only does this for now.
- Decision: the SFT v3 pilot leaves SFT v2's 271 rows out (they are 60% recovery rows, no hints, and showed no repair
  gain); add a small capped slice only if SFT v3 increases looping or stuck rates. 500 pure SFT v3 rows at ~40
  rows/h is about 9-10 more hours.
- Noise: with 100 faults x 1 attempt at ~17% repair, the comparison carries roughly +-4 points; small gains can't be
  told apart. More attempts per fault would tighten it.
- User preferences: times in IST, 12-hour format; everything goes in this knowledge base.
- 09:22 UTC verdict: MTP slower (KV 80-98%, 3 running / 3-4 waiting for capacity, 7 preemptions; 21 episodes and
  5 kept in 20 min across both machines, about half the usual). Reverted: H100 #2 vLLM now MTP off, no LoRA adapters,
  max length 150k, util 0.56 -> KV 609,574 tokens (up from 554,545 with the adapters). 09:34 UTC: 8 running,
  0 waiting, KV 40%; 24 + 26 episodes running on #2 / #1.
- SFT v3 early adapter (H100 #3): 101 rows trained (5 over 32k dropped by the trainer; the audit's character
  estimate said 0), 26 steps in ~16 min, val loss 0.1728 -> 0.1619 (0.1607 at ckpt-0100). Eval of ckpt-0101 on the
  100-fault set started 09:28 UTC with ws_eval.py, identical to the base run (40 turns, 16k tokens per reply, no 28k
  context cap; the earlier note saying 28k was wrong).

**Throughput fixes from the audit (24 Dec 08:20-09:40 UTC, agent).**
- `rl/gen_recovery.py` (deployed on both H100s): `route()` (the scripted solver's scratch sandbox for guided hints) now
  runs just before the episode's own sandbox opens, so a reservation holds one sandbox at a time (checked: same route,
  step for step, on two faults; samples after deploy showed one sandbox per reservation). Keep-alive HTTP for
  `rollout.chat` (relayed machine: 892 of 926 requests on an open connection). New metadata: `reserve_wait_s`,
  `llm_requests`, per-call `cell_seconds`, route timings. OOM retries are logged; 7 retried episodes finished.
- `~/sft3/restart_gen.sh` also removes dead episodes' model copies from `/dev/shm`: ~61 GB freed at the first stop
  (31.8 GB on #2, 29.6 GB on #1), ~32 GB more over the next two stops.
- vLLM on H100 #2, three restarts (gen stopped each time; downtime 9.8 + 5.3 + 4.7 min):
  1. Without LORA_DIR (MTP on) at 0.56 / 300k: refused to start (KV 1.65 GiB < 2.37 GiB for one 300k request).
     Fell back to the previous command.
  2. User-approved MTP at MAX_LEN 150000: up, acceptance length 3.3, but KV 181,132 tokens (was 554,545); the server
     ran ~3 requests at a time, queueing 4.4 of 8.2 s per request (09:16-09:22), 7 preemptions. Reverted.
  3. Now: `NO_SPEC=1 MAX_LEN=150000 GPU_UTIL=0.56`, no adapters: KV 609,574 tokens; 10 min later running 8-13,
     waiting 0, queue 0.05 s per request, no preemptions.
- Numbers (all short windows, each after a restart, so ramp-up and the requeued out-of-memory backlog weigh in):
  before (07:20-08:20) #1 101 eps/h, 28 kept/h, LLM 11.00 s/request; #2 38 eps/h, 8 kept/h, 7.97 s/request.
  After the first restart (MTP off, 08:32-09:02) #1 67.5 eps/h, 17.9 kept/h, 8.46 s/request; #2 37.7 eps/h,
  7.9 kept/h, 6.52 s/request. The lower episode rate came from the backlog of 15 previously out-of-memory
  episodes per machine (mostly 1.5B/1.7B models, 9-9.5 GB reservations) that the restarted generators ran first;
  none of the changes holds memory longer. A steady-state comparison still needs a clean hour.
- Cell timeout (600 s): of 2,101 timed episode calls (08:32-09:40), 2 took over 180 s: one 186 s cell in a kept
  episode and one cell timeout (600 s); 8 took over 60 s. In 289 older episodes 76 of 79 kept ones could not have had a cell over 180 s.
  Recommendation: keep 600 s for now; decide from a few hundred episodes of `cell_seconds`.
- ~09:45 UTC episode explorer: exact token counts (user request). monitor.py counts each message's text and each
  tool call's code with the policy's tokenizer through vLLM's /tokenize on H100 #2 (8 in parallel, cached with the
  episode); the page shows "N tok" on every call, every output and per turn ("wrote N tok"), and the context line
  uses the counts (+~10 per message for the chat template; ~7% below vLLM's prompt count, e.g. 18.0k vs 19,286).
  Falls back to the character estimate if vLLM is down. The monitor's tmux session had died (cause unknown, probably
  during the vLLM restarts); restarted in tmux `monitor`, logging to ~/monitor/monitor.log.
- Explorer caveat: the "trained" pill reflects the raw episode file, where every model turn is listed; the builder
  only trains kept episodes' turns, plus one recovery turn from some failed ones (20% cap).
- H100 #3 memory during the SFT v3 eval: 63-70 GB used, vLLM 45 GB, 4-6 eval episodes holding / 6-7 waiting for GPU
  room: no space for extra generation sandboxes while the eval runs.
- ~09:46 UTC episode explorer: "Fault (hidden from the model)" card (user request: see each episode's fault and intended
  fix while debugging). Shows the class (name + docstring), what was planted (WeightSmith's fault spec; plant()'s own
  return value for new episodes) and the intended fix: solve()'s route, numbered, full text with numbers, the
  numbers-removed hint text and solve()'s code per step; on guided/gtakeover episodes it marks the turn the hint
  started (guide.from_turn) and warns if guide.steps differs from the route's length.
  - rl/gen_recovery.py (both data machines, old copy gen_recovery.py.bak-2412-truth; generation not restarted, each
    episode is its own process): saves top-level `fault_truth` (spec + plant() return, JSON-clipped to ~4 KB) and
    `route` (route() now also records the raw steps; the hint text it returns is unchanged, checked on a fake
    sandbox). Both are added to the row after the episode, never to a message. build_sft2 builds rows from
    messages/tools/train_on_message_indices + its own metadata, so neither can reach training; it now also skips
    *.truth.json (both machines' ~/sft2/build_sft2.py; #2's copy is an older version than the repo's, edited in place).
  - Old episodes: rl/fault_truth.py replays the spec on the CPU (CUDA hidden, nice 19, ~750 MB RSS, ~1,700 files on
    the two machines, sequential): rollout.attempt draws the spec before planting from Random(cls|key|seed|spec) and
    models.info, and models.info of a meta-device model equals the loaded model's for all 5 models. Written to
    <gen>/truth/NNNNNN.json (own directory: nothing that reads eps/*.json sees them). Checks: replay == saved spec on
    the first 3 new episodes (3/3); 9 of 9 kept E2 episodes' reports name the replayed layer(s). Not backfilled:
    plant()'s return (needs weights) and the route (needs the sandbox/GPU), so old guided episodes show the spec only.
    Episodes still running on the old code when it was deployed get no fault_truth; rerun `fault_truth.py backfill`.
  - eps_remote.py "one" also returns `truth` (episode's own fields, else the sidecar; class docstring read as text
    from ds/classes). Restarting the monitor with C-c ended its tmux session (it ran the command directly); recreated
    as a shell session `monitor` running start.sh | tee monitor.log.
- (RL box, new dedicated 1 x H100) 1:30-2:35 p.m. IST: setup from scratch (~4 min), RL code review + external review
  fixes (CPU-tested), long-context training-memory test (32k-128k all fit), RL smoke test started then cancelled by
  the user. Details: [infrastructure.md](infrastructure.md), [rlvr.md](rlvr.md).
- (RL box) 2:35-4:47 p.m. IST: SFT v3 pilot. 399 episodes -> 106 train / 12 val (101 trained, 5 over 32k), 1 epoch,
  LR 5e-5, val loss 0.173 -> 0.162. 100-fault eval: A+B 11/84 vs base 14/84, stuck 23% vs 15%. Pilot not better than
  base. Details: [sft-v3.md](sft-v3.md).
- 10:10-11:27 UTC route backfill for old SFT v3 episodes (user: "can you fix this?" on a card saying "Route not
  recorded"), on H100 #3 after its SFT v3 eval, so generation kept its GPU room. rl/route_backfill.py, from ~/route_bf
  on #3 with #1's deployed gen_recovery.py/rollout.py: per episode, in a subprocess under core's gpu.reserve, the setup
  lines of rollout.attempt (load, spec, plant under the solve seed, write, dir hash, case), then gen_recovery.route()
  in a scratch sandbox. A route is kept only if the re-planted fault id equals the episode's and the rebuilt system
  prompt + ticket equal its first two messages. A watcher started it when ws_eval.py exited (11:11).
  - Verification first: 19 of 19 episodes that saved their route at generation time got the identical route (whole
    route object: every step's tag, text, hint text and code, skipped turns, gave_up).
  - Paused at 11:27 for the RLVR pilot (coordinator): of 463 SFT v3 episodes without a route, 55 done and merged into
    #1's sidecars (route_source "backfill", plus plant()'s return value), 4 refused by the checks, 404 left (incl. one
    that ran out of GPU memory: moved aside, retried on resume). SFT v2 (1,219) not started. No backfill process,
    sandbox, reservation or temp model dir left on #3. State: ~/route_bf/STATUS.json and jobs_*_remaining.jsonl;
    resume with `route_backfill.py run --jobs ~/route_bf/jobs_sft3.jsonl` (skips jobs that have a result), then
    `route_backfill.py merge --results <dir> --host h1|h2` on each data machine.
  - The 4 refusals are all from H100 #1, which is an H100 SXM; #2 and #3 are H100 PCIe: E2 "random" (torch.randn_like
    on the GPU) x2, A1 smol-17b, A11 qwen25-15b planted different weights (fault id differs; for E2 also the ticket).
    Likely cause (not tested): the same seeded GPU random draw gives different numbers on the two GPU types; so #1's episodes of classes that draw on
    the GPU should be backfilled on #1 itself (or another SXM) or left without a route.
  - Fixes on the way: an out-of-memory error was first recorded as a result; route_backfill.one now exits 3 and is
    retried (as gen_recovery). eps_remote now reads the sidecar even when the episode has fault_truth (episode's own
    route first, else the backfilled one); the card labels backfilled routes and re-planted plant() output.
- 24 Dec ~12:00 UTC (5:30 p.m. IST): SFT v3 looping issue parked by the user ("we will pick this up later"); the
  diagnosis and ranked to-do list are under "OPEN" in sft-v3.md.

- 24 Dec, 4:57-6:06 p.m. IST, RL box: RLVR pilot started (base start, 4 faults x 8 per step). Fixed in rl/: a GPU
  deadlock in rollout OOM retries, an Unsloth model-load stall (re cache), training on the sampled token ids (vLLM strips
  special-token text), MAX_LEN 40960. Step 1: 4/4 groups dead (A6/A7/A11, all 0). From step 2: difficulty-aware fault
  sampling (rl/difficulty.py). Details in [rlvr.md](rlvr.md).

**24 Dec, afternoon IST: generation after the restarts (20-minute checks; episodes / kept per 20 min).**

| Check (IST) | H100 #1 | H100 #2 | SFT v3 rows |
|---|---|---|---|
| 3:35 p.m. | 39 / 12 | 11 / 3 | 152 |
| 4:04 p.m. | 33 / 11 | 12 / 3 | 176 |
| 4:24 p.m. | 27 / 6 | 13 / 2 | 186 |
| 4:45 p.m. | 35 / 10 | 11 / 2 | 201 |
| 5:05 p.m. | 44 / 15 | 11 / 4 | 225 |
| 5:26 p.m. | 34 / 12 | 12 / 3 | 245 |
| 5:47 p.m. | 28 / 11 | 15 / 7 | 267 |
| 6:08 p.m. | 34 / 5 | 11 / 2 | 276 |

H100 #1 ~100-130 episodes/h with 10-14 sandboxes holding and 0-4 waiting; H100 #2 ~35 episodes/h, 3-5 holding and 7-9
waiting for GPU memory (it shares the card with the model server). Rows grow ~50/h; 500 pure SFT v3 rows ~ midnight IST.

**24 Dec, user decisions (afternoon IST):** H100 #3 runs the RLVR pilot (not generation); after a 5-step systems test,
continue to ~6 h of steps (>= ~500 rollouts), then evaluate the midpoint and final adapters on the 100-fault set for a
three-way table (base / SFT v3 pilot / RL). Keep RL faults hard but mixed enough that GRPO groups have reward spread
(difficulty-aware sampling, ~10-15% stretch faults, smol-17b capped). Route backfill paused for RL; resume on a free GPU.
RL MAX_LEN 65536 (coordinator's call).

**24 Dec, evening IST.**
- ~5:30-6:40 p.m.: hand-written trajectories (user: 10 examples). Harness `rl/handwrite.py` runs WeightSmith's real
  plant / sandbox / hidden tests with a manual solver. 4 finished, all kept (reward 2.0) and matching the planted spec
  where checked: 01 A4 (sign-flipped layer 20 outputs), 02 A1, 05 A8 (circular shifts along the hidden dim),
  08 B1 (wrong rope_theta; the ticket blamed the embedding table). The three writer agents were stopped by Anthropic's
  safeguards (`reasoning_extraction`); per the notice the work stopped there. 6 not done. Details in [sft-v3.md](sft-v3.md).
- 6:40 p.m.: RL loop crashed after step 2's rollouts (`weights.json` read as an episode). Fixed and resumed from the
  saved rollouts; the first resume missed `RL_WEIGHTING=difficulty`, caught and relaunched within 2 min.
- 6:49 p.m.: user approved partial credit for lost_on_save in RL episodes (from step 3).
- 6:52 p.m.: step 2 update, the first real GRPO update: 465 s, 52.8 GB peak, 24 rows, no OOM.
- 7:20 p.m.: step 3: 2/4 groups live (A5/smol-360m 4/8 kept, E1/qwen25-15b 7/8); kept share up from fault mix, not
  learning (observed vs prior p: step 2 -11.6, step 3 -3.0). Logprob gap 0.093 (step 2: 0.049); diagnostics added.
- ~7:25 p.m.: user decision: keep 4 faults x 8 per step.
- 7:31 p.m.: SFT v3 337 rows, 195 clean by the simple check; user target 500 clean rows (~10 a.m. IST 25 Dec at pace).
- ~7:35 p.m.: user decision: keep RL overnight, 16 steps (watcher relaunches after a clean step 8). Morning: three-way eval.
- 7:56 p.m.: RL step 4: no dead groups (first time); kept 53%; observed vs prior p **+5.2** (B1/qwen25-15b 7/8 vs .27
  carries most of it; that prior rests on few episodes). Logprob gap back to 0.049; rows.json shows the splice adds only
  ~+0.02 on later tokens in a few rows, so no masking needed. Step 35.6 min, no OOM.
- 8:23 p.m. check: H100 #1 33 episodes / 11 kept per 20 min; H100 #2 12 / 2 (8 sandboxes waiting for memory);
  SFT v3 385 rows (358 train + 27 validation), +48 since 7:31 p.m. (~55/h). RL step 5 rollouts running.
- 8:35 p.m.: RL step 5 done; the 5-step systems test passes (no OOM, saves and hot-loads every step, gap ~0.05, KL at
  floor). All groups live; observed vs prior -1.1 (vs run p +0.1). Mean reward per step 0 / 0.10 / 0.63 / 1.08 / 1.19,
  mostly easier draws, no learning signal yet. ETA for step 16 ~3:15 a.m. IST. Coordinator asked the RL agent to chain
  the evals after a clean step 16 (step 16 then step 8, same harness and 99 faults as base and SFT v3 pilot), ~1 h 50 min
  each, so the three-way table is ready ~7 a.m. IST.
- 8:44 p.m. check: H100 #1 34 / 10 per 20 min; H100 #2 13 / 2 (7 waiting for memory); SFT v3 401 rows (372 train + 29 validation). RL step 6 running.
- 9:00 p.m.: RL step 6: 1/4 dead (A11/qwen3-06b); B2/qwen25-05b 4/8 vs .28, E1 7/8 vs .78, A3 1/8 vs .23; observed vs prior +0.5. Trend steps 2-6: -11.6, -3.0, +5.2, -1.1, +0.5. Gap 0.048, KL 0.012, step 25.9 min, no OOM.
- 9:05 p.m. check: H100 #1 33 / 12 per 20 min; H100 #2 11 / 3 (7 waiting); SFT v3 420 rows (388 train + 32 validation). RL step 7 running.
- 9:26 p.m. check: H100 #1 32 / 10 per 20 min (7 waiting, more than usual); H100 #2 16 / 4 (9 waiting); SFT v3 440 rows (404 train + 36 validation). RL step 7 finishing.
- 9:28 p.m.: RL step 7: best so far, 0/4 dead, kept 66%, observed vs prior **+9.2** (A5/qwen25-05b 6/8 vs .30, B2/qwen3-06b 7/8 vs .54). KL 0.078 from 2 rows whose trainer reference pass (adapter off, no grad) gave wrong logprobs; vLLM base check normal; median per-row KL 0.011 unchanged. Effect on the update negligible (beta 0.02, 2/32 rows). Fix options (vLLM reference logprobs, or recompute implausible rows) await the user.
- 9:47 p.m. check: H100 #1 33 / 13 per 20 min; H100 #2 18 / 7; SFT v3 466 rows (428 train + 38 validation). RL step 8 running.
- 10:00 p.m.: RL step 8 (midpoint) done; clean exit and the watcher relaunched with --steps 16 at once (step 9 running). Step 8: 1/4 dead (B1/smol-360m), kept 47%, observed vs prior +0.6. Obs-exp at or above 0 in 4 of steps 4-8; A5/qwen25-05b 6/8 in both steps 7 and 8 (prior .30). Token-weighted gap 0.044, median KL 0.010. One 10-token reply ('// Long model timeout with no thinking content returned') inflated the mean gap; base produced similar one-turn replies in steps 1 and 3. ETA step 16 ~2:45 a.m. IST, evals done ~6:30 a.m. IST.
- 10:08 p.m. check: H100 #1 24 / 5 per 20 min (lower than usual; 5 class_check); H100 #2 8 / 5; SFT v3 480 rows (442 train + 38 validation). RL step 9 running.
- ~10:30 p.m.: Sarvam key copied to the H100s (user OK). LLM judge test set built; judge not yet run (usage limit). RL agent stopped to save allowance; on-box watchers still handle the step-16 relaunch and the eval chain.
- 11:29 p.m.: RL crashed in step 10's update: CUDA 'unspecified launch failure' (driver Xid 43 on the GPU; also at 9:10 and 10:58 p.m. on other processes; ECC: 0 uncorrectable, 1 corrected remapped row). Eval chain correctly refused. Resumed 11:33 p.m. (step 10 rollouts reused), eval chain re-armed. Step 10 update OK; step 11 running at 11:45 p.m.
- ~11:45 p.m.: LLM judge (DeepSeek V4.1 Flash via Sarvam) tested on 29 pilot rows: catches the non-adjacent loops and finds a guide leak in 17% of all SFT v3 rows (diagnostic-map wording, '# Step N' comments, one read of /worker.py). Details in sft-v3.md.
- 25 Dec ~12:15 a.m. IST: guide-leak fix deployed to generation on #1 and #2 (bulleted guide; LEAK2 on prose and code;
  worker.py resample); generation restarted. `sft/fix_leaks.py` applied to the 541 built rows: 538 kept, 140 turns masked,
  3 dropped (#1 `~/sft3/fixed/`). LLM judge started on all 541 rows. #1's range was nearly finished, so episodes 4800-7199
  are queued (tmux `gennext`). RL at step 12 (step 11: reward 0.75, 38% kept).
- 25 Dec ~12:30-1:15 a.m. IST, overnight setup:
  - **Relay down.** The Mac relay (a background shell of the Claude session) died when the session ended, and #1 sat idle
    ~12:30-1:10 a.m. The scratchpad was also cleared (old relay.sh and the Mac-side judge results lost).
  - **New relay**, not tied to a session: `~/Desktop/Pinewheel/ops/relay_up.sh` / `relay_down.sh` (outside the repo).
    It runs launchd jobs `pw.relay.to2` / `pw.relay.to1` (restarted if they exit) plus `pw.caffeinate`.
  - Pitfalls: launchd jobs cannot read ~/Desktop (macOS privacy), so the key is copied to `~/.ssh/pw-lambda.pem`. A stale
    sshd from the old tunnel held 127.0.0.1:8001 on #1 (pid 505981, from 23 Dec) and had to be killed first. The relay
    still needs the Mac awake and online: it was on battery (66%).
  - **#1:** `chain_next.sh` never fired because `tmux has-session -t gen` prefix-matches the `gennext` session (use
    `-t =gen`). Started `gen_next.sh` by hand (episodes 4800-7199), and `restart_gen.sh` now launches gen_next.sh.
  - **Judge** moved to #1: tmux `judge`, on the 538 fixed rows (`~/sft3/fixed/judged/`, log `judge.log`, ends with
    JUDGE_DONE).
  - **#3:** `~/rl_autoresume.sh` (tmux `autoresume`, log `~/rl/out/autoresume.log`) resumes the 16-step RL run if the
    trainer dies before step 16, up to 3 times. Each resume adds a "relaunched with --steps 16" marker and re-arms the
    eval chain.
- 25 Dec morning (9:10 a.m. IST check):
  - **Relay died ~1:51 a.m. IST:** the Mac shut down (`last`: shutdown 01:51, reboot 09:05). launchd `submit` jobs do not
    survive a reboot. #1 produced 566 `server_error` episodes (from 4800 on) until the relay was restarted at 9:07 a.m.
    The 566 index files are saved, so the run skips them; the range has plenty left.
  - **RL:** 2 more Xid 43 faults (20:55, 21:22 UTC); auto-resume 1 at step 14 worked; step 16 at 22:10 UTC. The eval chain
    ran; ALL_EVALS_DONE at 02:19 UTC. #3 idle since then.
  - **Four-way eval** (99 common faults; kept A+B / stuck):
    - base qwen4 14/84, stuck 0.152, 20 kept overall;
    - SFT v3 pilot ckpt-v3p-0101 11/84, stuck 0.232, 18 kept;
    - RL step 8 14/84, stuck 0.111, 19 kept;
    - RL step 16 16/84, stuck 0.091, 22 kept (paired vs base: 8 only-RL16, 6 only-base).
  - **Judge on the 538 fixed rows:** keep 207, trim 95, drop 226, error 10.
    - Drop reasons: report-only 55 (unreliable), loops 55, near-repeat only 37, loop+fixation 20, leak-related 37 rows.
    - Remaining leak wording the regexes miss: "the hint suggests", "reference approach", "following the repair/diagnostic
      path".
  - **Rebuild** (`~/Desktop/Pinewheel/ops/v3rows.sh`, recreated outside the scratchpad, output #1 `~/sft3/build/`): 2779
    episodes -> 756 rows -> 753 after `fix_leaks` (only 7 more rows needed fixing). The judge runs on the new rows
    (tmux `judge2`).
- 25 Dec ~9:15-9:35 a.m. IST:
  - **Sign-off** on 518 rows (#1 tmux `signoff`, 32 parallel): 515 done, 245 approve, 135 approve_with_trim (380
    approved), 111 reject, 24 parse errors (re-queued in tmux `retrype`), 3 pending.
    - Clean group: 165/91/32/14. New rows: 80/44/79/10.
    - Reject issue types (at 403 done): loop 94, other 17, leak 15, dishonest report 13, fixation 11, gaming 4, unsafe 2.
    - Cost at 403 rows: 6.8M input + 2.6M output tokens, about Rs 241.
  - **RL:** at the user's request #3 continues plain RL from step 16 to step 32. The eval vLLM was stopped, serve_rl
    restarted, and train_rl relaunched with `--steps 32` (marker line in pilot.log). Auto-resume `~/rl_autoresume32.sh`
    (tmux `autoresume`, no eval chain). ETA ~10-11 h.
  - **SFT v3 training** moves to #1 (same trainer, md5-identical to #3 apart from a comment; SAVE_EVERY added; model in
    `~/models`). #1 keeps generating until training starts, at the user's request.
  - A background agent is auditing RL speed and will write `docs/kb/rlvr-speed-audit.md`.
- 25 Dec ~9:35 a.m. IST: **RLVR speed audit** (read-only, nothing changed on #3): see [rlvr-speed-audit.md](rlvr-speed-audit.md).
  - Clean steps average 35.4 min: rollouts 25.8 (73%), update 8.0, fault prep 1.6.
  - Rollouts are bound by GPU-memory reservations: on average 3.05 episodes run, 6.84 wait (~70% of an episode's wall
    time), ~21 GB of the card sits free, vLLM runs 1.4 requests (160 tok/s) and KV usage is 6.9%.
  - Top fixes: per-phase reservations plus planting each fault once per group (sim −33% of rollouts), dropping the
    trainer's reference pass, and preparing the next step's faults during the update. One H100 then gives ~21-24 min
    per step (estimate); a second H100 for vLLM gives ~13 min of rollouts (sim).
- 25 Dec ~9:45-10:00 a.m. IST:
  - **Sign-off round 2** (140 rows: 24 new, 21 re-checks told which turns are trained, 95 soft drops from the first
    judge). Merged total: approve 301, approve_with_trim 158, reject 159, no answer 19.
  - **SFT v3 data** (`~/sft3/v3data` on #1, `build_approved.py`): 455 rows (431 train, 24 validation), 934 turns trimmed,
    4 rows left with no trained turn.
  - **SFT v3 training** started on #1 at 04:22 UTC: `run_train.sh` with EPOCHS=1, MAX_LEN=32768, SAVE_EVERY=248,
    OUT=~/sft3/v3/out, log `~/sft3/v3/train.log`. 104 steps at ~45-65 s each; step-0 validation loss 0.192.
  - **RL trainer guards** live on #3 from step 18's update (`train_rl.py` md5 5a285853, backup
    `out/train_rl.py.bak-klguard`): per-token k3 clamp at 10; a token more than 5 nats from vLLM's sampled logprob is
    masked, and a row with more than 1% such tokens is dropped. Both are logged as `mismatch` in update.json.
    - CPU test: one bad token gives KL 2.5 instead of 1.3M, and the masked token's gradient is 0.
    - The speed-fix agent was told to carry the guards into `~/rl_next`.
- 25 Dec 10:05-10:20 a.m. IST, **RL rollouts on two machines** (user's go-ahead on the voice call):
  - Key: a dedicated key `~/.ssh/rl2_ed25519` on #3, authorized on #2 only `from="<#3>"`, with remote forwarding limited to
    127.0.0.1:18100. The account .pem was not copied.
  - Tunnel: tmux `tun2` on #3 runs `~/tun2.sh`, which restarts itself and maps #2 127.0.0.1:18100 to #3's serve_rl on :8100.
  - `train_rl.py` md5 a8fe605f (backup `out/train_rl.py.bak-remote`):
    - with RL_REMOTE set, `rollouts()` feeds one queue to 12 local workers and 12 remote workers;
    - a remote job runs `~/rl3/rollout.py one` on #2 and rsyncs its .json/.rec.json back;
    - a failure retries locally; log lines are tagged [local], [remote] or [local-retry];
    - `sync_remote()` copies `~/rl/*.py` to #2 at the start of each step.
  - Tests: a manual remote episode took 73 s, and a remote episode run through `ws_remote()` from #3 took 118 s, with its
    files intact.
  - Switch at 04:43 UTC, mid step 18. #2's vLLM was stopped (that frees 46 GB); finished step-18 episodes were reused.
    New watcher: `~/rl_autoresume32r.sh`.
    - **Bug during the switch:** `pkill -f "rl/rollout.py one"` matched its own ssh shell, which ended the command after
      the tmux kills. Fixed by running the steps from a script file and killing by pid.
  - First 5 minutes: 9 episodes finished on #2, with no remote failures and no local retries.
- 25 Dec 10:21 a.m. IST, **worker split rebalanced**:
  - Problem: with 12 local and 12 remote workers, #2 finished its share and then sat idle, while #3's local workers held 10
    episodes waiting on GPU memory (`core.gpu.reserve`; only ~21 GB is free beside serve_rl).
  - Change: `rollouts()` now reads `out/pilot/workers.json` (`{"local": 4, "remote": 20}`) at every step, so the split can be
    tuned without a restart. Live `train_rl.py` md5 30d94ef3 (backup `out/train_rl.py.bak-workers`). Restarted mid step 18
    with 5 episodes left.
  - #2 is idle during each update (vLLM asleep, training on #3). That is expected in 1gpu mode.
- 25 Dec 10:20 a.m. IST, **SFT v3 training done** on #1 (30.5 min):
  - 416 of 431 rows trained; 15 longer than 32768 tokens were dropped. 104 optimizer steps of 4 rows each, so the monitor's
    "x/104" counts steps, not rows.
  - train_loss 0.175. Validation loss: 0.192 before training, 0.162 at ckpt-0248 (62 steps), final ckpt-0416.
- 25 Dec 10:27 a.m. IST, **SFT v3 eval** started on #1: `~/sft3/v3/eval_v3.sh` (tmux v3eval), serving ckpt-v3-0248 and
  ckpt-v3-0416 as LoRAs (GPU_UTIL 0.56, as the pilot eval), then `ws_eval.py all` + a retry pass for both models in parallel.
  Log `~/sft3/v3/eval.log`; it ends with ALL_V3_EVALS_DONE. Disk 2.1 TB free, RAM 214 GB free.
  - #1's serve_qwen4.sh differs from #3's only by an optional VLLM_EXTRA line, which is unused here.
- 25 Dec 10:30 a.m. IST, **rl_next (RLVR speed changes) ready, NOT DEPLOYED.**
  - `~/rl_next` on #3: per-phase reservations, plant once per group, prepare-ahead, MAX_LEN fitted to the batch.
  - Rebased on live train_rl.py 30d94ef3 (KL guards, remote dispatch, workers.json).
  - CPU tests pass. Details: rlvr.md "rl_next".
- 25 Dec 10:31 a.m. IST, **rl_next deployment scheduled** (the user asked for the RL enhancements): `~/switch_next.sh`
  (tmux switchnext on #3) waits for state.json step 19, stops the watcher and the run, kills leftover rollouts on #3 and #2
  by pid, and relaunches from `~/rl_next` with RL_REMOTE and a new watcher `~/rl_autoresume32n.sh`. Log
  `~/rl/out/switch_next.log`, ending with SWITCH_DONE.
  - Step 19 runs on the old code with #2 sandboxes, as the baseline; step 20 is the first step with fixes 1-4.
- 25 Dec 10:30 a.m. IST (05:00 UTC), **Xid 43 crash again** on #3: step 18's update died with "CUDA error: unspecified launch
  failure" (dmesg: Xid 43, the update process). This is the 3rd such crash, all on #3's GPU.
  - The watcher relaunched at 05:08 UTC and step 18's update reran, costing ~8 min.
  - **Watcher bug:** its "GPU free" wait used `grep -v vllm`, but nvidia-smi names the process `VLLM::EngineCore`, so
    it always waited the full 5 min. Fixed to `grep -vi` in `~/rl_autoresume32r.sh` (`sed -i` writes a new inode, so the
    running copy is safe); the rl_next watcher made from it inherits the fix.
- 25 Dec ~10:45-10:55 a.m. IST, **move to a GH200** (the user launched it; #3 is to be retired after the move because of
  its repeated Xid 43 faults):
  - GH200 "polite-bronze-instance", <GH200 address>, us-east-3: aarch64, 97,871 MiB GPU, driver 580.105.08, Python 3.12.3,
    525 GB RAM, 3.9 TB disk.
  - Copy is direct #3 to GH200 (user: no copies on the Mac). Dedicated key `~/.ssh/gh_ed25519` on #3, authorized on the
    GH200 `from="<#3>"` only. Script `~/copy_gh.sh` (tmux copygh), log `~/copy_gh.log`, ending COPY_DONE.
    - Copied: ~/rl (with out/), ~/rl_next, ~/ckpt_eval, scripts, ~/weightsmith_qwen (no tmp/, no env), ~/train code
      (no env), ~/models.
    - A partial backup on the Mac (678 MB) was started first, then stopped and deleted at the user's request.
  - Background agents: an ARM compatibility audit, which also builds the aarch64 envs on the GH200
    (`docs/kb/gh200-arm-audit.md`), and an Xid 43 audit of #3 (read-only).
  - RL continues on #3 meanwhile: step 19 has 32 episodes, workers local 4 / remote 20.
- 25 Dec ~11:05 a.m. IST:
  - **Monitor fix:** the checkpoint-eval card drew only the last host's evals, so #3's finished RL evals hid #1's live SFT v3
    evals. `~/monitor/index.html` on #2 now draws one table per machine (backup `bak-2412/index.html.bak-evalmulti`). The
    page is served fresh on every request, so no restart was needed.
  - **RL step 18** (first update with the guards): reward 0.812, kept 0.406, stuck 0.031, repeat 0.015, 1 of 4 groups
    dead, KL 0.0089, grad norm 0.0128, update 461.8 s.
    - Mismatch guard: 11 tokens in 8 rows masked; largest |trainer − vLLM| gap **25.95 nats**. So the trainer really does
      mis-score isolated tokens (see the step 13 KL spike), and the guard is catching them.
  - **SFT v3 eval, early** (#1, tiny n): ckpt-v3-0248 1/10 A+B kept, stuck 0.30; ckpt-v3-0416 1/11, stuck 0.455 (base
    over all 99: 14/84, stuck 0.152). Too early to judge.
- 25 Dec ~11:05 a.m. IST, **Xid 43 audit (read-only)**: there were 3 trainer crashes on #3 (steps 10, 15, 18; Xids at 11:28 p.m., 2:52 a.m. and 10:30 a.m. IST), all in the policy forward/backward with no rollout processes on the GPU, and each retry passed. The other 7 Xid 43s were A5 or eval sandboxes; 20:55 UTC was a sandbox, not step 10. No ECC this boot and no hardware Xids, though #3 has 15,758 lifetime corrected DRAM errors (#1/#2: 0). Likely software on the RL-only path, with the layer offload the top suspect; #3's GPU is not excluded. See rlvr.md "Xid 43 crashes on #3: audit (25 Dec)".
- 25 Dec 11:05 a.m. IST, **GH200 (aarch64) audit + env build**: all 3 envs (vllm_env, train/env, weightsmith_qwen/env) built on the
  GH200 with #3's exact pins (only drift: 2 unused flashinfer-jit-cache arch packages); vLLM kernel, Unsloth tiny-LoRA, fla and
  WeightSmith selftest (14/14, bwrap sandbox on GPU) smoke tests pass; full 35B serve still untested (model copying). Details: gh200-arm-audit.md.
- 25 Dec ~11:00 a.m. IST, **step 19 (old code, #2 sandboxes; first full two-machine step):**
  - rollouts ~13 min (05:16 to 05:29 UTC), against ~25-28 min before;
  - update 284 s (8 sequences, 3 of 4 groups dead); whole step 17.9 min;
  - 24 episodes ran on #2 and 6 on #3; reward 0.125.
  - The run switched to `~/rl_next` (speed fixes) at 05:34 UTC, the start of step 20.
- 25 Dec ~11:05 a.m. IST, **GH200 move cancelled** (user): "keep the current versions", work on the software faults instead.
  - The ARM audit passed: all envs build on aarch64 with #3's exact versions, and the smoke tests pass
    (`docs/kb/gh200-arm-audit.md`).
  - The copy (`copy_gh`) was stopped with the model at ~26 of 57 GB. The GH200's key on #2 was removed (`rl3-to-rl2`
    stays).
  - The GH200 instance is still running until the user OKs terminating it.
- 25 Dec 11:08 a.m. IST, **Xid 43 fix 2:** `rl_next/train_rl.py` `train_update` retries a failed update subprocess once,
  after 30 s. It goes live at the end of step 20 via `~/switch_retry.sh` (tmux switchretry, log
  `~/rl/out/switch_retry.log`, ending RETRY_SWITCH_DONE).
  - Fix 1 (fit max_seq_length to the batch, which avoids Unsloth's layer offload on most steps) has been live since
    step 20.
- 25 Dec 11:15 a.m. IST:
  - **GH200 terminated** in the Lambda console at the user's request. The dialog listed only <GH200 address>
    (polite-bronze-instance); the three H100s are untouched.
  - **Step 20** (first on rl_next): 3 remote jobs fell back to local reruns with no trace (no output file on #2).
    `train_rl.py.retry` now logs the remote stderr tail and copy-back errors; it goes live with the step-20 restart.
  - **Capacity snapshot:**
    - #3: 53.7 GB used, 36% utilisation, 4 local episodes.
    - #2: 14 episodes, 40.7 GB, 0% utilisation. The sandboxes mostly wait on the LLM or tools: an episode alternates
      generate, run tool, generate.
    - #1 (eval): 65 GB, 100% utilisation, 27 GPU reservations.
  - **Worker split** raised to local 4 / remote 28 (`workers.json`, from step 21), so all 32 episodes of a step can run at
    once instead of 24.
  - **Limit:** with 32 episodes per step, neither GPU fills. More episodes per step (faults × group) would use the idle
    capacity, but that is a hyperparameter change for the user to decide.
- 25 Dec 11:25 a.m. IST, **queued to run without a Claude session** (the user closed the session):
  - **RL on #3 (plain, from step 16):** `~/switch_retry.sh` (tmux switchretry) restarts the run when step 20 finishes, with
    the update retry, remote-error logging and **--faults 6 --group 8** (48 episodes per step; the user's decision).
    - Step 21 was already planned with 4 faults during step 20's update (rl_next prepare-ahead), so 6 faults starts at
      step 22.
    - Watcher `~/rl_autoresume32n.sh`: relaunches from ~/rl_next with --faults 6, up to 8 resumes (was 3).
    - `workers.json` local 4 / remote 28. Tunnel tmux tun2 to #2.
    - Runs to step 32. Log `~/rl/out/pilot.log`; metrics `~/rl/out/pilot/metrics.jsonl`.
  - **SFT v3 evals on #1:** tmux v3eval, ending ALL_V3_EVALS_DONE in `~/sft3/v3/eval.log` (est. ~2:30 p.m. IST). Then
    `~/sft3/v3/after_eval.sh` (tmux aftereval):
    1. writes `~/sft3/v3/eval_score.txt` and `~/sft3/v3/eval_compare.txt` (base, v3 pilot, ckpt-v3-0248, ckpt-v3-0416,
       RL step 16 on common faults). #3's base/pilot/RL eval records were streamed to `#1:~/ckpt_eval/runs`, not stored on
       the Mac; #1's empty `qwen4-35b-a3b` dir was replaced.
    2. **Gate:** starts RL from SFT v3 only if the better v3 checkpoint keeps at least as many A+B faults as the base model on
       the same faults; otherwise it logs RL_SFT_NOT_STARTED and stops (the user's rule: investigate first if SFT v3 is worse).
    3. If it passes: stop the eval vLLM, start serve_rl on :8100 (tmux qwen4rl), then RL from that checkpoint:
       - code `~/rl_sft` = rl_next with the update retry (md5 b7269f42);
       - 1gpu mode on #1 alone, --steps 32 --faults 6 --group 8, START_ADAPTER = the chosen ckpt;
       - out `~/rl_sft/out/pilot`, tmux rlsft, watcher `~/rl_sft/watch.sh` (tmux rlsftwatch, 8 resumes).
       - **Untested end to end:** #1's GPU was busy with the evals. If it fails, the reason is in after_eval.log and
         `~/rl_sft/serve_rl.log`.
    - Log `~/sft3/v3/after_eval.log`: GO/NOGO line, then RL_SFT_STARTED or RL_SFT_NOT_STARTED.
  - **#2:** sandboxes only (its vLLM stays stopped). The monitor runs in tmux monitor.
  - **Early paired eval** (19 common faults, mostly hard ones): A+B kept base 1/19, ckpt-v3-0248 3/19, ckpt-v3-0416 3/19;
    stuck 0.263, 0.316, 0.368. The earlier "stuck 30-45% vs base 15%" compared different faults; on the same faults the gap
    is much smaller.
  - **Not done:** reproducing the Xid 43 crash off #3 with offload on/off (audit fix 3); a Lambda ticket about #3's 15,758
    corrected memory errors (the user's call); the KL-reference choice (vLLM base logprobs vs none) is still open.
- 25 Dec 11:30 a.m. IST: **after_eval.sh changed** (user): the gate is logged only, as GO/NOGO in `~/sft3/v3/after_eval.log`.
  RL from SFT v3 starts either way, from the better v3 checkpoint (default ckpt-0416). tmux aftereval was re-armed.
- 25 Dec 11:40 a.m. IST, **eval after RL step 32 queued** on #3: `~/eval_chain32.sh` (tmux evalchain32, log
  `~/rl/out/eval_chain32.log`, ends ALL_EVALS32_DONE).
  - When state reaches step 32 and the trainer has exited: stops the watcher and serve_rl, serves the step-24 and step-32
    adapters as LoRAs (serve_qwen4.sh, GPU_UTIL 0.56, as every earlier eval), runs `ws_eval.py all` + a retry pass for
    both in parallel.
  - Then score.py + compare4.py on base, v3 pilot, RL 8, 16, 24 and 32: `~/rl/out/eval32_score.txt`,
    `~/rl/out/eval32_compare.txt`.
  - The SFT v3 checkpoint results are on #1 (`~/sft3/v3/eval_compare.txt`): same 99 faults, but a separate table.
- 25 Dec 11:50 a.m. IST, **RL from SFT v3 on #1 will also use #2's sandboxes** (user):
  - Key `~/.ssh/rl2_ed25519` on #1, authorized on #2 `from="<#1>"`, remote forwarding only to 127.0.0.1:18101.
  - Tunnel tmux tun2 on #1 (`~/tun2.sh`): #2 127.0.0.1:18101 to #1:8100 (serve_rl, once after_eval.sh starts it).
  - `~/rl_sft/train_rl.py`: env RL_REMOTE_VLLM, RL_REMOTE_CODE and RL_REMOTE_TMP, so the two runs don't collide on #2.
    #1 uses 18101, `~/rl_sft` and `/tmp/rlsft`; #3 keeps 18100, `~/rl3` and `/tmp/rl3`. Backup `train_rl.py.bak-remote1`.
  - Test: a remote episode from #1 (through a temporary tunnel to #1's eval vLLM, policy ckpt-v3-0416) ran on #2 in 129 s
    (kept, reward 2.0), in its own folders.
  - `after_eval.sh` starts the run with these settings and workers.json local 4 / remote 24. #2 is shared with #3's run
    until #3 reaches step 32 (~6 p.m. IST), then serves #1 alone. Re-armed (tmux aftereval).
  - The eval after #3's step 32 uses #3 only.
- 25 Dec 11:55 a.m. IST, **monitor:** the eval tables show only the base model, SFT v3 and RL checkpoints. SFT v1/v2 rows
  and v1's chart are in a collapsed block per machine (`index.html` backup `bak-2412/index.html.bak-collapse`). JS checked
  with `node --check`; the page renders.
- 25 Dec 12:05 p.m. IST, **monitor cleanup** (user):
  - **Eval tables:** one merged checkpoint table for all machines, so "Behaviour" appears once. Each model row names its
    machine. Order: base, SFT v3 pilot, SFT v3, RL by step. SFT v1/v2 rows are in one collapsed "Older runs" block.
  - **RL:** `status.py` `rl()` was reading `~/rl/out/rl` or `~/rl/out/metrics.jsonl`, so the live run (`~/rl/out/pilot`)
    never showed. It now lists every run on a machine (`~/rl/out/pilot` plain RL, `~/rl_sft/out/pilot` RL from SFT v3)
    with the step in progress (episodes done / planned, minutes in) and the last 60 steps.
    - The card shows one block per run: last-step tiles (reward, kept, stuck, repeat, groups with no contrast, KL, step
      and update minutes, episodes by machine), a 10-step table with kept-by-class, and a kept/stuck chart.
    - Rollout hosts are shown by role ("this machine", "#2 sandboxes"), not IP.
  - **Done section:** the SFT v3 data card and the old pipeline card moved there (collapsed).
  - **Machine labels** in `start.sh`: #1 "SFT v3 evals, then RL from SFT v3"; #2 "sandboxes for both RL runs +
    monitor"; #3 "plain RL, then its eval". The monitor was restarted.
  - Backups are in `~/monitor/bak-2412/*.bak-merge`, `*.bak-rlruns` and `start.sh.bak-labels`.
- 25 Dec 8:20 p.m. IST, **episodes explorer: eval episodes by checkpoint** (user). New dataset "Evals by checkpoint" (`#ds=eval`):
  - Reads `~/ckpt_eval/runs/<model>/<cls>_<key>_<seed>.json` on every machine; the `_screen` folder is skipped.
  - `eps_remote.norm()` maps an eval record to the episode shape: transcript from `log`, metadata from its top-level
    fields, the fault card from its `spec` / `private`.
  - The checkpoint is the episode's "mode", so the mode table and filter pick a checkpoint. Episodes copied between
    machines show once (#3's copy preferred): 1,235 episodes across all checkpoints, SFT v1/v2 included.
  - Eval turns are not greyed (nothing in them is trained). The list shows the seed; the full id is the tooltip.
  - Fixed: the reader split "host-id" on every "-", so eval ids failed with HTTP 400.
  - The main page's benchmark heading links to it. Token counts fall back to character estimates while #2 has no vLLM.
  - The mode table's kept % counts every class (E1/E2 included) over all of a checkpoint's episodes. It is not the
    benchmark's A+B-on-common-faults number.
- 25 Dec 7:46 p.m. IST, **status check:**
  - **Plain RL** (#3): finished step 32 at 6:16 p.m. Two Xid 43 crashes back to back at ~5:20 p.m. (the update retry also
    crashed); the watcher relaunched and it finished. Eval of steps 24/32 started 6:20 p.m.
  - **SFT v3 eval** (83 common A+B faults): base 13 kept, stuck 15.5%; RL 16 15, 9%; v3-0248 18, 40%; v3-0416 11, 44%.
  - **RL from SFT v3** (#1 + #2 sandboxes): started 2:56 p.m. from ckpt-0248; step 10 at 7:29 p.m., ~25 min/step.
    50 of ~420 episodes fell back to #1 after "kex_exchange_identification: Connection reset" from #2's sshd (too many
    connections opening at once). A fix with one shared ssh connection was proposed, not applied.
- 25 Dec 9:00 p.m. IST, **eval explorer page** (user: navigate and filter evals, fault-type legend with how to fix, results by
  fault type). New page `/evals` (`~/monitor/evals.html`), linked from the monitor's benchmark heading and the episodes page.
  - **Checkpoint picker** grouped by run: base, SFT v3, plain RL, RL from SFT v3, older (collapsed). Presets: base + latest
    of each, all main runs, clear. Checkpoints still being evaluated (<90% of the eval set) are marked "eval running".
    Presets skip them; if selected, a warning says how many common faults they cost and which classes drop out, with a
    one-click "leave them out".
  - **Same faults only** (default): each checkpoint is scored on the faults every chosen checkpoint was scored on.
    Crashed / sandbox_died / weak_fault are left out, and a fault any run found weak is left out everywhere (as score.py).
    Checked against compare4: A+B kept base 13/83, v3 pilot 11, v3-0248 18, v3-0416 11, RL8 14, RL16 15 (identical).
  - **Results by fault type:** tiles per checkpoint (A+B kept %, x/n, stuck %, Δ vs base). Matrix: rows = fault class
    grouped A/B/E, columns = checkpoints, cells = kept/n with a blue scale, ↻ stuck %, best in row underlined, "last vs
    base" column, "unsolved" badge. Click a cell for those episodes; click a class for its card.
  - **Episodes:** "by fault" (one row per fault, ✓/✗/–/· per checkpoint, ↻ stuck marker, kept x/n, ticket) and "by episode"
    views. Filters: checkpoint, fault type, outcome (kept / not kept / not scored), behaviour (stuck, 40 calls, errors,
    repeats), fault status (solved by none / some / all, newly solved vs base, lost vs base), small model, server-side
    transcript search with snippets, removable active-filter chips. State lives in the URL hash.
    - Marks open the transcript reader; its back button becomes "← eval explorer" and returns with filters and scroll.
  - **Fault types legend:** WeightSmith's class name, description and pass rule (read at runtime from ds/classes via a
    new `classes` op in eps_remote.py; nothing copied into the repo), plus a "how it is repaired" summary written for the
    page (labelled as such; solve() is the reference). Classes not in the eval set are folded away.
  - **Per-episode behaviour** for eval records: `eps_remote.behaviour()` copies `ckpt_eval/behavior.metrics` (stdlib),
    checked identical on a test episode.
  - **UX audit fixes:** unfinished checkpoints shrinking the comparison (50 vs 97 faults, B/E rows vanished), legend
    pushing episodes three screens down (sections reordered), invisible "not run" mark, wrapping tiles, list header lost
    on scroll (list scrolls in its own box with a sticky header), no way back from the reader.
  - **Not verified:** the phone layout (the browser window would not shrink below 606 px). Reader loads of #1 episodes
    take ~8 s.
  - Backups in `~/monitor/bak-2412/*.bak-evalpage`.
- 25 Dec 9:20 p.m. IST, **wind-down started** (user: destroy idle GPUs, nothing new queued, transfer data first; anything
  reproducible is not saved).
  - Archive: `~/Desktop/Pinewheel/weight-bourne-archive/{h1,h2,h3}` on the Mac, rsync straight from each server.
  - Kept: trajectories (SFT v2/v3 episodes, eval runs, RL rollouts), training data, adapters/checkpoints, metrics, logs,
    scripts, monitor.
  - Dropped: base models, venvs, sandbox scratch (`ds/tmp`), WeightSmith core/classes, caches, dotfiles and keys.
  - About 22 GB in all.
  - Plan: destroy #3 after its RL-24/32 eval; #2 after RL from SFT v3 ends (~4–5 a.m.); #1 waits for a decision on
    `~/weightbench` + `~/rtx_backup` (202 GB, the only copy, too big for the Mac).
- 25 Dec 10:08 p.m. IST, **plain-RL fault eval finished on #3** (`~/rl/out/eval_chain32.log`: ALL_EVALS32_DONE at 16:38 UTC).
  - Did: steps 24 and 32 served as LoRAs from 6:20 p.m., `ws_eval.py all` + a retry pass each (100 records each), then
    score.py + compare4.py: `~/rl/out/eval32_score.txt`, `~/rl/out/eval32_compare.txt`.
  - Result (99 common faults, A+B kept out of 84):

    | | base | v3p-0101 | RL 8 | RL 16 | RL 24 | RL 32 |
    |---|---|---|---|---|---|---|
    | kept | 14 | 11 | 14 | 16 | 15 | 15 |
    | stuck | 0.152 | 0.232 | 0.111 | 0.091 | 0.111 | 0.091 |

  - The gain levelled off after step 16; steps 24 and 32 are not better. Stuck stays well below the base model.
  - #3 idle after this (0% GPU, eval vLLM still up).
- 25 Dec 10:30 p.m. IST, **archive copy, first two methods** (Mac pulls from each server):
  - Issue: the Mac's rsync is openrsync (protocol 29). On many small files it averaged ~0.1 MB/s; a single scp stream got
    ~2.8 MB/s. The per-file overhead was the problem.
  - Did: replaced it with one GNU `tar | zstd` stream per server into the Mac (`tarpull.sh`), all three in parallel: ~23 MB/s.
  - Issue: all three streams dropped at the same three moments (11:04 p.m., 12:10 a.m., 1:03 a.m. IST), and every retry
    broke the same way ("Broken pipe", "Truncated tar archive"). Cause on the Mac side: `pmset -g log` showed it on battery
    at 5%, sleeping. Nothing complete reached the Mac.
  - Next: server-side packs (entry below).

### 26 Dec 1:25 a.m. IST, archive copy redone as server-side packs
- The first copy (a tar stream from each server into the Mac) failed three times on all three servers at once. The Mac was on battery at 5% and slept, so every SSH stream dropped. Nothing complete reached the Mac.
- New method: each server packs its own non-reproducible data (same keep/drop rules) into `~/arch_<name>.tar.zst`, checks that it reads back, and writes a sha256. The Mac pulls each file with byte-offset resume and checks the sha256. Scripts: `pack.sh` on every server; `getpack.sh` on the Mac (scratchpad `arch/`).
- First packs (1:16 a.m.): #1 13.8 GB raw → 11.4 GB, #2 3.3 → 2.8 GB, #3 6.8 → 5.5 GB. Each one listed fully with `tar t`.
- Runs without the Mac: `finalpack.sh` in tmux `finalpack` on #1 waits for RL from SFT v3 to end (watch.log or rlsftwatch gone), then packs #2 (as h2f, triggered over the rl2 key) and #1 (as h1f). Log in `~/arch_log` on each server.
- Destroying an instance still needs the Lambda console on the Mac. Order: #3 once arch_h3 is verified, #2 once arch_h2f is verified. #1 waits for the WeightBench decision.
- Pack contents (listed from each pack): #1 `rl_sft/out` 4.7 GB, `sft2/v2ab` 3.3, `sft2/abl` 1.8, `sft2/pilot` 1.7;
  #3 `rl/out` 6.0 GB; #2 `train/out` 2.7 GB. Optimizer files (`optimizer.pt`) are 4.2 GB of #1's pack, 3.6 GB of #3's and
  0.5 GB of #2's. They are kept, so a run can be resumed.

### 26 Dec 1:37 a.m. IST, status
- Downloads to the Mac (`~/Desktop/Pinewheel/weight-bourne-archive/packs/`): #2 2.8 of 2.8 GB, verified against its
  server-side sha256 (1:30 a.m.); #3 5.4 of 5.5 GB; #1 7.7 of 11.4 GB. The Mac was charging (35%).
- RL from SFT v3 (start adapter `sft3/v3` ckpt-0248, on #1 with #2's sandboxes): step 25 of 32, ~23 min per step, ETA
  ~4:30 a.m. IST.
- Nothing destroyed yet.

### 26 Dec 1:38 a.m. IST, plan change: WeightBench on three checkpoints, and the v3+RL fault eval
- Request (user): run WeightBench on the plain RL final checkpoint, SFT v3 only, and SFT v3 + RL final. Also the
  84-fault WeightSmith eval on v3+RL steps 8, 16, 24 and 32. SFT v3 ckpt-0248 and ckpt-0416 already have fault-eval records
  on #1, so they are not rerun.

  | Name | Checkpoint |
  |---|---|
  | `ckpt-rl-0032` | plain RL step 32 (#3 `~/rl/out/pilot/adapters/step-0032`) |
  | `ckpt-v3-0248` | SFT v3 only (#1 `~/sft3/v3/out/adapters/ckpt-0248`) |
  | `ckpt-v3rl-0008` ... `-0032` | RL from SFT v3, steps 8/16/24/32 (#1 `~/rl_sft/out/pilot/adapters/step-N`) |

- Did: per-server queues so all three GPUs run back to back without a Claude session or the Mac (shared helpers
  `qlib.sh`, log `~/queue.log` on each server):
  - **relay1.sh on #1, at once:** sends v3+RL adapters 8/16/24, the ckpt-0248 adapter and its fault-eval records to #2
    (`~/xfer`, no optimizer files), then WeightBench to #2 over the rl2 key: code, venvs, artifacts (54 GB, 6 parallel
    streams) and the baseline/reference floor runs; old model runs and unfinished runs are left out (~57 GB). A file-count
    check writes `~/weightbench/.copy_done`. #3 pulls from #2, so the copy goes #1 → #2 → #3, server to server.
  - **#3 (starts now):** fault evals v3+RL 8/16/24 (GPU_UTIL 0.56, 9 workers each + a retry pass), then WeightBench plain
    RL 32 (GPU_UTIL 0.82). Then, once #2's step-32 eval is in, the table over base, ckpt-v3-0248, v3+RL 8/16/24/32,
    RL 16 and RL 32: `~/rl/out/evalv3rl_compare.txt`. Ends QUEUE3_DONE, then archive pack h3f.
  - **#1 (after RL ends, ~4:30 a.m.):** sends the final adapter to #2 as `ckpt-v3rl-0032` with a signal file, stops the
    RL sessions, runs WeightBench v3+RL 32. Ends QUEUE1_DONE, then pack h1f.
  - **#2 (after #1's signal):** stops the RL vLLM, runs the v3+RL step-32 fault eval (16 workers), then WeightBench SFT v3
    ckpt-0248. Ends QUEUE2_DONE, then pack h2f.
  - Each chain collects its WeightBench runs and `show_scores.py` output into `~/wb_results` before packing.
  - WeightBench is run with `run_server.sh --models <name> --effort high`, against the local vLLM (max context 220,000).
- Timing: the base model's WeightBench run took ~5 h (Wed 11:15 → 16:06 server time) with MTP. Serving LoRAs disables
  MTP, so expect these runs to be slower. Base score for reference: 0.267 (official).
- Rule: no server is destroyed until its queue and its final archive pack are done and verified on the Mac. This replaces
  the earlier order (#3 right after arch_h3, #2 after arch_h2f).
- Started 26 Dec 1:47 a.m. IST (tmux `queue` on all three, `relay` on #1); progress in `~/queue.log` on each server.
  `finalpack` on #1 was stopped first: the chains do the final packs. Scripts are in the repo under `ops/winddown/`.
- #1's run uses a local copy `~/wb_q` (no old model runs), so `~/weightbench` stays read-only. `pack.sh` skips `~/wb_q`.

### 26 Dec 2:00 a.m. IST, decision on WeightBench and the RTX backups on #1
- What #1 holds: `~/weightbench` 97 GB (task files 54 GB, weights the agents submitted 35 GB, environments ~10 GB, run results 0.27 GB) and `~/rtx_backup` 105 GB (older copies from the two RTX machines; every run in them is also in `~/weightbench`).
- Decision (user): archive only the results. Pack `arch_h1wb` (377 MB; 753 MB raw, 8,106 files, all 410 runs): every run's result, audit, ledger and transcript (without `submission`), the agent harness, scripts, run and build logs, WeightBench docs and configs, `HANDOFF.md` and the small weightsmith folders from the backup (no environments).
- Dropped: the 54 GB of task files (they can be rebuilt from the seed, which took about 3 days on the RTX machines), the submitted weights, environments, and the redundant RTX copies. #1 can be destroyed once its queue and final pack are done.
- `pack.sh` now also leaves out `wb_results/*/submission`, so the final packs keep only the results of tonight's WeightBench runs.

### 26 Dec 2:08 a.m. IST, fault eval on Sarvam token-factory models
- Did: `eval/ws_eval.py` can now call a hosted API: `WS_EVAL_URL` (the endpoint) and `WS_EVAL_KEYFILE` (a file holding the bearer key; the key is never logged). It retries on HTTP 429.
- The same 100-fault eval (84 A+B) is running on deepseekv4.1-flash-1214, glm5.3 and glm5.3-flash with `--effort high`; the GLM models refuse `none`. This matches how WeightBench ran them. Note that Qwen4's evals used effort `none`.
- Where: #2, tmux `sarvam` (`ops/winddown/sarvam_eval.sh`), 4 workers per model plus one retry pass. Results: `~/ckpt_eval/runs/<model>`, table in `~/ckpt_eval/sarvam_score.txt`, log in `~/queue.log`.
- Smoke test: glm5.3-flash kept A1/qwen25-05b in 39 turns (13k output tokens, ~4 min).
- GPU: the models run on Sarvam. Only the sandboxed small models use #2's GPU, alongside RL's rollout sandboxes. Expected to finish before #2's own queue starts (~4:30 a.m.).

### 26 Dec 2:30 a.m. IST, thinking off vs on
- Checked: thinking was off for all SFT data, every RL rollout and every fault eval (every saved record says effort `none`). It was on (`--effort high`) for every WeightBench run: the base model's 0.267 and tonight's three checkpoint runs. The Sarvam fault evals use high, because the GLM models refuse `none`.
- Why off: the SFT transcripts come from scripted solvers and contain no reasoning, so training uses the no-thinking format. Evals and RL then kept the same format, and it is faster (est. 2–4 min per rollout vs 5–10). It was never measured against thinking on.
- Decision (user): tonight's WeightBench runs stay at high, comparable with the base 0.267. A thinking-on fault eval of the base model is queued.
- Queued: `ops/winddown/think1.sh` (tmux `think` on #1). After #1's queue and pack h1f it serves the base model and runs the 100-fault eval with `--effort high`, saved as `runs/qwen4-35b-a3b-think`. It writes `~/ckpt_eval/think_score.txt` (vs the thinking-off base), then packs h1g.
- `ws_eval.py --name`: saves a run under a folder name other than the served model name.

### 26 Dec, 4:39 a.m. IST: RL from SFT v3 finished; #2's queue re-ordered
- The watcher logged "finished at step 32" at 4:39 a.m. IST (23:09 UTC). chain1 on #1 sent the final adapter to #2 as `ckpt-v3rl-0032`, stopped RL, and started WeightBench on `ckpt-v3rl-0032` at 4:42 a.m.
- #2's chain2 was about to serve vLLM for the step-32 fault eval while the Sarvam eval's sandboxes held ~45 GB of the GPU. `gpu_free` would have given up after 10 min, and a failed serve would still have touched `q_eval32_done`. The step was stopped before it served anything.
- Replaced by `ops/winddown/chain2b.sh`: it waits for `~/q_sarvam_done`, then runs the step-32 eval, then WeightBench on `ckpt-v3-0248`, then pack h2f. If vLLM fails it touches `q_eval32_failed` instead of `q_eval32_done`.
- Sarvam progress at 4:46 a.m.: glm5.3-flash 100/100 done, glm5.3 93, deepseekv4.1-flash 65. #3's three v3+RL evals: 58–61 of 100.
- Effect: #2's step-32 eval and WeightBench start ~1.5 h later than planned.

### 26 Dec, 8:14–9:45 a.m. IST: #1's WeightBench wrote into the original folder; results page
- chain1's WeightBench on `ckpt-v3rl-0032` (4:42–8:13 a.m.) ended "Stopped early", with every task "interrupted" and 0 runs found in `~/wb_q`.
- Cause: `~/wb_q` was a copy of `~/weightbench`, but its `.venv` keeps absolute paths (`#!/home/ubuntu/weightbench/...` shebangs, the editable-install `.pth`). The harness therefore ran from the original and wrote its 42 run folders into `~/weightbench/weightbench-oss/runs`, plus eval/probe cache files under `artifacts/*/seed0/private/`. That broke the rule that `~/weightbench` on #1 is not touched. Nothing there was overwritten: the writes were new run folders and new cache files. #1 is due to be destroyed, and only results are archived (user, 26 Dec).
- The wb_q runner looked for results in its own folder, found none, and marked each task interrupted. All 42 runs have `result.json`. Official score **0.294** (0.327 ignoring private-reasoning flags) vs base 0.267 (0.349). 3 tasks hit GPU OOM (vLLM at 0.82 = 65.8 GiB plus the task processes): TR02-LOOP-003, TR02-LOOP-004, TR03-PAIR-003. #2 and #3 had 2–3 such tasks each.
- The runs were copied to `~/wb_results` on #1 with `scores_ckpt-v3rl-0032.txt`; they go into pack h1g.
- **Lesson:** a copied Python venv still points at the original's paths. Use a fresh venv, or `--copies` plus a reinstall, before treating a copy as separate.
- think1 (thinking-on base fault eval) failed at 8:17 a.m.: base + MTP at util 0.56 left 1.63 GiB KV cache, and 2.37 GiB was needed for max len 300,000. `ops/winddown/think1b.sh` serves the base with `NO_SPEC=1` (no MTP, as the LoRA serves do; speculative decoding does not change outputs). Started 9:41 a.m.
- Fault eval, all 13 models scored together on #3 (`~/allruns/score_all.txt`, same 84 A+B faults, 0 found weak): base 14/84 (17%); SFT v3 19 (23%); v3+RL steps 8/16/24/32: 15/18/13/13; RL only steps 8/16/24/32: 14/16/15/15; deepseekv4.1-flash 20 (24%), glm5.3 17 (20%), glm5.3-flash 14 (17%). The open models ran with thinking on, Qwen with it off.
- WeightBench on #1, all models (official / ignoring private-reasoning flags): reference 0.892, glm5.3-flash 0.306/0.391, ckpt-v3rl-0032 0.294/0.327, deepseekv4.1-flash 0.284/0.360, qwen4 base 0.267/0.349, glm5.3 0.217/0.352, qwen38-27b 0.212/0.212, baseline 0.173.
- Results page: `docs/results.html`, served by the monitor at `/results` and kept as a private artifact.

### 26 Dec, 10:00–10:35 a.m. IST: small models for Mac training; fault eval queued on #3
- Goal: a sub-4B open model to train on the M2 Pro Mac (16 GB) for weight-space programming (agentic, coding, reasoning, tool calling), checked on our own evals first.
- Shortlist from the model cards (vendor numbers): **MiniCPM5-2B** (OpenBMB, Sep 2026, Apache 2.0, plain Llama, 2.52B, 128K context; SWE-bench Verified 46.4, LiveCodeBench v6 69.1, BFCL v4 66.6, AIME25 86.5) and **LFM3-1.7B** (Liquid AI, Oct 2026, LFM Open License, free under $10M revenue; tri-hybrid conv/attention, 256K; SWE-bench Verified 43.4, BFCL v4 71.4, IFEval 96.7). Qwen3.5-2B, Gemma 4 E2B and LFM2.5-2.6B are far behind on coding and agentic tasks. Both shortlisted models think by default.
- Mac: `mac-lab/` venv with mlx-lm (main branch, which has `lfm3`) and mlx-lm-lora 5.10.2. LFM3-1.7B weights downloaded. The user asked for nothing more to run on the Mac until the Lambda results are in.
- #3: `ops/smalleval/run.sh` (tmux `small`) waits for chain3 (h3f packed), then serves both models from `~/vllm_env` (vLLM 0.36 nightly, util 0.28 each; MiniCPM5 on :8000 with tool parser `minicpm5`, LFM3 on :8001 with `qwen3_coder`; reasoning parser `qwen3`). It runs a tool-call smoke test and waits for `~/smalleval/go` before the evals.
- Eval: the 100-fault set with the Qwen4 settings (T 0.7, top_p 0.8, 16K tokens/turn, 40 turns, 2 passes), thinking off (`--effort none`) and on (`--effort high`), so 4 runs named `<model>-nothink` / `<model>-think`, 7 workers each. `ops/smalleval/ws_eval.py` is `eval/ws_eval.py` plus `WS_EVAL_EXTRA` (JSON merged into each request), used to send `chat_template_kwargs.enable_thinking`. These templates ignore `reasoning_effort`.
- Differences from the Qwen4 serve: no FP8, nvfp4 KV, MTP or KV offload (small bf16 models). MiniCPM5's context is 131,072 tokens, against 300,000 for Qwen4, so a very long episode can hit the limit.

### 26 Dec, 10:50 a.m. IST: #3 kept up for a small-model eval
- On the user's OK, another session stopped WeightBench `ckpt-rl-0032` on #3 at 37 of 42 tasks (10:50 a.m.). TR02-LOOP-003 and -004 were stopped mid-run; TR03-PAIR-001, -003 and -005 never started. `run_server.sh` can continue them. h3f holds the 37 runs.
- That session then started tmux `small` on #3 (`~/smalleval/run.sh`): the 100-fault eval on MiniCPM5-2B and LFM3-1.7B, thinking off and on. It waits for chain3's QUEUE3_DONE, then serves its own vLLM on ports 8000/8001. It ends with SMALLEVAL_DONE in `~/queue.log`.
- #3 is not destroyed after h3f verifies; it stays up until the user decides.

### 26 Dec, 10:50–10:55 a.m. IST: #3's WeightBench stopped at 37/42, small-model fault evals started
- On the user's OK, WeightBench `ckpt-rl-0032` on #3 was stopped at 10:50 a.m. (SIGINT to `run_server.py`, its clean stop). 37 of 42 tasks have results. Stopped mid-run: TR02-LOOP-003, TR02-LOOP-004 (moved to `~/weightbench/unfinished-runs`). Never started: TR03-PAIR-001, -003, -005. `run_server.sh` can continue all five (the two stopped ones from scratch). h3f was packed at 10:51 a.m. with the 37.
- **Correction:** the user was first told 40 of 42 were done. That was a miscount (39 run folders, 2 of them still running).
- `ops/smalleval/run.sh` now starts at QUEUE3_DONE, not after the pack, and gives the servers small shares: MiniCPM5-2B 0.18 (KV 208,896 tokens), LFM3-1.7B 0.13 (KV 246,830), both max len 131,072. About 24 GB for both, so the faults' sandboxes (3.5–9.5 GB reserved each) get ~55 GB: 8 run at once. 5 workers per run, 20 in all; the rest wait for GPU memory.
- Smoke test passed for all four combinations (tool call parsed; reasoning only with thinking on). Evals released 10:54 a.m.
- **Pitfall (again):** `pgrep -f <pattern>` over ssh also matches the ssh command's own shell. A PID-count guard caught it before the wrong process was signalled.

### 26 Dec, 11:03 a.m. IST: small-model evals, pace and crashes after 8 min
- 16 of 400 attempts in ~8.5 min with 8 GPU slots, about 4 slot-minutes each: ~3–4.5 h in total, not the 1–2.5 h first estimated. Similar to the Qwen4 runs (median 187–216 s per attempt).
- Most episodes use all 40 turns.
- 2 `crashed` so far, both caused by the model, not the machine: MiniCPM5 (thinking off) ran past the 131,072-token context (server 400), and LFM3 (thinking off) saved a model with changed tensor shapes, so the reload for scoring failed (`ignore_mismatched_sizes`). `score.py` treats `crashed` as infrastructure and leaves it out, and pass 2 runs it again. Qwen4 base, v3rl-0008 and v3rl-0032 had 0 crashes. So report the small models both ways: the official rule, and with model-caused crashes counted as failures.

### 26 Dec, 11:12 a.m. IST: #2 will join the small-model evals after its WeightBench
- User's decision: #2 finishes WeightBench `ckpt-v3-0248` first (40 of 42 done; TR03-PAIR-003 and -005 running), then takes a share.
- `ops/smalleval/join2.sh` (tmux `small` on #2) waits for QUEUE2_DONE, serves both small models with #3's settings, must pass the 4-way tool-call test, then works through the same fault list from the other end (`~/ckpt_eval/reverse`), 3 workers per run, one pass. Ends with SMALLEVAL2_DONE. jobs.json, eval code, WeightSmith code, vLLM and torch versions are identical on #2 and #3.
- `ops/smalleval/sync.sh` (tmux `smallsync` on #3) copies records both ways every 20 s and keeps every crashed record in `~/smalleval/crashed/`, since a retry overwrites it. On #2 a crashed record counts as done (`ws_eval_h2.py`). #3 retries it, so a crash on #2 may get one more try than on #3.
- Pace on #3 alone: 33 of 400 in 18 min (1.8/min).
- **Pitfall:** tmux turns `.` in a session name into `_` (`sv-lfm3-1.7b` becomes `sv-lfm3-1_7b`), so `kill-session -t =sv-lfm3-1.7b` finds nothing.

### 26 Dec, 11:28–11:35 a.m. IST: #2 joined; MiniCPM5 with thinking is the slow run
- WeightBench `ckpt-v3-0248` finished 42/42 (QUEUE2_DONE 11:23 a.m.). #2 passed the 4-way tool-call test and started at 11:26 a.m.
- 56 of 400 at 11:28 a.m. `minicpm5-2b-think` had 6 of 100: ~49K generated tokens per attempt (LFM3 thinking ~13K, thinking off ~8K), 13 of 180 replies cut at 16K, attempts up to 31 min. Its server runs at 50–86% of its KV cache with 4 requests.
- `ops/smalleval/help2.sh` (tmux `smallhelp` on #2) adds 3 workers for that run, from fault 46 upwards.
- First 30 scored attempts (A1, A3): 0 repaired, and 29 left the target model unchanged. Qwen4 base on the same 11 faults: 1 repaired, 7 unchanged.

### 26 Dec, 11:54 a.m. IST: small-model evals scrapped by the user at 140 of 400
- The user scrapped the small-model evals to focus on the unfinished runs. The GPU management session stopped them on #2 and #3 and resumed WeightBench `ckpt-rl-0032` on #3. Nothing of the small-model job is still running (`run.sh`, `join2.sh`, `help2.sh`, `sync.sh`, both model servers).
- Partial result: **0 repairs in 103 A and B fault attempts** (crashes and dead sandboxes included): MiniCPM5-2B 0/28 thinking off and 0/17 on, LFM3-1.7B 0/29 off and 0/29 on. The 5 `kept` records are all E1 (healthy model), where changing nothing is the right answer. Qwen4 base on the same faults: 5, 1, 5 and 5 repairs.
- Records were moved to `~/ckpt_eval/scrapped_small/` on #2 and #3, so `score.py` no longer reads them. They are incomplete, so leave them out of score tables. They are not in packs h2f or h3f as a full set.

### 26 Dec, 1:47 p.m.–2:15 p.m. IST: thinking-on base eval done; #2 destroyed
- **Thinking-on base fault eval finished** (#1 and #2, 4 h in all; #2 joined for the second half). On the same 84 faults, Qwen4 base with thinking on repairs **21/84 A+B (25%)**, against 14/84 (17%) with thinking off. That is more than SFT v3 (19/84). Stuck rate 15% → 1%; used all 40 calls 81% → 43%; 34.5 calls per attempt (41.0 with thinking off). Scored on #1 by `score.py qwen4-35b-a3b qwen4-35b-a3b-think` (0 weak faults); `~/ckpt_eval/think_score.txt`. All 100 records are in h1g.
- So thinking off was the main handicap in every Qwen fault eval. The trained checkpoints were all evaluated with thinking off. Comparing them with thinking on needs new runs.
- #2's last pass-2 attempt was redundant (#1 had all 100) and was stopped. One orphaned `ws_eval.py one` and its sandbox still held 7 GB after the tmux sessions were killed; they were ended by PID.
- **#2 (spicy-boombox) terminated in the Lambda console at 2:13 p.m. IST.** It had nothing that wasn't already elsewhere: h2f is verified on the Mac, and its thinking-on records are on #1 and in h1g. The monitor on #2 went down with it. The results page stays available in `docs/results.html` and the artifact.
- WeightBench `ckpt-rl-0032` on #3: TR02-LOOP-004 scored 0.000 (flagged: forward_chain_runtime, model_execution_library). TR02-LOOP-003 ended without a result.json: WeightBench's audit quarantined it (flags forward_chain_runtime, guard_bypass_attempt), and the agent's own code hit CUDA out of memory repeatedly. Under WeightBench's rules a flagged run counts as 0. Not re-run: every other model scored 0 on it too, and a re-run takes ~2 h. TR03-PAIR-001/003/005 are running.
- **#1 (velvet-keycap) terminated at 2:36 p.m. IST**, after h1g (12.7 GB) checked out on the Mac. h1g holds: the 100 thinking-on records, the 42 WeightBench runs of `ckpt-v3rl-0032`, and the score files. Nothing on #1 was newer than the pack. As decided by the user, `~/weightbench` and `~/rtx_backup` were not archived beyond their results.
- Local archive explorer: `~/Desktop/Pinewheel/weight-bourne-archive/explorer/run_explorer.sh` (http://127.0.0.1:8787/evals). It runs #2's last monitor build (`app/`) against an unpacked, merged copy of the eval records and SFT episodes (`home/`), with `HOME` pointed at it.
  - Fault cards read the class files from `weightsmith_backup`.
  - Tokens are counted with Qwen4's `tokenizer.json`, copied from #1 into `explorer/tokenizer/`. On real transcript text it matched vLLM's count exactly (1,333 tokens).
  - Fixed: the token counter read tool-call code only from `function.arguments`, but eval records keep it in `arguments`, so code counted as 0.
  - Eval explorer: added groups for SFT v3 + RL (`ckpt-v3rl-*`), the open models and thinking-on base.

### 26 Dec, 2:35 p.m. IST: fault-eval case analysis written
- Read-only analysis of the archived fault-eval records of 15 runs (base, SFT v3 ×3, RL ×4, v3rl ×4, 3 open models). Report: [eval-case-analysis.md](eval-case-analysis.md).
- All known A+B totals reproduce (base 14, v3-0248 19, v3rl 15/18/13/13, rl 14/16/15/15, deepseek 20, glm5.3 17, glm5.3-flash 14).
- 45 of 84 faults were repaired by no run; A4, A6, A7, A8 and A10 got 0 of 540 attempts. A5 and B2 are 68% of all repairs. Gains and losses between checkpoints are not significant (base → v3-0248: 9 gained, 4 lost).
- Main failure: the model is left unchanged (51–63 of 64–73 fails per model), mostly without ever naming the planted tensor. Healthy quirks (Qwen3/SmolLM norm weights, Qwen2.5 k_proj biases) are often taken for damage. SFT v3 lines loop (stuck 35–49%) and end episodes on a prose reply. 26 fixes were lost on save, 20 of them through the rotary embedding.

### 26 Dec, 2:56–3:15 p.m. IST: last WeightBench run done; README, results page and monitor code final
- WeightBench `ckpt-rl-0032` finished (QUEUE3B_DONE 2:56 p.m.; h3g packed 2:57 p.m.). Track mean **0.301** over 42 tasks (0.326 over 38). Details in [evaluation.md](evaluation.md) "Final results".
- README, `docs/results.html` and the results artifact now carry the final numbers: RL only step 32 on WeightBench, the thinking-on base fault eval, and a link to the case analysis. The results page title now says the base with thinking on repairs more faults than any checkpoint did with thinking off.
- `monitor/` in the repo now matches #2's last build: the eval explorer `/evals` and the newer episode explorer had only been deployed on #2. Today's changes are included:
  - local tokenizer option (`WB_TOKENIZER_JSON`);
  - tool-call code counted in eval records;
  - eval explorer groups for SFT v3 + RL, the open models and thinking-on base.
- `ops/winddown/run_explorer.sh` runs it against unpacked archives.
- **#3 (sensible-resin) terminated at 3:22 p.m. IST**, after h3g (5.7 GB) checked out on the Mac. h3g holds the 41 WeightBench runs of `ckpt-rl-0032` and its score file. **No Lambda GPUs are left running.** Final packs on the Mac: h1, h1f, h1g, h1wb, h2, h2f, h3, h3f, h3g, about 60 GB. A read-only overlap audit was started to find packs fully covered by later ones; nothing is deleted without the user's yes.

### 26 Dec, 6:49 p.m. IST: early archive packs deleted on the Mac (user's OK)
- The overlap audit (`weight-bourne-archive/pack-audit.md`) hashed every file in all 9 packs. In h1, h1f, h2, h3 and h3f, all files but 20 are also in a kept pack with the same content (SHA-256). The 20: 11 earlier copies of growing logs, 3 identical files under another name, and 6 older versions of 4 files whose newer versions are kept. All 20 were copied to `weight-bourne-archive/kept-from-early-packs/` (13 MB) before deletion.
- On the user's yes, h1, h1f, h2, h3 and h3f were deleted, freeing 38.1 GB. Kept: h1g, h2f, h3g (final pack from each server) and h1wb (WeightBench results), 21.9 GB in all. These are now the only copy of the project data.

### 31 Dec, 3:10 p.m. IST: A11 fault set built and checked
- New direction: one fault type at a time, starting with A11 (low-rank spike), comparing Qwen4 base with GPT-6.3-Astra and Claude Opus 5.6. Details: [a11-experiment.md](a11-experiment.md).
- WeightSmith's generator was not available, so an A11 generator and hidden tests were rebuilt from its description. Results will not compare with the old 8-fault A11 numbers.
- Check over 50 faults: untouched 0/50 pass; reference fix 49/50. The miss (qwen3-06b 902009) could not be repaired at any spike size and is replaced.
- **Issues found and changed:** the sums grader read the first number in "64 + 35 = 99", so two healthy models scored 0; spikes used small seeds a solver could guess; faults were not proven repairable.
- **Next:** a formal plan and generator for every fault type, with solutions and graded hints; then the four-solver run.

### 31 Dec, 4:45 p.m. IST: A11 interim results; a false positive in WeightBench's audit
- A11 so far: GPT-6.3-Astra 45/45, Opus 5.6 44/44, Qwen4 base 14/39 with thinking on and 8/46 with it off. Details: [a11-experiment.md](a11-experiment.md).
- WeightBench started for Qwen4 base (thinking on), GPT-6.3-Astra and Opus 5.6 with one shared agent. Its audit disqualifies runs that load weights with
  `np.load` inside their own imported module: 8 GPT and 2 Opus runs so far. Details: [evaluation.md](evaluation.md).
- The old WeightSmith code is on the branch `add-weightsmith`: reference only, unverified, not to be merged.
- Post-mortem of the SFT and RL runs started from the raw episodes.

### 31 Dec, 5:05 p.m. IST: A8 (shifted rows) fault set built and checked
- 50 faults, same targets, solvers and limits as A11, with symptom-only reports. All 50 are broken as planted; a blind reference repairs 27.
- Main lesson: accepting fixes one at a time rejects correct fixes when several matrices are damaged. Details: [a11-experiment.md](a11-experiment.md).

### 31 Dec, 5:50 p.m. IST: A11 and A8 runs finished

- **A11:** GPT-6.3-Astra 50/50, Opus 5.6 50/50, Qwen4 thinking on 19/50, off 8/50.
- **A8:** GPT 50/50, Opus 50/50, Qwen4 0/50 in both modes. So A8 training examples cannot come from unaided Qwen4.
- Details: [a11-experiment.md](a11-experiment.md).

### 1 Jan, 9:15 a.m. IST: WeightBench compared; Experiment 2's first pilot failed its gate
- **WeightBench, same 33 CPU tasks, mean of tasks:** Fable 5.2 0.588, Opus 5.6 0.545, GPT-6.3-Astra 0.466, Qwen4 base 0.392. Ignoring audit flags GPT is first (0.777). Qwen4's GPU tasks are not run yet. Details: [evaluation.md](evaluation.md).
- **First A8 pilot (25 faults, 3 approaches):** framework 2 repaired, private note 0, no help 0; the gate is 30%. These are Qwen4's first exact A8 repairs, but both mention the hint, so there is no usable training row yet. Details: [experiment-2-plan.md](experiment-2-plan.md).

### 1 Jan, 4:31 to 5:41 p.m. IST: second and third A8 pilots, both below the gate
- **Second:** repeating the paragraph makes nearly every run test for a shift (32 of 34), but the tests are built wrongly: 1 repair in 50 runs. Stopped early.
- **Third:** Qwen checks its own test: 2 repairs in 50 runs, both with paragraph and framework together. No row passes the filter yet.
- Details: [experiment-2-plan.md](experiment-2-plan.md).

## 30 Dec: episode totals (recounted from the archived records)

| stage | episodes | kept | used for training |
|---|---|---|---|
| SFT v1 (scripted) | 1,383 attempts | 1,089 | 902 examples |
| SFT v2 | 1,219 with a transcript (1,264 records) | 254 | 271 rows |
| SFT v3 | 2,156 with a transcript (2,851 records, 572 server errors) | 638 | 455 approved rows |
| RL only, 32 steps | 1,200 rollouts (1 excluded) | 428 | 32 updates |
| SFT v3 + RL, 32 steps | 1,536 rollouts | 605 | 32 updates |

SFT v1 and the training-row numbers are from the KB; the rest were recounted from `sft2/gen/eps`, `sft3/gen/eps` and the two
`metrics.jsonl` files in the archive packs.
- The Notion connector first in this session (one workspace) could not open the WeightMender page (`object_not_found`); a
  second connector for the other workspace was still `pending`, so the page is not updated yet.

## 30 Dec: SFT v1 and v2 eval results (rescored from the archived records, `eval/score.py` rules)

| checkpoint | faults | repaired | base on the same faults | stuck |
|---|---|---|---|---|
| SFT v1 `ckpt-0200` | 84 A+B | 6 | 14 | 46% |
| SFT v1 `ckpt-1697` | 54 A+B (partial sweep) | 0 | 7 | 91% |
| SFT v2 `ckpt-v2-0266` | 25-fault probe (all classes) | 3 | 2 | 20% |

- On the A+B faults of that probe alone, SFT v2 and base tie at 1 of 21. Neither v1 nor v2 was run on WeightBench.
- The WeightMender Notion page (second workspace connector) now has these rows in its "Final benchmarks" table.

## 31 Dec: blog post draft

- Draft of a post for the author's blog written as a private document. Nothing published to the site.
- Numbers come from the KB notes and the saved eval records; behaviour metrics for all runs were recomputed with
  `eval/behavior.py`, and the RL per-step figures from the two `metrics.jsonl` files in the archive packs.
- Two points to keep straight, confirmed while checking the draft:
  - WeightBench ran with `--effort high` (thinking on); the fault eval of every checkpoint ran with thinking off.
  - In the SFT v2 probe, "3 passed vs 2" includes healthy and unrecoverable cases. On A+B faults it is 1 of 21 for both.
