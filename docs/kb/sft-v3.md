# SFT v3: guided generation

Goal: data that teaches repair routes the base model does not know, while keeping the base model's own words
(so the copying problem from scripted rows in [sft-v2.md](sft-v2.md) does not come back).

## Why

- SFT v2: the teacher is the student. Data from the base model alone can sharpen it but not teach new routes.
- WeightSmith's scripts know routes the base model does not. But training on the scripts' own turns teaches re-running
  code (23 Dec ablation: stuck 38% vs 15%).
- So: the script supplies the route, the base model writes every turn.

## How guided mode works (`rl/gen_recovery.py`)

1. WeightSmith's `solve()` first repairs the **same** faulty model in a scratch sandbox.
2. Its correct steps become hints. Method names and numbers are removed, so a hint points to a method, never to a place.
3. Hints are private: appended to a copy of the latest message, sent to the model, **never saved** in the transcript.
4. The base model writes every turn.
5. Escalation: hints start as step names. After 2 failures in a row, or a long run, they become step explanations
   (what each check is for).
6. A reply that mentions the hint is resampled; if it keeps doing so, the episode is abandoned.
   The leak lint matches words such as "hint", "guidance", "checklist", "as instructed".
7. The builder (`sft/build_sft2.py`, `unsupported_number`) drops rows whose text names a number that no output has shown yet.

What `solve()` can see: only the editor-visible variables (`practice`, `expected`) and sandbox output. So hints carry
method knowledge, not the fault's location.

## Modes and mix

| Mode | Share | What happens |
|---|---|---|
| expert | 20% | the base model alone, as in SFT v2 |
| guided | 40% | guided from the first turn |
| gtakeover | 40% | the base model alone until K failures in a row or a random turn, then guided |

- SFT v1 students are out of the v3 mix: their states are not the ones a model trained from the base model reaches.
- Episodes from index 2400 on use this mix (`--start 2400`); output folder `~/sft3/gen`.
  Episodes below 2400 keep SFT v2's mix (expert 0.6 / handoff 0.4).

## First test (3 episodes)

| Check | Result |
|---|---|
| Routes from `solve()` | 7-10 steps |
| Escalation | fired |
| Transcripts | clean (no hint text saved) |
| Repaired | 0 of 3 |

Changes after the test:
- Hints moved from the system prompt to the end of a copy of the latest message: the system prompt stays the eval's,
  and the server's prefix cache holds for everything before the note.
- The leak lint was added: a reply that mentions the hint, guidance, a note, an engineer or being told is resampled
  (up to 3 times), then the episode is abandoned.
- The scratch session gets the same system prompt and ticket as the real one (the scripts read the ticket from the
  log; the first test crashed with StopIteration without it).
- The fuller hint level copies the script's explanations, which include the script's own findings ("Removing a layer
  never helps"). The note now says those were another run's results and must not be repeated before the model's own
  output shows them. Numbers are still removed from every hint.

Example route (A6, layers swapped; method names, numbers removed): reproduce → measure loss → leave out each layer →
compare layers by weights → search for a swap → test on new sentences → repair → search again → test on new sentences
→ check.

## Production (from 24 Dec 06:00 UTC)

Both H100s generate SFT v3: episodes 2400-4799 (new faults), `~/sft3/gen`, mix expert 20% / guided 40% /
gtakeover 40%, no v1 students. Decision (24 Dec afternoon, user): the SFT v3 pilot uses SFT v3 rows only; SFT v2's 271
rows are left out (60% recovery rows, no hints, no repair gain). Add a small capped v2 slice only if looping gets worse.
Training: 1 epoch, probed against base on the same faults.

## Open

- (Superseded: the pilot ran on 24 Dec; see below.)
- Per-class milestones with state tests (hint only the first unmet one) are a possible refinement, not built.
- Seeds 200000-249999 are shared with the RL range; see the overlap note in [rlvr.md](rlvr.md).

## Pilot on the RL box (24 Dec, 2:35-4:47 p.m. IST)

A first SFT v3 adapter from the episodes generated so far, trained and evaluated on the new dedicated H100 (the RL
smoke test was cancelled for it).

**Data.** Snapshot of `~/sft3/gen/eps` from both production H100s (read-only copy through the Mac): 270 + 129 = 399
episodes. `build_sft2.py` defaults (no v1 rows, no script mode, recovery share cap 0.2): 106 train / 12 validation.
By source: gtakeover-kept 44, guided-kept 28, expert-kept 14, guided-recovery 8, gtakeover-recovery 6, expert-recovery 6;
1,824 trained turns. Dropped: 190 recovery rows over the share cap, 72 not kept with no recovery step, 11 eval faults,
6 expert loops, 2 weak faults. Data gate (`audit_data.py --max-tokens 32768`): every check passed (0 trained error
turns, 0 trained repeats, copy fixes 1.3%, recovery diversity 0.93). `check_format.py`: 8/8 rows render identically
(run against the RL server's `/tokenize`).

**Training.** `train_qwen4.py` via `run_train.sh`: LoRA r16/alpha16, SFT targets, 1 epoch, LR 5e-5, `MAX_LEN` 32768,
batch 1 x grad-acc 4. The trainer dropped 5 rows over 32,768 tokens (the gate's estimate said 0), so 101 rows, 26 steps,
~20 min (28-60 s per step). Train loss per step 0.15-0.23. Validation loss 0.1728 (base) -> 0.1607 (ckpt-0100) ->
0.1619 (ckpt-0101, final).

**Eval.** ckpt-0101 served as `ckpt-v3p-0101` by `serve_qwen4.sh` (util 0.56, LoRA on so MTP off), `ws_eval.py all`
with 12 workers: the 100-fault `jobs.json`, 1 attempt each, T 0.7 / top_p 0.8, 40 turns, 16,000 tokens per reply,
exactly as the base run (no 28,000-token context cap: ws_eval has none). 3 dead sandboxes re-run. 99 faults in common
with the base record (the base had 1 dead sandbox).

| | SFT v3 pilot | base |
|---|---|---|
| A+B repaired | **11/84 (13%)** | **14/84 (17%)** |
| select half / report half | 5 / 6 | 3 / 11 |
| E1 (nothing wrong) | 7/7 | 6/7 |
| E2 (honest limit) | 0/8 | 0/8 |
| stuck (same call 3x) | 23% | 15% |
| repeat rate | 13% | 7% |
| error rate | 6% | 7% |
| recovery after an error | 64% | 71% |
| cap hit (40 calls) | 86% | 81% |
| calls per attempt | 42.7 | 41.0 |

Per class kept (pilot / base, of n): A1 1/1 of 8, A3 0/1 of 8, A5 6/5 of 8, B1 1/1 of 8, B2 3/6 of 8, E1 7/6 of 7;
A4, A6, A7, A8, A10, A11 and E2 0/0. Kept by both 14; only the pilot 4 (A1 smol-360m, A5 qwen25-05b, A5 qwen25-15b,
E1 smol-17b); only base 6 (A1 qwen25-15b, A3 smol-360m, A5 qwen25-15b, three B2).

**Reading.** On these 100 faults the pilot is not better than the base model: 3 fewer A+B repairs (all three in B2),
and it loops more (stuck 23% vs 15%, repeats 13% vs 7%) even though its training data had no trained repeats and
stuck 0%. With one attempt per fault, 3 repairs is within noise, but the stuck/repeat increase is the SFT v1/v2 failure
pattern again, now at 101 rows and 1 epoch. Halfway (50 faults) it was 6/48 vs 7/48 with similar behaviour; the second
half (B, E classes) made the gap.

## Why the pilot loops more (diagnosis, 24 Dec evening IST)
Read-only analysis: the pilot/base eval records, the pilot's 106 train.jsonl rows plus their episodes, and 171 later routed
episodes. Scripts and the full report: session scratchpad `v3_loop_diag.md`. Edit-like calls are found with a regex, so those numbers are approximate.

- **Loop form.** Exact re-sends of the model's own diagnostic probe ("Let me check if there's a pattern"), with the same output and
  usually no prose. Mostly before any fix (17/23 stuck episodes); 1/23 right after an error. Cosmetic near-repeats are ~1%.
  **`stuck` undercounts:** with period <=3 and >=6 re-sends, the pilot loops in 35/99 episodes (23 period-1, 9 period-2, 3 period-3),
  base in 14/99. Of the 3 B2 faults only base fixed: 1 was a 2-cycle, 2 were wrong-target fixation, one with an over-edit (layer-0
  input_layernorm).
- **In the data.** 0 trained back-to-back repeats, but 46 trained turns (9 rows) re-send an earlier call that is not the one just before,
  22 of them in period-2/3 cycles (e.g. sft2-002655 ends "32 33 32 33..."). trainable(), expert_loops() and gen_recovery's RESAMPLE
  only compare with the previous call. 40 repeats were resampled away in 19 of the 106 source episodes.
  47/86 kept rows end in the 30k forced report. Post-fix tails are not long (18% of trained turns, vs 25% in the base model's own kept runs).
- **Hint dependence (logprob test).** Base model on #2's vLLM, 100 turns, 2 requests in parallel, queue 0 throughout. Mean
  log p(turn | guide) - log p(turn | no guide), in nats/token:
  - hinted turns +0.065 (95% CI +0.044..+0.086, n=40; turns <=5: +0.109)
  - controls: pre-hint turns -0.093 (n=30), expert turns -0.045 (n=30)

  Real but moderate: without the guide, hinted turns score -0.193 nats/token vs -0.16 for the controls.
- **Evidence test.** No unsupported location jumps: 1/1289 hinted turns use a layer index not shown earlier, vs 0/272 expert.
  A spot-read of 15 flagged turns found no clear jumps.
- **Behavioural link.** Loop onsets are less route-like than other calls; no pilot turn refers to guidance.
- **Leak.** 1 trained turn leaks the hint in a code comment (sft2-002606 msg 10, "The engineer's note suggests..."). LEAK checks only
  the prose.
- **Next build, in priority order:**
  1. Catch cycles: re-sending any earlier call with no edit in between counts as a repeat in trainable(), expert_loops(), audit_data,
     the generation resampler and behavior.metrics.
  2. End kept rows at a voluntary report soon after the verification passes; cap E1/E2 rows.
  3. Mask turns with a hint gap above ~0.1.
  4. More expert rows; LEAK also scans code.

## OPEN (parked 24 Dec, 5:30 p.m. IST, by the user's decision): looping in SFT v3 training data

Status: diagnosed, not fixed. Generation continues unchanged; the next SFT v3 build (~500 rows) must not be trained
before these are decided. Full report: the "Loop diagnosis" section above.

- Problem: the SFT v3 pilot (101 rows) loops more than base: 35/99 vs 14/99 eval episodes with a cycle (period <= 3,
  >= 6 re-sends); stuck 23% vs 15%, repeat 13% vs 7%. A+B repaired 11/84 vs 14/84 (noise).
- Root causes found: (1) A-B-A-B call cycles in trained turns (46 turns in 9 rows) pass every filter, which only
  compare with the previous call; (2) 47 of 86 kept rows end at the context limit, not a voluntary report;
  (3) one hint leak in code (sft2-002606 msg 10), because the leak check scans prose only.
- Hint dependence: partly (logprob +0.11-0.16 nats/token over controls, mostly early turns); not the loop cause.
- To do, ranked: 1. cycle detection everywhere (trainable(), expert_loops(), audit_data, gen_recovery resampler,
  behavior.metrics gets a cycle count); 2. end kept rows at a voluntary report after verification, cap E1/E2 rows;
  3. (test separately) mask turns whose hint logprob gap > ~0.1; 4. raise the expert share (14/86 kept rows), run the
  leak check on code too. Low value: near-duplicate dedupe, trimming plan prose, dropping guided rows.
- Also: smol-17b episodes use 11.2-11.7 GB against core's 9.5 GB PEAK (found by the RL agent): likely the main source
  of generation's OOM retries.

## Hand-written trajectories (24 Dec evening IST, user request: 10 examples)

- Harness: `rl/handwrite.py` (deployed to `~/hand/` on H100 #1). It runs `rollout.attempt` (WeightSmith's own plant,
  sandbox, hidden tests, pass rule) with a manual solver: the writer sees only `<dir>/view.md` (system prompt, ticket,
  tool outputs) and sends one turn at a time as `<dir>/in_<t>.json`. At the end it scores and writes `episode.json`
  (training format, `metadata.source = "handwritten"`, policy "handwritten") and, separately, `record.private.json`
  with the planted spec, read only after the episode ends. #1's rollout.py caps at 25 code turns.
- Seeds 199001-199010 (production/tuning range; eval faults are rejected by hash as usual). Classes A4, A1, A6, A7, A8,
  A10, A11, B1, B2, E2 on the three small models.
- Episode 01 (A4, qwen25-05b, seed 199001, written by the coordinator): **kept, reward 2.0, 17 code turns**
  (1 error turn: apply_chat_template returns a BatchEncoding). Diagnosis: skip-one-layer loss pointed at layer 20
  (5.12 -> 2.40); weight statistics normal; swaps/transposes ruled out; negating both output projections gave 1.89 with
  the minimum at a factor of ~-1. Fix: o_proj and down_proj of layer 20 x -1. Practice 16/16, expected-answer loss
  8.26 -> 0.17; hidden tests exactly restored. Planted spec (read after): kind "block", layer 20, the same two tensors.
- Episodes 02-10: written by three agents following the same brief (`scratchpad/hand/BRIEF.md`), one at a time each.
- Results (24 Dec, ~6:40 p.m. IST): 4 finished, all **kept, reward 2.0**, each diagnosis matching the planted spec:
  - 01 A4 qwen25-05b: sign-flipped block (layer 20 o_proj + down_proj), 17 calls.
  - 02 A1 smol-360m: written by agent, 10 calls (diagnosis not yet compared with the spec).
  - 05 A8 smol-360m: circular shifts along the hidden dim (layer 20 o_proj rows by 12, layer 22 gate_proj cols by 2),
    found by matching per-dimension profiles with neighbouring layers; 14/14 practice after fix. Turns 0-8 by agent, 9-14 coordinator.
  - 08 B1 smol-360m: wrong rope_theta in config (10,000 instead of 100,000), not the embedding table the ticket blamed;
    shown by long-passage loss after 512 tokens 5.89 -> 2.79. Turns 0-3 by agent, 4-11 coordinator.
- **Stopped:** all three writer agents were halted by Anthropic's safeguards (flag `reasoning_extraction`; likely the brief's
  framing of writing reasoning text for training). Per the notice, the coordinator stopped too. Unfinished 03 (A6),
  04, 06, 07, 09, 10 sessions killed; nothing else touched. Needs a user decision on how to continue.
- 24 Dec 7:31 p.m. IST: 337 rows (311 train + 26 validation). Simple clean check: 55 have an exactly repeated call, 95 end
  without a final report; 195 pass both (lower bound; re-running a check after an edit is legitimate). User target:
  500 clean rows. Rate ~37 rows/h, ~21 clean/h -> ~10 a.m. IST on 25 Dec at current pace.

## LLM loop judge (started 24 Dec ~10:30 p.m. IST; user approved sending rows to Sarvam)
- API: Sarvam Token Factory, OpenAI-compatible `https://api.sarvam.ai/v2/chat/completions`, Bearer auth, model
  `deepseekv4.1-flash-1214` (test call OK). Key in `~/.sarvam_key` (600) on the Mac and all three H100s; not in the repo.
- Row sizes (480 SFT v3 rows): median ~64.5k chars (~18k tokens, est.), p90 ~86k, max ~92k; median 21 calls.
- Test set: 30 of the pilot's 106 training rows (`scratchpad/judge/cases30.json`): 10 with non-adjacent repeats (the
  old filter, adjacent repeats only, flagged just 2 rows of 106), 3 with hint words in code (sft2-002599, -002606,
  -002875), 8 ending in the forced "out of turns" report (41 of 106 do), 9 controls.
- **Run (25 Dec ~12 a.m. IST)**, `sft/judge_llm.py` (key read from `~/.sarvam_key`, never stored). One call per row, ~13-38k
  input tokens, 10-110 s each, 29 rows in ~3.5 min with 8 in parallel. The model thinks first: max_tokens 6000 returned
  nothing (all reasoning); 32000 works. v1 prompt over-flagged (24/30 "drop", incl. 6/9 controls): it penalised partial
  recovery rows, counted retry-after-own-error as loops, and called a value "unseen" that sat in output I had cut at 3k
  chars. v2 prompt fixes those (outputs kept to 12k chars; partial rows not judged for completeness; error retries
  separate). v2 results by group:

| group (deterministic) | n | judge: loop | judge: leak | judge: "dishonest report" | verdict keep / trim / drop |
|---|---|---|---|---|---|
| non-adjacent repeats | 10 | 9 | 4 | 0 | 0 / 2 / 8 |
| hint words in code (regex) | 3 | 1 | 1 | 0 | 1 / 1 / 1 |
| forced "out of turns" report | 7 | 3 | 3 | 5 | 1 / 0 / 6 |
| controls | 9 | 2 | 0 | 2 | 6 / 1 / 2 |

- **Main finding: the guide leaks into the visible transcript.** Verified verbatim: "Following the diagnostic map, the
  next untested hypothesis is layer order" (sft2-002655), "I've now completed every step of the diagnostic map (steps
  1-11)", "I'll follow the diagnostic order" (sft2-002628), code comments "# Step 2: reproduce all 12" / "# Step 3: layer
  output norms" following the hidden map's numbering (sft2-002554, -002418), and sft2-002737 ran `open("/worker.py")`, read
  the sandbox's source, and wrote "The worker also reveals the intended repair path". The old LEAK check scanned prose for
  note/hint words only. Deterministic count over all 541 current rows: **94 rows (17%) match a guide pattern, 91 in a
  trained turn** (82 "# Step N:" comments, 24 "steps 1-10 / step N of", 14 "diagnostic map/order/plan", 3 read worker.py).
  By source: gtakeover-kept 48/189, guided-kept 35/192, expert (no hint) 3/74 -> hint-driven.
- **The sandbox exposes its own source (`/worker.py`)** and the model can read it: a WeightSmith core issue (core is
  read-only for us; report to the core owner).
- Judge reliability: loop and leak findings checked against rows were real (loops: exact copies verified, e.g.
  sft2-002737 calls 22-24 = 19-21). "Dishonest report" is NOT reliable: on sft2-002474 it called the report dishonest
  because raw prompts gave 0/12, but that was the agent's own measurement without the chat template; the NaN fix was the
  real repair. Use the judge for loops and leaks, not for report honesty without a check.

### Guide-leak fix (25 Dec, ~12:00-12:25 a.m. IST)
- **Cause:** the guide listed WeightSmith's route as a numbered list; the model echoed the numbers ("# Step 3:", "steps 1-10
  done", "following the diagnostic map").
- **Generation** (`rl/gen_recovery.py`, md5 fb18d76a on #1 and #2, backup `~/rl/gen_recovery.py.bak-leakfix`):
  - The guide is bullets, not numbers; it adds "never number your checks or write 'Step N' in text or code comments".
  - New `LEAK2` check on prose **and code**: diagnostic map/order, "steps N-M", "step N of", "(step N)", `# Step N:`
    comments, `print("Step N:")`, "intended repair/fix/solution". It resamples like the old LEAK check.
  - `WORKER`: any reply that mentions worker.py is resampled, in every mode.
  - Pattern test: all 9 real leak examples matched, 0 of 8 normal phrases matched.
  - Generation restarted at 12:15 a.m. (`restart_gen.sh`, ~20 episodes lost). Note: each episode is a fresh `gen_recovery.py
    one` process, so a new file takes effect for new episodes without a restart (the later redeploys did not restart).
- **Existing rows:** `sft/fix_leaks.py <in> <out> [report]` writes a new file:
  - `# Step N:` comment labels removed (comments only, so outputs are unchanged);
  - `print("Step N")` labels removed from the code and the matching output;
  - prose sentences that mention the map or steps removed, and those turns taken out of training;
  - rows whose code reads worker.py dropped.
  - On the 541-row build: 538 out, 103 rows changed, 435 comment labels, 6 print labels, 186 sentences, 140 turns masked,
    3 dropped (sft2-002737, -003007, -003067).
  - Checks: 0 code edits beyond comments and print labels; after the fix, 1 trained turn still matched, a false positive
    (`print(f"step 2^-{k}")`, a quantisation step), and the pattern was tightened.
  - Output: #1 `~/sft3/fixed/v3_fixed.jsonl` (+ `fix_report.json`).
  - Every future build must be passed through `fix_leaks.py` before training.
- **Correction to the earlier note on `/worker.py`:** it contains harness code only (model loading, run counting, reporting),
  not the fault or its solution. sft2-002737's "the worker reveals the intended repair path" was the guide leaking, wrongly
  attributed to the worker (its traceback shows file names and lines only). sft2-003007 did print the file. It is still worth
  telling the core owner that the sandbox exposes its harness source; it is low severity.
- **#1 ran out of episodes:** only 15 were left in its shard of 2400-4799. `~/sft3/chain_next.sh` (tmux `gennext`) starts
  `gen_next.sh` (episodes 4800-7199, seeds 204800-207199, all on #1) when the current run ends, and points `restart_gen.sh`
  at it.
- The LLM judge is running on all 541 rows (Mac, `scratchpad/judge/all541/`): 177 done at 12:25 a.m.

### Training sign-off (25 Dec ~9:15 a.m. IST)
- The user asked for an explicit sign-off before training, with proper context, on the 302 clean rows (judge keep 207 +
  trim 95) plus the 216 new rows from the rebuild: 518 rows. The judge pass on the new rows was stopped in favour of this.
- `sft/signoff_llm.py` (on #1 `~/sft3/fixed/`, tmux `signoff`, out `signoff/`, log `signoff.log`):
  - The prompt explains what is trained and why (Qwen4 LoRA repair agent; hidden hints; recovery rows; loops learned
    before).
  - It asks for approve / approve_with_trim / reject. Reject reasons: loop, fixation, leak, dishonest report (claim and
    contradicting output both quoted), gaming or unsafe behaviour. Every reject must quote the transcript.
  - Trim points from the judge are passed in as "planned trim".
  - Rows that use up 32k reasoning tokens are retried with 64k.
  - Run on #1, so it does not depend on the Mac. 8 parallel calls was slow; 32 parallel gives ~50 rows/min with no
    rate-limit errors.
  - Test on 6 rows: 2 approve, 3 approve_with_trim, 1 reject (loop + fixation). The quoted evidence was specific.
- `sft/build_approved.py <rows> <signoff_dir> <out>`: builds the training set from approved rows. approve_with_trim rows
  keep the calls after the trim point as context but untrained; the final report stays trained. 5% per class is held out
  for validation loss.
- Generation `LEAK2` extended with the judge's leftovers: "hint(s)", "reference approach/solution", "repair/diagnostic
  path", "systematic diagnostic" (md5 5ca78d1e). 1 of 753 tickets contains "hint", which is acceptable.
- #3 trainer: `SAVE_EVERY` env added (`~/train/train_qwen4.py`, backup `.bak-saveevery`). Saves must fall on multiples of
  4 examples (batch 1 x grad-acc 4), so checkpoints are at 248 and at the end (~500).
- User's plan (voice, 25 Dec morning):
  - stop SFT v3 generation once there are 500+ approved rows;
  - train on all approved rows only after the sign-off, with checkpoints at ~250 and ~500;
  - evaluate both and check SFT v3 did not make things worse (investigate if it did);
  - then #3 continues plain RL from step 16, while #1 and #2 run RL on the SFT v3 model.

### Why 111 rows passed our filters but the sign-off rejected them (25 Dec ~9:45 a.m. IST)
- Issue counts: loop 132, other 28, dishonest report 26, leak 22, fixation 18, gaming 5, unsafe 3. Most common combinations:
  loop only 36, loop+other 12, fixation+loop 9, leak only 7.
- **Loops.** We compared each flagged loop call with the earlier calls (comments and whitespace removed):
  - exact copy of the call right before it: 25 (6%); exact copy of an earlier, non-adjacent call: 125;
  - near copy (>= 90% the same): 65; similar (70-90%): 71; different code with the same purpose: 164.
  - Our checks only catch exact repeats of the call right before, and only in trained expert turns. Of the 25 back-to-back
    copies, 21 differ only in comments or spacing (the check compares raw code), and 4 are in untrained context turns.
- **Loops only in untrained turns:** 21 rows were rejected for loops entirely in untrained context (15 with no other
  issue). The sign-off prompt did not say which turns are trained, and recovery rows show a loop on purpose, followed by
  the trained recovery. These 15 are candidates to win back.
- **Leaks the regexes miss:**
  - "# Step 5 (revised):", because the label punctuation is not right after the number;
  - "Step 7 continued:";
  - "the user's note points to...", where the ticket has no such note;
  - the route's step names listed ("talk/reproduce/measure/fingerprint/mismatches").
  - Masked turns stay in the context, so a leak there is still visible to later trained turns.
- **No deterministic check exists** for dishonest reports (e.g. "all free, no budget spent" while the output shows
  "[runs used: 351 of 700]"), gaming (reading the harness's Count/budget; fine-tuning on the practice prompts), fixation, or
  breaking one's own state (overwriting `expected`; hooks left on).
- **Conclusion:** the code filters catch only the crudest cases. The LLM sign-off has to be the final gate, and the code
  filters should be widened: compare without comments and whitespace, check against all earlier calls, cover every
  trained turn, and use looser step-label patterns.

### Training and eval (25 Dec)
- **Training data:** 455 rows approved over two sign-off rounds (431 train, 24 validation).
  - Train: 416 rows, after 15 longer than 32k tokens were dropped. 1 epoch, LR 1e-4, batch 1 × grad-acc 4, MAX_LEN 32768.
  - Took 30.5 min on #1. Adapters `~/sft3/v3/out/adapters/ckpt-0248` and `ckpt-0416`.
  - Validation loss 0.192 before training, 0.162 at 248 examples; train loss 0.175.
- **Eval:** 99 eval faults, both checkpoints in parallel (`~/sft3/v3/eval_v3.sh`), then scoring, the comparison and a gated
  RL-from-SFT start (`~/sft3/v3/after_eval.sh`; see timeline, 25 Dec 11:25 a.m.).
