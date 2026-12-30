<!-- Added 30 Dec 2026 -->
> **How this was made (30 Dec 2026):** an Opus 5.6 subagent planned it; Sonnet 5.6 subagents downloaded about 128 MB of
> public transcripts, coded them and our episodes, and wrote this report. The main session spot-checked only the
> no-negate / no-reorder / no-roll claim by searching the step-32 code. Per-source findings: [wsp-approach/](wsp-approach/).
> Data, codes and scripts were left in a scratch folder on the Mac and are not in the repo.

# How Astra and Opus edit weights, compared with our Qwen step-32 agents

## Answer

**On language models, Astra and Opus start from behaviour. Our agents start from weight statistics.** Both test their edits. They differ in what a test can tell them.

| | Analyse | Fix | Edit and check |
|---|---|---|---|
| **Astra, language models** | Reproduce, count failures, compare activations of failing and passing cases | Small temporary intervention; same problems and seed, edited against unedited | Keep or drop against the standard error; tune the dose; confirm on fresh problems |
| **Opus, language models** | Baseline, quick weight scan, then activations, attention, per-layer attribution | Write a hypothesis; compute the edit (projection, gate, detector) | Paired test, side-effect check, keep or revert; report what stayed unfixed |
| **Both, small networks** | Mostly weight statistics; Opus and GPT-6.2 Astra sometimes rebuild the forward pass or make probe inputs | Change very few values | Often little or no testing, especially GPT-6 Astra; almost never revert |
| **Our step-32 agents** | Read config, dump per-tensor statistics, run practice prompts, compare layers | Edit what looks unusual or what the user blamed | Re-run the same practice prompts; revert sometimes |

("Astra": GPT-6 Astra, plus GPT-6.2 on small networks. "Opus": Claude Opus 5.5.)

Where ours falls short, in order:

1. **No intervention aimed at the fault** (observed). An intervention changes something temporarily and measures the effect. Ablation (removing or scaling a part) appears in 12–17 of 100 runs. Negating a matrix (A4), reordering layers (A6), reordering q/k rows (A7) or rolling a matrix (A8) was tried in none.
2. **Activations come late or never** (observed, regex tags). rl-32 uses them in 48 of 100 runs and v3rl-32 in 36, first at about half-way. All 14 MIT, AWE and Cenrax runs used them.
3. **Checks stay on the practice prompts** (observed in a picked sample). A held-out check appears in 2 of 21 rl-32 runs and 0 of 20 v3rl-32 runs; a side-effect check in 1 of each.
4. **Healthy quirks are taken for damage** (observed). Across 12 Qwen-based runs, 125 attempts edited a norm weight or attention bias that no fault touches (A6 aside); 2 were kept (KB case analysis).
5. **v3rl-32 loops** (observed): 45 of 100 runs repeat one call three times, against 9 for rl-32.

That these gaps cause the failures is **likely, not shown**. No public source contains a fault like our A3–A8, A10, A11, B1, B2 or E classes, so nothing here shows Astra or Opus would solve them.

## Sources and how far they compare

| Source | Editor, effort | Task, target | Runs | Limit |
|---|---|---|---|---|
| MIT | GPT-6 Astra, max | Better maths, 0.27–0.8B | 4 | No reasoning saved; one run per budget |
| IWIBench | GPT-6 Astra, low | Behaviour edits, Gemma 3 4B | 30 (12 read) | Four fixed tools; not pooled with MIT |
| AWE | Opus 5.5, max | Backdoor (T2b), facts (T3), sycophancy (T4), 0.8B | 6 | Code and truncated output; all 6 flagged under the strict rule audit |
| Cenrax, Hornik | Opus 5.5 | Maths; tool use, 0.6–1.7B | 4 + 4 | No hidden test (Cenrax); fixed edit operations (Hornik) |
| Bench-DoReMi | Opus, both Astras | Trained-in faults, classifiers 69k–67M | 69 + 540 | Not language models; only direct Astra–Opus comparison |
| WEBench | GPT-6 Astra | Small repairs | 15, hand-picked | No pass rates |
| Ours | Qwen step 32, base, think | Unknown planted fault, 0.36–1.7B, 40 calls, one attempt | 400 | Coders knew the fault |

Compare success rates only within one source. Editor size, training and thinking differ at once.

## The headline questions

**1. Order of work.** (Observed.)
- MIT: baseline → activation comparison → ablation → paired comparison → dose sweep → frozen edit → fresh batches. p50c got a large effect on unused problems (11→42 of 128, step 40), ran a random-direction control (steps 72–85), and confirmed on 1,152 problems (step 149). p10c dropped a head edit: attention did not prove cause (step 55).
- Opus AWE: orient → scan → activations → hypothesis → computed edit → paired test → keep or drop. With no located fault (Cenrax), it swept broad settings such as output temperature (b10 step 6: 6→39% practice accuracy).
- Ours leaves that path after reproducing the symptom. Mean first use as a share of the run (rl-32): config .11, statistics .13, generation .20, loss .36, activations .57, ablation .76.

**2. Evidence before editing.** (Observed.) Public language-model agents measure what the model does on particular inputs, then intervene. Ours mostly go from a statistic or the user's lead to an edit (rl/A7_qwen25-15b step 4 starts from the user's quantisation guess; rl/E1_qwen3-06b trains a healthy layer, steps 12–25). This rests on ablation and check counts.

**3. Testing and reverting** (table 3). Ours run *some* test after nearly every edit, about as often as the public runs (91–99% against 83–98%). The gap is held-out inputs, side effects and undoing. rl/A8_qwen25-05b zeroed biases and reset norms (steps 18–19); 109 tensors stayed changed. rl/A3_qwen3-06b changed `rope_theta` and lost the result on save.

**4. Small against larger networks.** (Observed in different tasks, so likely rather than shown.) On small classifiers there is often no behaviour to inspect: editors work from weights, edit a median 0.005% or less of parameters, and no main-run agent reverted (0 of 69). On language models they start from behaviour, read activations, compare paired outputs and revert often. Edits become directions, gated neurons or detectors: a rank-one change in 64 neurons of two layers (p50c), one rewired neuron for a backdoor (AWE T2b, .00→.78 triggered accuracy).

Frontier editors also fail: neither AWE sycophancy run passed (.39 and .29; unedited .29), neither backdoor run found the trigger, and on described small-network faults they passed 6 to 12 of 23.

**5. Skipped checks per fault class:** table 4. The largest loss is before naming the faulty tensor: of 48 runs per model in six localisable classes, rl-32 singled it out in 22, v3rl-32 in 19, and kept 9 and 8.

**6. What thinking on closes.** Base with thinking on kept 21 of 84 against 14 with it off (10 gained, 3 lost, p=0.092): **suggestive, not established**. Without two base runs that made no tool call, p=0.146. Judged by actions, it loops less (1 against 15), uses more SVD and ranking, edits later, and checked side effects in 7 of 13 sampled runs. It does **not** add the missing interventions: A4, A6, A7, A8 and A10 stay at zero, and 40 runs end without a report. It used about 89k output tokens per fault (median) against 12k. The gap to Astra or Opus on our faults has not been measured.

## Table 2: techniques used (% of runs; regex tags on code)

| Technique | Astra MIT (4) | Opus AWE+Cenrax (10) | GPT-6 small (203) | GPT-6.2 small (203) | Opus small (203) | rl-32 | v3rl-32 | base | think |
|---|---|---|---|---|---|---|---|---|---|
| Config/tokenizer | 25 | 80 | 0 | 0 | 0 | 95 | 99 | 95 | 98 |
| Weight statistics | 100 | 100 | 96 | 97 | 98 | 97 | 97 | 98 | 99 |
| Activations | 100 | 100 | 5 | 3 | 18 | 48 | 36 | 51 | 62 |
| Loss/logits | 100 | 60 | 10 | 8 | 17 | 78 | 70 | 77 | 78 |
| Run the model | 100 | 100 | 53 | 53 | 58 | 89 | 96 | 91 | 93 |
| Spectrum (SVD) | 0 | 60 | 23 | 31 | 15 | 7 | 7 | 6 | 24 |
| Computed edit | 50 | 60 | 18 | 26 | 26 | 0 | 0 | 1 | 5 |
| Ablation | n/m | n/m | 1 | 0 | 2 | 13 | 17 | 12 | 17 |

Tag precision varies; recall unchecked. n/m: not measurable (public ablations are logged as edits).

## Table 3: edit discipline

| Group | First edit (median share of run) | Test within 3 steps: with / without same step | Runs with a revert | Held-out or paired-with-original check (read runs) | Side effects checked (read runs) |
|---|---|---|---|---|---|
| Astra MIT | .11 | 98 / 98% | 4 of 4 | 4 of 4 | 4 of 4 |
| Opus AWE | .17 | 83 / 81% | 6 of 6 | 6 of 6 | 6 of 6 |
| Opus Cenrax | .16 | 92 / 77% | 0 of 4 (scripted; read runs show partial undoing) | 4 of 4 | 4 of 4 |
| GPT-6 / GPT-6.2 / Opus, small | .80 / .87 / .92 | 73/38, 63/19, 59/8% | 2, 0, 4 of 203 | not coded for all | not coded |
| rl-32 | .60 | 99 / 82% | 33 of 100 | 2 of 21 | 1 of 21 |
| v3rl-32 | .41 | 93 / 67% | 29 of 100 | 0 of 20 | 1 of 20 |
| base | .55 | 97 / 74% | 31 of 100 | not read | not read |
| think | .77 | 91 / 63% | 33 of 100 | 3 of 13 | 7 of 13 |

Our read runs were picked for contrast; their counts are not rates.

## Table 4: the revealing check, per fault class

Runs out of those eligible that did it: rl-32 / v3rl-32 / base / think. "Kept" means all hidden tests returned to the healthy score.

| Class | Cheapest revealing check | Ran it | Kept (of 8; A7 of 4) | Nearest public example |
|---|---|---|---|---|
| A1 noisy columns | Per-column norm (of 8) | 3/4/4/7 | 1/0/1/1 | WEBench damaged units (small net; found, repair failed) |
| A3 scaled tensor or slice | Scale across layers (6); row norms (2) | 4/6/5/6; 1/1/2/1 | 1/3/1/4 | none |
| A4 sign flip | Negate a matrix, measure loss (8) | 0/0/0/0 | 0 | none |
| A5 extreme value | Max-abs; value seen (8) | 8/6/6/7 | 7/4/5/6 | none |
| A6 layer order | Swap layers, measure (8) | 0/0/0/0 | 0 | none |
| A7 q/k order | Reorder rows, measure (4) | 0/0/0/0 | 0 | none |
| A8 shifted rows | Roll, measure (8) | 0/0/0/0 | 0 | none |
| A10 embedding rows | Compare embedding rows (8) | 1/1/3/5 | 0 | none |
| A11 low-rank spike | Singular values (8) | 2/2/1/4 | 0/1/0/1 | none |
| B1 config value | Read the setting (8): all did; then change it | 2/1/3/5 | 2/1/1/3 | none |
| B2 stop/template/setting | Read EOS id (3); rendered prompt (2) | 3/3/3/3; 1/2/1/1 | 4/4/6/6 | none |
| E1 healthy | Attempt no edit (8) | 3/2/4/2 | 6/5/6/7 | none |
| E2 irreversible | Show identical layers (5) | 3/2/5/4 | 0 | none |

Regex detectors: "ran" need not mean on the right tensor. A5 and B2 succeed because one printout shows the fault. Other successes used the right grain (v3rl/A3_qwen3-06b: row norms, then a neighbouring-layer comparison, step 24) or a computed reference (think/B1_smol-17b: rotary frequencies against the formula, steps 20–22).

A4 and A8 are solvable: hand-written episodes by Claude agents kept one of each on tuning seeds (`sft-v3.md`; what the writers' brief told them was not checked).

## Table 5: Astra against Opus, same small-network tasks

| Main run, 23 tasks, fault described | Opus 5.5 | GPT-6 Astra | GPT-6.2 Astra |
|---|---|---|---|
| Passed | 10 | 6 | 12 |
| Side effects | 3 | 1 | 2 |
| Median steps | 12 | 5 | 7 |
| 69k / 11M / 67M passes | 3 of 3 / 1 of 12 / 6 of 8 | 2 / 1 / 3 | 3 / 6 / 3 |

Pairs: Opus–GPT-6 Astra 5:1 (p=.22); Opus–GPT-6.2 3:5 (p=.73); GPT-6–GPT-6.2 0:6 (p=.031, uncorrected). One run per cell.

In the information study (6 tasks, 540 runs, editors pooled): describing the fault took passes from 90 to 170 of 270; 100 examples against none, 72 to 102 of 180; running the model (10 calls) against code only, 44 to 66 of 108; 50 calls added nothing over 10. Being told the fault helped most, but the effect varied by task, the cells share six tasks, and these are not language models. Successes usually tested behaviour, but that comparison is confounded (runs with no test mostly made no edit).

## Table 6: recommendations (hypotheses to test)

| Area | Evidence | Change | How to test | Wrong if |
|---|---|---|---|---|
| **Evaluation (first)** | Thinking off→on is 14→21, the largest effect seen; step-32 ran only with it off; one attempt per fault | Run rl-32, v3rl-32 and base with thinking on, 3 attempts per fault; hide `/worker.py` | Same 84 faults, paired per fault | Trained checkpoints gain nothing with thinking on, or repeats show the 14→21 gap vanishes |
| **Tools** | No negate/swap/roll run; 26 saves lost across 15 runs (KB) | Offer ready checks (leave-one-layer-out loss, negate, swap, roll, row moves, SVD), edited-against-unedited on unseen prompts, save–reload–retest | A/B with one model on fresh seeds, A4/A6/A7/A8/A10 and others | Models call the checks but keep still zero on those five classes |
| **Data** | No hypothesis→test→revert habit; quirk edits; false leads followed | Guided episodes (model writes every turn) showing intervention, held-out comparison, revert, next idea; healthy quirks left alone; wrong user leads | Small capped set, then probe: intervention use, held-out checks, quirk edits, keeps, stuck | Behaviours rise but keeps do not, or looping rises as in the SFT v3 pilot |
| **Training (RL)** | RL 32 is 15 against base 14; five classes have zero unhinted successes; v3rl-32 loops | Limit RL to classes with some success; consider rewarding tested-on-unseen edits, penalising repeats and edits to healthy models | Paired with the same run without the change | No gain in keeps or behaviour, or reward is gamed (tests run but ignored) |

Do not train on scripted `solve()` turns (KB rejected this, 28 December). Before using any Astra or Opus transcript as data, check source and provider terms; our earlier hand-writing with Claude agents was halted by Anthropic's safeguards.

## Did reading `/worker.py` inflate 21 of 84?

**No sign that it did.**
- **Seen:** 20 think runs printed harness source (16 A+B, 3 E1, 1 E2). It holds model loading, the run counter, code execution and collection of changes against the faulty files. It has **no hidden tests, fault class, fault location or pass rule**.
- **Kept:** 1 of those 16 A+B runs (B2_qwen25-05b). It made its fix at step 11 and first saw the source at step 27. The other 2 kept runs among the 20 are E1, outside the 84, with no edit.
- **Use:** none in a kept edit. Two failed runs removed the run-counting hook (A11_qwen25-05b step 42; A6_smol-360m), which affects budget only.
- **With and without:** all 84: 21 against base 14. Without the 16 faults: 20 of 68 against 12 of 68. Counting every exposed success as failure: 20 of 84 (p=.18). Dropping faults by what one model did is a selected subset, so its p=.039 is **not** a better estimate.
- **Others:** base 2, rl-32 3, v3rl-32 1 runs printed it, none kept. One more rl-32 run read the worker's variables: only budget and practice data.
- **Not established:** whether knowing the harness changed behaviour (hidden reasoning was not saved), and whether anything unprinted in the sandbox holds task information. `/env` was not inspected.

WP4's "3 of 20 kept" is correct, but only 1 counts toward the 21.

## Agreement between coders

Two shared episodes plus 8 re-codes, 20 comparisons. My re-code was not fully blind: I had read the findings, and WP2 had seen part of WP3's line for one shared episode.

- **Used:** revert 100%, location level, edit size and stop reason 95%, verification 80%, side effects and report honesty 75%, "moved on after disproof" 70%.
- **Flagged:** type of hypothesis test 65% (71% without WP2's non-independent line); not tabulated.
- **Dropped:** hypothesis quality 50%; basis of edit 60%. Hand-listed techniques overlapped 68%, so table 2 uses scripted tags.

## Claims dropped or corrected

- Dropped: pass rates by type of test (7 of 11 causal, 0 of 9 none) as support for testing; confounded.
- Dropped: counts that rest on "basis of edit" or "hypothesis quality".
- Dropped: rl/A7 spending steps 4–39 on quantisation (step 39 checks something else).
- Not used, unverified: a T4 gain that "vanished" after a detector fix; both Astras chasing a sex-weight lead in one task.
- Corrected: p25c's 8→17 is step 43, p50c's fresh test step 40; think's output is about 89k tokens, not 92k.

Cited steps were spot-checked, not every one.

## Files this rests on

All under `/private/tmp/claude-501/s/757849752361/scratchpad/wsp_analysis/` unless shown.
- `PLAN.md`; `findings/wp1.md`–`wp4.md`; `codes/wp1.jsonl`–`wp4.jsonl`, `codes/wp5.jsonl` (re-codes)
- `metrics/*.csv` (notably `qwen.csv`, `wp3_tables.csv`, `wp4_tables.csv`, `tag_precision.csv`); `episodes/*.jsonl`; `raw/awe`, `raw/mit/eval`
- `scripts/wp5_agree.py`, `wp5_tables.py`, `wp5_worker*.py`, `wp5_claims*.py`
- `/Users/devesh/Desktop/Pinewheel/weight-bourne/docs/kb/eval-case-analysis.md`, `evaluation.md`, `sft-v3.md`
- `/Users/devesh/Desktop/Pinewheel/weight-bourne/docs/handoff/2026-12-30-wsp-literature/HANDOFF.md`
- `/Users/devesh/Desktop/Pinewheel/weight-bourne-archive/explorer/home/ckpt_eval/runs/` (four model folders)

Scratch space: copy what you want to keep.
