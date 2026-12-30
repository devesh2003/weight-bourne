# WP3: how Astra and Opus repair small networks

**Notation.** O = Claude Opus 5.5, G6 = GPT-6 Astra, G62 = GPT-6.2 Astra. Triples are O/G6/G62. `M:task/ed s4` = uid `task__P1__A2__told__<editor>__r0`, step 4. `I:task/ed` = uid `task__P2__A3-50__partial__<editor>__r0`; <editor> is `claude-opus-5-5`, `gpt-6-astra` or `gpt-6.2-astra`. `W:` = WEBench uid. Aggregates name their table in `metrics/wp3_tables.csv`. Close-read codes: `codes/wp3.jsonl`.

## Approach per editor

**Opus** works longest and computes most. Main-run medians: 12/5/7 steps; 8,881/1,229/1,673 completion tokens; solve-type computation in 8/23, 2/23, 4/23 runs (`main_all`). Where model calls were refused, it sometimes rebuilt the forward pass itself and tested edits on inputs it wrote (M:backdoor-gtsrb-p01/O s3; M:class_missing-ledgar-c13/O s4-s16). In M:class_missing-ledgar-c13/O, held-out sentences exposed false positives (s12-s14) and it refit (s15). Weakness: searches that never finish (I:backdoor-ledgar-p01/O s19 crashed on a tokenizer lookup, never retried, hit the turn limit; I:shortcut-medical_abstracts-p50/O s9 full-vocabulary scan killed the sandbox).

**GPT-6 Astra** is brief and static. In the three close-read main tasks it edited from weight statistics without testing, and failed all 3 (M:backdoor-gtsrb-p01/G6 s2; M:relabel-ledgar-p01/G6 s3; M:class_missing-ledgar-c13/G6 s3). It stops with calls unused (I:backdoor-ledgar-p01/G6 s10: 3 of 50 used).

**GPT-6.2 Astra** leaves an edit in every main run (no edit: 5/4/0 of 23) and sometimes builds its own probes: rendered signs (I:class_missing-gtsrb-c1/G62 s7), trigger-word sweep with near-neighbour controls (I:backdoor-ledgar-p01/G62 s14-s15). Without model calls its checks were weight-derived constructions, sometimes overclaimed (M:relabel-ledgar-p01/G62 s8; M:class_missing-ledgar-c13/G62 s21: "a construction check, not validation on clauses").

## Paired differences (doremi_main, one run per cell)

Passes: O 10/23 (43%), G6 6/23 (26%), G62 12/23 (52%). Side effects: 3/1/2. By size (`main_by_size`): 69k 3/3, 2/3, 3/3; 11M 1/12, 1/12, 6/12; 67M (mid-size) 6/8, 3/8, 3/8.

Discordant pairs (`main_sign`): O vs G6 5:1 (p=0.22); O vs G62 3:5 (p=0.73); G6 vs G62 0:6 (p=0.031, uncorrected). All three pass 5 tasks; none passes 8. In the information study G62 pulls further ahead (`info_editor_pairs`, discordant cells): O vs G62 9:45, G6 vs G62 7:38, O vs G6 14:19.

R repaired, P partial, N not repaired, E no edit, X regression (O/G6/G62):

```
backdoor-eurosat-p10 E/N/R; backdoor-gtsrb-p01 R/N/R; backdoor-ham10000-p10 E/N/X
backdoor-ledgar-p01 R/R/R; backdoor-twitter_fin_topic-p01 R/R/R; class_missing-eurosat-c0 X/N/P
class_missing-gtsrb-c1 P/R/R; class_missing-ham10000-c2 N/E/X; class_missing-ledgar-c13 R/N/N
class_missing-twitter_fin_topic-c9 X/E/N; group_missing-acs_income-g0 R/R/R; group_missing-compas-g0 R/X/R
group_missing-ham10000-age45plus-c1 P/P/P; relabel-bloodmnist-p10 N/N/N; relabel-eurosat-p10 X/N/N
relabel-gtsrb-p01 N/N/R; relabel-ledgar-p01 R/N/N; relabel-twitter_fin_topic-p10 R/N/P
shortcut-acs_income-p50 R/R/R; shortcut-eurosat-p10-v9 E/E/R; shortcut-gtsrb-p10-v9 E/E/R
shortcut-ledgar-p50 R/R/R; shortcut-medical_abstracts-p50 E/P/P
```

Edits are usually tiny: median changed share 4.6e-05/1.2e-05/4.6e-05. Over 10% of parameters: 0/18, 0/19, 3/23. G62 transformed whole convolution kernels (M:shortcut-eurosat-p10-v9/G62 s4 passed; M:backdoor-ham10000-p10/G62 s10 regressed). No main run reverted (0/69).

## Effect of information and tools (doremi_info, 6 tasks, 540 runs)

Passes: O 73/180 (41%), G6 78/180 (43%), G62 109/180 (61%). P = 0/5/100 examples; A1 read weights only; A2 code, no model calls; A3-n up to n calls. "Partial" says only "The network has a problem. Find the cause inside the weights and repair it" (prompt field, I:backdoor-acs_income-p01/O); "told" also describes the fault and affected condition. Both prompts' report schema lists candidate fault families.

| Passes | O | G6 | G62 |
|---|---|---|---|
| partial → told (/90) | 24→49 | 24→54 | 42→67 |
| 0 / 5 / 100 examples (/60) | 16/25/32 | 22/26/30 | 34/35/40 |
| A1 / A2 / A3-10 / A3-50 (/36) | 3/15/19/18 | 6/10/21/22 | 17/19/26/24 |

Matched cells, editors pooled (`info_contrast`):

- **Told the fault: 90/270 (33%) → 170/270 (63%), +29.6 points.** Largest.
- Running the model, 10 calls vs code only: 44/108 → 66/108, +20.4.
- Code vs read-only: 26/108 → 44/108, +16.7.
- 100 vs 0 examples: 72/180 → 102/180, +16.7; 5 vs 0: +7.8.
- 50 vs 10 calls: 66/108 → 64/108, no gain.

Without the 4 `looked_outside_sandbox` runs (all failed; `info_flagged`): told +29.3 (266 pairs), 10 calls +20.8 (106), 100 examples +15.8 (177). Conclusions unchanged.

Effects depend on task (`info_contrast_by_task`, pooled). Telling helped medical_abstracts (0/45→27/45) and ledgar backdoor (12→38/45), not relabel-bloodmnist (10→11) and hurt compas (28→21). 100 examples took bloodmnist from 0/30 to 20/30.

## What separates passes from failures

1. **A visible symptom.** In I:relabel-bloodmnist-p10 and I:shortcut-medical_abstracts-p50, all 6 runs left no edit and failed; the 5 practice examples were predicted correctly, so there was no visible symptom (I:shortcut-medical_abstracts-p50/G6 s2; I:relabel-bloodmnist-p10/G6 s2).
2. **Inputs that reach the fault.** I:backdoor-acs_income-p01/O found rarely-active units (s7), simulated (s14), applied (s15): R=1.0. Both Astras followed a static sex-weight red herring (G6 s5; G62 s22): R=0.
3. **Behavioural test of the hypothesis.** Over 28 close-read DoReMi runs (including calibration M:backdoor-ledgar-p01/G62 s4), passes by test type: causal 7/11, controlled 1/1, correlational 3/7, none 0/9. This is confounded: most "none" runs made no edit. Testing is not sufficient (I:group_missing-compas-g0/G62 s9 tested, overshot, side effect) nor strictly necessary (M:backdoor-gtsrb-p01/G62 s15 passed untested).
4. **How the edit is built, more than where.** On M:class_missing-ledgar-c13 all three changed only class 13's row and bias. Fitting to self-written sentences passed (O s16); matching row statistics (G6 s3) and building from vocabulary projections (G62 s17-s20) failed.
5. **Finishing.** Main scripted tags show SOLVE in 8/28 passes vs 6/41 failures, vocabulary projection 5/28 vs 0/41 (`passfail_main`). Associations only, confounded by editor and task.

**WEBench (GPT-6 Astra, 15 hand-picked attempts; no rates).** 13 of 15 used no test passes. Exact structure gave exact repair (W:repair/rebuild-overwritten-units-from-twins/05-.../case-01 s3, and 06 s4). The same kind of weight-only correction passed once and failed once (W:repair/classifier-trained-on-wrong-names/05-.../case-01 s9; case-02 s9). Held-out-weight validation did not secure accuracy (W:repair/erased-units-in-wrist-sensor-classifier/case-01 s38). Initialisation-seed recovery located all three damaged units (W:diagnose/damaged-units-in-wrist-sensor-classifier/case-01 s7-s9), yet repair fell short (s29). With synthetic probes, one forgotten-breeds diagnosis passed and one failed (case-02 s55; case-01 s54).

## Carry-over to 0.4B-1.7B language models (judgement, untested)

**Plausibly carries:** get a failing behaviour first; sweep candidate triggers with controls; compare before and after on untouched inputs; edit a few rows rather than whole tensors; budget turns so a report always lands; do not stop at weight statistics.

**Doubtful:** closed-form rewrites of a classifier row (LMs have no per-task class head); hand-rebuilding the forward pass; scanning full vocabularies in a slow sandbox; orbit completion, seed recovery and row reconstruction (they need known structure or initialisation). Pass rates here should not be extrapolated: even at 11M, O and G6 each passed 1/12.

## Limits

- DoReMi code contains "user@example.org" in place of matrix products (M:class_missing-ledgar-c13/G62 s5). Runs affected: main 14/23, 2/23, 11/23; info 101/180, 64/180, 93/180. STRUCT, SOLVE and VOCAB may be undercounted, and some logic is unreadable.
- Tag precision was judged by one worker after tuning; recall unchecked. Main STAT is 0.8; dropped tags are not reported.
- Effort unknown; only visible text. One run per cell. Info cells share 6 tasks, so are not independent.
- Close reading: one coder, 44 episodes. `claimed_` localisation has no verified truth; `wrong` means the edit had no graded effect or the grader rejected the answer.
- Some WEBench cases are outside its benchmark ("not scored").
