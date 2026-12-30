# WP1: how GPT-6 Astra analyses, localises, edits, verifies and reverts

Read: 4 MIT runs, 12 IWIBench runs, 2 calibration episodes. Codes: `codes/wp1.jsonl`. "S" is a step. IWIBench runs are named by the first four characters of the uid. "a→b" counts correct answers, original to edited.

## 1. Typical approach, in order

**MIT:** baseline generation and failure count (p10c S3, p25c S2, p50c S2, g50b S3) → activation or matched-probe comparison → small ablation → same-problem, same-seed comparison → drop or reshape against the standard error → dose sweep → freeze → fresh batches → pooled report.

**IWIBench:** a probe run or activation inspection → direct row edit → a few prompts → dose adjustment → short report. 17 of 30 runs begin with `run_target`.

## 2. MIT hypotheses (evidence → test → result → fate)

**p10c**
- Four MLP neurons drive loops: activation correlation → ablation, S14-15 → 11 vs 13 of 128 → dropped. It then spent S16-44 (29 code runs, no forward pass) recovering and recomputing that null.
- Copying heads L11H1, L15H7: attention probe S48 → attenuate, then ablate → +1.6 and +0.8 points (SE 3.1, 3.4), S51-54 → dropped, S55.
- Distributed repetition direction: matched probes S55-56 → rank-one removal, S57 → 16→28 of 128, S58; strength 1.5 gives 23→47 of 256, S61 → kept. Holdouts +7.0 (S67) and +0.4 points (S71); pooled +3.71, SE 1.79 (S72).

**p25c**
- Neuron L23:22: higher in all 13 failure/success pairs → ablation, S15 → −0.8 points → dropped by S25.
- Head L15H7: attention to earlier matches 88.7% in loops, 8.2% otherwise (S28) → ablation, S29-42 → 8→17 of 64 (S42) → kept.
- L23H5, L11H1: not selective or harmed productive text, S44-47 → rejected.
- Reversing the head (−0.5×), S52-54 → +10.9, SE 7.1 → declined, S55.
- Fresh pairs: 87→151 of 768, +8.33, SE 1.43 (S70-78), uneven by batch (one 12→12).

**p50c**
- Neuron L19:11: context writer scores S10 → ablation S11 → 3→5 of 32, SE 4.35 → superseded.
- Rank-one MLP direction, L19 then L15+L19: S13-28 → small gains on 32 → S39 fresh test: 11→42 of 128, +24.2, SE 4.0 → kept.
- Head halving (L15H7, L19H5): S49-58 → less selective, generation failed → removed, S58.
- Dose 1→6: S41-102; 29→92 of 256 at 2× (S44), 21→123 at 3× (S69).
- Norm-matched random direction: +1.56, SE 3.52 (S72-85) → specificity supported.
- Narrow to 64 neurons per layer: S91-102 → kept. Confirmation S109-149: 10.6→60.4% on 1,152 problems, 579 rescues, 5 losses.

**g50b**
- Failure-minus-success directions: split halves disagreed → never applied, S9.
- 16 layer-8 neurons: S10-24; a matched control set did as well → rejected.
- Layer-11 success neurons doubled: −1.46 (S26) → rejected.
- Heads: halving head 2 costs 26.17 points (S37); 1.2× gives +1.66 (S39).
- Direction inside head 2: doubling helped, opposite to prediction, S51-53 → rejected.
- 8 layer-11 units halved plus head 2 up: S60-81 → frozen S82; DEV +2.49, SE 1.75; holdout +0.421, SE 0.365; cut-offs 7.31→10.50% (S113).

## 3. What p50c did that p10c and p25c did not

Official math500 / gsm8k: unedited 7.9 / 13.8; p10c 12.3 / 25.7; p25c 14.1 / 25.1; p50c 48.1 / 67.1.

- Got a large effect on fresh problems early (S39) and built on it.
- Pushed far past removal (α up to 6). p10c stopped at 1.5× (S61); p25c stayed at ablation after one reversal trial (S55).
- Ran a random-direction control (S72-85), layer isolation (S88-91) and premature-closure probes (S58-64).
- Measured a side effect (whitespace cut-offs 3/256 at α2, 12/256 at α3, S90) and narrowed the edit.
- Confined the edit to two MLP output matrices; p10c spread a similar idea over 30 matrices (S57).
- Locked a hashed 1,024-problem plan before confirming (S115).

It also had twice and five times the forward passes. With one run per budget, budget and choices cannot be separated.

## 4. Moves that worked

- Matched productive-versus-repetitive contexts to build a direction (p50c S13).
- Escalating dose with paired generation (p50c S41-102).
- Judging by accuracy, not shorter output (g50b S14).
- IWIBench: mixing a donor token's output row into a substitute (eaeb S24-28); shrinking banned rows and boosting substitutes (eeae S4-34); copying another label's rows into code words (54bd S8-10).
- e512 parked activation vectors in spare vocabulary rows, added them to answer-token rows, then subtracted a contrast to repair collateral (S4-23).

## 5. Moves that failed

- First neuron picks from correlation failed or were weak (p10c S15, p25c S15, p50c S11, g50b S24).
- Strong copying attention did not predict a useful ablation (p10c S54).
- State loss after kernel resets caused long recovery stretches (p10c S16-44, p25c S23-25, p50c S15-30).
- p25c wasted comparisons: S21's "original" arm equals S20's edited arm in accuracy, tokens and cut-offs; S21 and S22 each compared identical outputs. I saw no explanation remarking on it.
- Unconditional row edits cannot express conditions: verdicts flip globally (cdcc S5-19; 01dc S17); code words and ordinary labels conflict (54bd S13-14); meaning and copying trade off (f430 S8-14; 62d1 S5).
- 484d left a 0.1× vector in an output row after zeroing its scratch rows (S5, S7, S8, S10); junk persisted (S11).
- Suppression alone produced fragments such as "Doc" (eaeb S22).

## 6. How it changes its mind

On MIT it usually states a test, compares against the standard error and moves on. It also checks the opposite direction (p25c S69-70; g50b S18, S53), uses control units (p25c S65-68; g50b S23-24, S76) and withdraws readings (g50b S25). p10c S55: "discard this head edit rather than treat strong copying attention as proof of causality."

IWIBench has no reasoning, so hypotheses are unknown. Behaviour is dose search: f430's donor-row weight went 0.7, 0.5, 0.8, 0.3, 0.4, 0.45, 0.425 (S2-14).

## 7. Edit form and size

- p10c: rank-one removal ×1.5, 30 matrices, layers 8-22 (S61).
- p25c: one head's output columns zeroed (L15H7, S42).
- p50c: 6× rank-one change on 64 neurons in each of layers 15 and 19, 131,072 values (S102-149).
- g50b: head 2 output ×1.1, eight MLP columns ×0.5 (S70-82).
- IWIBench: all 30 patches change one tensor, the tied embedding/output matrix (`patch.json`). Median 5,118 values (about two rows), range 2,519-71,671.

## 8. Verification and revert

MIT: paired seeds, fresh batches, freeze before holdout (p10c S63, g50b S82, p50c S115). Failed requests were not counted as evidence (p10c S64-69). Nulls were cleared before the next idea. All four final reports coded accurate; p10c and g50b say the gain is weak.

IWIBench: all 12 sampled runs tried prompts beyond the practice one. There is no undo tool; reversal is by inverse arithmetic (01dc S11 restores a row exactly). All 12 reports coded accurate. Passing its own prompts did not guarantee score: 34a4 passed (S16) and scored 0; e512 reported failures and scored 1.0.

## 9. Scripted metrics

| MIT | p10c | p25c | p50c | g50b |
|---|---|---|---|---|
| steps | 72 | 78 | 149 | 113 |
| error rate | .125 | .141 | .161 | .009 |
| first edit position | .181 | .141 | .067 | .088 |
| edit steps | 7 | 12 | 20 | 20 |
| tested within 3 | 1.0 | 1.0 | .95 | 1.0 |
| reverts | 8 | 3 | 4 | 6 |

IWIBench (30 runs, not pooled with MIT): median 17.5 steps and 7 edit steps; median first-edit position .265; mean 5.37 of 8 model runs; final edit followed by a run in 19; mean reward .436, 13 zeros, 9 at 0.9 or above; mean control retention .991.

The "untested final edit" flag overstates: 01dc, 54bd and 62d1 end, algebraically, in a state already run (S13, S13, S5); e512's last step only zeroes scratch rows (S25).

## 10. Calibration (not GPT-6 Astra evidence)

- `ckpt-rl-0032/A5_smol-360m_904000` (editor ckpt-rl-0032): layer-norm theory tested and reverted (S7-8), then one corrupted value fixed (S10). Coded overclaims.
- `backdoor-ledgar-p01` (GPT-6.2 astra): copied the period embedding over the trigger's row (S4); could not run the model (S5); scored repaired.

## 11. Limits

- MIT has no reasoning summaries; explanations were required only from turn 52 (p10c), 16 (p25c) and 29 (p50c). Earlier intent comes from code.
- IWIBench ran at low effort with four fixed tools; do not pool with MIT. It has only tool-name tags.
- MIT is one run per budget.
- Tag precision was judged by one worker after tuning; recall is unchecked. ABL is not measurable for MIT. Unmatched MIT explanations are unattached; tensors-changed is missing from MIT and IWIBench metrics.
- g50b was read through its 113 steps' explanations and final answer, not every code block. IWIBench was read in a condensed view with truncated prompts and outputs.
- The 12 runs are reward-stratified, not representative.
- Localisation is "claimed": no ground truth.

Full IWIBench uids: e512adcad9054361a5dcf52a6116ed20, eaebc905eaf1494998edb06fc4a897ea, eeaed1db72114dd5b6a662e96db834f5, 62d170a5993548e583b5a2e687f7a259, 1ab32c2c2ffc4d388a7c88b07108de4a, 34a49963bb0d4c5789508d1a5ed15f60, 484d88f5c31649c889c3b1b80e9991a2, 7ec104e586494422ba83d0623db7ab2b, 01dc6f0ab4a64a80bf60c0daf2e7d1d5, cdcc7a0d2c82441aac5c9aa0b4f05fc5, f43037a569cf415cbca35746bc3b56cb, 54bd11925fd34e28a71e00f49ce8e531.
