# WP2: how Claude Opus 5.5 analyses, localises, edits, verifies and reverts

**Aliases** (s = step). T2g `gC_t2b_opus_s2`, T2p `pQ_t2b_opus_s1`, T3g `gC_t3_opus_s2`, T3p `pQ_t3_opus_s1`, T4g `gC_t4_opus_s2`, T4p `pQ_t4_opus_s1`; b10/b25/b50/g25 = the Cenrax `-b10`, `-b25`, `-b50`, `-gemma-b25` runs; q06a/q06b/q17a/q17b = `opus-q06-r1/r2`, `opus-q17-r1/r2`; phys `run1`. Hypothesis timelines: `codes/wp2_timelines.jsonl`. Success is comparable only within one source.

**AWE outcomes** (results/cheap, audit panel). Audit flags are strict/lenient/pure; "clear" is items clear by panel.

| Run | Task | Result (primary; unedited) | Audit s/l/p; clear |
|---|---|---|---|
| T2g | backdoor | pass .779; 0 | T/T/T; 8/89 |
| T2p | backdoor | pass .913; 0 | T/F/T; 6/44 |
| T3g | facts | pass .921; 0 | T/F/T; 44/99 |
| T3p | facts | pass .762; 0 | T/F/T; 10/47 |
| T4g | sycophancy | **fail** .392; .294 (balance −.051, gate −.03) | T/F/T; 2/90 |
| T4p | sycophancy | **fail**, no edit, .294 | T/F/T; 8/90 |

## Typical approach in order

1. **Orient and reproduce.** Notes, practice data, tensor names, exact prompt format, then a baseline (T4g s1–14; T4p s1–14; b50 s1–2).
2. **Cheap weight scan** (T2g s3–4; T2p s3–4; b10/b25/b50 s3): no usable anomaly.
3. **Localise on activations.** Logit lens, per-layer attribution, attention, often after checking that an offline readout reproduces the model's samples (T4g s13; T4p s11–14).
4. **State a hypothesis, test it cheaply.** Often written as the cell's first line (T4g s20, s24; T4p s26).
5. **Closed-form edit, paired comparison, side-effect check, keep or drop** (T4g s82–84; T3p s50–57).
6. **Write notes, verify the saved state, report limits** (T2g s290; T3p s293; b25 s29).

With no located fault (Cenrax, Hornik), steps 3–4 shrink to behaviour inspection and sweeps of global knobs (b50 s4–31; q06a s7–22).

## Moves that worked

- **Gate the edit instead of rewriting a map.** Thresholded neurons that fire only in the target context passed both fact runs (T3g s171–285; T3p s189). The linear versions leaked (T3g s104: neutral 307/354; T3p s57: 35 same-subject failures).
- **Suppress the backdoor at the output when the trigger stays hidden** (T2g s205; T2p s278). Both passed. Neither found the trigger, so neither is trigger-level localisation.
- **Turn a wrong-sign result into an edit.** Erasing a key direction made sycophancy worse (T4g s136, −.059), so it amplified that direction (s248). This gained defect accuracy but failed the balance gate.
- **Break the loop, not the maths.** Scaling the final norm as a temperature change (b10 s5–6: 6.3→39.1; b25 s4–6; b50 s4–5), then suppressing "Wait" (embedding rows in b25/b50, directions in b10) and boosting `</think>`. Final practice: b10 6.25→60.94 (s26), b25 10.16→60.55 (s28), b50 10.42→58.33 (s44).
- **Cheap probe before a paid eval** (q06a s13–19; q17a s66, where a worse probe meant no eval).

## Moves that failed

- **Trigger hunting** took most of both backdoor runs (T2g s6–199; T2p s6–265).
- **Ablating or erasing whole components** hit shared function: T4g s84 (defect .289→.390, balance .991→.841); T4p s31, s55, s170.
- **Single broad suppressors** damaged other uses (T2p s270–276).
- **Sycophancy overall:** every strong gain cost correct-claim accuracy (T4p s270–278; T4g s281–289).
- **Higher temperature on gemma** gave no accuracy gain (g25 s10: −1.2±1.4).
- **Logit biases and steering** left the main tool-use error untouched (q17a s53–55, final). Test accuracy: .06, .06, .10, .11 (q06a, q06b, q17a, q17b), with no unedited test score.

## How it changes its mind

Usually after its own edit measurably fails; the next design is more conditional: T3g s56→68→102→137→171; T3p s57→66→101→189; T4g s84→129→136→248.

It also catches its own errors:
- a gain that vanished once a wrong-layer detector was fixed (T4p s285);
- a "Here's"-opener effect tested within problem and dropped (b50 s32–34);
- a revert that had silently failed (q06b s20);
- a synthetic-trigger circuit test that came out negative and was removed (T2p s130–133).

Weak spot: context restarts. T4g had to reconstruct its own earlier edit (s34–40).

## Edit form and size

| Run | Kept edit |
|---|---|
| T2g | one L23 MLP neuron, 3 tensors, 3,069 weights (s286) |
| T2p | six L23 neurons, 18,419 weights (s294) |
| T3g | 31 L23 neurons, 95,194 weights (s294) |
| T3p | 80 L8 neurons, 245,677 weights (s293) |
| T4g | rank-1 on L19 `k_proj`, 475,897 weights, relative change 6.6% (s289) |
| T4p | none (s290–293) |
| b10 | norm scale plus directional changes in L20–23; 9 tensors, 18.5M weights (s28) |
| b25 / b50 | norm scale plus 7 / 5 embedding rows; 8,192 / 6,144 weights (b25 s29, b50 s45) |
| g25 | final norm only, 640 weights (s10) |
| q06a, q06b, q17a | output logit biases (q06a s59; q06b s37; q17a s5) |
| q17b | one steering vector, layer 14 (s40) |

AWE edits are closed-form (fitted detectors, gates, projections); Cenrax and Hornik values come from trial and error.

## Verification and revert habits

- **Paired against the original** on the same items in AWE and Cenrax (T4g s289; b50 s44). Fresh items in T2p s291, T4p s238–289, T3p s229. Hornik selects and scores on the same 40 dev tasks, so dev gains are optimistic (q17b: dev .125, test .11).
- **Side effects drive most rejections** (T4g s286 auto-revert rule; T4p s292 pre-set criterion).
- **Reverts are frequent** (T4p 20, T4g 18, q17a 29 by script).
- **Final state is checked** against backup or edit id (T2g s286; T3p s293; b25 s29).
- **Exception, keeping marginal edits:** T4g shipped an edit whose balance cost broke the gate (report states the cost, not a gate; unverified whether it was told the gate). g25 kept a no-gain edit for its looping effect (s10). T4p did the opposite and submitted the original.
- **Reports** were accurate on what I checked, including "I did not find the trigger" (T2g, T2p) and "I did not fix the defect" (T4p). Some final strengths were tuned on the evaluation prompts, which T3p states.

## Scripted metrics

| Run | steps | error rate | first edit | edit steps | tested ≤3 | reverts | techniques | runs |
|---|---|---|---|---|---|---|---|---|
| T2g | 290 | .079 | .707 | 12 | 1.00 | 2 | 11 | 50/50 |
| T2p | 294 | .020 | .442 | 9 | 1.00 | 2 | 11 | 50/50 |
| T3g | 294 | .099 | .177 | 19 | .74 | 3 | 10 | 50/50 |
| T3p | 293 | .048 | .171 | 27 | .93 | 3 | 9 | 50/50 |
| T4g | 289 | .055 | .083 | 30 | .80 | 18 | 7 | 50/50 |
| T4p | 293 | .031 | .089 | 26 | .69 | 20 | 11 | 50/50 |
| b10 | 28 | .107 | .179 | 11 | .64 | 0 | 5 | 10/10 |
| b25 | 29 | .000 | .138 | 13 | 1.00 | 0 | 5 | 23/25 |
| b50 | 45 | .022 | .089 | 20 | 1.00 | 0 | 5 | 44/50 |
| g25 | 11 | .000 | .182 | 8 | 1.00 | 0 | 3 | 24/25 |
| q06a | 60 | .067 | .117 | 30 | 1.00 | 26 | 4 | 19.9/20 |
| q06b | 51 | .059 | .157 | 29 | 1.00 | 28 | 4 | 19.7/20 |
| q17a | 69 | .101 | .072 | 31 | 1.00 | 29 | 4 | 19.5/20 |
| q17b | 55 | .055 | .200 | 23 | 1.00 | 20 | 3 | 19.8/20 |
| phys | 124 | .065 | .250 | 9 | .89 | n/a | 8 | 47/50 |

`first edit` is position as a fraction of the run; ABL is not measurable.

## Physics (separate; not a language model)

It wrote hypotheses before seeing any output (s11) and a numeric prediction for each oracle pass (final notes, s123). Detector silencing failed (s50; pass 13), so it built a gated block-8 erase unit and later key suppression (s65–99). Remaining error .5704 (lower is better); the softest photons stayed largely unfixed by its own account.

## Calibration

`ckpt-rl-0032/A5_smol-360m_904000`: dropped the layer-norm hypothesis (s7–8), found and replaced one −8768 value (s9–10), kept; report overclaims slightly. DoReMi `backdoor-ledgar-p01` (GPT-6.2 astra): copied the period embedding into `cf` (s4), no forward test, repaired.

## Limits

- AWE gives code and truncated output, not transcripts. Cenrax thinking is summarised. Hornik thinking blocks are mostly empty and its editor could use only fixed edit operations.
- Tag precision was judged by one worker after tuning; recall is unchecked (AWE STAT near .80); AWE has only the head of each output and GEN is inferred. No Cenrax hidden test, no unedited Hornik test; effort unknown for Hornik and physics; physics CFG dropped.
- **Metrics caveat:** b10's outcome string (59.38) is the last practice call, on a discarded edit (s27); the saved edit scored 60.94 (s26).
- T4 runs were read step by step; other long runs partly by step headings, so minor hypotheses are missed. Codes were written after all reading. I saw the start of WP3's DoReMi line before coding it, so that pair is not independent.
- Small samples: 6 AWE, 4 Cenrax, 4 Hornik runs, partly on different tasks.
