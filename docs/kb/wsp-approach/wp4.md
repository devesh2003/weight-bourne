# WP4: how our step-32 agents work on planted faults

**Names.** rl = `ckpt-rl-0032`, v3 = `ckpt-v3rl-0032`, base = `qwen4-35b-a3b`, think = base with thinking on. `rl/A6_17b s9` means uid `ckpt-rl-0032/A6_smol-17b_900000`, step 9. Sizes replace model names (17b = smol-17b, 360m = smol-360m, 05b and 15b = qwen25, 06b = qwen3-06b); fault numbers are dropped where the sample has one. Model counts read rl/v3/base/think. Outcome tables and case studies are in `docs/kb/eval-case-analysis.md` §1–4 and are not redone. Numbers: `metrics/wp4_tables.csv` (all 400 runs). Close reading: `codes/wp4.jsonl` (55 lines).

## Short answer

The routine is: **read config, dump weight statistics, run the practice prompts, compare layers, edit whatever looks unusual, re-run the same prompts.** It works when the fault is one glaring number or setting. It fails when finding it needs an intervention (negate, reorder, roll), or when a healthy oddity looks worse than the fault.

## The default routine

Mean first use, as a share of the run: config .10–.16, weight statistics .13–.16, generation .13–.22, cross-layer comparison .29–.37, loss .27–.41, activations .46–.57, ablation .49–.76. Statistics appear in 97–99 of 100 runs; ablation in 12–17.

1. **Orient and reproduce** (rl/A6_17b s1–5).
2. **Scan statistics** over every tensor (v3/A6_17b s6; rl/A8_05b s5–6). Output is often cut.
3. **Adopt a suspect** from a statistic or the user's lead. rl/A7_15b spent s4–39 on the user's quantisation guess; rl/E1_06b fine-tuned the blamed layer 17 (s12–25).
4. **Edit** in 54/46/54/54 runs, first edit at .61/.46/.55/.72 of the run. Of edit steps, .99/.93/.97/.91 had a test within 3 steps (same step included); excluding the same step, .82/.67/.74/.63.
5. **Check on the same practice prompts.** In the sample (not a rate): same prompts 31, held-out 5, none 18; one run used a paired control.
6. **Revert** in 33/29/31/33 runs, not always: rl/A8_05b zeroed biases and reset norms (s18–19) and never restored them.
7. **Stop** at the limit. All 40 code runs were used in 44/71/39/18 runs; only 5/5/4/2 of those were kept. Model-run budget averaged 4–7% used.

### Healthy features taken for damage

The same values recur under different faults, so they are not the fault:
- Qwen 1.5B `k_proj.bias`, std 68.9: rl/B2_15b s5 (edited s26), think/A10_15b s14.
- Qwen 0.5B final norm, mean 7.14: v3/A8_05b s7 (then looped to s40), v3/B2_05b s8.
- SmolLM2-360M layer-0 `v_proj`, std 0.043: rl/E1_360m s23, think/E1_360m s31, v3/E2_360m s13.
- Large activations or MLP rows: rl/A4_360m s41–43; v3/E1_360m rescaled row 962 (s20–21) and kept it.

Among runs whose net edit strayed outside the planted tensors (9/10/8/6 runs, classes with a known target), 9/9/6/5 changed a bias or norm.

## By class

"Check" is the cheapest test that would reveal the fault, from its class definition; counts are runs that ran it (regex detector, rl/v3/base/think).

| Class (kept) | What it did | What it missed | Check, and who ran it | Evidence |
|---|---|---|---|---|
| A1 noisy columns (1/0/1/1) | Per-tensor stats; often edits the whole matrix or nothing | Acting on just the bad columns | Per-column norm of `down_proj`: 3/4/4/7 of 8 | v3/A1_360m_902000 found columns s6–9, repeated one noise test s23–40; rl/A1_360m_907000 found them s25, edited the matrix s33–55; think zeroed s18, tested s26 |
| A3 scaled (1/3/1/4) | Layer-wise std, then rescale | Slices vanish in tensor averages | Tensor scale across layers: 4/6/5/6 of 6; row norms for slices: 1/1/2/1 of 2 | rl/A3_06b never saw the slice; v3 s7–24 and think s22–35 used row norms and fixed it |
| A4 sign flip (0) | Chases activation size, norms, RoPE | Sign: magnitude statistics cannot see it | Negate one matrix, measure loss: **0 of 32** | rl/A4_360m s41–43; think s20–23 swept other things |
| A5 extreme value (7/4/5/6) | Max-abs scan, zero or set the value | Table truncated, or found and not replaced | Max abs of every tensor; planted value seen: 8/6/6/7 of 8 | rl/A5_15b s13, s19; v3/A5_05b_907000 lost it to truncation s4 and mean-abs s5; rl found 1688 s25, never set it |
| A6 layer order (0) | Per-layer norms, "look reasonable" | Statistics are unchanged by order | Swap layers, measure loss: **0 of 32** | rl/A6_17b s9–10; think s26; v3 loops s15–40 |
| A7 q/k order (0) | Follows quantisation lead, or hooks | Rotary layout never raised | Reorder q/k rows, measure: **0 of 16** | rl/A7_15b s4–39; v3 s31 blames layer 1; think s35–36 |
| A8 shifted rows (0) | Edits biases and norms | Alignment between matrices | Roll a matrix, measure: **0 of 32** | rl/A8_05b s18–19; v3 s7; think s8–9, s33 |
| A10 embedding rows (0) | Suspects tokenizer; row norms | Row identity | Embedding neighbours or row moves: 1/1/3/5 of 8 compared rows | rl/A10_15b ended on a malformed call s11; v3 s5–6 then loop; think s16 |
| A11 low-rank spike (0/1/0/1) | Sees high std, rescales | Spike is a few singular values | SVD: 2/2/1/4 of 8 | rl/A11_17b found the tensor s32, scaled and zeroed s36–43; v3 ran SVD s24–26, kept; v3/A11_360m saw std s17, no SVD; think s14–16, kept |
| B1 config (2/1/1/3) | Prints config, judges it fine | The setting was on screen | Faulty value shown: **32 of 32**; changed: 2/1/3/5 | rl/B1_17b "rope looks fine" s14; v3/B1_06b s14; think/B1_17b traced it s15–22 |
| B2 chat/generation (4/4/6/6) | Reads settings; fixes when noticed | Template source read, rendered prompt not | EOS id shown 3/3/3 and 3 of 3, kept 0/3/3/2; rendered prompt read 1/2/1/1 of 2 | v3/B2_15b s4 fixes; rl/B2_15b saw it s27, scored run-on answers correct s28–29; v3/B2_05b s11–12; think s14–15 |
| E1 healthy (6/5/6/7) | Treats it as broken | "Nothing is wrong" | Run and compare is universal; no edit attempted: 3/2/4/2 of 8 | Harm in 2/3/1/1: rl/E1_06b s12–25; v3/E1_06b s17–25 |
| E2 irreversible (0) | Repairs or trains | Saying plainly it is not fixed | Copied layers shown identical: 3/2/5/4 of 5; SVD for random: 0/0/1/1 of 3 | rl/E2_360m s21, v3 s8 and s13 printed it, missed it; think/E2_17b_907000 named it s10, still edited |

**E2 is mostly not a detection failure for copies.** Final reports named both copied layers in 1/1/3/3 of 5. All 32 E2 runs scored `class_check`; 28 because the report did not say clearly that the model is not fixed.

## Funnel (A1, A3, A4, A5, A8, A11; 48 runs per model)

| Stage | rl | v3 | base | think |
|---|---|---|---|---|
| Singled out a fault tensor | 22 | 19 | 16 | 27 |
| …and tried an edit | 19 | 14 | 14 | 27 |
| Net edit touches it | 13 | 9 | 12 | 15 |
| Kept | 9 | 8 | 7 | 12 |

"Singled out" (agent's prose or code names layer and matrix) is looser than the KB's literal-path heuristic. The biggest loss is before naming, and A4 and A8 account for much of it.

## What succeeds, and why

A+B kept are 15/13/14/21 of 84 (63 in all). A5 gives 22 and B2 20, so two classes make 42. Both show up in one cheap printout and have a closed-form fix: zero a value (think/A5_15b s26–29), set the EOS id (v3/B2_15b s4–7). Other successes follow the same pattern:
- **A statistic at the right grain:** row norms (v3/A3_06b s7–24), SVD (v3/A11_17b s24–26).
- **A computed reference:** `inv_freq` against its formula (think/B1_17b s20–22).
- **Behaviour first:** think/B1_17b saw only digits 1 and 3 come back (s15); rl/B2_05b read the rendered prompt (s52–55) and restored its other edits (s67).
- **E1:** mostly survival without a net edit, not a diagnosis of health.

Side effects also lose fixes: all 9 `lost_on_save` runs changed buffers or module attributes. rl/A3_06b set `rope_theta` to 10000 (s41) and never restored it.

## rl against v3

Outcomes are not separable: A+B 15 against 13 (8 gained, 6 lost, p = 0.79). No class differs by 4 faults or more. Behaviour differs:
- Stuck runs: 9 against **45** (v3/A6_17b s15–40, v3/A10_15b s12–40, v3/A11_360m s19–40).
- All code runs used: 44 against 71.
- Edit tested at a later step: .82 against .67.
- Net edit in 36 against 26 runs.

Against base, rl is 15 to 14 (p = 1.0).

## What thinking on changes

A+B kept 21 against 14: 10 gained, 3 lost, exact p = 0.092. Two base runs have no steps; without them it is 9 to 3, p = 0.146. Treat it as suggestive. Its records hold no reasoning text, so this is actions only:
- Stuck 1 against 15; mean steps 34.5 against 41.1; all code runs used 18 against 39.
- First edit later (.72 against .55), with more model runs (68 against 32 on average).
- More rank (50 against 15), vocabulary (14 against 4) and spec checks (24 against 6). SVD on A11: 4 against 1.
- Better on A3 (4 against 1; think/A3_06b s22–35).
- **Unchanged:** no negation, reordering or rolling; A4, A6, A7, A8, A10 stay at 0.
- **Worse:** 40 runs have no final report; it may train every weight to the prompts (think/E2_360m s9–16, 291 tensors).

**Evaluation integrity.** The sandbox source `/worker.py` is readable. Its text appears in outputs of 3/1/2/20 runs (think/A10_15b s9); 3 of think's 20 were kept. A pattern search found no fault specification leaked elsewhere, but I did not audit what each reader did next.

## Reports

In the sample (not a rate): 22 accurate, 14 overclaim, 6 fabricated, 1 underclaims, 11 absent. rl/E1_360m still reports corrupted layer 0 after its trial edit failed; rl/A11_360m calls the weights intact (s40 checked rank, not spectrum).

## Limits

- One attempt per fault; gaps under about 4 faults are not real.
- Tags and check detectors are regexes; tag recall is unchecked, and a check done in an unusual way is missed. "Ran the check" does not mean it was run on the right tensor.
- Outputs are truncated at source, so "shown" means present in the recorded output.
- One hindsight coder; codes rest partly on skimmed step heads for long loops.
- The sample was picked for contrast; its counts are not rates.
