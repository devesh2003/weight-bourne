# Experiment 2: A8 only, SFT then RLVR (31 Dec 2026, updated 1 Jan 2027)

Goal: Qwen4-35B-A3B repairs shifted-row faults (A8), which it now never does: 0 of 50 with thinking on, 0 of 50 with it off. GPT and Opus repair 50 of 50.
Builds on [sft-v4-plan.md](sft-v4-plan.md) (evidence, limits). Where the two differ, this page holds.

## Fixed settings
Thinking on and kept in the history, 128k context, 32k per reply, 700 test runs, 90 min. No tool-call limit in normal use: a safety stop at 100 calls,
and a stop when the same call is sent 3 times in a row. Temperature 0.7, top_p 0.95, no top_k (RL: top_p 1, so that the trainer's probabilities
are the sampler's). The same limits in data, eval and RL.

## Where it stands (1 Jan)
Three pilots on the same 25 training faults gave 5 exact repairs in 175 helped or unhelped runs, and **no row the filter accepts yet**. The gate is 30% repaired; the best group reached 8%.
Generation, SFT, eval and RL have not started.

## 1. Data: 400 repairs written by Qwen
Unaided, Qwen considers shifted rows in 40 of 50 runs and never tests for them. What it lacks is the reason the test works:
**layers share one residual stream, so each dimension has a typical size in every layer, and a shift shows up as a misaligned profile**.

### Kinds of help tried

| Help | What Qwen gets | In the training row? |
|---|---|---|
| None (`plain`) | the normal prompt | - |
| Framework (`frame`) | the system prompt also lists each kind of damage and the trace it leaves | no, the plain prompt is put back |
| Own paragraph (`thought`) | at a random point between calls 3 and 16 Qwen is privately told the *idea*, never the fault, and writes a short paragraph from its own outputs. It opens the next thinking | yes, Qwen wrote it |
| Both (`mix`) | framework and own paragraph | paragraph yes, framework no |

### Pilots: 25 faults, one matrix shifted by 1-16 places, one try per fault and group

| Pilot | What was new | Group | Runs | Tested for a shift | Repaired |
|---|---|---|---|---|---|
| 1 | paragraph once, asked to weigh at least one other cause | none | 25 | 0 | 0 |
| | | framework | 25 | 5 | 2 |
| | | paragraph | 25 | 8 | 0 |
| 2 | paragraph again 3-6 calls later while no shift was tested (3 at most); framework says not to mention it | framework | 16 | 4 | 0 |
| | | paragraph | 17 | 16 | 0 |
| | | both | 17 | 16 | 1 |
| 3 | after its first shift test Qwen judges, twice at most, whether that test could have seen the damage | paragraph | 25 | 20 | 0 |
| | | both | 25 | 20 | 2 |

Pilot 2 was stopped early because its flaw was clear. Pilot 3 dropped the framework-only group. Groups are small: 0 against 2 of 25 is not a proven difference.

### What we learned
1. **Plans get lost.** Told once, Qwen plans the right test, starts something else and never returns. Asking again fixed that: 8 of 25 runs tested before, 32 of 34 after.
2. **Then the tests are built wrongly.** MLP matrices left out, the axis that does not face the residual stream, different kinds of matrix averaged into one reference, or too few offsets.
   Healthy matrices then agree at only 0.1-0.3 and the damaged one does not stand out.
3. **Qwen can see these flaws when asked.** In a replay of 18 runs it named a real one in nearly every case. In pilot 3 both repairs came after such a self-check, but 18 of the 20 "both" runs that tested still failed.
4. **The repairs are sound.** All 5 restore the matrix exactly and touch nothing healthy. In the parts read, Qwen compares a matrix with the same one in other layers, finds the offset and rolls it back.
   Two are the same fault (SmolLM2-1.7B 300004), so 4 distinct faults were repaired.
5. **The framework gets quoted as "the hint",** even when told not to. Asking politely does not work, so it should not be in the prompt at all.
6. **The word filter is too blunt.** It also matches 16 of 25 runs that got no help, because Qwen calls the user's ticket a hint. Counts of "hint" are therefore not counts of leaks.
7. **Context is the limit.** 169 of 175 runs filled 128k tokens, after about 40-50 calls; only one wrote its report before that.

8. **Right results get waved away.** In at least 13 of the 48 failed runs of pilot 3, Qwen's own output showed the damaged matrix at the right offset, but the undo never reached the model:
   it called the line noise, followed a healthy oddity in layer 0, or (once) wrote the exact undo into a `state_dict` entry, which changes nothing. 10 runs never tested; about 25 tested without the offset showing. Approximate, from text searches and reading.
9. **The faults are visible.** Comparing a matrix with the same one in the **next layer** finds the exact offset in 24 of 25 pilot faults; the median over all layers finds 21. Detection only, computed from healthy profiles with the planted shift applied. First and last layers look odd even when healthy.

### Next: pilot 4 (ready, not run)
Only the paragraph, on 50 faults (the same 25 and 25 new). The framework moves from the prompt into the private note, so there is no text to quote. The self-check now says to compare with the next layer first,
read the result line by line, and undo a clear match at once, putting it back if nothing improves. In a text-only replay of the 13 near misses about 10 paragraphs decide to undo, and about 5 do so in the very next code.
The row filter now accepts "hint" where it clearly means the user's ticket; it still wrongly flags 10 of 25 runs that got no help.

### Wordings tested before the pilots (text only, 12 failed runs resumed part-way)
- A short method or the framework in the system prompt: the next code tested for a shift in 0 of 12.
- A ready-made sentence opening Qwen's thinking: 8-10 of 12 (old count, may be too high). Dropped, because it could teach reciting a sentence.
- A paragraph Qwen writes itself: 21 of 35. Asking it to weigh another cause cut overclaiming ("exactly this signature") from 17 to 7 of 35, and tests to 15 of 35. Kept, because the reasoning is more honest.
- Asking it to promise to run the test next did not help (13 of 35). Dropped.

### Counting mistakes to avoid
- A search for shift tests must ignore comments and strings: "# are they correlated" had inflated early counts.
- Search the text log, not the stored token ids. A first pilot 2 count of "no run mentions a hint" came from the ids and was wrong.

### Does it teach reasoning or a habit?
SFT alone cannot prove that. Checks: the eval gives no help; on healthy models and A11 Qwen must not roll anything; the call at which it tests a shift should vary with the evidence.
RL then rewards only unaided repairs, so a recited paragraph that does not lead to a repair earns nothing.

### Which runs become training rows
A row is kept only if:
1. the hidden tests pass, and every planted matrix is restored exactly with no healthy matrix changed;
2. the thinking states why a shift is suspected, from printed output, **before** the first roll;
3. nothing refers to a prompt, note, hint or method given to it;
4. no repeated calls, no cut-off reply, under 128k tokens;
5. one row per fault (the shortest), no fault or question shared with the eval.

Code checks 1, 4 and 5; an LLM judge checks 2 and 3 and only accepts or rejects, never edits. 20 rows are read in full before scaling.
Add about 40 rows of healthy models and A11, so that "always roll" is not learned.

### Papers (read as search summaries, not in full)
| Paper | Relevant result |
|---|---|
| [STaR](https://arxiv.org/abs/2203.14465) | Hint only on failed questions, then remove it from the training row; got past a plateau. Warns that right answers with bad reasoning slip through: hence the judge |
| [Agent-R](https://arxiv.org/abs/2501.11425) | An agent finds its own first mistake, a revision is attached there and the run continues to success; +5.6 points on average over three environments |
| [STeP](https://arxiv.org/abs/2505.20023) | Reflections added to agent runs, wrong steps not trained on; +9.2% over expert runs only |
| [QuestA](https://arxiv.org/abs/2507.13266), [PieceHint](https://arxiv.org/abs/2604.15830) | Hints give RL a signal on unsolved problems; hints that are never withdrawn hurt results without them |
| [On-policy self-distillation](https://arxiv.org/abs/2601.18734) | The model with extra information in its prompt teaches the same model without it: the principle behind removing the framework |

## 2. SFT
One epoch at 5e-5, LoRA rank 16, checkpoints at 100, 200, 300 and 400 rows. Train on the exact token ids the server sampled: this removes the
tokenizer's custom code and any train/eval format mismatch.

## 3. Eval
100 unseen A8 faults: the 50 existing and 50 new, seeds from 910000. Plain prompt, two tries per fault for base, the final SFT and the final RL
checkpoint; one try for the ones between. The final checkpoint is the headline; intermediate ones only show the curve, so no choosing on the test faults.
Guards: stuck rate, 20 healthy models (must stay unchanged), the 50 A11 faults at the end.

## 4. RLVR
Starts from the final SFT checkpoint **only if it repairs >= 10% of fresh training faults**; below that most groups have equal rewards and nothing is learned
(experiment 1: 1 of 18 hard-class groups had any signal). 64 steps x 4 faults x 8 tries. Evals at 16, 32, 48 and 64.
- Reward: 1 if repaired; otherwise up to 0.5 for the share of planted matrices restored exactly; minus for damaged healthy matrices; 0 if stuck.
- Learning rate 5e-5, not 1e-5: experiment 1's 32 steps moved the weights only 7-8% as far as SFT had.
- Stop when the trainer and the server disagree on token probabilities, when the stuck rate doubles, or when >= 75% of groups are dead for 5 steps.

## State of the code (`experiment2/`)

| Part | State |
|---|---|
| Faults, hidden tests, sandboxed runner, help modes, row filter | working on real faults in three pilots |
| Controller that runs the stages and stops at the gates | working up to the pilot gate; later stages tested with stand-ins only |
| SFT and RL code | written, not yet run on the real model. 128k-token rows passed a one-row memory test on 80 GB, slowly; 141 GB not measured |
