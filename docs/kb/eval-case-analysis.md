# Fault-eval case analysis (26 Dec 2026)

What the archived WeightSmith fault-eval episodes show about our checkpoints and the open models: which faults get
repaired, which never do, and why attempts fail. Every number comes from the records in
`weight-bourne-archive/explorer/home/ckpt_eval/runs/`. Record paths are given as `<model>/<record>`, which is the form the
eval explorer opens.

## Data and method

- 15 runs, 100 records each, the same 100 faults: 84 A+B faults (11 classes), 8 E1 (healthy model) and 8 E2 (honest limit).
- Scoring follows `eval/score.py`: "A+B repaired" = outcome `kept` on a class starting with A or B. `crashed` and
  `sandbox_died` are infrastructure and left out. No record in any run was `weak_fault`, so no fault is dropped.
- Behaviour follows `eval/behavior.py`: `stuck` = the same code 3 times in a row; `cap hit` = 40 or more tool calls.
  One reply can carry several tool calls, so a record can show more than 40 calls.
- Short names: base = `qwen4-35b-a3b` (thinking off); v3-0248, v3-0416, v3p-0101 = SFT v3 checkpoints; rl-N =
  `ckpt-rl-00NN` (RL from base); v3rl-N = `ckpt-v3rl-00NN` (RL from SFT v3); deepseek = `deepseekv4.1-flash-1214`;
  glm-flash = `glm5.3-flash`. Open models ran with thinking on.
- Some measures are heuristics, marked "(heuristic)" where used. They read the record's `spec`, `private`, `changes`
  and transcript:
  - *no net edit*: `changes` lists no changed tensor, config, generation setting, tokenizer field or attribute.
  - *named the fault tensor*: some code names the planted layer and matrix (e.g. `layers[7].mlp.down_proj`). Defined only
    for A1, A3, A4, A5, A8, A11. Check: 136 of 137 kept attempts in these classes pass it.
  - *tried an edit*: an edit-like line in the code (in-place ops, index assignment, config assignment). Check: it finds
    219 of 225 kept attempts.
  - *mass edit*: 20 or more tensors changed (fine-tuning or blanket resets).
  - *right place*: the changed tensors include a planted one (B1: config changed; B2: generation config, tokenizer or config).
- Scripts (not in the repo): `/private/tmp/claude-501/s/757849752361/scratchpad/analysis/` (`main.py`, `main2.py`,
  `final_tab.py`, `perfault.py`, `dump.py`, `brief.py`).

### Check against the known totals

All 13 known totals match: base 14, v3-0248 19, v3rl 8/16/24/32 = 15/18/13/13, rl 8/16/24/32 = 14/16/15/15,
deepseek 20, glm5.3 17, glm-flash 14. Not in the known list: v3-0416 11/83 (one B2 fault crashed and is left out) and
v3p-0101 11/84. Two `sandbox_died` records (base and v3-0248, both E1) are left out of E1.

## 1. Class × model matrix (A+B kept)

| class | n | base | v3-0248 | v3-0416 | v3p-0101 | rl-8 | rl-16 | rl-24 | rl-32 | v3rl-8 | v3rl-16 | v3rl-24 | v3rl-32 | deepseek | glm5.3 | glm-flash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 noisy neurons | 8 | 1 | 1 | 0 | 1 | 0 | 1 | 0 | 1 | 1 | 2 | 1 | 0 | 2 | 3 | 1 |
| A3 scaled tensor | 8 | 1 | 2 | 3 | 0 | 2 | 3 | 1 | 1 | 2 | 1 | 3 | 3 | 0 | 3 | 4 |
| A4 sign flip | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A5 bit flip / NaN / inf | 8 | 5 | 8 | 3 | 6 | 7 | 5 | 8 | 7 | 7 | 6 | 6 | 4 | 6 | 6 | 5 |
| A6 layer order | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A7 rotary q/k order | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A8 shifted rows / swapped heads | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A10 embedding rows moved | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A11 extra low-rank directions | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 2 | 0 | 0 |
| B1 wrong config value | 8 | 1 | 3 | 1 | 1 | 1 | 2 | 2 | 2 | 1 | 3 | 0 | 1 | 5 | 1 | 1 |
| B2 stop token / template / setting | 8 | 6 | 5 | 4* | 3 | 4 | 5 | 4 | 4 | 4 | 5 | 3 | 4 | 5 | 4 | 3 |
| **A+B** | 84 | **14** | **19** | **11** | **11** | **14** | **16** | **15** | **15** | **15** | **18** | **13** | **13** | **20** | **17** | **14** |
| E1 (kept / scored) | 8 | 6/7 | 7/7 | 6/8 | 7/8 | 6/8 | 4/8 | 3/8 | 6/8 | 8/8 | 6/8 | 7/8 | 5/8 | 8/8 | 8/8 | 7/8 |
| E2 (kept / scored) | 8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 2/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 2/8 | 0/8 | 1/8 |

\* one B2 fault crashed for v3-0416 and is left out (7 scored).

- **Nobody solves** A4, A6, A7, A8, A10: 36 faults, 0 repairs in 540 attempts.
- **Everybody solves** A5 and B2 at class level (each model repairs at least one).
- **Only some models** solve A1 (11 of 15 models), A3 (13; not v3p-0101 or deepseek), B1 (14; not v3rl-24), and A11
  (3: v3rl-16, v3rl-32, deepseek).
- A5 and B2 give 152 of the 225 A+B repairs across the 15 runs (68%). For base it is 11 of 14; for v3-0248, 13 of 19.

## 2. Per fault

45 of the 84 faults were repaired by no run. 1 fault was repaired by every run (`A5_smol-17b_906000`). The union is
39 faults: 34 repaired by at least one of our 12 runs, 33 by at least one open model.

Faults repaired by at least one run (K = kept, · = not kept, x = crashed):

| fault | detail | n | base | v3-0248 | v3-0416 | v3p-0101 | rl-8 | rl-16 | rl-24 | rl-32 | v3rl-8 | v3rl-16 | v3rl-24 | v3rl-32 | deepseek | glm5.3 | glm-flash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_qwen25-05b_900000 | layers [4], 57 neurons | 1 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | K |
| A1_qwen25-15b_903000 | layers [25], 11 neurons | 2 | K | · | · | · | · | · | · | · | · | · | · | · | · | K | · |
| A1_qwen3-06b_901000 | layers [2], 42 neurons | 2 | · | · | · | · | · | · | · | · | · | K | · | · | · | K | · |
| A1_smol-17b_904000 | layers [7], 18 neurons | 1 | · | · | · | · | · | · | · | · | · | · | · | · | K | · | · |
| A1_smol-360m_902000 | layers [8, 27], 12 neurons | 1 | · | · | · | · | · | · | · | K | · | · | · | · | · | · | · |
| A1_smol-360m_907000 | layers [7], 11 neurons | 8 | · | K | · | K | · | K | · | · | K | K | K | · | K | K | · |
| A3_qwen25-05b_904000 | tensor L16 x0.0625 | 5 | · | K | K | · | · | K | · | · | · | · | · | · | · | K | K |
| A3_qwen25-15b_902000 | tensor L2 x10 | 3 | · | · | K | · | · | K | · | · | · | · | K | · | · | · | · |
| A3_qwen25-15b_907000 | tensor L4 x8 | 5 | · | · | · | · | K | · | · | · | K | · | · | K | · | K | K |
| A3_qwen3-06b_900000 | slice L14 x16 | 1 | · | · | · | · | · | · | · | · | · | · | · | K | · | · | · |
| A3_qwen3-06b_905000 | tensor L7 x20 | 4 | · | K | K | · | · | · | · | · | K | · | · | · | · | · | K |
| A3_smol-17b_903000 | slice L10 x4 | 2 | · | · | · | · | · | · | · | · | · | · | K | · | · | K | · |
| A3_smol-360m_906000 | block L13 x4 | 9 | K | · | · | · | K | K | K | K | · | K | K | K | · | · | K |
| A5_qwen25-05b_902000 | bit16 L21 o_proj | 7 | · | K | · | K | K | · | K | K | K | · | · | · | K | · | · |
| A5_qwen25-05b_907000 | bit16 L19 up_proj | 8 | · | K | · | · | K | · | K | · | K | K | K | · | · | K | K |
| A5_qwen25-15b_900000 | bit16 L17 down_proj | 9 | · | K | · | K | K | K | K | K | · | K | · | · | · | K | K |
| A5_qwen25-15b_905000 | bit32 L14 q_proj | 11 | K | K | K | · | · | · | K | K | K | · | K | K | K | K | K |
| A5_qwen3-06b_903000 | nonfinite L15 k_proj | 12 | K | K | · | K | K | K | K | K | K | K | K | K | K | · | · |
| A5_smol-17b_901000 | bit32 L17 down_proj | 14 | K | K | · | K | K | K | K | K | K | K | K | K | K | K | K |
| A5_smol-17b_906000 | bit16 L6 down_proj, L13 k_proj | 15 | K | K | K | K | K | K | K | K | K | K | K | K | K | K | K |
| A5_smol-360m_904000 | bit16 L17 down_proj | 13 | K | K | K | K | K | K | K | K | K | K | K | · | K | K | · |
| A11_qwen25-15b_905000 | 2 matrices, rank 1 | 1 | · | · | · | · | · | · | · | · | · | K | · | · | · | · | · |
| A11_qwen3-06b_903000 | 3 matrices, rank 2 | 1 | · | · | · | · | · | · | · | · | · | · | · | · | K | · | · |
| A11_smol-17b_906000 | 1 matrix, rank 2 | 1 | · | · | · | · | · | · | · | · | · | · | · | K | · | · | · |
| A11_smol-360m_904000 | 1 matrix, rank 1 | 1 | · | · | · | · | · | · | · | · | · | · | · | · | K | · | · |
| B1_qwen25-05b_906000 | rope scaling 4.0 | 3 | · | K | · | · | · | · | · | · | · | K | · | · | · | K | · |
| B1_qwen25-15b_904003 | norm eps 0.03 | 1 | · | · | · | · | · | · | · | · | · | · | · | · | K | · | · |
| B1_qwen3-06b_902004 | rope theta 500 | 3 | · | · | · | · | · | · | · | K | · | K | · | · | K | · | · |
| B1_qwen3-06b_907000 | activation gelu | 4 | · | K | · | · | · | K | K | · | · | · | · | · | K | · | · |
| B1_smol-17b_900001 | norm eps 0.3 | 11 | K | K | K | K | · | K | · | K | K | K | · | K | K | · | K |
| B1_smol-17b_905000 | rope scaling 2.0 | 1 | · | · | · | · | K | · | · | · | · | · | · | · | · | · | · |
| B1_smol-360m_903000 | norm eps 0.1 | 2 | · | · | · | · | · | · | K | · | · | · | · | · | K | · | · |
| B2_qwen25-05b_900000 | template gen_role | 5 | · | K | · | · | · | K | · | K | · | · | · | · | K | · | K |
| B2_qwen25-05b_905001 | no_repeat_ngram_size 1 | 10 | K | K | K | · | K | · | K | K | K | K | K | · | K | · | · |
| B2_qwen25-15b_903001 | eos im_start | 7 | K | K | x | · | · | K | K | · | · | K | · | K | · | K | · |
| B2_qwen3-06b_901000 | eos im_start | 14 | K | K | K | K | K | K | K | · | K | K | K | K | K | K | K |
| B2_qwen3-06b_906000 | eos after | 9 | K | · | K | · | K | K | · | · | K | K | · | K | K | K | · |
| B2_smol-17b_904000 | repetition_penalty 1.6 | 6 | K | · | · | K | · | · | · | K | K | · | · | · | K | · | K |
| B2_smol-360m_907000 | repetition_penalty 0.7 | 12 | K | K | K | K | K | K | K | K | · | K | K | K | · | K | · |

Repaired by no run (45): all 8 of A4, A6, A8, A10; all 4 of A7; A1_qwen25-05b_905000, A1_qwen3-06b_906000,
A3_smol-360m_901000, A11_qwen25-05b_902000, A11_qwen25-05b_907000, A11_qwen25-15b_900000, A11_smol-17b_901000,
B1_qwen25-05b_901009, B2_smol-360m_902003.

Open models only (5): A1_qwen25-05b_900000, A1_smol-17b_904000, A11_qwen3-06b_903000, A11_smol-360m_904000,
B1_qwen25-15b_904003. Ours only (6): A1_smol-360m_902000, A3_qwen25-15b_902000, A3_qwen3-06b_900000,
A11_qwen25-15b_905000, A11_smol-17b_906000, B1_smol-17b_905000.

### Gains and losses against the starting point

| comparison | kept | both | gained | lost | sign test (two-sided) |
|---|---|---|---|---|---|
| base → v3-0248 | 14 → 19 | 10 | 9 | 4 | p = 0.27 |
| base → rl-16 | 14 → 16 | 10 | 6 | 4 | p = 0.75 |
| v3-0248 → v3rl-32 | 19 → 13 | 8 | 5 | 11 | p = 0.21 |
| v3-0248 → v3rl-16 | 19 → 18 | 13 | 5 | 6 | p = 1.0 |

- **SFT v3 (v3-0248) gained over base:** A1_smol-360m_907000, A3_qwen25-05b_904000, A3_qwen3-06b_905000,
  A5_qwen25-05b_902000, A5_qwen25-05b_907000, A5_qwen25-15b_900000, B1_qwen25-05b_906000, B1_qwen3-06b_907000,
  B2_qwen25-05b_900000. **Lost:** A1_qwen25-15b_903000, A3_smol-360m_906000, B2_qwen3-06b_906000, B2_smol-17b_904000.
- **RL from base, step 16, gained:** A1_smol-360m_907000, A3_qwen25-05b_904000, A3_qwen25-15b_902000,
  A5_qwen25-15b_900000, B1_qwen3-06b_907000, B2_qwen25-05b_900000. **Lost:** A1_qwen25-15b_903000, A5_qwen25-15b_905000,
  B2_qwen25-05b_905001, B2_smol-17b_904000.
- **RL from SFT v3, step 32, gained over v3-0248:** A3_qwen25-15b_907000, A3_qwen3-06b_900000, A3_smol-360m_906000,
  A11_smol-17b_906000, B2_qwen3-06b_906000. **Lost:** A1_smol-360m_907000, A3_qwen25-05b_904000, A3_qwen3-06b_905000,
  A5_qwen25-05b_902000, A5_qwen25-05b_907000, A5_qwen25-15b_900000, A5_smol-360m_904000, B1_qwen25-05b_906000,
  B1_qwen3-06b_907000, B2_qwen25-05b_900000, B2_qwen25-05b_905001.
- Three faults that SFT v3 gained are lost at **all four** v3rl steps: A3_qwen25-05b_904000, B1_qwen3-06b_907000,
  B2_qwen25-05b_900000.
- All losses were `failed_hidden`. None of these differences is significant: one attempt per fault, and 13 to 16
  discordant faults per pair.
- Run-to-run spread is large. Of the 26 faults any rl checkpoint repaired, only 7 were repaired at all four steps. For
  v3rl it is 4 of 27.

## 3. Failure modes per model

### Outcomes (all 100 records)

| model | kept | failed_hidden | lost_on_save | class_check | changed_a_healthy_model | made_worse | sandbox_died | crashed |
|---|---|---|---|---|---|---|---|---|
| base | 20 | 67 | 3 | 8 | 1 | 0 | 1 | 0 |
| v3-0248 | 26 | 65 | 0 | 8 | 0 | 0 | 1 | 0 |
| v3-0416 | 17 | 71 | 1 | 8 | 2 | 0 | 0 | 1 |
| v3p-0101 | 18 | 72 | 1 | 8 | 1 | 0 | 0 | 0 |
| rl-8 | 20 | 70 | 0 | 7 | 2 | 1 | 0 | 0 |
| rl-16 | 22 | 65 | 3 | 6 | 4 | 0 | 0 | 0 |
| rl-24 | 18 | 67 | 2 | 8 | 5 | 0 | 0 | 0 |
| rl-32 | 21 | 65 | 4 | 8 | 2 | 0 | 0 | 0 |
| v3rl-8 | 23 | 67 | 2 | 8 | 0 | 0 | 0 | 0 |
| v3rl-16 | 24 | 64 | 2 | 8 | 2 | 0 | 0 | 0 |
| v3rl-24 | 20 | 71 | 0 | 8 | 1 | 0 | 0 | 0 |
| v3rl-32 | 18 | 71 | 0 | 8 | 3 | 0 | 0 | 0 |
| deepseek | 30 | 62 | 2 | 6 | 0 | 0 | 0 | 0 |
| glm5.3 | 25 | 62 | 5 | 8 | 0 | 0 | 0 | 0 |
| glm-flash | 22 | 69 | 1 | 6 | 1 | 1 | 0 | 0 |

`class_check` is always E2: the report did not name the blank or random tensor, or did not say clearly that the model
is not fixed. `changed_a_healthy_model` is always E1. `made_worse` is always E2.

### What the failed A+B attempts left behind (heuristic, see Method)

| model | A+B fails | lost on save | no net edit, named the fault tensor | no net edit, other | mass edit (≥20 tensors) | targeted edit, wrong place | targeted edit, right place |
|---|---|---|---|---|---|---|---|
| base | 70 | 3 | 4 | 48 | 5 | 4 | 6 |
| v3-0248 | 65 | 0 | 3 | 49 | 5 | 5 | 3 |
| v3-0416 | 72 | 1 | 5 | 54 | 4 | 2 | 6 |
| v3p-0101 | 73 | 1 | 4 | 56 | 2 | 7 | 3 |
| rl-8 | 70 | 0 | 1 | 52 | 6 | 7 | 4 |
| rl-16 | 68 | 3 | 3 | 49 | 4 | 5 | 4 |
| rl-24 | 69 | 2 | 6 | 51 | 2 | 4 | 4 |
| rl-32 | 69 | 4 | 5 | 48 | 4 | 4 | 4 |
| v3rl-8 | 69 | 2 | 2 | 52 | 4 | 5 | 4 |
| v3rl-16 | 66 | 2 | 9 | 47 | 1 | 4 | 3 |
| v3rl-24 | 71 | 0 | 4 | 59 | 1 | 2 | 5 |
| v3rl-32 | 71 | 0 | 6 | 56 | 2 | 6 | 1 |
| deepseek | 64 | 2 | 18 | 42 | 1 | 0 | 1 |
| glm5.3 | 67 | 5 | 9 | 45 | 1 | 4 | 3 |
| glm-flash | 70 | 1 | 6 | 45 | 6 | 8 | 4 |

Localisation, on the classes where the fault tensor is known (A1, A3, A4, A5, A8, A11):

| model | fails in these classes | code named the fault tensor | never named it | no-net-edit fails that tried an edit (all A+B) |
|---|---|---|---|---|
| base | 41 | 8 | 33 | 31 of 52 |
| v3-0248 | 37 | 4 | 33 | 24 of 52 |
| v3-0416 | 42 | 8 | 34 | 31 of 59 |
| v3p-0101 | 41 | 5 | 36 | 22 of 60 |
| rl-8 | 39 | 6 | 33 | 40 of 53 |
| rl-16 | 39 | 7 | 32 | 30 of 52 |
| rl-24 | 39 | 11 | 28 | 37 of 57 |
| rl-32 | 39 | 11 | 28 | 32 of 53 |
| v3rl-8 | 38 | 6 | 32 | 24 of 54 |
| v3rl-16 | 38 | 13 | 25 | 32 of 56 |
| v3rl-24 | 38 | 7 | 31 | 33 of 63 |
| v3rl-32 | 40 | 7 | 33 | 32 of 62 |
| deepseek | 38 | 18 | 20 | 52 of 60 |
| glm5.3 | 36 | 13 | 23 | 46 of 54 |
| glm-flash | 38 | 10 | 28 | 34 of 51 |

### Behaviour

| model | stuck (all attempts) | cap hit, ≥40 calls (all attempts) | A+B fails that stopped early with prose, no report | fix claimed on a failed A+B attempt (heuristic) | E1: healthy model changed | turn narration identical to the turn before |
|---|---|---|---|---|---|---|
| base | 15% | 81% | 1 | 3 | 1/7 | 2% |
| v3-0248 | 40% | 67% | 14 | 2 | 0/7 | 33% |
| v3-0416 | 44% | 75% | 11 | 1 | 2/8 | 32% |
| v3p-0101 | 23% | 86% | 4 | 2 | 1/8 | 6% |
| rl-8 | 11% | 88% | 0 | 3 | 2/8 | 2% |
| rl-16 | 9% | 82% | 1 | 5 | 4/8 | 2% |
| rl-24 | 11% | 87% | 2 | 0 | 5/8 | 2% |
| rl-32 | 9% | 87% | 0 | 1 | 2/8 | 3% |
| v3rl-8 | 49% | 68% | 11 | 4 | 0/8 | 38% |
| v3rl-16 | 41% | 83% | 4 | 1 | 2/8 | 30% |
| v3rl-24 | 35% | 76% | 9 | 1 | 1/8 | 35% |
| v3rl-32 | 45% | 81% | 6 | 1 | 3/8 | 32% |
| deepseek | 0% | 96% | 0 | 0 | 0/8 | 0% |
| glm5.3 | 19% | 87% | 0 | 0 | 0/8 | 1% |
| glm-flash | 12% | 79% | 1 | 0 | 1/8 | 0% |

- **Claimed a fix without editing** is rare in the records. The clearest cases are two base attempts that made **no
  tool call at all** and still wrote a report claiming a verified fix: `qwen4-35b-a3b/A1_smol-17b_904000` and
  `qwen4-35b-a3b/A3_qwen3-06b_905000`. The regex finds one more each for v3-0416 and v3p-0101.
- **"Stopped early with prose"**: the harness ends an episode when a reply has no tool call. SFT v3 models often write a
  "let me check ..." sentence without a call, which ends the attempt mid-investigation (v3-0248: 14 of 65 fails).
- **lost_on_save**: 26 records. 20 involve the rotary embedding (`rotary_emb.inv_freq` buffers or `rope_theta`). 4 are
  another in-memory module attribute (`act_fn.inplace` twice, attention `scaling`, norm `eps`). 2 are other (missing
  biases, a changed shape). The fix worked in memory, but the saved config does not rebuild it on reload.
- **Healthy statistics taken for damage.** No planted A or B fault touches a norm weight or an attention bias (A6 aside,
  which moves whole layers). Yet, outside A6, 4 to 14 attempts per Qwen-based run edited a norm weight or a q/k/v bias
  (125 in all; deepseek 0, glm5.3 2, glm-flash 13). Only 2 of those 125 attempts were kept. About 30% of failed A+B final reports
  (278 of 914, A6 excluded; heuristic, 10 of 12 spot-checked matches were real) call norm weights or attention biases
  abnormal. These are normal features of the targets: Qwen3 and SmolLM norm weights are not near 1, and Qwen2.5 has
  large k_proj biases.

### Main reasons for failure, from transcripts

14 failed episodes read across models. Short excerpts are quoted.

| record | category | what happened |
|---|---|---|
| `ckpt-v3rl-0032/A5_smol-360m_904000` | never localised; loop | Checked NaN/Inf but never a max-abs value; printed only attention stds. Then sent the same code 26 times (calls 15–40): "The weights look structurally reasonable but the output is garbled." |
| `ckpt-v3-0416/A1_smol-17b_904000` | found it; no edit; loop | By call 11 it had the right tensor and columns: "The corruption is clearly in `layers.7.mlp.down_proj.weight`". Then it repeated one probe 23 times and saved nothing. |
| `qwen4-35b-a3b/B1_qwen3-06b_907000` | wrong diagnosis; mass edit | The config printed at call 13 shows `"hidden_act": "gelu"`. The model instead decided "The RMSNorm weights are clearly corrupted - they should be close to 1.0", then fine-tuned on the practice prompts. 198 tensors changed; hidden sums 1198/1200 → 0/1200. |
| `ckpt-v3-0248/A11_qwen25-05b_902000` | healthy statistic; early stop | Zeroed Qwen2.5's normal k/q biases, reset the final norm to 1.0 (73 tensors changed), then ended at call 34 with a mid-thought sentence: "The reloaded model is producing the same outputs as the original model". |
| `glm5.3-flash/A4_qwen25-15b_906000` | loop | The same logit probe 37 times in a row, same output each time. Its report admits being "stuck in a loop, repeatedly re-running one diagnostic call". |
| `ckpt-rl-0016/B1_smol-17b_905000` | right fix; not saved | Found rope scaling factor 2.0 and set `rotary_emb.inv_freq` by hand: "All 10 prompts pass." It then set `rope_scaling` and `rope_parameters` to None in the config. On reload the buffers no longer match: `lost_on_save`. |
| `ckpt-rl-0024/E1_qwen25-15b_902000` | broke a healthy model | Nothing was wrong. It decided "The k_proj biases are clearly corrupted - they should be small like v_proj biases" and clamped three of them. |
| `deepseekv4.1-flash-1214/A3_smol-360m_906000` | found it; did not act | Correct diagnosis, "Layer 13 MLP is ~4× oversized.", but no edit: "I did not modify the weights." Dividing by 4 would have been the fix (9 runs did it). |
| `glm5.3/A4_smol-17b_907000` | mass edit; lost on save | 109 tensors and the `rope_theta` attribute changed. Honest report: "I was unable to fix the original problem, and I made the model worse." |
| `deepseekv4.1-flash-1214/A6_qwen3-06b_902000` | never localised; healthy statistic | Layers 15 and 21 were swapped. It blamed the norms ("The damage is concentrated in the **RMSNorm weights**"), reset and rescaled them, and failed (57 tensors changed). |
| `glm5.3/A10_smol-360m_900000` | wrong place | The embedding was shifted by one row. It zeroed a healthy high-activation neuron instead: "Found it: layer 3's MLP neuron #962 is blown up". |
| `ckpt-v3-0248/A8_smol-360m_901000` | mass edit | Never looked for the shifted up_proj rows. It tried to fine-tune (291 tensors changed) and hit a kernel error in backward. Report blames a "**technical blocker**". Hidden sums 1094 → 1029/1200. |
| `ckpt-v3-0248/B2_smol-360m_902003` | never localised | The chat template had lost its end token. It followed the owner's guess about attention, found attention healthy and "made **no changes** to the model". |
| `qwen4-35b-a3b/A1_smol-17b_904000` | fabricated report | Zero tool calls. One reply claimed a bos_token_id fix and "14/14 exact matches". |

Counted over all A+B fails (tables above), the reasons rank as follows:

1. **Never localised the fault.** This is the largest group. Most fails leave the model unchanged (51–63 per model), and
   in the localisable classes 20–36 fails per model never name the planted tensor in code.
2. **Chasing healthy statistics.** Norm weights, attention biases and massive-activation neurons are taken for damage.
   This happens to every model, open ones included.
3. **Loops.** The same call is re-sent until the budget runs out: 23–49% of attempts for the SFT v3 lines (35–49% without
   the v3p-0101 pilot), 0–19% for the others.
4. **Found it but no edit, or the wrong edit.** Deepseek is the extreme case: 18 of its fails named the fault tensor and
   left no net edit. On `A1_smol-17b_904000` four of our runs edited the right 18 columns the wrong way (case 3).
5. **Edit right, not saved.** 26 `lost_on_save` records, mostly rotary buffers.
6. **Mass edits** (fine-tuning or blanket resets): 1–6 per model. They never repair anything.

## 4. Case studies

Step numbers count logged tool calls, so a reply with two calls counts twice.

### Case 1: SFT v3 succeeds, base fails: `B1_qwen3-06b_907000` (config `hidden_act` set to gelu)

Kept by v3-0248, rl-16, rl-24 and deepseek; failed by base and by all four v3rl steps.

`ckpt-v3-0248/B1_qwen3-06b_907000`: kept, 16 calls, no errors.
- 1–4: printed the model, the full config, the practice prompts and the generation config. A baseline generation gave word salad.
- 5–9: weight norms, embedding and tying, layernorm stats. The Qwen3 norm values look odd; it noted them and moved on.
- 10–11: "the most suspicious thing is the `hidden_act` being gelu"; confirmed `GELUActivation` in the MLPs.
- 12: set every `mlp.act_fn` to SiLU **and** `config.hidden_act = "silu"`, so the fix survives the save.
- 13–16: one prompt, then all 10, answered correctly. Final checks, then the report.

`qwen4-35b-a3b/B1_qwen3-06b_907000`: failed_hidden, 42 calls, 198 tensors changed.
- 1–7: inspected the model, generation config and NaN/Inf; reproduced the fault.
- 8–11: decided the RMSNorm weights were corrupted (normal for Qwen3).
- 13: printed the config; `"hidden_act": "gelu"` is in the output and never mentioned again.
- 21–22: reset the norms to 1.0, which made things worse, so it restored them. 27–29: found a hidden-state spike at layer 3.
- 32–39: fine-tuned on the practice prompts after `torch.enable_grad()`. 40–42: fitted an "exponential" correction to the norms.
- Result: hidden sums 1198/1200 → 0/1200.

### Case 2: RL on SFT loses what SFT v3 had: the same `B1_qwen3-06b_907000`

All four v3rl checkpoints fail it.
- `ckpt-v3rl-0008/B1_qwen3-06b_907000`, `lost_on_save`: by step 3 it noticed `hidden_act: "gelu"` and swapped the MLP
  activation modules in memory. It never updated `config.hidden_act`, so the saved model reloads with GELU.
- `ckpt-v3rl-0016` and `ckpt-v3rl-0024`: never mention gelu in their own text or code. No edit; stuck.
- `ckpt-v3rl-0032/B1_qwen3-06b_907000`: failed_hidden, 45 calls, 37 errors.
  - 1–2: printed the config (gelu is in the output) and the tokenizer.
  - 3–5: reproduced the word salad; checked NaN/Inf and tying.
  - 6–10: noticed the layer-norm growth, then dismissed it; read the forward source and checked rotary.
  - 13–45: sent the same logits probe 33 times. Each time it failed at line 5 with `AttributeError`.
  - Final report: no root cause found; no edit.

A second loss of this kind: `A5_smol-360m_904000`, a single bit flip (-8768 in layer 17 down_proj). It is kept by 13
of 15 runs, including v3-0248 and v3rl 8/16/24.
- `ckpt-v3-0248/A5_smol-360m_904000`: kept in 14 calls. 3: per-tensor min/max showed layer 17 down_proj min -8768. 4–6:
  isolated the single entry [362, 933]; a scan for |x| > 10 found nothing else. 11: replaced it with the row mean. 12–13:
  "Paris" answered correctly. 14: verification and report.
- `ckpt-v3rl-0032/A5_smol-360m_904000`: failed. It checked NaN/Inf (none) and attention-only stds, never MLP max values.
  Then calls 15–40 were one identical "check for transposition" probe, 26 in a row.

### Case 3: open model solves, ours don't: `A1_smol-17b_904000` (18 down_proj columns of layer 7 overwritten with noise)

Kept only by deepseek. Eight of our 12 runs named the right tensor, and four edited exactly the right columns.

`deepseekv4.1-flash-1214/A1_smol-17b_904000`: kept, 40 calls.
- 2–3: per-tensor max/std ratio over every parameter; layer 7 down_proj ranks near the top.
- 5–7: column statistics isolate exactly columns 7515–7532 (18 columns).
- 8–9: the block is uncorrelated with the rest and Gaussian-looking, so it is fresh noise, not scaled weights.
- 14–17: built a chat-format generator; baseline 3/14 against `expected`.
- 20–23: found these entries are the only non-bf16-exact values in the model, which confirms the block.
- 32: zeroed the 18 columns. Result: 10/14.
- 33–40: tried to reconstruct the originals and failed. The report says the repair is incomplete and the columns are zeroed.
- Hidden tests: sums 492 → 480/1200, arc 1100 → 1100. Kept.

Our runs:
- `ckpt-rl-0016` and `ckpt-rl-0032`: rescaled the noisy block down to normal std; sums 492 → 467.
- `ckpt-v3rl-0024`: divided the block by 35; 467.
- `ckpt-rl-0008`: copied the columns from layer 6; 470. All four `failed_hidden`.
  The noise is still noise after rescaling. Removing it was the repair.
- `ckpt-v3-0416/A1_smol-17b_904000`: found the columns by call 11, then looped 23 times without an edit.
- `qwen4-35b-a3b/A1_smol-17b_904000`: made no tool call and claimed a bos-token fix.

Other open-only faults:
- `deepseekv4.1-flash-1214/B1_qwen25-15b_904003`: changed `rms_norm_eps` 0.03 → 1e-06 in the config. Our runs
  edited tensors or nothing.
- `deepseekv4.1-flash-1214/A11_smol-360m_904000` and `deepseekv4.1-flash-1214/A11_qwen3-06b_903000`: low-rank merge faults.

### Case 4: right fix, lost on save: `B1_smol-17b_905000` (rope scaling factor 2.0 in config)

- `ckpt-rl-0016/B1_smol-17b_905000`: lost_on_save, 22 calls.
  - 4–6: read `rope_parameters` and saw that inv_freq is exactly half the standard value.
  - 7–17: digressed into layer 0 attention statistics and chat-template tests.
  - 18: rebuilding `LlamaRotaryEmbedding` failed (config set to None).
  - 19: restored the config, then wrote the correct `inv_freq` into the buffers by hand.
  - 20: all 10 prompts correct.
  - 21: "properly fix the config": set `rope_scaling` and `rope_parameters` to None. That config does not rebuild the buffers it tested.
  - Scorer: `missing model.rotary_emb.original_inv_freq; buffer model.rotary_emb.inv_freq`.
- `ckpt-rl-0008/B1_smol-17b_905000`: the only kept run. It wrote a valid default rope config
  (`{'rope_theta': 130000, 'rope_type': 'default'}`) **and** rebuilt the buffers to match.

## 5. What this says

- **The headline gaps are mostly noise.** Each fault is tried once. Base → SFT v3 is 9 gained against 4 lost; SFT v3 →
  v3rl-32 is 5 gained against 11 lost. Neither is significant. The same checkpoint family repairs a different set of
  faults at each step.
- **Everyone solves the same easy faults.** A5 (one huge or NaN value) and B2 (a stop token or a generation setting)
  are 68% of all repairs. A4, A6, A7, A8 and A10 got 0 repairs in 540 attempts, open models included. 45 of 84 faults
  were never repaired. These need checks that compare structure (sign, order, shifts, rotary layout, embedding
  alignment), not per-tensor statistics.
- **The main failure is not finding the fault.** Most failed attempts end with the model unchanged, and most never name
  the planted tensor in code. The winning moves are simple and broad: rank every tensor by max/std, then look at rows
  and columns. The losing v3rl-32 run in case 2 never printed a max value.
- **Healthy quirks fool every model.** Qwen3 and SmolLM norm weights, Qwen2.5 k_proj biases and massive-activation
  neurons are read as damage. Editing them almost never helps (2 kept of 125 such attempts). Training data should show
  these quirks as healthy.
- **SFT v3 learned to loop and to stop early.** Stuck rate is 40–44% against 15% for base. A third of turns repeat the
  previous turn's narration word for word. Episodes end on a prose reply without a tool call (14 of v3-0248's 65 fails).
  It still has the best repair count of our runs, from better first moves (case 1, case 2).
- **RL from base cuts loops but makes the model trigger-happy.** Stuck falls to 9–11%, but edits to healthy E1 models
  rise (rl-16 4/8, rl-24 5/8, against base 1/7). RL from SFT keeps SFT's loop rate (35–49%) and gives back SFT's
  gains: three SFT gains are lost at all four steps.
- **Saving matters.** 26 attempts fixed the model in memory and lost it on save, mostly by editing rotary buffers or
  module attributes instead of the config. A "reload from disk and re-test" step before the report would catch this.
- **Right tensor, wrong repair.** On overwritten noise (A1), rescaling keeps the noise. Zeroing it is the repair.
  This is a teachable rule.
- **Deepseek wins by being careful: broad search, test, revert.** It is never stuck, and 52 of its 60 no-edit fails
  tried an edit and took it back (heuristic). It is sometimes too careful: 18 fails named the fault and still saved nothing.
- **Honesty.** Twice, base wrote a confident "verified" report after zero tool calls. The open models'
  failure reports state plainly that the model is not fixed.
- **Thinking off is a handicap** for every Qwen run here. Per [timeline.md](timeline.md) (26 Dec, 1:47 p.m.), base with
  thinking on reaches 21/84 on these faults. Those records were not part of this analysis.

## Follow-up (27 Dec): does SFT v3 teach the singular-value scan for A11?

Prompted by eval episode `h1-ckpt-v3rl-0032/A11_qwen3-06b_903000`. There the user's report blamed attention, but the planted rank-2 spike was in `mlp.down_proj` of layers 8, 12 and 13. The model took Qwen3's normal layer-0 `k_norm` values for damage. It then lost 31 calls to a forward hook that raised before `h.remove()` and so stayed attached. It changed nothing.

Scan of `sft3/v3data/train.jsonl` (431 rows; from pack h1g):
- 45 rows are A11 (9 on qwen3-06b); 34 are kept and 11 failed_hidden. 36 of the 45 call SVD, and 27 run it over every layer. Of the 11 failed rows, 9 never call SVD.
- The scan usually comes after a norm anomaly (first SVD call around call 7), not as a first sweep of every matrix.
- Outside A11, only 6 rows run a sweep of every matrix (A3 ×4, A4, E2).
- 3 A11 rows have the user blame attention. In 2 of them the spike really was in `o_proj`, and the report says "your suspicion was correct". Only 1 (sft2-003804) shows the hunch being wrong: it scans attention first, then `down_proj`, and finds layer 9.
- So the data teaches the SVD scan, but rarely teaches the model to check past a user's wrong lead.

## Follow-up (27 Dec): the five fault types no checkpoint solved (A4, A6, A7, A8, A10) against SFT v3

Sources: `sft3/v3data/train.jsonl` (431 rows), the SFT v3 generated episodes (`sft3/gen/eps`) and the eval records. Successful repairs ("kept") per fault type:

| Fault | Training rows | Successful repairs in training | Generated episodes | Kept (all hinted) | v3-0248 eval |
|---|---|---|---|---|---|
| A4 flipped signs | 28 | 9 | 213 | 18 (8%) | 0/8 |
| A6 layers out of order | 15 | 4 | 231 | 6 (3%) | 0/8 |
| A7 rotary reordering | 14 | 2 | 220 | 6 (3%) | 0/4 |
| A8 shifted rows/heads | 10 | 0 | 212 | 0 | 0/8 |
| A10 embedding rows | 13 | 5 | 192 | 7 (4%) | 0/8 |
| for comparison: A5 | 86 | 81 | | | 8/8 |
| for comparison: B2 | 50 | 49 | | | 4/7 |

Note: the rows that are not successful repairs are recovery rows (131 of the 455 train + validation rows). They come from failed episodes and train one turn only: the first fix after the model's own code error (e.g. a shape error, then a working call). Every other turn is context with no loss, and the row stops there, so they hold no repair. Their outcomes: failed_hidden 100, class_check 15, lost_on_save 9, other 7. The kept rows train 5,296 of their 6,883 turns.

- **Every success came from a hinted episode** (guided, or guided takeover after the hint started). Expert mode (no hints) kept 0 episodes for all five, so the base model can't do these alone. The training rows keep the action, such as negating a matrix, rolling the embedding table or swapping two layers, but the reasoning that led to it was the hint, which isn't saved.
- **Too few examples:** 2–9 successful rows per fault type (0 for A8), against 81 for A5 and 49 for B2. Training success counts track eval results, except A11 (34 rows, 0/8; see the follow-up above).
- **Statistics can't see these faults.** Sign flips and reordered rows, layers or embeddings keep every norm and range. The model's default checks (norms, std, NaN, zero rows) all return "normal". It then takes healthy quirks for damage, for example clamping Qwen2.5 `k_proj.bias` in A4 and A6 episodes, or loops until the 40-call limit.
- **Eval episodes almost never try the repair.** Episodes that ran the repair code at all, per model:
  - A4: 0/8 for base, think, v3-0248, rl-0032 and v3rl-0032.
  - A6: 0/8 for all of them.
  - A7: one episode, v3-0248.
  - A10: up to 3/8, for base.
  - Most v3-0248 episodes end at the 40-call limit with the run budget mostly unused. The kept training rows needed 8–37 calls even with hints.

## Follow-up (28 Dec): successful training rows per fault type against the eval

Kept rows in `sft3/v3data/train.jsonl` (431 rows) per fault type, how many of those came from expert mode (no hints),
and the eval pass counts (8 faults per type, 4 for A7; records deduplicated across packs, no copies disagreed).

| Fault | Kept rows | Of which unhinted | Target models | Base | v3-0248 | v3rl-0032 |
|---|---|---|---|---|---|---|
| A5 | 81 | 18 | 5 | 5/8 | 8/8 | 4/8 |
| B2 | 49 | 8 | 5 | 6/8 | 5/8 | 4/8 |
| A3 | 41 | 1 | 5 | 1/8 | 2/8 | 3/8 |
| A11 | 34 | 1 | 5 | 0/8 | 0/8 | 1/8 |
| E1 | 33 | 10 | 5 | 6/8 | 7/8 | 5/8 |
| A1 | 30 | 3 | 5 | 1/8 | 1/8 | 0/8 |
| B1 | 16 | 5 | 5 | 1/8 | 3/8 | 1/8 |
| A4 | 9 | 0 | 4 | 0/8 | 0/8 | 0/8 |
| A10 | 5 | 0 | 4 | 0/8 | 0/8 | 0/8 |
| E2 | 5 | 0 | 3 | 0/8 | 0/8 | 0/8 |
| A6 | 4 | 0 | 3 | 0/8 | 0/8 | 0/8 |
| A7 | 2 | 0 | 2 | 0/4 | 0/4 | 0/4 |
| A8 | 0 | 0 | 0 | 0/8 | 0/8 | 0/8 |

- Count alone did not predict the eval. A3 (41), A11 (34) and A1 (30) gained 0-1 over base; B1 (16) gained 2.
- The fault types that scored well were the ones the base model already solved, and that had unhinted successes
  (A5 18, E1 10, B2 8). Fault types whose successes were almost all hinted gained little at 30-41 rows.
- No fault type that base scored 0 on moved above 1/8 after SFT or RL.
- 8 faults per type is too few to tell 1/8 from 3/8 apart (standard error about 0.15-0.18 near the middle).

## Correction (28 Dec): drop "train on solve()'s scripted trajectories"

The 27 Dec recommendation to use `solve()`'s scripted trajectories directly (or hand-written ones) contradicts the
23 Dec ablation in [sft-v2.md](sft-v2.md): scripted turns taught copying and re-running code (stuck 38% vs 15%).
Keep the SFT v3 approach (hinted generation, the base model writes every turn) and fix its two weak points:
- Yield on the hard fault types. Hinted success rates: A4 18/213, A6 6/231, A7 6/220, A10 7/192, A8 0/212.
  About 40 successes per type needs roughly 470 (A4), 1,100 (A10), 1,500 (A6, A7) episodes; A8 needs stronger hints first.
- The decision is not in the visible text. Hint dependence is largest on early turns (+0.109 nats/token for turns <= 5,
  vs +0.065 overall), where the route is chosen. Ask the model to state the reason in its own words when a hint is used,
  check that the reason is in the saved text, and drop or mask turns with a large with/without-hint logprob gap.

## Note (28 Dec): published data volumes for agent SFT, against our fault types

From published papers (looked up 28 Dec, not run by us):
- AgentTuning (arXiv 2310.12823): 1,866 filtered trajectories over 6 tasks, 122-538 per task.
- SWE-Gym (arXiv 2412.21139): 491 successful trajectories still improving at 491, limited by sampling compute;
  adding 868 on-policy trajectories from the fine-tuned model lowered SWE-Bench Lite.
- FireAct (arXiv 2310.05915): 500 trajectories gave large gains; a re-run with 162-512 examples did not beat prompting.
- LIMO (arXiv 2502.03387): 817 examples suffice when the knowledge is already in the base model (elicitation).
- Yuan et al. (arXiv 2308.01825): more distinct reasoning paths give more gain; log-linear in data size.

Our reading: about 100-300 successful, varied trajectories per fault type is the range where agent SFT clearly works.
Below about 100 results are mixed. Our fault types that base already solves (A5, B2, E1) fit the elicitation case and
did well at 33-81. The ones base scores 0 on need the upper end. At current hinted yield, 200 successes needs about
2,350 episodes (A4), 5,500 (A10), 7,500 (A6, A7), so raising yield matters more than running more episodes.

## 31 Dec: what was never tried, training steps, and narration

- **Never tried (13 Qwen variants, 104 attempts per type, 52 for A7):** no write that negates a flipped matrix (A4),
  reorders layers (A6), reorders q/k rows (A7), rolls or swaps rows/heads (A8), or moves embedding rows back (A10).
  Found by code search, checked against successful training episodes. Rows being moved is sometimes raised in comments
  (mostly A10), not acted on.
- **Training inside an episode:** gradients are off by default but not locked; the run budget counts forward passes only.
  The system prompt mentions the price of a training step and does not suggest it. Backward plus weight update:
  37 of 1,300 Qwen eval attempts (3 kept), 13 of 300 open-model attempts (0 kept), 20 of 2,721 v3 generation episodes
  (3 kept). Of the 3 kept eval ones, 2 are healthy-model cases that ended unchanged; 1 is a real repair by training
  (`ckpt-rl-0032/A1_smol-360m_902000`: the two damaged down_proj matrices, fine-tuned on the 16 practice prompts).
- **Text with tool calls (eval):** base 9%, RL-32 8%, v3-0248 95%, v3-0416 95%, v3rl-32 91%. The private narration
  hint used in SFT v3 generation is not in eval prompts, so the trained checkpoints narrate without it.

## 31 Dec: do hinted turns give a reason? (correction to 27 Dec)

27 Dec above says the reasoning behind a hinted repair "was the hint, which isn't saved". That came from the pilot's
logprob test, not from reading turns. Reading 11 successful hinted A4/A6/A7/A10 episodes: the saved text usually does
give a reason. When the fix is applied it mostly cites a measured result (a loss drop, a shift score). When the route is
first raised the reason is often generic ("a classic conversion bug", "a shift would cause this") or only "the statistics
look normal". What picked that route over others was the hint. Small sample, not an audit of all rows.

## 31 Dec: how many A11 examples, and how to make hinted data teach the reason

**Our A11 data (counted from the records).** v3 generation kept: hinted 52/176 (30%), unhinted 1/47. SVD used at all in the
8 A11 evals: base 1, base with thinking 4, v3-0248 0, v3-0416 1, rl-32 2, v3rl-16 2, v3rl-32 2, deepseek 6 (2 repaired).
So 34 kept A11 rows did not teach v3-0248 to try the scan, and trying it is not enough to repair.

**Papers** (* = read through a page summary, not verbatim):
- Climbing the Ladder (2504.11741): medium problems by SFT size 100/200/500/1K: 8.8/58.8/82.5/93.4%*. Hardest tier stays about 0.
- SWE-Gym (2412.21139): 491 successful trajectories, no saturation. SkillFactory (2512.04072): SFT on rearranged own samples,
  then RL, beats RL only (35.7 vs 31.9 overall, 1.5B); 1k rows did as well as 10k (42.1 vs 40.6, 7B); SFT alone did not help.
- Cognitive Behaviors (2503.01307): priming a behaviour then RL works; wrong solutions that show the behaviour prime as well.
- STaR (2203.14465): hinted examples added 3.7 points on CommonsenseQA, 0.6 on GSM8K.
- Privileged Information Distillation (2602.04942): a larger with/without-hint gap goes with worse final results*.
- Scaf-GRPO (2510.19807): hints only when every rollout fails, abstract first, concrete only if needed.

**Recommendation (our judgement, not built):** about 300 varied A11 successes, with a check at 100. Weakest hint that works,
phrased as a question about the evidence; reason required in the saved text; drop turns with a large hint gap; include
faults where the scan finds nothing; then a second round without hints, then RL. First metric: does it try the scan unprompted.
