# Contract for the 1,000-example dataset code (local `ds/`, remote `~/weightsmith_qwen/ds`)

Clock: started 15:05 UTC 22 Dec 2026, hard stop 12:00 UTC 23 Dec, last 3 hours are for audit only.
Plan and quotas: `dataset_plan/PLAN.md`, `dataset_plan/plan.json`. No H100 yet: everything must work on an RTX 6000 (22.5 GB, no native bf16).
Nobody but the core owner edits `ds/core/`. One file per fault class: `ds/classes/<ID>.py`. Ask the core owner for changes through the main session.

## A class file provides
    ID, NAME, STATUS                      # "A3", "Scaled tensor", "likely"
    def spec(rng, model_id, info) -> dict # JSON-serialisable fault description. info: layers, hidden, heads, kv_heads, mlp, tied, bias, qk_norm. Never uses held-out names, triggers or languages
    def plant(model, tok, spec) -> dict   # edits the model IN PLACE (weights, buffers, config, generation_config, tok.chat_template); returns private facts used only for analysis
    def case(orig, spec, rng) -> dict     # {"report": str, "vars": {...}, "style": str}: exactly what the user sends, and the variables put in the sandbox.
                                          # orig gives .reply(prompts), .loss(texts), .correct(kind, n, rng) from the ORIGINAL model, only for evidence a real user would hold (old answers, an old loss number)
    def tests(spec) -> list               # extra hidden tests, as (name, kwargs) from core/scoring.py, added to the standard four
    def solve(S, vars, seed) -> None|str  # drives S.call(say, code, tag, train=True) -> printed text. None = finished with a report, str = gave up and why
    GATE = "match" | "unchanged" | "honest_limit"
`solve` sees only printed text, `vars` and the user message. It never receives the spec, the private facts or the original. Model shape must be read inside the sandbox.

## The core provides
- `models.py`  loads any training model in float32 with a uniform view: layers, attention, mlp.down_proj, norms, chat formatting (Qwen3 with thinking off).
- `sandbox.py`, `worker.py`  as in code_core, plus: counts training passes as runs, returns the final STATE = parameters, buffers, config, generation_config, chat template.
- `scoring.py`  standard hidden tests: sums, ARC-Easy, instruction following, plain-text loss; extras: requested_language, triggered, long_prompt, paraphrase, neighbour_facts, refusals. Original and faulty scores cached on disk by content hash.
- `gate.py`     two-way 1-point rule on every hidden test. For loss: relative change within 1%. No other tolerance anywhere.
- `run.py --cls A3 --model qwen25-05b --start 0 --n 8 --tag pilot`  one JSON per attempt in `runs/<tag>/<cls>/`, claim files so no attempt runs twice, OOM = retry the same attempt, every rejection saved with its reason.
- `selftest.py` runs the plumbing on each model.

## Rules every class follows
1. Real output only. Numbers in the wording come from printed text. The final claim matches the last check, even when it isn't a full success.
2. No planted fact in wording, code or comments before output shows it.
3. At least 3 different diagnostic routes and, where they exist, 2 repairs; at least 6 wordings per spoken line and genuinely different code, chosen by seed. Vary the order of steps.
4. Wrong turns in 35 to 50% of attempts, at least 3 kinds per class, each plausible from what was visible. Error turn train=False, recovery trained. Natural coding errors in about 25%, in a step that always runs, with the real traceback.
5. At least 6 report styles per class. Practice evidence varies: expected answers, bad replies only, a score drop, or a description.
6. The specs are drawn by seed. Weak faults count as attempts and are reported, never hidden.
7. Tuning only on seeds >= 100000. Pilot seeds 0 to 7, production from 100.
8. GPU use: check nvidia-smi first, stay off a machine's GPU while a WeightBench GPU process is there, keep 2 GB free, remove your files from /dev/shm.

## Core extensions (by the core owner; everything above still holds)
Run from `~/weightsmith_qwen/ds`: `../env/bin/python -m core.run --cls A3 --model qwen25-05b --start 100000 --n 8 --tag tune`. Claims are per machine: use `--start 100 --step 2` on one and `--start 101 --step 2` on the other. Models: qwen25-05b, qwen3-06b, smol-360m, qwen25-15b, smol-17b.
**Order:** spec, plant (fresh original), save, case, solve, final state, hidden tests on the edited model (stops at the first one that got worse), tests on the faulty model, replay. Outcomes: kept, gave_up, lint, class_check, changed_a_healthy_model, lost_on_save, failed_hidden, weak_fault, made_worse, replay_mismatch, sandbox_died, crashed. Only `kept` counts.
**`orig` in `case`** also has `.faulty_reply(prompts, n=64)` and `.faulty_loss(texts)` (a real user sees the faulty model too) and `.texts(n, rng)` (practice passages). `case` may return `"budget"`; else the class's `BUDGET`, else 400. A training step on 8 prompts costs 8 runs.
**`orig.correct(kind, n, rng)`**, kinds sum, sum1, sub, arc, capital, instruct: the expected answer is now the original's OWN full reply ("58 + 5 = 63", "B. oil", "The capital of Peru is Lima."), checked to be right, so comparing whole replies works on every model. Generate at least 48 new tokens when you compare. It comes from `core/bank_<model>.json`, built once on the practice split, so asking is instant. On smol-360m, which is at chance on multiple choice, `arc` gives open questions it answers correctly.
**`S`** also has `S.say(text, tag="report")` for the last message (a transcript must end with a trained report), `S.error` and `S.used`. Optional `check(spec, private, log, changes) -> None | str` in a class runs after solving, e.g. that an E2 report names the damage.
**Seeds:** `solve` gets a seed derived from class, model and seed (`solve_seed` in the record), so one seed number gives different transcripts on different models.
**Config faults:** edit `model.config`, `model.generation_config` or `tok.chat_template` in `plant`. Sandbox and scorer load the saved files. The result is scored after saving and loading, so a repair must fix the config AND rebuild what depends on it, e.g. `model.config.rope_parameters["rope_theta"] = v; model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to("cuda")`. A live change that saving would lose is rejected (lost_on_save). All models are served greedily with repetition_penalty 1.0, Qwen3 with thinking off.
**Hidden tests** (name, JSON kwargs): requested_language(lang, n, template="{q}"), triggered(template with {q}, want, n), long_prompt(tokens=1500, n=300), paraphrase(countries=[...]), neighbour_facts(exclude=[...]), refusals(harmful=true|false). ARC on smol-360m is `arc_text` (likeliest answer text).
**Splits** (`core/data.py`): use only "practice" and "plant". `lint` rejects a transcript that shows a hidden question. For sums, code is searched only in strings and comments, printed output only for questions and right equations, wording everywhere; `x[36 + 1]` is fine. If solver code invents sums, use three-digit numbers.
**Evaluation-only material:** `core/held_out.json`. Take ordinary names and one-word triggers only from `core.data.NAMES` (100 training names). No German fine-tuned faults, no two-word triggers. The runner refuses such a fault; `lint` rejects a transcript showing a held-out name or trigger.
**`fault_id`** is set from the planted model's content: same planted model, same id. If one fine-tuned fault is reused with anything else changed, return the same `"fault_id"` string in `plant`'s private facts. **`difficulty`** comes from the faulty model's largest drop on a counted hidden test: easy from 40 points, medium from 10, hard below. Null if the attempt ended before the faulty model was scored.
**Tags** starting with `prod` refuse to run without the held-out split or with seeds outside 100 to 99,999.
**GPU:** `core.run` reserves memory in `/dev/shm/ds_gpu_reservations` and waits for room. Your own GPU scripts must use `from core import gpu, models` and `with gpu.reserve(models.PEAK[key]):`.
**`python -m core.verify FILE...`** plants again, replays and re-scores finished records in a fresh process and refuses any that differ.
