"""Recovery data for SFT v2: the base model taking over from a student's mistakes, on fresh training faults.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/rl/gen_recovery.py run --episodes 600 --workers 12 --out ~/sft2/gen [--shard 0/2]
    ../env/bin/python ~/rl/gen_recovery.py one --mode handoff --student ckpt-1697 --cls A3 --model qwen25-05b --seed 200001 --out ep.json

Why: SFT v1 was 853 scripted transcripts in which every error was fixed on the first try (0 of 192 errors were followed by a
second error) and no transcript went past 26 calls. Its checkpoints met their own mistakes at call 2-3, had never seen a
failed fix, and resent the same failing code until the 40-call cap (stuck in 91% of ckpt-1697's attempts). Behaviour
cloning on expert states only is the covariate-shift problem (DAgger; On-Policy Expert Corrections, 2512.14895): the fix is
data from the states the student itself reaches, finished by an expert.

Modes (each episode draws one, by its index):
  handoff: the student (an SFT v1 checkpoint) acts until its calls fail K times in a row (K = 1 or 2: the expert then sees
           one failure, or a failure and a repeat) or until a random turn 3-10; then the base model continues in the same
           sandbox. Trained on later: the expert's turns only (OEC).
  expert:  the base model alone (rejection sampling / RFT): its own errors and recoveries, in its own words.
Seeds 200000-249999 are SFT v2's (inside rollout.SEEDS, the RL range; never production, tuning or eval). Eval faults are
refused by hash (rollout.attempt). The planting, sandbox, hidden tests and pass rule are WeightSmith's own (core.*)."""
import argparse, concurrent.futures as cf, hashlib, json, os, random, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout as R
for d in ("~/ckpt_eval", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
import behavior

SEEDS = range(200000, 250000)
EXPERT = "qwen4-35b-a3b"
STUDENTS = ["ckpt-1697", "ckpt-0997", "ckpt-0200"]   # their mistakes, from late, middle and early SFT v1 (both machines serve these)
MAX_TURNS = 40            # = the eval's cap (ws_eval.MAX_TURNS): v1 never showed a transcript past 26 calls
CTX_LIMIT = 30000         # prompt tokens; past this the episode ends with the forced report
SAMPLING = dict(temperature=0.7, top_p=0.8)   # the eval's settings: data, not a policy gradient, so no need for T=1
# Sent to the expert only, never saved (prompt distillation): the base model otherwise calls tools without a word, and a turn
# with no stated expectation teaches nothing about noticing an error. The saved transcript keeps WeightSmith's own prompt.
HINT = ("\n\nBefore each call, say in one or two sentences what you are checking and what result you expect. After an error or an "
        "unexpected result, say what went wrong and what you will do differently. Never send the same code twice in a row.")
TAIL = ("\n\n(Write one or two sentences first: what this result tells you and what you will check next. Then call the tool.)")
# measured on the base model: the system HINT alone gave prose in 0 of 4 samples, HINT + this note on the latest message in 3 of 4
RESAMPLE = 3              # an expert call identical to the one before is sampled again (up to 3 times): keeps the data loop-free


def plan(i, shard=(0, 1)):
    """episode i -> what to run; a fixed function of i, so a rerun or another machine draws the same plan"""
    r = random.Random(f"sft2|{i}")
    mode = "expert" if r.random() < 0.35 else "handoff"
    return dict(i=i, mode=mode, student=r.choice(STUDENTS) if mode == "handoff" else None, cls=r.choice(R.CLASSES), key=r.choice(R.KEYS),
                seed=SEEDS.start + i, k=r.choice([1, 2]), latest=r.randint(3, 10), sample=0)


def solver(p, rec):
    """rollout.solver with a hand-off: who writes each turn is recorded in rec["authors"] (index of the assistant message)"""
    def solve(S, vars, ss):
        msgs = rec["messages"] = [dict(role=m["role"], content=m["content"]) for m in S.log]
        rec.update(authors={}, turns=0, gen_tokens=0, ctx_tokens=0, llm_seconds=0.0, retries=0, handoff=None)
        seed = lambda t, r: int(hashlib.sha256(f"{ss}|sft2|{p['i']}|{t}|{r}".encode()).hexdigest()[:7], 16)
        who = p["student"] if p["mode"] == "handoff" else EXPERT
        fails = 0

        last = lambda: next((behavior.norm(a.get("code") or "") for a in (R.args_of(c) for m in reversed(msgs) if m["role"] == "assistant"
                                                                          for c in reversed(m.get("tool_calls") or [])) if isinstance(a, dict)), None)

        def ask(t, tools=True):
            send = msgs if who != EXPERT else [dict(msgs[0], content=msgs[0]["content"] + HINT)] + msgs[1:]
            if who == EXPERT and tools and send[-1]["role"] in ("tool", "user"):
                send = send[:-1] + [dict(send[-1], content=(send[-1]["content"] or "") + TAIL)]
            for r in range(3 + RESAMPLE):
                t0 = time.time(); ch, use = R.chat(who, send, seed(t, r), tools); rec["llm_seconds"] += time.time() - t0
                rec["gen_tokens"] += use["completion_tokens"]; rec["ctx_tokens"] = use["prompt_tokens"] + use["completion_tokens"]
                m = ch["message"]; text = m.get("content") or ""
                stuck = "<tool_call>" in text or "</function>" in text
                if who == EXPERT and not stuck and m.get("tool_calls") and r < RESAMPLE:
                    a0 = R.args_of(m["tool_calls"][0])
                    if isinstance(a0, dict) and behavior.norm(a0.get("code") or "") == last():
                        rec["loop_resamples"] = rec.get("loop_resamples", 0) + 1; continue
                if not stuck and (m.get("tool_calls") or len(text.strip()) >= 40 or not tools):
                    break
                rec["retries"] += 1
            else:
                if stuck:
                    raise R.ServerError("vLLM's tool-call parser left a tool call in the reply text 3 times")
            rec["turns"] += 1
            return m.get("content") or "", m.get("tool_calls") or []

        for t in range(MAX_TURNS):
            if who != EXPERT and (fails >= p["k"] or t >= p["latest"]):
                who = EXPERT; rec["handoff"] = dict(turn=t, after_failures=fails)
            say, calls = ask(t)
            rec["authors"][len(msgs)] = who
            if not calls:
                msgs.append(dict(role="assistant", content=say)); S.say(say); return None
            msgs.append(dict(role="assistant", content=say, tool_calls=[
                dict(id=c["id"], type="function", function=dict(name=c["function"]["name"], arguments=c["function"]["arguments"])) for c in calls]))
            for c in calls:
                a = R.args_of(c)
                out = S.call(say, a["code"], "llm") if isinstance(a, dict) and isinstance(a.get("code"), str) else "error: the tool takes one argument, code (a string)"
                msgs.append(dict(role="tool", content=out, tool_call_id=c["id"], name="run_python"))
                fails = fails + 1 if behavior.is_error(out) else 0
            if rec["ctx_tokens"] > CTX_LIMIT:
                break
        if who != EXPERT:            # the student never handed over: nothing to learn from this episode
            rec["handoff"] = dict(turn=None, after_failures=fails)
        msgs.append(dict(role="user", content=R.OUT_OF_TURNS)); rec["forced_report"] = True
        say, _ = ask(99, tools=False); rec["authors"][len(msgs)] = who
        msgs.append(dict(role="assistant", content=say)); S.say(say)
        return None
    return solve


def one(p, out):
    from core import run, gpu, models
    assert p["seed"] in SEEDS and p["seed"] in R.SEEDS
    R.TEMPERATURE, R.TOP_P = SAMPLING["temperature"], SAMPLING["top_p"]
    C = run.load_cls(p["cls"]); R.eval_faults()
    rec = dict(plan=p, policy=EXPERT)
    for k in range(3):
        try:
            with gpu.reserve(models.PEAK[p["key"]]):
                R.attempt(C, p["key"], p["seed"], run.Evidence(p["key"]), rec, solver(p, rec))
            break
        except R.ServerError as e:
            rec.update(outcome="server_error", reason=str(e)); break
        except Exception as e:
            if not run.is_oom(e):
                raise
            rec.update(outcome="oom", reason=repr(e)[-300:]); run.clean(); time.sleep(30 * (k + 1))
    rec["reward"] = R.reward(rec)
    row = R.training_row(rec)
    row.update(authors={str(i): w for i, w in (rec.get("authors") or {}).items()}, handoff=rec.get("handoff"), plan=p, loop_resamples=rec.get("loop_resamples", 0),
               behaviour=behavior.metrics(row["messages"], MAX_TURNS))
    row.pop("sampled", None)
    R.save(row, out)
    print(json.dumps({k: row["metadata"].get(k) for k in ("outcome", "reward", "turns", "total_seconds")} | {"handoff": rec.get("handoff")}))


def run_all(a):
    os.makedirs(f"{a.out}/eps", exist_ok=True)
    s, n = map(int, a.shard.split("/"))
    todo = [plan(i) for i in range(a.start, a.start + a.episodes) if i % n == s and not os.path.exists(f"{a.out}/eps/{i:06d}.json")]
    print(f"{len(todo)} episodes to run (shard {s}/{n})", flush=True)

    def go(p):
        f = f"{a.out}/eps/{p['i']:06d}.json"
        if os.path.exists(f):
            return
        cmd = [sys.executable, os.path.abspath(__file__), "one", "--plan", json.dumps(p), "--out", f]
        r = subprocess.run(["timeout", "3600", *cmd], cwd=R.DS, capture_output=True, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1] if r.returncode == 0 else f"exit {r.returncode}: {r.stderr.strip()[-300:]}"
        print(time.strftime("%H:%M"), p["i"], p["mode"], p["student"] or "", p["cls"], p["key"], tail[:200], flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, todo))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "one", "plan"])
    ap.add_argument("--episodes", type=int, default=600); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default=os.path.expanduser("~/sft2/gen"))
    ap.add_argument("--plan"); ap.add_argument("--mode"); ap.add_argument("--student"); ap.add_argument("--cls"); ap.add_argument("--model")
    ap.add_argument("--seed", type=int); ap.add_argument("--k", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "run":
        run_all(a)
    elif a.cmd == "plan":
        print("\n".join(json.dumps(plan(i)) for i in range(a.start, a.start + a.episodes)))
    else:
        p = json.loads(a.plan) if a.plan else dict(i=a.seed - SEEDS.start, mode=a.mode or "handoff", student=a.student, cls=a.cls, key=a.model,
                                                    seed=a.seed, k=a.k, latest=10, sample=0)
        one(p, a.out)
