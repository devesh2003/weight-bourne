"""WeightSmith as a benchmark: a model served by vLLM is the solver, on a fixed set of fresh faults.
Planting, the sandbox, the checks and the hidden tests are WeightSmith's own (core.run.attempt); only the solver is swapped.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm ckpt-0200 [--workers 8] [--per-class 4]
    ../env/bin/python ~/ckpt_eval/ws_eval.py summary qwen4-35b-a3b ckpt-0100 ckpt-0200 ...
Results: ~/ckpt_eval/runs/<llm>/<cls>_<model>_<seed>.json. "kept" = repaired: every hidden test back to the healthy model's score
(or, for E1/E2, the honest outcome). Faults the planting left too weak, and crashes, are left out of the score.
Seeds 900000+ are used only here (production 100-99,999, tuning 100000-199,999), so no eval fault was trained on."""
import argparse, collections, concurrent.futures as cf, json, os, subprocess, sys, time, urllib.error, urllib.request
sys.path.insert(0, os.path.expanduser("~/weightsmith_qwen/ds"))

URL = "http://127.0.0.1:8000/v1/chat/completions"
OUT = os.path.expanduser("~/ckpt_eval/runs")
CLASSES = ["A1", "A3", "A4", "A5", "A6", "A7", "A8", "A10", "A11", "B1", "B2", "E1", "E2"]
KEYS = ["qwen25-05b", "qwen3-06b", "smol-360m", "qwen25-15b", "smol-17b"]
SEED0, MAX_TURNS, MAX_TOKENS = 900000, 40, 16000
RAW = []   # every reply: finish reason, tokens, start of the text, number of tool calls (kept in the record, for debugging)


def jobs(per_class):          # the same list for every checkpoint, so results compare
    return [(c, KEYS[(i + j) % len(KEYS)], SEED0 + j) for i, c in enumerate(CLASSES) for j in range(per_class)]


def chat(llm, effort, msgs, seed, tools=True):
    from core import sandbox
    body = dict(model=llm, messages=msgs, tools=[sandbox.TOOL], max_tokens=MAX_TOKENS, seed=seed,
                temperature=0.7, top_p=0.8, reasoning_effort=effort, tool_choice="auto" if tools else "none")
    for wait in (5, 15, 45, 120, 300):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            o = json.load(urllib.request.urlopen(req, timeout=900))
            RAW.append(dict(finish=o["choices"][0]["finish_reason"], tokens=o["usage"]["completion_tokens"],
                            content=(o["choices"][0]["message"].get("content") or "")[:2000], calls=len(o["choices"][0]["message"].get("tool_calls") or [])))
            return o["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            if e.code < 500:  # a bad request won't get better by waiting: stop, with the server's reason
                raise RuntimeError(f"server refused the request ({e.code}): {e.read()[:1500]!r}")
            time.sleep(wait)
        except OSError:       # server restarting or busy: wait, then retry
            time.sleep(wait)
    raise RuntimeError("model server not answering")


def llm_solver(llm, effort):
    def solve(S, vars, seed):  # same signature as a class's scripted solve(); returns why it gave up, or None
        msgs = [{"role": m["role"], "content": m["content"]} for m in S.log]      # system + user, as WeightSmith wrote them
        for _ in range(MAX_TURNS):
            for retry in range(3):   # vLLM's qwen4 parser now and then drops a tool call, leaving a few stray words ("me"): ask again
                r = chat(llm, effort, msgs, seed + retry)
                say, calls = r.get("content") or "", r.get("tool_calls") or []
                if calls or len(say.strip()) >= 40:
                    break
            if not calls:
                S.say(say)
                return None
            msgs.append({"role": "assistant", "content": say, "tool_calls": calls, "reasoning_content": r.get("reasoning") or ""})
            for c in calls:
                try:
                    out = S.call(say, json.loads(c["function"]["arguments"])["code"], "llm")
                except (ValueError, KeyError, TypeError) as e:
                    out = f"error: bad tool arguments ({e})"
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
        msgs.append({"role": "user", "content": "You are out of turns. Do not run more code: write your final report now."})
        S.say(chat(llm, effort, msgs, seed, tools=False).get("content") or "")   # the edits so far are then scored as usual
        return None
    return solve


def one(a):
    from core import run, gate, gpu, models, sandbox
    gate.held_spec = lambda *_: None          # evaluation may draw held-out faults; training never could
    style = []                                # dataset-only rules (no trained error turns etc.): kept for reference, not a failure here
    lint = gate.lint
    gate.lint = lambda log: style.extend(lint(log)) or []
    sandbox.replay = lambda *a, **k: (0, None)   # the replay check proves a transcript reproduces; a benchmark needs only the result
    sandbox.state_diff = lambda *a: []
    C = run.load_cls(a.cls)
    C.solve = llm_solver(a.llm, a.effort)
    f = f"{OUT}/{a.llm}/{a.cls}_{a.model}_{a.seed}.json"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    for k in range(5):
        try:
            with gpu.reserve(models.PEAK[a.model]):
                rec = run.attempt(C, a.model, a.seed, run.Evidence(a.model))
            break
        except Exception as e:
            if not run.is_oom(e):
                rec = dict(cls=a.cls, key=a.model, seed=a.seed, outcome="crashed", reason=repr(e)[-1500:])
                break
            run.clean(); time.sleep(30 * (k + 1))
    rec["llm"], rec["effort"], rec["raw_replies"], rec["style_findings"] = a.llm, a.effort, RAW, style
    json.dump(rec, open(f + ".tmp", "w"), ensure_ascii=False); os.replace(f + ".tmp", f)


def run_all(a):
    os.makedirs(f"{OUT}/{a.llm}", exist_ok=True)
    todo = [j for j in jobs(a.per_class) if not os.path.exists(f"{OUT}/{a.llm}/{j[0]}_{j[1]}_{j[2]}.json")]
    print(f"{a.llm}: {len(todo)} attempts to run", flush=True)
    def go(j):
        c, m, s = j
        cmd = [sys.executable, __file__, "one", "--llm", a.llm, "--effort", a.effort, "--cls", c, "--model", m, "--seed", str(s)]
        subprocess.run(["timeout", "3600", *cmd], cwd=os.path.expanduser("~/weightsmith_qwen/ds"), capture_output=True)
        f = f"{OUT}/{a.llm}/{c}_{m}_{s}.json"
        print(time.strftime("%H:%M"), a.llm, c, m, json.load(open(f))["outcome"] if os.path.exists(f) else "no record", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, todo))


def summary(names):
    print(f"{'llm':16} {'kept':>9}  " + " ".join(f"{c:>4}" for c in CLASSES) + "  outcomes")
    for n in names:
        recs = [json.load(open(f"{OUT}/{n}/{f}")) for f in sorted(os.listdir(f"{OUT}/{n}")) if f.endswith(".json")]
        recs = [r for r in recs if r["outcome"] not in ("weak_fault", "crashed", "sandbox_died")]   # not the model's doing
        by = collections.defaultdict(list)
        for r in recs:
            by[r["cls"]].append(r["outcome"] == "kept")
        k = sum(sum(v) for v in by.values())
        print(f"{n:16} {k:>3}/{len(recs):<3} {100 * k / max(1, len(recs)):3.0f}% " + " ".join(f"{sum(by[c]):>2}/{len(by[c])}" for c in CLASSES),
              dict(collections.Counter(r["outcome"] for r in recs).most_common(4)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["one", "all", "summary"])
    p.add_argument("names", nargs="*")
    p.add_argument("--llm", default="qwen4-35b-a3b")
    p.add_argument("--effort", default="none", help="none matches the training transcripts, which have no thinking")
    p.add_argument("--cls"); p.add_argument("--model"); p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--per-class", type=int, default=4)
    a = p.parse_args()
    {"one": one, "all": run_all, "summary": lambda a: summary(a.names or [a.llm])}[a.cmd](a)
