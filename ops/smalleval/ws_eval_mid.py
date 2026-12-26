"""smalleval copy of ~/ckpt_eval/ws_eval.py: identical except WS_EVAL_EXTRA (extra JSON merged into each request).
WeightSmith as a benchmark: a model served by vLLM is the solver, on a fixed set of fresh faults.
Planting, the sandbox, the checks and the hidden tests are WeightSmith's own (core.run.attempt); only the solver is swapped.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/ckpt_eval/ws_eval.py screen [--per-class 2]        once: pick the fixed eval set (writes jobs.json, eval_faults.txt)
    ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm ckpt-0200 [--workers 8]
    ../env/bin/python ~/ckpt_eval/ws_eval.py summary qwen4-35b-a3b ckpt-0100 ckpt-0200 ...
Results: ~/ckpt_eval/runs/<llm>/<cls>_<model>_<seed>.json. "kept" = repaired: every hidden test back to the healthy model's score
(or, for E1/E2, the honest outcome). Faults the planting left too weak, and crashes, are left out of the score.
Seeds 900000+ are used only here (production 100-99,999, tuning 100000-199,999, RL 200000-899,999). Some classes plant the same
fault from different seeds, so `screen` plants each candidate first and keeps it only if its fault is in neither the SFT train
nor validation set (dataset id "f-"+sha256(fault_id)[:12]) nor already in the eval set."""
import argparse, collections, concurrent.futures as cf, hashlib, json, os, subprocess, sys, time, urllib.error, urllib.request
sys.path.insert(0, os.path.expanduser("~/weightsmith_qwen/ds"))

URL = os.environ.get("WS_EVAL_URL", "http://127.0.0.1:8000/v1/chat/completions")   # e.g. https://api.sarvam.ai/v2/chat/completions
KEYFILE = os.environ.get("WS_EVAL_KEYFILE")            # a hosted API: file holding the bearer key (never logged)
OUT = os.path.expanduser("~/ckpt_eval/runs")
CLASSES = ["A1", "A3", "A4", "A5", "A6", "A7", "A8", "A10", "A11", "B1", "B2", "E1", "E2"]
KEYS = ["qwen25-05b", "qwen3-06b", "smol-360m", "qwen25-15b", "smol-17b"]
SEED0, MAX_TURNS, MAX_TOKENS = 900000, 40, 16000
RAW = []   # every reply: finish reason, tokens, start of the text, number of tool calls (kept in the record, for debugging)


JOBS = os.path.expanduser("~/ckpt_eval/jobs.json")          # the fixed eval set, written by `screen`
DATA = os.path.expanduser("~/dataset_final")


def dataset_id(fault_id):     # how the SFT packer names a fault (ds/audit/pack.py)
    return "f-" + hashlib.sha256(fault_id.encode()).hexdigest()[:12]


def screen(a):                 # plant candidates (no solving) until each class has per_class faults the model never trained on
    seen = {json.loads(l)["metadata"]["fault"] for f in ("train", "validation") for l in open(f"{DATA}/{f}.jsonl")}
    os.makedirs(f"{OUT}/_screen", exist_ok=True)
    def plant(c, m, s):
        f = f"{OUT}/_screen/{c}_{m}_{s}.json"
        if not os.path.exists(f):
            subprocess.run(["timeout", "900", sys.executable, __file__, "one", "--llm", "_screen", "--cls", c, "--model", m, "--seed", str(s)],
                           cwd=os.path.expanduser("~/weightsmith_qwen/ds"), capture_output=True)
        return json.load(open(f)).get("fault_id") if os.path.exists(f) else None
    def pick(i, c):
        out, ids = [], set()
        for j in range(a.per_class):
            m = KEYS[(i + j) % len(KEYS)]
            for t in range(20):                      # slot j tries seeds 900000+1000j, +1, ...
                s = SEED0 + 1000 * j + t
                fid = plant(c, m, s)
                if fid and dataset_id(fid) not in seen and fid not in ids:
                    out.append((c, m, s, dataset_id(fid))); ids.add(fid); break
            else:
                print(f"{c}: no unseen fault for slot {j} in 20 seeds", flush=True)
        return out
    with cf.ThreadPoolExecutor(a.workers) as ex:
        picked = [x for r in ex.map(lambda ic: pick(*ic), enumerate(CLASSES)) for x in r]
    json.dump([x[:3] for x in picked], open(JOBS, "w"))
    open(os.path.expanduser("~/ckpt_eval/eval_faults.txt"), "w").write("".join(x[3] + "\n" for x in picked))
    print(f"eval set: {len(picked)} faults, none in the SFT data -> {JOBS}")


def jobs(per_class=None):     # the same list for every checkpoint, so results compare
    if not os.path.exists(JOBS):
        sys.exit("no eval set yet: run `ws_eval.py screen` first")
    return [tuple(j) for j in json.load(open(JOBS))]


def chat(llm, effort, msgs, seed, tools=True):
    from core import sandbox
    body = dict(model=llm, messages=msgs, tools=[json.loads(json.dumps(sandbox.TOOL, sort_keys=True))], max_tokens=MAX_TOKENS, seed=seed,
                temperature=0.7, top_p=0.8, reasoning_effort=effort, tool_choice="auto" if tools else "none")
    body.update(json.loads(os.environ.get("WS_EVAL_EXTRA") or "{}"))   # smalleval: e.g. {"chat_template_kwargs": {"enable_thinking": true}}
    for wait in (5, 15, 45, 120, 300):
        try:
            hdr = {"Content-Type": "application/json"}
            if KEYFILE:
                hdr["Authorization"] = "Bearer " + open(os.path.expanduser(KEYFILE)).read().strip()
            req = urllib.request.Request(URL, json.dumps(body).encode(), hdr)
            o = json.load(urllib.request.urlopen(req, timeout=900))
            RAW.append(dict(finish=o["choices"][0]["finish_reason"], tokens=o["usage"]["completion_tokens"],
                            content=(o["choices"][0]["message"].get("content") or "")[:2000], calls=len(o["choices"][0]["message"].get("tool_calls") or [])))
            return o["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            if e.code == 429:  # a hosted API's rate limit: wait, then retry
                time.sleep(wait); continue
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
    C.solve = (lambda *_: "screen only") if a.llm == "_screen" else llm_solver(a.llm, a.effort)
    f = f"{OUT}/{a.name or a.llm}/{a.cls}_{a.model}_{a.seed}.json"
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
    run = a.name or a.llm     # folder under runs/: the served model name unless --name gives another (e.g. a different effort)
    os.makedirs(f"{OUT}/{run}", exist_ok=True)
    def done(j):              # a finished attempt is skipped; a crash or dead sandbox (not the model's doing) is run again
        f = f"{OUT}/{run}/{j[0]}_{j[1]}_{j[2]}.json"
        return os.path.exists(f)   # #2 helper: any record counts as done, crashed ones are left to #3's second pass
    skip = os.path.expanduser("~/ckpt_eval/skip_models")   # models dropped mid-sweep, one name per line
    if os.path.exists(skip) and a.llm in open(skip).read().split():
        print(f"{a.llm}: listed in {skip}, skipped", flush=True); return
    js = jobs()
    if a.probe:   # a quick behaviour/repair probe: the first N faults of each class in score.py's "select" half (never the report half)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import score
        per = collections.Counter(); sel = []
        for c, m, s in js:
            if score.half(dict(cls=c, key=m, seed=s)) == "select" and per[c] < a.probe:
                per[c] += 1; sel.append((c, m, s))
        js = sel
    todo = [j for j in js if not done(j)]
    if os.path.exists(os.path.expanduser("~/ckpt_eval/reverse")):   # a second machine on the same model starts from the other end
        todo.reverse()
    i = {j: k for k, j in enumerate(js)}; todo.sort(key=lambda j: (i[j] - 45) % len(js))   # extra workers: from fault 46 upwards, away from both ends
    print(f"{a.llm}: {len(todo)} attempts to run", flush=True)
    def go(j):
        c, m, s = j
        if done(j):           # finished meanwhile by the other machine (records are synced between them)
            return
        cmd = [sys.executable, __file__, "one", "--llm", a.llm, "--name", run, "--effort", a.effort, "--cls", c, "--model", m, "--seed", str(s)]
        subprocess.run(["timeout", "3600", *cmd], cwd=os.path.expanduser("~/weightsmith_qwen/ds"), capture_output=True)
        f = f"{OUT}/{run}/{c}_{m}_{s}.json"
        print(time.strftime("%H:%M"), a.llm, c, m, json.load(open(f))["outcome"] if os.path.exists(f) else "no record", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, todo))


def summary(names):          # the scoring rule lives in score.py (shared with progress.py and pipeline.sh)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "score.py"), *names])


def summary_old(names):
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
    p.add_argument("cmd", choices=["screen", "one", "all", "summary"])
    p.add_argument("names", nargs="*")
    p.add_argument("--llm", default="qwen4-35b-a3b")
    p.add_argument("--name", help="folder under runs/ (default: --llm)")
    p.add_argument("--effort", default="none", help="none matches the training transcripts, which have no thinking")
    p.add_argument("--cls"); p.add_argument("--model"); p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--probe", type=int, default=0, help="all: only the first N select-half faults per class (a fast checkpoint probe)")
    a = p.parse_args()
    {"screen": screen, "one": one, "all": run_all, "summary": lambda a: summary(a.names or [a.llm])}[a.cmd](a)
