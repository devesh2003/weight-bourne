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
  script:  the student acts as in handoff, then WeightSmith's own solve() takes over in the same sandbox (it reads only the
           ticket, the variables and printed output, so it can start from any state). If the student changed the model, a
           reload turn comes first, and the reloaded state is checked to equal the faulty model exactly. Trained: the script's
           turns, except its wrong turns (masked by WeightSmith) and the fix after its planted coding errors (a one-substring
           change of the failed call: v1's copy-fixes are what taught the checkpoints to resend failing code).
  guided:  (24 Dec, SFT v3 data) the base model writes every turn, but WeightSmith's solve() first repairs the same faulty model in a scratch
           sandbox, and its steps become private hints (sent, never saved): first only the names of the checks, then, after two
           failures in a row or a long run, what each check is for. Numbers are removed from hints, so a hint can point to a
           method but never to a place; build_sft2 also drops rows whose text names a number no output has shown yet.
           Why: in expert mode the teacher is the student, so the data can sharpen but not teach (no repair gain at 271 rows);
           the scripts know routes the base model does not, but their own turns teach re-running code (23 Dec ablation).
  gtakeover: the base model alone until it fails K times in a row or reaches a random turn 3-10, then guided as above.
Seeds 200000-249999 are SFT v2's (inside rollout.SEEDS, the RL range; never production, tuning or eval). Eval faults are
refused by hash (rollout.attempt). The planting, sandbox, hidden tests and pass rule are WeightSmith's own (core.*)."""
import argparse, concurrent.futures as cf, hashlib, http.client, io, json, os, random, re, subprocess, sys, threading, time, types
import urllib.error, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout as R
for d in ("~/ckpt_eval", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
import behavior


class KeepAlive:
    """R.chat's HTTP on one persistent connection per episode process, in place of urllib's new connection per request
    (24 Dec: through H100 #1's ssh relay a new connection costs ~1.0-1.4 s per request, an open one ~0.5-0.9 s; on #2 both ~1 ms).
    vLLM closes connections idle for ~5-6 s (measured), so one idle longer than IDLE is replaced before use, and a request that
    fails at once on a reused connection is sent again on a new one (the server closed it without reading the request).
    With warm=True (the relay), a background thread keeps a fresh connection open while the sandbox runs, so the relay's channel
    setup is not paid inside the request. Only the transport changes: the request body, retries and errors are R.chat's own.
    RL_HTTP_KEEPALIVE=0 turns this off (R.chat then uses urllib as before)."""
    IDLE = 3.0

    def __init__(self, url, warm):
        u = urllib.parse.urlsplit(url); self.host, self.port = u.hostname, u.port or 80
        self.lock = threading.Lock(); self.conn = None; self.since = 0.0; self.warm = warm; self.thread = None
        self.stats = dict(new=0, reused=0, stale_retry=0)

    def _fresh(self):
        c = http.client.HTTPConnection(self.host, self.port, timeout=900); c.connect(); return c

    def _keep_warm(self):
        while True:
            time.sleep(0.5)
            with self.lock:
                if self.conn is None or time.time() - self.since > self.IDLE:
                    old, self.conn = self.conn, None
                    if old:
                        old.close()
                    try:
                        self.conn = self._fresh(); self.since = time.time()
                    except OSError:
                        pass

    def urlopen(self, req, timeout=None):
        u = urllib.parse.urlsplit(req.full_url); target = u.path + ("?" + u.query if u.query else "")
        with self.lock:
            if self.warm and self.thread is None:
                self.thread = threading.Thread(target=self._keep_warm, daemon=True); self.thread.start()
            for k in range(2):
                c = self.conn; reused = c is not None and time.time() - self.since <= self.IDLE
                if not reused:
                    if c:
                        c.close()
                    self.conn = None; c = self._fresh(); self.conn = c; self.stats["new"] += 1   # OSError: R.chat waits and retries
                else:
                    self.stats["reused"] += 1
                t0 = time.time()
                try:
                    c.request(req.get_method(), target, body=req.data, headers=dict(req.header_items()))
                    r = c.getresponse(); data = r.read()
                except (http.client.HTTPException, OSError) as e:
                    c.close(); self.conn = None
                    if k == 0 and reused and time.time() - t0 < 5 and isinstance(e, (ConnectionError, http.client.BadStatusLine)):
                        self.stats["stale_retry"] += 1; continue
                    if isinstance(e, OSError):
                        raise
                    raise OSError(f"{type(e).__name__}: {e}") from e   # R.chat retries OSError (urllib would raise this one bare)
                break
            self.since = time.time()
            if r.will_close:
                c.close(); self.conn = None
        if r.status >= 400:
            raise urllib.error.HTTPError(req.full_url, r.status, r.reason, r.msg, io.BytesIO(data))
        return io.BytesIO(data)


HTTP = None
if os.environ.get("RL_HTTP_KEEPALIVE", "1") != "0":
    # R.chat looks up urllib.request.urlopen through rollout's own global `urllib`: only rollout's calls are rerouted
    HTTP = KeepAlive(R.URL, warm=bool(os.environ.get("RL_VLLM_URL")) and os.environ.get("RL_HTTP_WARM", "1") != "0")
    R.urllib = types.SimpleNamespace(request=types.SimpleNamespace(Request=urllib.request.Request, urlopen=HTTP.urlopen), error=urllib.error)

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
SCRIPT, MASKED = "script", "script-masked"   # authors of the takeover's turns: trained / context only
RELOAD_SAY = ["My edits so far may have left the model in a worse state, so I'll reload it from its saved files and start from a clean copy.",
              "That approach is going nowhere and I've changed the model along the way. I'll reload the original files before trying again.",
              "I can't trust the model's state after those attempts. Reloading it from disk first.",
              "Before changing direction, I'll undo everything I did by reloading the model and tokenizer from their files.",
              "Those changes didn't help and may have added damage. I'll restore the model as it was loaded, then work through this step by step.",
              "Let me reset: reload the model from its files so that whatever I try next starts from the model the user gave me."]
RELOAD_CODE = """from transformers import AutoModelForCausalLM, AutoTokenizer
path = model.config._name_or_path
fresh = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa")
with torch.no_grad():
    src = dict(list(fresh.named_parameters(remove_duplicate=False)) + list(fresh.named_buffers()))
    for name, t in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers()):
        t.copy_(src[name])
for live, saved in ((model.config, fresh.config), (model.generation_config, fresh.generation_config)):
    live.__dict__.clear(); live.__dict__.update(saved.__dict__)   # also drops settings added since loading
tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
del fresh, src
print(f"reloaded {path}: {sum(p.numel() for p in model.parameters()):,} parameters")"""
RESTART = ["Let me step back and go through this systematically. ", "I'll start again from the beginning, more carefully this time. ",
           "That isn't working, so I'll take a different route. ", "Time to change approach. ", "", ""]
LEAK_RESAMPLE = 5         # a reply that mentions the private guidance is sampled again up to 5 times, then the episode is abandoned
RESAMPLE = 3              # an expert call identical to the one before is sampled again (up to 3 times): keeps the data loop-free


def plan(i, shard=(0, 1)):
    """episode i -> what to run; a fixed function of i, so a rerun or another machine draws the same plan"""
    r = random.Random(f"sft2|{i}")
    # 23 Dec ablation: 188 rows of the base model's own kept transcripts left its behaviour as it was (stuck 15%), 188 scripted
    # v1 rows made it copy earlier code (stuck 38%). So no more script mode: the base model writes every trained turn.
    # 24 Dec, SFT v3: guided modes (the script knows the route, the base model writes the turns); v1 students out, their states
    # are not the ones a model trained from the base model reaches. SFT v3 runs from episode 2400 on (--start 2400, ~/sft3/gen),
    # so its seeds are new faults; SFT v2's episodes 0-2399 keep their own plans.
    if i < 2400:
        u = r.random(); mode = "expert" if u < 0.6 else "handoff"                      # SFT v2's mix, as generated
    else:
        u = r.random(); mode = "expert" if u < 0.2 else "guided" if u < 0.6 else "gtakeover"
    return dict(i=i, mode=mode, student=r.choice(STUDENTS) if mode in ("handoff", "script") else None, cls=r.choice(R.CLASSES), key=r.choice(R.KEYS),
                seed=SEEDS.start + i, k=r.choice([1, 2]), latest=r.randint(3, 10), sample=0)


def takeover(C, S, vars, ss, p, msgs, rec):
    """script mode: WeightSmith's solve() continues the student's episode in the same sandbox"""
    from core import sandbox
    r = random.Random(f"{ss}|takeover|{p['i']}"); n0 = len(S.log); reloaded = not sandbox.unchanged(S.box.state())
    if reloaded:
        S.call(r.choice(RELOAD_SAY), RELOAD_CODE, "reload")
        if not sandbox.unchanged(S.box.state()):
            raise Abandon("the reload did not restore the faulty model exactly")
    gave_up = C.solve(S, vars, ss)
    rec["takeover"] = dict(reloaded=reloaded, gave_up=gave_up if isinstance(gave_up, str) else None)
    prev, first = None, not reloaded
    for m in S.log[n0:]:
        if m["role"] == "tool":
            msgs.append(dict(role="tool", content=m["content"], tool_call_id=m["tool_call_id"], name="run_python")); continue
        text = (r.choice(RESTART) + m["content"]) if first else m["content"]; first = False
        rec["authors"][len(msgs)] = MASKED if (not m.get("train", True) or prev == "coding error") else SCRIPT
        tc = (m.get("tool_calls") or [None])[0]
        msgs.append(dict(role="assistant", content=text) if tc is None else dict(role="assistant", content=text, tool_calls=[
            dict(id=tc["id"], type="function", function=dict(name=tc["name"], arguments=json.dumps(tc["arguments"], ensure_ascii=False)))]))
        prev = m.get("tag") if tc else prev
    return None


GUIDE = ("\n\nPrivate note, not part of the conversation (never mention it, or say you were told anything): an engineer who repaired this kind of "
         "fault worked through the checks below, in this order. Use them as a map only. Write your own code and explanations, run "
         "each check yourself, and state only what your printed output shows. Where a step mentions a finding, that was their "
         "run, not yours: never repeat it before your own output shows it. Skip the steps you have already done and go on "
         "from the first one you have not. The conversation has limited room: print compact summaries (a few lines per check), "
         "never whole configs or per-tensor tables. Change weights in place, never replace modules; only parameters are saved, "
         "so edits to buffers (such as rotary inv_freq) or module attributes are lost. Present each check as your own idea: "
         "never refer to a note, map, list or plan, and never number your checks or write \"Step N\" in text or code comments. If you cannot "
         "repair it, say plainly in the report that the model is still not fixed.\n{steps}")
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
LEAK = re.compile(r"\b((?:the|a|your|my) hints?|guidance|private note|the note|engineer|colleague|(?:i was|i've been|i am) told|as instructed|the map|checklist)\b", re.I)
# guide echoes found in SFT v3 rows by the LLM judge (25 Dec): the numbered guide's step numbers and wording, in prose or code
LEAK2 = re.compile(r"(?i)diagnostic (?:map|order|plan|checklist|steps)|\bsteps? \d+\s*(?:-|–|to|and|through)\s*\d+\b|completed (?:every|all|each) step|"
                   r"\bstep \d+ of\b|\(step \d+\)|^\s*#\s*step \d+[a-z]?\s*[:.)-]|print\(\s*f?[\"']\s*step \d+[a-z]?\s*[:.)-]|intended (?:repair|fix|solution)|"
                   r"\bhints?\b|reference (?:approach|solution|route)|(?:repair|diagnostic) (?:path|route)|systematic diagnostic", re.M)
WORKER = re.compile(r"worker\.py")   # the sandbox harness source (model loading, run counting; not the fault): never teach reading the environment (any mode)


def route(C, p, rec, vars, ss, head=None, md=None, Session=None):
    """guided modes: WeightSmith's solve() on the same faulty model, in a scratch sandbox; its correct steps, numbers removed"""
    from core import run, models, sandbox
    md = md or (run.ROOT + "/tmp" if models.GB[p["key"]] > 4 else "/dev/shm") + f"/rl_{C.ID}_{p['key']}_{p['seed']}_{os.getpid()}"   # = rollout.attempt's
    T = (Session or sandbox.Session)(md, rec["budget"], vars)
    run0, cells = T.box.run, rec.setdefault("route_cell_seconds", [])
    def timed(code):
        t0 = time.time()
        try:
            return run0(code)
        finally:
            cells.append(round(time.time() - t0, 2))
    T.box.run = timed
    for m in (head or rec["messages"][:2]):   # the same system prompt and ticket: the scripts read the ticket from the log
        T.msg(m["role"], m["content"])
    try:
        gave_up = C.solve(T, vars, ss)
    finally:
        T.box.close()
    steps, prev, full, skipped = [], None, [], 0
    for m in T.log:
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        ok = m.get("train", True) and m.get("tag") not in ("coding error", "reload") and prev != "coding error"   # no wrong turns, no planted slips
        prev = m.get("tag")
        if ok and (not steps or steps[-1]["tag"] != m.get("tag")):
            steps.append(dict(tag=NUM.sub("N", m.get("tag") or "check"), say=NUM.sub("N", (m["content"] or "").strip())))
            # for the episode explorer only (saved as the file's top-level `route`, never sent): the same step with its numbers
            a = m["tool_calls"][0].get("arguments"); code = str((a.get("code") if isinstance(a, dict) else a) or "")
            full.append(dict(tag=m.get("tag") or "check", say=(m["content"] or "").strip()[:1500], hint_tag=steps[-1]["tag"], hint_say=steps[-1]["say"][:1500],
                             code=code[:600] + (" ..." if len(code) > 600 else "")))
        else:
            skipped += 1
    rec["route_full"] = dict(steps=full, skipped_turns=skipped, gave_up=gave_up if isinstance(gave_up, str) else None)
    return steps, gave_up if isinstance(gave_up, str) else None


def guide_text(steps, level):
    # bullets, not numbers: with a numbered list the model wrote "Step 3", "steps 1-10 done" into its own text and code
    return GUIDE.format(steps="\n".join(f"- {x['tag']}" + (f": {x['say']}" if level > 1 and x["say"] else "") for x in steps))


class Abandon(Exception):
    pass


def early_route(C, p, rec):
    """guided modes: run route() just before rollout.attempt opens the episode's sandbox, not inside solve() while that sandbox is
    open. Two sandboxes in one GPU reservation were seen (6.2 GB under a 5.0 GB reservation, throughput audit 24 Dec), and the
    OOM exits were concentrated in guided/gtakeover episodes. The route depends only on the faulty model's files (read-only to
    both sandboxes), the ticket and the solve seed, so it is the same route; solve() checks that it was computed from the same
    messages and seed, and otherwise computes it as before. Only the time at which it runs changes (gtakeover: also for the
    few episodes that end before their hand-off)."""
    from core import run, sandbox
    Orig, pre = sandbox.Session, {}

    def make(md, budget, vars, **k):
        if "report" not in rec or budget != rec.get("budget") or vars != rec.get("vars"):
            return Orig(md, budget, vars, **k)   # not the episode's session (rollout.attempt sets these just before opening it)
        sandbox.Session = Orig
        names = ", ".join(f"`{v}`" for v in vars)   # = rollout.attempt's first two messages
        head = [dict(role="system", content=sandbox.SYSTEM.format(vars=" and " + names if names else "")), dict(role="user", content=rec["report"])]
        ss = run.solve_seed(C.ID, p["key"], p["seed"]); t0 = time.time()
        try:
            pre["result"] = route(C, p, rec, vars, ss, head=head, md=md, Session=Orig)
        except Exception as e:   # raised where route() used to run (solve(), at the hand-off), so outcomes are recorded as before
            pre["error"] = e
        pre.update(head=head, ss=ss, vars=vars, seconds=round(time.time() - t0, 1))
        return Orig(md, budget, vars, **k)
    sandbox.Session = make
    return pre, lambda: setattr(sandbox, "Session", Orig)


def solver(p, rec, C=None, pre=None):
    """rollout.solver with a hand-off: who writes each turn is recorded in rec["authors"] (index of the assistant message)"""
    def solve(S, vars, ss):
        msgs = rec["messages"] = [dict(role=m["role"], content=m["content"]) for m in S.log]
        rec.update(authors={}, turns=0, gen_tokens=0, ctx_tokens=0, llm_seconds=0.0, retries=0, handoff=None)
        seed = lambda t, r: int(hashlib.sha256(f"{ss}|sft2|{p['i']}|{t}|{r}".encode()).hexdigest()[:7], 16)
        who = p["student"] if p["mode"] in ("handoff", "script") else EXPERT
        fails = 0
        G = dict(on=False, level=1, steps=[], fails=0)   # guided modes: hints from solve(), sent only

        def guide_on(t):
            same = pre and "head" in pre and pre["ss"] == ss and pre["vars"] == vars and \
                [(m["role"], m["content"]) for m in pre["head"]] == [(m["role"], m["content"]) for m in msgs[:2]]
            if same:
                rec["route_pre"] = True; rec["route_seconds"] = pre["seconds"]
                if "error" in pre:
                    raise pre["error"]
                G["steps"], why = pre["result"]
            else:
                if pre and "head" in pre:
                    rec["route_pre"] = "mismatch"; rec["route_cell_seconds"] = []
                t0 = time.time(); G["steps"], why = route(C, p, rec, vars, ss); rec["route_seconds"] = round(time.time() - t0, 1)
            G["on"] = bool(G["steps"]) and why is None
            G["level"] = 2   # v2 (24 Dec 07:20): the full route from the start; step names alone kept 2 of 23, nearly every repair came after level 2
            rec["guide"] = dict(version=2, from_turn=t, steps=len(G["steps"]), gave_up=why, used=G["on"], escalated_at=t if G["on"] else None)

        last = lambda: next((behavior.norm(a.get("code") or "") for a in (R.args_of(c) for m in reversed(msgs) if m["role"] == "assistant"
                                                                          for c in reversed(m.get("tool_calls") or [])) if isinstance(a, dict)), None)

        def ask(t, tools=True):
            send = msgs if who != EXPERT else [dict(msgs[0], content=msgs[0]["content"] + HINT)] + msgs[1:]
            if who == EXPERT and tools and send[-1]["role"] in ("tool", "user"):
                # guidance goes at the end of a copy of the latest message: the system prompt stays as the eval's, and the
                # server's prefix cache holds for everything before it
                send = send[:-1] + [dict(send[-1], content=(send[-1]["content"] or "") + TAIL + (guide_text(G["steps"], G["level"]) if G["on"] else ""))]
            for r in range(3 + max(RESAMPLE, LEAK_RESAMPLE)):
                t0 = time.time(); ch, use = R.chat(who, send, seed(t, r), tools); rec["llm_seconds"] += time.time() - t0
                rec["llm_requests"] = rec.get("llm_requests", 0) + 1
                rec["gen_tokens"] += use["completion_tokens"]; rec["ctx_tokens"] = use["prompt_tokens"] + use["completion_tokens"]
                m = ch["message"]; text = m.get("content") or ""
                stuck = "<tool_call>" in text or "</function>" in text
                ticket = (msgs[0]["content"] + " " + msgs[1]["content"]).lower()   # "colleague" etc. in the user's own ticket is fine
                code = "\n".join(str((R.args_of(c) or {}).get("code") or "") if isinstance(R.args_of(c), dict) else "" for c in m.get("tool_calls") or [])
                echo = (G["on"] and (any(x.group(0).lower() not in ticket for x in LEAK.finditer(text)) or LEAK2.search(text + "\n" + code))) or WORKER.search(text + "\n" + code)
                if not stuck and echo:
                    rec["leak_resamples"] = rec.get("leak_resamples", 0) + 1; rec.setdefault("leaks", []).append(text[:400])
                    if r < LEAK_RESAMPLE:
                        continue
                    # rollout.attempt catches every exception inside solve() and records "edit_crashed": mark it here
                    rec["abandoned"] = "the reply mentions the private guidance (or reads the sandbox source) after resampling"
                    raise Abandon(rec["abandoned"])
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
                rec["handoff"] = dict(turn=t, after_failures=fails)
                if p["mode"] == "script":
                    return takeover(C, S, vars, ss, p, msgs, rec)
                who = EXPERT
            if p["mode"] == "guided" and t == 0:
                guide_on(0)
            # v2: gtakeover hands over by turn 3-5 (was 3-10: the route then came with ~16 calls left and the context ran out)
            if p["mode"] == "gtakeover" and "guide" not in rec and (fails >= p["k"] or t >= 3 + (p["latest"] - 3) % 3):
                rec["handoff"] = dict(turn=t, after_failures=fails); guide_on(t)
            if G["on"] and G["level"] == 1 and (fails >= 2 or t - rec["guide"]["from_turn"] >= len(G["steps"]) + 4):
                G["level"] = 2; rec["guide"]["escalated_at"] = t
            say, calls = ask(t)
            rec["authors"][len(msgs)] = who
            if not calls:
                msgs.append(dict(role="assistant", content=say)); S.say(say); return None
            msgs.append(dict(role="assistant", content=say, tool_calls=[
                dict(id=c["id"], type="function", function=dict(name=c["function"]["name"], arguments=c["function"]["arguments"])) for c in calls]))
            for c in calls:
                a = R.args_of(c); t0 = time.time()
                try:
                    out = S.call(say, a["code"], "llm") if isinstance(a, dict) and isinstance(a.get("code"), str) else "error: the tool takes one argument, code (a string)"
                finally:
                    rec.setdefault("cell_seconds", []).append(round(time.time() - t0, 2))   # sandbox time per call (cell timeout: 600 s)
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
    pre, undo = early_route(C, p, rec) if p["mode"] in ("guided", "gtakeover") else (None, lambda: None)
    try:
        t_wait = time.time()
        with gpu.reserve(models.PEAK[p["key"]]):
            rec["reserve_wait_s"] = round(time.time() - t_wait, 1)   # time spent waiting for the GPU reservation
            R.attempt(C, p["key"], p["seed"], run.Evidence(p["key"]), rec, solver(p, rec, C, pre))
        if rec.get("abandoned"):   # was recorded as edit_crashed with reward 0 (throughput audit, 24 Dec)
            rec.update(outcome="abandoned", reason=rec["abandoned"])
    except Abandon as e:
        rec.update(outcome="abandoned", reason=str(e))
    except R.ServerError as e:
        rec.update(outcome="server_error", reason=str(e))
    except Exception as e:
        if not run.is_oom(e):
            raise
        # No retry in this process: it would keep the GPU memory of the failed try while waiting for a new reservation,
        # which gpu.room() counts as someone else's, and every job on the machine waits forever (seen 23 Dec, 21:10).
        # Exit without a file: the episode runs again in a fresh process on the next pass.
        print(f"oom: {repr(e)[-200:]}", file=sys.stderr); sys.exit(3)
    finally:
        undo()
    rec["reward"] = R.reward(rec)
    row = R.training_row(rec)
    # throughput measurements (24 Dec): not used by build_sft2, which builds its own metadata
    row["metadata"].update({k: rec.get(k) for k in ("reserve_wait_s", "llm_requests", "cell_seconds", "route_cell_seconds", "route_seconds", "route_pre")},
                           http=dict(HTTP.stats) if HTTP else None)
    row.update(authors={str(i): w for i, w in (rec.get("authors") or {}).items()}, handoff=rec.get("handoff"), takeover=rec.get("takeover"), guide=rec.get("guide"), leaks=rec.get("leaks"), leak_resamples=rec.get("leak_resamples", 0), plan=p, loop_resamples=rec.get("loop_resamples", 0),
               behaviour=behavior.metrics(row["messages"], MAX_TURNS))
    row.pop("sampled", None)
    # for the episode explorer only (24 Dec): the planted fault and solve()'s route. Added after the episode, never in any
    # message; build_sft2 builds its rows from messages/tools/train_on_message_indices and its own metadata, so neither is trained.
    row.update(fault_truth=truth(C, p, rec), route=rec.get("route_full"))
    R.save(row, out)
    print(json.dumps({k: row["metadata"].get(k) for k in ("outcome", "reward", "turns", "total_seconds")} | {"handoff": rec.get("handoff")}))


def clip(x, limit=4000):
    """x as JSON-safe data, cut to about `limit` bytes of JSON (long lists shortened, then the whole thing as a string)"""
    x = json.loads(json.dumps(x, default=str), parse_constant=str)
    def short(v, n):
        if isinstance(v, list):
            return [short(y, n) for y in v[:n]] + ([f"... {len(v) - n} more"] if len(v) > n else [])
        return {k: short(y, n) for k, y in v.items()} if isinstance(v, dict) else v
    for n in (None, 32, 12, 4):
        y = x if n is None else short(x, n)
        if len(json.dumps(y)) <= limit:
            return y
    return json.dumps(x)[:limit - 20] + " ... (cut)"


def truth(C, p, rec):
    """what was planted: WeightSmith's fault spec (drawn before planting) and what plant() returned; None before planting"""
    if "spec" not in rec and "private" not in rec:
        return None
    return dict(version=1, source="plant", cls=C.ID, name=getattr(C, "NAME", None), doc=(C.__doc__ or "").strip()[:1000], key=p["key"], seed=p["seed"],
                fault_id=rec.get("fault_id"), spec=clip(rec.get("spec")), private=clip(rec.get("private")))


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
        for _ in range(3):   # an out-of-memory exit (3) leaves no file: run it again, or the mix skews against the big models
            r = subprocess.run(["timeout", "3600", *cmd], cwd=R.DS, capture_output=True, text=True)
            if r.returncode != 3:
                break
            print(time.strftime("%H:%M"), p["i"], p["mode"], p["cls"], p["key"], f"oom exit 3 (try {_ + 1} of 3): {r.stderr.strip()[-120:]}", flush=True)
            time.sleep(60)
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
