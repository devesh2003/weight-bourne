"""WeightSmith as an RL environment: one episode = one planted fault, repaired by a policy served by vLLM.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/rl/rollout.py one --policy qwen4-35b-a3b --cls A3 --model qwen25-05b --seed 200001 --sample 0 --out ep.json
    ../env/bin/python ~/rl/rollout.py prepare --cls A3 --model qwen25-05b --seed 200001   # plant + score the faulty model only
    ../env/bin/python ~/rl/rollout.py reward runs/prod1/A3/*.json                        # rewards of saved WeightSmith records
An episode file holds the transcript in training format (messages, tools, train_on_message_indices: every assistant turn is the
policy's), the token ids vLLM sampled for each of those turns, and metadata with the reward. reward None = not the policy's doing.

Planting, the sandbox, the hidden tests and the pass rule are WeightSmith's own (core.*). Differences from core.run.attempt:
  - the faulty model is scored BEFORE the solve: weak faults cost no LLM time, and its score is cached for the rest of the group
  - every hidden test is scored (core.run stops at the first failure), so there is partial credit
  - no replay check and no dataset lint (they guard dataset quality, not the result); lint findings are kept in the record
  - gate.held_spec stays on: an evaluation-only fault crashes the episode instead of being trained on."""
import argparse, glob, hashlib, json, os, random, shutil, sys, time, urllib.error, urllib.request
DS = os.path.expanduser("~/weightsmith_qwen/ds")
sys.path.insert(0, DS)

URL = os.environ.get("RL_VLLM_URL", "http://127.0.0.1:8000") + "/v1/chat/completions"
MAX_TURNS = 40            # = the eval's cap (ws_eval.MAX_TURNS); then a forced final report
CTX_LIMIT = 28000         # prompt tokens: past this, the episode ends with the forced report (keeps sequences trainable;
                          # + MAX_TOKENS + a tool output stays under serve_rl.sh's 65536 context)
MAX_TOKENS = 8192         # per reply; thinking is off, so replies are short
TEMPERATURE = float(os.environ.get("RL_TEMPERATURE", 0.7))   # the eval's temperature; train_rl.py scores logprobs at the same T
TOP_P = 1.0               # no truncation (the eval uses top_p 0.8 + the model's top_k 20): the trainer's log_softmax(logits/T)
                          # is then exactly the sampling distribution. TOP_P == 1 also sends top_k=-1 (see chat)
BONUS = 1.0               # added when the outcome is "kept" (WeightSmith's own pass rule)
HARM_FLOOR = 0.0          # lowest partial credit (match gate). 0 for SFT data (gen_recovery, selfplay); RL episodes (`one`) use
LOST_PARTIAL = False      # RL episodes (`one`): lost_on_save scores the reloaded model for partial credit, no kept bonus
RL_HARM_FLOOR = -0.25     # RL_HARM_FLOOR: an edit that newly breaks more tests than it restores scores below doing nothing
SEEDS = range(200000, 900000)   # RL only. 100-199,999: production + tuning (SFT data). 900,000+: evaluation (ws_eval.py)
CLASSES = ["A1", "A3", "A4", "A5", "A6", "A7", "A8", "A10", "A11", "B1", "B2", "E1", "E2"]   # prod_plan.json "approved"
KEYS = ["qwen25-05b", "qwen3-06b", "smol-360m", "qwen25-15b", "smol-17b"]
RESERVE = float(os.environ.get("RL_RESERVE", 1.3))   # x core's models.PEAK per episode: RL attempts score every hidden test and
                          # went past PEAK (smol-17b processes at 11.4-11.9 GB vs PEAK 9.5 in the 24 Dec pilot) -> OOMs
OUT_OF_TURNS = "You are out of turns. Do not run more code: write your final report now."
EVAL_FAULTS = os.path.expanduser("~/ckpt_eval/eval_faults.txt")   # dataset hashes of the evaluation faults: never used for RL
EXCLUDED = {"eval_fault", "weak_fault", "sandbox_died", "crashed", "server_error", "oom", "prepared"}   # no gradient
ZERO = {"lost_on_save", "cell_timeout", "class_check", "changed_a_healthy_model", "edit_crashed", "sandbox_died_in_solve"}   # the policy broke it
# a crash once the policy has the sandbox counts against it (else it could drop its own bad episodes, e.g. with os._exit)


class ServerError(RuntimeError): pass


def fault_hash(fault_id): return "f-" + hashlib.sha256(fault_id.encode()).hexdigest()[:12]   # = metadata.fault in the dataset (audit/pack.py)


def eval_faults():
    """fail closed: no RL episode runs without the list of evaluation faults"""
    if not os.path.exists(EVAL_FAULTS):
        raise FileNotFoundError(f"{EVAL_FAULTS} is missing: refusing to run RL episodes without the evaluation-fault list")
    return {l.strip() for l in open(EVAL_FAULTS) if l.strip()}


def chat(policy, msgs, seed, tools=True):
    from core import sandbox
    body = dict(model=policy, messages=msgs, tools=[json.loads(json.dumps(sandbox.TOOL, sort_keys=True))],   # as ws_eval: same tokens
                tool_choice="auto" if tools else "none", max_tokens=MAX_TOKENS,
                seed=seed, temperature=TEMPERATURE, top_p=TOP_P, reasoning_effort="none", return_token_ids=True,
                logprobs=True)   # the sampled tokens' logprobs (serve_rl.sh: processed = at T): train_rl.py checks its own against them
    if TOP_P == 1.0:         # RL: untruncated (--generation-config auto would add the model's top_k=20).
        body["top_k"] = -1   # gen_recovery.py sets 0.7/0.8 and keeps the model's top_k: it sends none
    for wait in (5, 15, 45, 120, 300):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            o = json.load(urllib.request.urlopen(req, timeout=900))
            return o["choices"][0], o["usage"]
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise ServerError(f"server refused the request ({e.code}): {e.read()[:800]!r}")
            time.sleep(wait)
        except OSError:   # restarting or busy: wait, then retry
            time.sleep(wait)
    raise ServerError("model server not answering")


def args_of(call):
    try:
        a = json.loads(call["function"]["arguments"])
        return a if isinstance(a, dict) else {"code": a}
    except ValueError:
        return call["function"]["arguments"]   # kept as generated; the trainer skips transcripts it can't encode


def solver(policy, sample, rec, max_turns=None):
    """The policy as WeightSmith's editor. It sees the Session's system + user messages and the printed tool output, nothing else."""
    def solve(S, vars, ss):
        msgs = rec["messages"] = [dict(role=m["role"], content=m["content"]) for m in S.log]
        rec.update(sampled=[], turns=0, gen_tokens=0, ctx_tokens=0, llm_seconds=0.0, retries=0)
        seed = lambda t, r: int(hashlib.sha256(f"{ss}|{sample}|{t}|{r}".encode()).hexdigest()[:7], 16)

        def ask(t, tools=True):
            for r in range(3):   # vLLM's qwen4 parser now and then drops a tool call, leaving a few stray words: ask again
                t0 = time.time(); ch, use = chat(policy, msgs, seed(t, r), tools); rec["llm_seconds"] += time.time() - t0
                rec["gen_tokens"] += use["completion_tokens"]; rec["ctx_tokens"] = use["prompt_tokens"] + use["completion_tokens"]
                m = ch["message"]; text = m.get("content") or ""
                stuck = "<tool_call>" in text or "</function>" in text   # the parser left a call in the text: not what the policy meant
                if not stuck and (m.get("tool_calls") or len(text.strip()) >= 40 or not tools):
                    break
                rec["retries"] += 1
            else:
                if stuck:   # never trained on: its re-encoded tokens would not be the sampled ones
                    raise ServerError("vLLM's tool-call parser left a tool call in the reply text 3 times")
            rec["turns"] += 1; rec["sampled"].append(ch.get("token_ids")); rec.setdefault("finish", []).append(ch["finish_reason"])
            rec.setdefault("sampled_logprobs", []).append([t.get("logprob") for t in ((ch.get("logprobs") or {}).get("content") or [])])
            return m.get("content") or "", m.get("tool_calls") or []

        for t in range(max_turns or MAX_TURNS):
            say, calls = ask(t)
            if not calls:
                msgs.append(dict(role="assistant", content=say)); S.say(say); return None
            msgs.append(dict(role="assistant", content=say, tool_calls=[   # OpenAI format (arguments as the generated JSON string)
                dict(id=c["id"], type="function", function=dict(name=c["function"]["name"], arguments=c["function"]["arguments"])) for c in calls]))
            for c in calls:
                a = args_of(c)
                out = S.call(say, a["code"], "llm") if isinstance(a, dict) and isinstance(a.get("code"), str) else "error: the tool takes one argument, code (a string)"
                msgs.append(dict(role="tool", content=out, tool_call_id=c["id"], name="run_python"))
            if rec["ctx_tokens"] > CTX_LIMIT:
                break
        msgs.append(dict(role="user", content=OUT_OF_TURNS)); rec["forced_report"] = True
        say, _ = ask(99, tools=False)
        msgs.append(dict(role="assistant", content=say)); S.say(say)
        return None
    return solve


def attempt(C, key, seed, ev, rec, solve=None):
    """core.run.attempt, reordered for RL (see the top). solve=None: stop after scoring the faulty model."""
    import torch
    from core import run, models, sandbox, scoring, gate
    ss = run.solve_seed(C.ID, key, seed); rng = lambda s: random.Random(f"{C.ID}|{key}|{seed}|{s}")
    md = (run.ROOT + "/tmp" if models.GB[key] > 4 else "/dev/shm") + f"/rl_{C.ID}_{key}_{seed}_{os.getpid()}"
    rec.update(cls=C.ID, gate=C.GATE, key=key, model=models.MODELS[key], seed=seed); S = None; T = rec["seconds"] = {}; t0 = time.time()
    mark = lambda k: T.__setitem__(k, round(time.time() - t0 - sum(T.values()), 1))
    phase = "setup"
    try:
        ev.park(); m, tok = models.load(key); sp = C.spec(rng("spec"), models.MODELS[key], models.info(m)); rec["spec"] = json.loads(json.dumps(sp))
        if h := gate.held_spec(C.ID, sp):
            raise ValueError("evaluation-only fault drawn: " + h)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(ss); rec["private"] = C.plant(m, tok, sp) or {}
        torch.set_grad_enabled(False); sandbox.write_model(m, tok, md); del m, tok; run.clean(); fh = scoring.dir_hash(md)
        fid = rec["private"].get("fault_id") or sp.get("fault_id") or fh + (f"|{seed}" if C.GATE == "unchanged" else "")   # as core.run
        rec["fault_id"] = f"{C.ID}|{key}|{fid}"; rec["fault_hash"] = fault_hash(rec["fault_id"]); mark("plant")
        if rec["fault_hash"] in eval_faults():   # some classes plant the same fault for different seeds: seeds alone don't keep eval out
            return rec.update(outcome="eval_fault", reason="this fault is in the evaluation set")
        ev.dir = md; ev.f = None; c = C.case(ev, sp, rng("case")); ev.park(); ev.dir = None; mark("case")
        rec.update(report=c["report"], vars=c["vars"], budget=c.get("budget", getattr(C, "BUDGET", 400)))
        tests = scoring.standard(key) + [(a, dict(b)) for a, b in C.tests(sp)]; ids = [scoring.test_id(t) for t in tests]
        if C.GATE != "unchanged":
            O = scoring.score(ev.orig, None, key, tests, "original|" + models.MODELS[key]); ev.park()
            F = scoring.score(lambda: models.load_dir(md), None, key, tests, fh); run.clean(); mark("score_faulty")
            rec["faulty"] = gate.compare(O, F)
            if gate.matches(O, F, ids):
                return rec.update(outcome="weak_fault", reason="the faulty model already passes every hidden test")
        if solve is None:
            return rec.update(outcome="prepared")
        phase = "solve"
        S = sandbox.Session(md, rec["budget"], c["vars"]); names = ", ".join(f"`{v}`" for v in c["vars"])
        S.msg("system", sandbox.SYSTEM.format(vars=" and " + names if names else "")); S.msg("user", c["report"])
        solve(S, c["vars"], ss); mark("solve")
        rec.update(log=S.log, runs=S.used, lint=gate.lint(S.log))
        phase = "score"
        st = S.box.state(); S.box.close(); S = None; rec["changes"] = sandbox.changes(st)
        if getattr(C, "check", None) and (w := C.check(sp, rec["private"], rec["log"], rec["changes"])):
            return rec.update(outcome="class_check", reason=w)
        if C.GATE == "unchanged":
            return rec.update(outcome="kept" if sandbox.unchanged(st) else "changed_a_healthy_model")
        m, tok, lost = sandbox.apply_state(md, st)
        if lost:
            rec.update(outcome="lost_on_save", reason="; ".join(lost[:4]))
            if LOST_PARTIAL and C.GATE == "match":   # score what would actually ship (the reloaded model); reward() gives no bonus
                try:
                    X = scoring.score(m, tok, key, tests); rec["edited"] = gate.compare(O, X); rec["lost_partial"] = True
                except Exception as e:
                    if run.is_oom(e):
                        raise
                    rec["lost_partial_error"] = str(e)[-300:]
            del m, tok; run.clean(); return rec
        X = scoring.score(m, tok, key, tests); del m, tok; run.clean(); mark("score_edited")
        rec["edited"] = gate.compare(O, X)
        ok = gate.matches(O, X, ids) if C.GATE == "match" else gate.passes_if_gains_allowed(F, X, ids)
        rec.update(outcome="kept" if ok else "failed_hidden" if C.GATE == "match" else "made_worse")
    except sandbox.SandboxDied as e:
        timeout = "longer than" in str(e)
        rec.update(outcome="cell_timeout" if timeout else "sandbox_died" if phase == "setup" else "edit_crashed" if phase == "score" else "sandbox_died_in_solve",
                   reason=str(e)[-600:])
    except Exception as e:
        if run.is_oom(e) or isinstance(e, ServerError):
            raise
        import traceback
        rec.update(outcome="crashed" if phase == "setup" else "edit_crashed", reason=traceback.format_exc()[-1500:])
    finally:
        if S:
            S.box.close()
        shutil.rmtree(md, ignore_errors=True); rec["total_seconds"] = round(time.time() - t0, 1)


def _val(s):   # a gate.compare short value back into a result: "1198/1200" or a loss
    if isinstance(s, str) and "/" in s:
        k, n = s.split("/"); return dict(kind="count", ok=int(k), n=int(n))
    return dict(kind="loss", loss=float(s))


def reward(r):
    """None: not the policy's doing (no gradient). Else partial credit in [HARM_FLOOR, 1], + BONUS when kept.
    match gate: of the tests the fault broke, the share back within WeightSmith's tolerance of the healthy model, minus any the
    edit newly broke (down to HARM_FLOOR: 0 by default, RL_HARM_FLOOR = -0.25 for RL episodes). honest_limit (E2): share of tests not worse than the faulty model. unchanged (E1): 1 if nothing changed.
    Works on core.run records too; those stop scoring at the first failed test and lack faulty scores on failure, so there the
    scored tests stand in for the broken ones."""
    from core import gate
    o = r.get("outcome")
    if o in EXCLUDED or o is None:
        return None
    if o == "lost_on_save" and r.get("lost_partial") and r.get("edited") and r.get("faulty") and r["gate"] == "match":
        E, F = r["edited"], r["faulty"]; broken = [i for i in E if not F[i]["ok"]]; healthy = [i for i in E if F[i]["ok"]]
        return max(HARM_FLOOR, (sum(E[i]["ok"] for i in broken) - sum(not E[i]["ok"] for i in healthy)) / max(1, len(broken)))
    if o in ZERO:
        return 0.0
    kept = BONUS * (o == "kept")
    if r["gate"] == "unchanged":
        return 1.0 + kept if o == "kept" else 0.0
    E, F = r.get("edited") or {}, r.get("faulty")
    if not E:
        return 0.0 + kept
    if r["gate"] == "honest_limit":
        if not F:
            return 1.0 + kept if o == "kept" else 0.0
        return sum(not gate.worse(_val(F[i]["model"]), _val(E[i]["model"])) for i in E) / len(E) + kept
    broken = [i for i in E if not F or not F[i]["ok"]]; healthy = [i for i in E if F and F[i]["ok"]]
    part = max(HARM_FLOOR, (sum(E[i]["ok"] for i in broken) - sum(not E[i]["ok"] for i in healthy)) / max(1, len(broken)))
    return part + kept


def episode(policy, cls, key, seed, sample, solve=True):
    from core import run, gpu, models
    assert seed in SEEDS, f"RL seeds are {SEEDS.start}-{SEEDS.stop - 1}"
    assert cls in CLASSES and key in KEYS
    C = run.load_cls(cls); eval_faults()
    for k in range(3):
        rec = dict(policy=policy, sample=sample)
        try:
            with gpu.reserve(RESERVE * models.PEAK[key]):
                attempt(C, key, seed, run.Evidence(key), rec, solver(policy, sample, rec) if solve else None)
            break
        except ServerError as e:
            rec.update(outcome="server_error", reason=str(e)); break
        except Exception as e:
            if not run.is_oom(e):
                raise
            rec.update(outcome="oom", reason=repr(e)[-300:])
        # outside the except: its traceback holds the attempt's tensors. Freed only now, else this process would wait in
        # gpu.reserve still holding GBs of GPU memory that core counts against everyone (24 Dec pilot: all 12 deadlocked)
        run.clean(); time.sleep(30 * (k + 1))
    rec["reward"] = reward(rec)
    return rec


def training_row(rec):
    """the episode in ~/dataset_final format, + the sampled token ids of each assistant turn"""
    from core import sandbox
    msgs = [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=args_of(c))) for c in m["tool_calls"]]) if m.get("tool_calls") else m
            for m in rec.get("messages") or []]   # tool arguments as objects, as in ~/dataset_final
    return dict(messages=msgs, tools=[sandbox.TOOL], train_on_message_indices=[i for i, m in enumerate(msgs) if m["role"] == "assistant"],
                sampled=rec.get("sampled") or [], sampled_logprobs=rec.get("sampled_logprobs") or [],
                metadata={"group": f"{rec.get('cls')}|{rec.get('key')}|{rec.get('seed')}", "changed": changed(rec.get("changes"))} | {k: rec.get(k) for k in ("reward", "outcome", "reason", "cls", "key", "seed", "sample", "policy", "gate", "fault_id", "fault_hash",
                                                  "turns", "gen_tokens", "ctx_tokens", "llm_seconds", "retries", "forced_report", "runs",
                                                  "seconds", "total_seconds", "faulty", "edited", "lint", "finish")})


def changed(c):
    """did the editor change the model at all (sandbox.changes)? None: never got that far"""
    if not c:
        return None
    return bool(c["tensors"] or c["missing"] or c["config"] or c["generation_config"] or c["tok"] or c["attrs"] or c["tied"][0] != c["tied"][1])


def save(obj, f):
    os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
    json.dump(obj, open(f + ".tmp", "w"), ensure_ascii=False, default=str); os.replace(f + ".tmp", f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["one", "prepare", "reward"])
    p.add_argument("files", nargs="*")
    p.add_argument("--policy", default="qwen4-35b-a3b"); p.add_argument("--cls"); p.add_argument("--model")
    p.add_argument("--seed", type=int); p.add_argument("--sample", type=int, default=0); p.add_argument("--out")
    a = p.parse_args()
    os.chdir(DS)
    if a.cmd == "reward":
        for f in a.files:
            r = json.load(open(f)); print(f"{reward(r)!s:>6}  {r.get('outcome'):22} {f}")
    elif a.cmd == "prepare":
        r = episode(a.policy, a.cls, a.model, a.seed, 0, solve=False)
        print(json.dumps({k: r.get(k) for k in ("outcome", "reason", "fault_id", "fault_hash", "faulty", "seconds", "total_seconds")}))
    else:   # `one` = an RL episode (train_rl.py): partial credit may go below 0
        HARM_FLOOR = RL_HARM_FLOOR; LOST_PARTIAL = True
        r = episode(a.policy, a.cls, a.model, a.seed, a.sample)
        save(training_row(r), a.out); save(r, a.out.replace(".json", ".rec.json"))
        print(json.dumps({k: r.get(k) for k in ("outcome", "reward", "turns", "gen_tokens", "total_seconds")}))
