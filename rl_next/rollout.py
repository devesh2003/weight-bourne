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
  - gate.held_spec stays on: an evaluation-only fault crashes the episode instead of being trained on.

rl_next (25 Dec speed changes, see docs/kb/rlvr.md "rl_next"; each has an env switch back to the old behaviour):
  - per-phase GPU reservation (RL_PHASED=1): FULL = RESERVE x PEAK while planting/scoring, SOLVE_GB[key] while the policy works.
    Shrinking never waits; growing back for scoring releases first, then waits at the episode's ORIGINAL queue time (no
    hold-and-wait, so no deadlock). After an OOM the retries reserve FULL for the whole episode, as before; 3 tries, then "oom".
  - per-phase peak GPU memory in rec["peak_gb"] (nvidia-smi, this process + its sandbox) and rec["peak_torch_gb"]
  - plant once per group (RL_PLANT_REUSE=1): `prepare --keep-plant` keeps the planted folder + its case in a plant cache;
    `one` copies it (its own writable copy), checks scoring.dir_hash against the cached hash, else plants afresh
  - `prepare` launched by train_rl.py during the update (RL_PREP_AHEAD_FLAG) admits itself with the trainer's peak held back."""
import argparse, glob, hashlib, json, os, pickle, random, shutil, subprocess, sys, threading, time, urllib.error, urllib.request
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

# ---- rl_next: per-phase reservation, peak logging, plant reuse, prepare-ahead guard
PHASED = os.environ.get("RL_PHASED", "1") == "1"   # 0 = one FULL reservation for the whole episode (the old behaviour)
# GB the policy's solve phase reserves (this process + its sandbox). Default: from the 24 Dec pilot (steps 2-16): a fit of the
# 10-s sampler's GPU use against each episode's phase timeline (2,300 samples). Solve-phase use per episode, mean / p95 of
# samples where every holder was solving the same model: qwen25-05b 2.9 / 3.2, qwen3-06b 3.2 / 4.5, smol-360m 2.4 / 2.7,
# qwen25-15b 6.9 / 9.8, smol-17b 7.8 / 12.2 GB. Default = p95 rounded up with margin, never above FULL (smol-17b: no saving).
# Tune from rec["peak_gb"]["solve"] (`rollout.py peaks`). Override: RL_SOLVE_GB="qwen25-15b=9.5,smol-360m=3"
SOLVE_GB = {"qwen25-05b": 4.0, "qwen3-06b": 5.0, "smol-360m": 3.5, "qwen25-15b": 10.5, "smol-17b": 12.35}
SOLVE_GB.update({k: float(v) for k, v in (x.split("=") for x in os.environ.get("RL_SOLVE_GB", "").split(",") if "=" in x)})
REUSE = os.environ.get("RL_PLANT_REUSE", "1") == "1"   # `one` uses the plant cache when there is one (else plants, as before)
PEAK_POLL = float(os.environ.get("RL_PEAK_POLL", 3))   # s between nvidia-smi reads for rec["peak_gb"]; 0 = off
PREP_AHEAD_FLAG = os.environ.get("RL_PREP_AHEAD_FLAG", "")   # set by train_rl.py on prepares started during the update:
# while this file exists vLLM is asleep and the trainer is (about to be) running; such a prepare is admitted only if the
# card keeps TRAINER_PEAK_GB for the trainer (its current use + what it may still grow to) besides every reservation
TRAINER_PEAK_GB = float(os.environ.get("RL_TRAINER_PEAK_GB", 62))   # measured: 60.2 GB nvidia-smi peak at 64k tokens
# (infrastructure.md, vLLM asleep included); pilot updates peaked at 51.5-52.8. Must stay > vLLM's wake-up growth (~43 GB)
MARGIN_GB = 2.0          # as core.gpu.room


def _smi(*q):
    return subprocess.check_output(["nvidia-smi", *q, "--format=csv,noheader,nounits"], text=True, timeout=30).strip().split("\n")


def _apps():
    """[(pid, GB)] of every compute process on the GPU"""
    out = []
    for l in _smi("--query-compute-apps=pid,used_memory"):
        try:
            p, m = l.split(","); out.append((int(p), int(m) / 1024))
        except ValueError:
            pass
    return out


def _cmd(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def room_ahead(gpu):
    """GB free for a prepare during the update (vLLM asleep): total - actual use - what each holder may still grow to
    (reserved - used) - what the trainer may still grow to (TRAINER_PEAK_GB - its use) - the margin. Unlike core.gpu.room
    it counts vLLM at its actual (asleep) use: it only wakes after the trainer has exited, and the trainer's TRAINER_PEAK_GB
    then covers its growth."""
    total, used = [int(x) / 1024 for x in _smi("--query-gpu=memory.total,memory.used")[0].split(",")]
    h = gpu._holders(); u = dict.fromkeys(h, 0.0); trainer = 0.0
    for p, m in _apps():
        o = next((x for x in gpu._parents(p) if x in h), None)
        if o:
            u[o] += m
        elif "train_rl.py update" in _cmd(p):
            trainer += m
    return total - used - sum(max(0.0, h[p] - u[p]) for p in h) - max(0.0, TRAINER_PEAK_GB - trainer) - MARGIN_GB


class Hold:
    """This process's GPU reservation, kept in core.gpu's files (same directory and format: R/<pid> = GB, R/wait_<pid> = the
    request time), so core.gpu's accounting of every other ds job stays right. core.gpu.reserve itself is not changed.
    get(gb): hold at least gb. Growing first releases what is held, then waits, FIFO by t0 = when the episode first asked:
    an episode that already started keeps its place ahead of newer ones, and nothing ever waits while holding.
    shrink(gb): lower the reservation in place (never waits). phased=False: get() reserves FULL once and shrink() does
    nothing (the old whole-episode reservation)."""

    def __init__(s, full, phased=True, limit=4 * 3600):
        s.full, s.phased, s.limit, s.t0, s.gb, s.log = full, phased, limit, time.time(), 0.0, []

    def _write(s, gpu, gb):
        f = f"{gpu.R}/{os.getpid()}"; open(f + ".new", "w").write(str(gb)); os.replace(f + ".new", f)   # not a digit name: invisible to core

    def get(s, gb, phase=""):
        from core import gpu
        gb = gb if s.phased else s.full
        if s.gb >= gb - 1e-9:
            return
        if s.gb:
            s.drop()
        os.makedirs(gpu.R, exist_ok=True); w = f"{gpu.R}/wait_{os.getpid()}"; t = time.time(); open(w, "w").write(repr(s.t0))
        try:
            while True:
                with open(gpu.R + "/lock", "a") as l:
                    import fcntl
                    fcntl.flock(l, fcntl.LOCK_EX)
                    ahead = PREP_AHEAD_FLAG and os.path.exists(PREP_AHEAD_FLAG)
                    if not gpu._older(s.t0) and not gpu.weightbench() and (room_ahead(gpu) if ahead else gpu.room()) >= gb:
                        s._write(gpu, gb); break
                if time.time() - t > s.limit:
                    raise TimeoutError(f"no {gb} GB free on the GPU for {s.limit} s")
                time.sleep(4 + 4 * random.random())
        finally:
            try:
                os.remove(w)
            except OSError:
                pass
        s.gb = gb; s.log.append(dict(phase=phase, gb=round(gb, 2), waited=round(time.time() - t, 1), ahead=bool(ahead)))

    def shrink(s, gb, phase=""):
        from core import gpu
        if s.phased and 0 < gb < s.gb:
            import fcntl
            with open(gpu.R + "/lock", "a") as l:
                fcntl.flock(l, fcntl.LOCK_EX); s._write(gpu, gb)
            s.gb = gb; s.log.append(dict(phase=phase, gb=round(gb, 2), waited=0.0, shrunk=True))

    def drop(s):
        from core import gpu
        if s.gb:
            try:
                os.remove(f"{gpu.R}/{os.getpid()}")
            except OSError:
                pass
            s.gb = 0.0


class Peaks:
    """per-phase peak GPU memory: nvidia-smi use of this process and its children (the bwrap sandbox) every PEAK_POLL s and
    at each phase change (rec["peak_gb"]); torch.cuda.max_memory_reserved() of this process per phase (rec["peak_torch_gb"])"""

    def __init__(s):
        s.phase, s.gb, s.torch, s.n = "setup", {}, {}, 0
        s.stop = threading.Event(); s.lock = threading.Lock()
        s.th = threading.Thread(target=s._run, daemon=True) if PEAK_POLL > 0 else None
        if s.th:
            s.th.start()

    def _run(s):
        while not s.stop.wait(PEAK_POLL):
            s.sample()

    def sample(s):
        try:
            from core import gpu
            me = os.getpid(); m = sum(g for p, g in _apps() if me in gpu._parents(p))
        except Exception:
            return
        with s.lock:
            s.n += 1; s.gb[s.phase] = round(max(s.gb.get(s.phase, 0.0), m), 2)

    def _torch(s):
        try:
            import torch
            if torch.cuda.is_initialized():
                s.torch[s.phase] = round(max(s.torch.get(s.phase, 0.0), torch.cuda.max_memory_reserved() / 2 ** 30), 2)
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def set(s, phase):
        if PEAK_POLL > 0:
            s.sample()
        s._torch()
        with s.lock:
            s.phase = phase

    def close(s):
        s.set("end"); s.stop.set()
        if s.th:
            s.th.join(10)
        return {k: v for k, v in s.gb.items() if k != "end"}, {k: v for k, v in s.torch.items() if k != "end"}


def plant_cache(cls, key, seed):
    """the plant cache of one fault: <dir>/model (the planted folder, as written) + <dir>/meta.pkl (spec, private, case,
    dir hash, fault id). On the same filesystem as the episode folders (os.rename), RAM for the small models as they are"""
    from core import run, models
    return (run.ROOT + "/tmp" if models.GB[key] > 4 else "/dev/shm") + f"/rl_plant_{cls}_{key}_{seed}"


def keep_plant(md, cache, meta):
    """move the prepared folder into the plant cache (atomic: built under a temporary name, then renamed). The cached files
    are made read-only: a stray in-place write fails instead of changing the shared copy"""
    tmp = f"{cache}.tmp{os.getpid()}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    try:
        os.rename(md, f"{tmp}/model")
        for f in os.listdir(f"{tmp}/model"):
            os.chmod(f"{tmp}/model/{f}", 0o444)
        with open(f"{tmp}/meta.pkl", "wb") as f:
            pickle.dump(meta, f)
        json.dump({k: v for k, v in meta.items() if k not in ("sp", "private")}, open(f"{tmp}/meta.json", "w"), default=str)
        if os.path.isdir(cache):   # another prepare of the same fault got there first (same content: dir hash in meta)
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            os.rename(tmp, cache)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True); raise


def load_plant(cache, cls, key, seed):
    """the cached meta, or None (no cache, or one from another fault / scoring version)"""
    try:
        from core import scoring
        meta = pickle.load(open(f"{cache}/meta.pkl", "rb"))
        if (meta.get("v"), meta.get("cls"), meta.get("key"), meta.get("seed"), meta.get("scoring")) == (1, cls, key, seed, scoring.VERSION) \
                and os.path.isdir(f"{cache}/model"):
            return meta
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
        pass
    return None


def copy_plant(cache, md):
    """the episode's own writable copy of the cached folder (plain files: no hard links, so nothing is shared)"""
    shutil.rmtree(md, ignore_errors=True); shutil.copytree(f"{cache}/model", md, copy_function=shutil.copyfile)


def scores_cached(h, key, tests):
    """would scoring.score(..., h) read every test from its disk cache (so no model is loaded, no GPU needed)?"""
    from core import scoring
    return all(os.path.exists(os.path.join(scoring.CACHE, scoring._sha(scoring.VERSION, h, key, scoring.test_id(t)) + ".json.gz")) for t in tests)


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


def attempt(C, key, seed, ev, rec, solve=None, H=None, keep=False, reuse=False):
    """core.run.attempt, reordered for RL (see the top). solve=None: stop after scoring the faulty model.
    H: a Hold (rl_next): the attempt reserves per phase itself. None: the caller holds one reservation for the whole attempt
    (gen_recovery, handwrite: unchanged behaviour). keep: `prepare --keep-plant` keeps the planted folder in the plant cache.
    reuse: copy the plant cache instead of planting, if there is one and its copy hashes to the cached dir hash."""
    import torch
    from core import run, models, sandbox, scoring, gate
    ss = run.solve_seed(C.ID, key, seed); rng = lambda s: random.Random(f"{C.ID}|{key}|{seed}|{s}")
    md = (run.ROOT + "/tmp" if models.GB[key] > 4 else "/dev/shm") + f"/rl_{C.ID}_{key}_{seed}_{os.getpid()}"
    rec.update(cls=C.ID, gate=C.GATE, key=key, model=models.MODELS[key], seed=seed); S = None; T = rec["seconds"] = {}; t0 = time.time()
    mark = lambda k: T.__setitem__(k, round(time.time() - t0 - sum(T.values()), 1))
    phase = "setup"; P = Peaks(); full = H.full if H else 0.0; kept = False
    get = (lambda gb, ph: H.get(gb, ph)) if H else (lambda gb, ph: None)
    try:
        cache = plant_cache(C.ID, key, seed); meta = load_plant(cache, C.ID, key, seed) if reuse and REUSE else None
        if meta:   # plant once per group: this episode's own copy of the prepared folder, outside any GPU reservation
            P.set("copy"); copy_plant(cache, md); fh = scoring.dir_hash(md)
            if fh != meta["fh"]:
                rec["plant_reuse"] = f"dir hash {fh} != cached {meta['fh']}: planted afresh"; shutil.rmtree(md, ignore_errors=True); meta = None
        if meta:
            sp = meta["sp"]; rec["spec"] = json.loads(json.dumps(sp)); rec["private"] = meta["private"]; rec["plant_reused"] = True
            if h := gate.held_spec(C.ID, sp):
                raise ValueError("evaluation-only fault drawn: " + h)
        else:
            get(full, "plant"); P.set("plant")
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
        if meta:
            c = dict(report=meta["report"], vars=meta["vars"], budget=meta["budget"])
        else:
            ev.dir = md; ev.f = None; c = C.case(ev, sp, rng("case")); ev.park(); ev.dir = None
        mark("case")
        rec.update(report=c["report"], vars=c["vars"], budget=c.get("budget", getattr(C, "BUDGET", 400)))
        tests = scoring.standard(key) + [(a, dict(b)) for a, b in C.tests(sp)]; ids = [scoring.test_id(t) for t in tests]
        if C.GATE != "unchanged":
            if not (meta and scores_cached("original|" + models.MODELS[key], key, tests) and scores_cached(fh, key, tests)):
                get(full, "score_faulty")   # something to compute: a model goes on the GPU
            P.set("score_faulty")
            O = scoring.score(ev.orig, None, key, tests, "original|" + models.MODELS[key]); ev.park()
            F = scoring.score(lambda: models.load_dir(md), None, key, tests, fh); run.clean(); mark("score_faulty")
            rec["faulty"] = gate.compare(O, F)
            if gate.matches(O, F, ids):
                return rec.update(outcome="weak_fault", reason="the faulty model already passes every hidden test")
        if solve is None:
            rec.update(outcome="prepared")
            if keep:
                keep_plant(md, cache, dict(v=1, cls=C.ID, key=key, seed=seed, scoring=scoring.VERSION, fh=fh, sp=sp, private=rec["private"],
                                           report=c["report"], vars=c["vars"], budget=rec["budget"], fault_id=rec["fault_id"],
                                           fault_hash=rec["fault_hash"], faulty=rec.get("faulty"), time=time.time()))
                kept = rec["plant_kept"] = True
            return rec
        phase = "solve"
        if H:
            if H.gb:
                H.shrink(SOLVE_GB.get(key, full), "solve")
            else:
                H.get(SOLVE_GB.get(key, full), "solve")
        P.set("solve")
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
        run.clean(); get(full, "score"); P.set("score")   # the sandbox is closed: back to FULL for the reloaded model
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
            rec["failed_phase"] = P.phase
            raise
        import traceback
        rec.update(outcome="crashed" if phase == "setup" else "edit_crashed", reason=traceback.format_exc()[-1500:])
    finally:
        if S:
            S.box.close()
        if not kept:
            shutil.rmtree(md, ignore_errors=True)
        rec["peak_gb"], rec["peak_torch_gb"] = P.close()
        if H:
            rec["reserve_gb"] = H.log
        rec["total_seconds"] = round(time.time() - t0, 1)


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


def episode(policy, cls, key, seed, sample, solve=True, keep=False):
    """one attempt with up to 3 tries on OOM. Try 1 reserves per phase (PHASED); after an OOM the retries reserve FULL for the
    whole episode (the old behaviour), so a too-small solve reservation costs one retry, never the episode. 3 OOMs: "oom"
    (excluded, no gradient). keep: `prepare --keep-plant`. `one` reuses the plant cache (REUSE)."""
    from core import run, models
    assert seed in SEEDS, f"RL seeds are {SEEDS.start}-{SEEDS.stop - 1}"
    assert cls in CLASSES and key in KEYS
    C = run.load_cls(cls); eval_faults(); ooms = []
    for k in range(3):
        rec = dict(policy=policy, sample=sample); H = Hold(RESERVE * models.PEAK[key], phased=PHASED and k == 0)
        rec["phased"] = H.phased
        try:
            attempt(C, key, seed, run.Evidence(key), rec, solver(policy, sample, rec) if solve else None, H=H, keep=keep, reuse=bool(solve))
            break
        except ServerError as e:
            rec.update(outcome="server_error", reason=str(e)); break
        except Exception as e:
            if not run.is_oom(e):
                raise
            rec.update(outcome="oom", reason=repr(e)[-300:]); ooms.append(dict(phase=rec.get("failed_phase"), phased=H.phased, reason=repr(e)[-200:]))
        finally:
            H.drop()   # before the wait below, as the old `with gpu.reserve` did
        # outside the except: its traceback holds the attempt's tensors. Freed only now, else this process would wait in
        # gpu.reserve still holding GBs of GPU memory that core counts against everyone (24 Dec pilot: all 12 deadlocked)
        run.clean(); time.sleep(30 * (k + 1))
    if ooms:
        rec["ooms"] = ooms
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
                                                  "seconds", "total_seconds", "faulty", "edited", "lint", "finish",
                                                  "peak_gb", "reserve_gb", "plant_reused", "ooms", "host")})


def peak_table(recs):
    """{model: {phase: {n, max, p95, mean}}} from rec["peak_gb"], + the solve reservation each model has now (to tune SOLVE_GB)"""
    from core import models
    by = {}
    for r in recs:
        for ph, v in (r.get("peak_gb") or {}).items():
            by.setdefault(r.get("key"), {}).setdefault(ph, []).append(v)
    q = lambda x, f: sorted(x)[min(len(x) - 1, int(f * len(x)))]
    return {k: {ph: dict(n=len(x), max=max(x), p95=q(x, .95), mean=round(sum(x) / len(x), 2)) for ph, x in sorted(v.items())}
            | dict(solve_gb_now=SOLVE_GB.get(k), full_gb=round(RESERVE * models.PEAK.get(k, 0), 2))
            for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))}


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
    p.add_argument("cmd", choices=["one", "prepare", "reward", "peaks"])
    p.add_argument("files", nargs="*")
    p.add_argument("--policy", default="qwen4-35b-a3b"); p.add_argument("--cls"); p.add_argument("--model")
    p.add_argument("--seed", type=int); p.add_argument("--sample", type=int, default=0); p.add_argument("--out")
    p.add_argument("--keep-plant", action="store_true", help="prepare: keep the planted folder in the plant cache for the group's `one`s")
    a = p.parse_args()
    os.chdir(DS)
    if a.cmd == "reward":
        for f in a.files:
            r = json.load(open(f)); print(f"{reward(r)!s:>6}  {r.get('outcome'):22} {f}")
    elif a.cmd == "prepare":
        r = episode(a.policy, a.cls, a.model, a.seed, 0, solve=False, keep=a.keep_plant)
        print(json.dumps({k: r.get(k) for k in ("outcome", "reason", "fault_id", "fault_hash", "faulty", "seconds", "total_seconds", "plant_kept", "peak_gb")}))
    elif a.cmd == "peaks":   # per model and phase: peak GB (nvidia-smi) over episode records, and the solve reservation in use
        print(json.dumps(peak_table([json.load(open(f)) for f in a.files]), indent=1))
    else:   # `one` = an RL episode (train_rl.py): partial credit may go below 0
        HARM_FLOOR = RL_HARM_FLOOR; LOST_PARTIAL = True
        r = episode(a.policy, a.cls, a.model, a.seed, a.sample); r["host"] = __import__("socket").gethostname()   # rl_next: which machine
        save(training_row(r), a.out); save(r, a.out.replace(".json", ".rec.json"))
        print(json.dumps({k: r.get(k) for k in ("outcome", "reward", "turns", "gen_tokens", "total_seconds")}))
