"""The controller of experiment 2: looks at what is finished, starts what is next.  Standard library only.

    python -I tick.py SETTINGS.json MANIFEST_SHA256 [SECONDS]      one pass; with SECONDS, a pass every SECONDS until the job is ended

pilot -> gate -> generate -> rows -> base_eval -> free_gpu -> sft -> sft_eval -> rl_gate -> rl -> done
A pass runs under a lock and can be repeated or killed at any point: work is finished when its output file exists, the rest is in
ROOT/state.json. It never starts work twice: a job is written down before it is submitted. ROOT/status.json says where things
stand, ROOT/controller.log what was done.

The control file is DATA. Its actions are the ones in ACTIONS, their values are checked against fixed lists and ranges, everything
else is refused and logged. Nothing from it reaches a command line except numbers and names this program already knows. The code
runs from a frozen copy: before every pass each file is checked against the manifest, whose own hash was given at the start."""
import fcntl, hashlib, json, math, os, re, stat, subprocess, sys, time
CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
STAGES = ("pilot", "gate", "generate", "rows", "base_eval", "free_gpu", "sft", "sft_eval", "rl_gate", "rl", "done")
USES_ENDPOINT = ("pilot", "generate", "base_eval")
LOST = ("crashed", "sandbox_died", "missing")
TRIES, GRACE = 3, 300             # submissions of one job; seconds a job may be absent from the scheduler's list before it counts as over
ASKED = "asked for in the control file"
ARMS = ("thought", "frame", "mix", "both")       # mix: thought, with the framework in the private note; both: thought and frame take turns
RANGES = dict(workers=(int, 1, 60, 20), episode_cpu=(int, 2, 32, 8), episode_mem_percent=(int, 50, 300, 100), episode_hours=(int, 1, 48, 8),       # type, least, most, default
              gpu_cpu=(int, 8, 96, 48), gpu_mem=(int, 64, 900, 600), gpu_hours=(int, 1, 336, 168), rl_parallel=(int, 1, 8, 4), sft_lr=(float, 1e-6, 5e-5, 5e-5), rl_lr=(float, 1e-6, 5e-5, 5e-5))
SEEDS = dict(pilot=300000, generate=301000, extra=380000, gate=390000, rl=400000, eval=910000)     # all but the last below 900000 and apart


class Refused(Exception): pass


# ---- small things
def write(path, obj):
    with open(path + ".tmp", "w") as f: json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def read(path, default=None):
    try:
        with open(path) as f: return json.load(f)
    except FileNotFoundError: return default


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def frozen(want):
    """why the code may not run, or None: every file as in MANIFEST, none missing, none extra"""
    m = os.path.join(CODE, "MANIFEST")
    if sha(m) != want: return "the manifest is not the one installed"
    with open(m) as f: L = dict(reversed(l.rstrip("\n").split("  ", 1)) for l in f)
    have = {os.path.relpath(os.path.join(d, x), CODE) for d, _, fs in os.walk(CODE) for x in fs} - {"MANIFEST"}
    if have != set(L): return f"files added or missing: {sorted(have ^ set(L))[:5]}"
    bad = [p for p, h in L.items() if os.path.islink(os.path.join(CODE, p)) or sha(os.path.join(CODE, p)) != h]
    return f"files changed: {bad[:5]}" if bad else None


# ---- the control file
def one_of(*names):
    def f(st, v):
        if not isinstance(v, str) or v not in names: raise Refused(f"must be one of {names}")
        return v
    return f


def job_name(st, v):
    if not isinstance(v, str) or v not in st["jobs"]: raise Refused("not a job of this controller")
    return v


def saved_step(st, v):
    if type(v) is not int or v not in (0, 16, 32, 48) or v and not os.path.exists(f"{st['root']}/rl/step-{v:04d}/metrics.json"): raise Refused("not 0 (the SFT adapter) or a finished step 16, 32, 48")
    return v


def do_retry(C, a): C.job(a["job"]).update(tries=0, held=False, skipped=False)
def do_skip(C, a):
    if not C.job(a["job"])["name"].startswith(("exp2-pilot", "exp2-gen-", "exp2-base-")): raise Refused("only an episode job can be skipped")
    C.kill(a["job"]); C.job(a["job"]).update(held=True, skipped=True, over=True)
def do_stop(C, a): C.kill(a["job"]); C.job(a["job"]).update(held=True, over=True)      # over: stopped on purpose is not a failure
def do_next(C, a):
    if a["from"] != C.st["stage"] or a["from"] == "done": raise Refused(f"the stage is {C.st['stage']}")
    if a["from"] not in ("gate", "rl_gate", "generate"): raise Refused("only a gate can be passed by hand, or the generation ended early")
    if a["from"] == "gate" and not C.st["arm"]: raise Refused("choose an arm first")
    C.st.update(paused=None, enough=True) if a["from"] == "generate" else C.go(STAGES[STAGES.index(a["from"]) + 1])
def do_repeat(C, a):
    if C.st["stage"] != "gate": raise Refused("the pilot is not at its gate")
    C.st.update(pilot_round=C.st.get("pilot_round", 1) + 1, arm=None); C.go("pilot")      # after a code update: a new round in a new folder
def do_pause(C, a): C.st["paused"] = ASKED
def do_resume(C, a): C.st.update(paused=None, ended=[])
def do_arm(C, a):
    if C.st["stage"] not in ("pilot", "gate"): raise Refused("the generation has started")
    C.st["arm"] = a["arm"]
def do_back(C, a):
    if C.st["stage"] != "rl": raise Refused("RL is not running")
    C.st["back_to"] = a["step"]; C.kill("exp2-rl")
def do_set(C, a):
    k, v = a["name"], a["value"]
    if k == "gpu_type":
        if not isinstance(v, str) or v not in C.S["gpu_types"]: raise Refused(f"must be one of {C.S['gpu_types']}")
    else:
        if not isinstance(k, str) or k not in RANGES: raise Refused(f"no such setting; there are {sorted(RANGES)} and gpu_type")
        t, lo, hi, _ = RANGES[k]
        if type(v) not in ((int,) if t is int else (int, float)) or not lo <= v <= hi: raise Refused(f"must be {t.__name__} from {lo} to {hi}")
        if k.endswith("_lr") and v > C.st["set"][k]: raise Refused("a learning rate can only be lowered")
    C.st["set"][k] = v


ANY = lambda st, v: v              # do_set checks name and value together
ACTIONS = dict(retry=(do_retry, dict(job=job_name)), skip=(do_skip, dict(job=job_name)), stop=(do_stop, dict(job=job_name)), next_stage=(do_next, {"from": one_of(*STAGES)}), repeat_pilot=(do_repeat, {}), pause=(do_pause, {}), resume=(do_resume, {}),
               choose_arm=(do_arm, dict(arm=one_of(*ARMS))), back_to=(do_back, dict(step=saved_step)), set=(do_set, dict(name=ANY, value=ANY)))


def control(path):
    """the control file as data, or Refused"""
    try: fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError: return {}
    except OSError as e: raise Refused(f"cannot be opened: {e.strerror}")
    with os.fdopen(fd, "rb") as f:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_size > 65536: raise Refused("not a plain file of yours under 64 KB")
        try: d = json.loads(f.read(65537).decode())
        except (ValueError, RecursionError) as e: raise Refused(f"not JSON: {type(e).__name__}")
    if not isinstance(d, dict) or set(d) - {"note", "allow_stop_endpoint", "actions"}: raise Refused("only note, allow_stop_endpoint and actions are allowed")
    if type(d.get("allow_stop_endpoint", False)) is not bool or not isinstance(d.get("actions", []), list) or len(d.get("actions", [])) > 500: raise Refused("allow_stop_endpoint must be true or false, actions a list")
    return d


# ---- one pass
class Pass:
    def __init__(self, S):
        self.S, self.root = S, S["root"]; self.path = f"{self.root}/state.json"
        self.st = read(self.path) or dict(root=self.root, stage="pilot", paused=None, arm=None, enough=False, back_to=None, round=1, target=S["kept"], set={k: v[3] for k, v in RANGES.items()} | dict(gpu_type=S["gpu_types"][0]), jobs={}, seen={}, applied={}, ended=[], refused=None)
        self.allow = False; self.live = {}; self.listed = set(); self.note = ""; self.now = time.time()

    def save(self): write(self.path, self.st)
    def log(self, *a):
        line = time.strftime("%F %T ") + " ".join(map(str, a)); print(line, flush=True)
        with open(f"{self.root}/controller.log", "a") as f: f.write(line + "\n")

    def sched(self, *a):
        r = subprocess.run([sys.executable, "-I", f"{CODE}/{self.S['scheduler']}", *a], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        if r.returncode: raise RuntimeError(f"scheduler {a[0]}: {r.stderr.strip()[-300:]}")
        return r.stdout.strip()

    def job(self, name): return self.st["jobs"][name]
    def go(self, stage): self.log("stage", self.st["stage"], "->", stage); self.st.update(stage=stage, paused=None, ended=[])
    def pause(self, why):
        if self.st["paused"] == ASKED: return
        if self.st["paused"] != why: self.log("PAUSED:", why)
        self.st["paused"] = why

    def kill(self, name):
        for i in self.live.get(name, []): self.log("kill", name, i); self.sched("kill", i)

    def commands(self):
        """apply the control file: each action once, by its id"""
        try: d = control(self.S["control"]); self.st["refused"] = None
        except Refused as e:
            if self.st["refused"] != str(e): self.log("control file refused:", e)
            self.st["refused"] = str(e); return
        self.allow = d.get("allow_stop_endpoint", False)
        for a in d.get("actions", []):
            i = a.get("id") if isinstance(a, dict) else None
            if not isinstance(i, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", i): i, bad = "bad-" + hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()[:12], "needs an id of small letters, digits and dashes"
            else: bad = None
            if i in self.st["applied"]: continue
            self.st["applied"][i] = "started"; self.save()        # a pass killed inside an action does not repeat it
            try:
                if bad: raise Refused(bad)
                if not isinstance(a.get("do"), str) or a["do"] not in ACTIONS: raise Refused(f"no such action; there are {sorted(ACTIONS)}")
                f, fields = ACTIONS[a["do"]]
                if set(a) - {"id", "do", "why"} != set(fields): raise Refused(f"needs exactly the fields {sorted(fields)}")
                for k, check in fields.items(): check(self.st, a[k])
                f(self, a); r = "done"
            except Refused as e: r = f"refused: {e}"
            self.st["applied"][i] = r; self.log("action", i, repr(a.get("do"))[:40] if isinstance(a, dict) else "?", r); self.save()

    def refresh(self):
        L = json.loads(self.sched("list")); self.endpoint = L["endpoint"]; self.live = {k: v for k, v in L["jobs"].items() if k in self.st["jobs"]}
        for k in self.live: self.st["jobs"][k]["seen"] = self.now

    def running(self, name): j = self.st["jobs"].get(name); return bool(j) and (name in self.live or not j["held"] and self.now - j["seen"] < GRACE and not j.get("over"))

    def want(self, name, kind, args, done):
        """bring one job along: 'done', 'running', 'failed' or 'ready' (may be submitted now)"""
        j = self.st["jobs"].get(name)
        if done:
            if j and not j.get("over"): j.update(over=True, ok=True); self.st["ended"].append(1)
            return "done"
        if self.running(name): return "running"
        if j and j["held"]: return "failed"
        if j and not j.get("over"): j["over"] = True; self.st["ended"].append(0); self.log(name, "ended without its result, try", j["tries"], "of", TRIES)
        return "failed" if j and j["tries"] >= TRIES else "ready"

    def submit(self, name, kind, args, res):
        j = self.st["jobs"].setdefault(name, dict(name=name, tries=0, held=False, skipped=False)); j.update(tries=j["tries"] + 1, seen=self.now, over=False); self.save()     # written down first: a pass killed here finds the job in the list
        i = self.sched("submit", name, json.dumps(res), "/bin/bash", f"{CODE}/{self.S['job']}", self.root, kind, *map(str, args)); self.live[name] = [i]; self.log("submit", name, i, res)

    # episodes
    def results(self, folder):
        """{file: [outcome, stuck]} of finished episodes; each file is read once"""
        S = self.st["seen"].setdefault(folder, {}); d = f"{self.root}/{folder}"
        new = os.listdir(d) if folder not in self.listed and os.path.isdir(d) else (); self.listed.add(folder)
        for f in new:
            if f.endswith(".json") and f not in S:
                try: r = read(f"{d}/{f}")
                except ValueError: continue
                if r["outcome"] not in LOST: S[f] = [r["outcome"], bool(r.get("stuck"))]
        return S

    def episodes(self, tag, items, until=lambda: False):
        """run items {cls, key, seed, samples, mode, most, folder} with at most `workers` jobs at a time; True when nothing is left"""
        left = 0; ready = []; p = self.st["set"]
        for x in items:
            R = self.results(x["folder"]); name = f"exp2-{tag}-{x['mode']}-{x['cls']}-{x['key']}-{x['seed']}".lower()
            s = self.want(name, "episode", x, all(f"{x['cls']}_{x['key']}_{x['seed']}_{k}.json" in R for k in range(x["samples"])))
            left += s in ("running", "ready")
            if s == "ready" and not self.st["paused"]: ready.append((name, x))
            if len(ready) >= p["workers"]: break
        busy = sum(self.running(k) for k in self.st["jobs"] if k.startswith(f"exp2-{tag}-"))      # after the results were read: a finished job frees its slot in this pass
        E = self.st["ended"] = self.st["ended"][-20:]
        if len(E) >= 10 and sum(E) < len(E) / 2: self.pause(f"{len(E) - sum(E)} of the last {len(E)} episode jobs ended without a result: read their logs, then resume"); ready = []
        if self.st["stage"] in USES_ENDPOINT and not self.endpoint and left: self.pause("the model endpoint is not running"); ready = []
        if self.st["paused"] == "the model endpoint is not running" and self.endpoint: self.st["paused"] = None
        if until(): return not busy
        for name, x in ready[:max(0, p["workers"] - busy)]:
            mem = self.S["models"][x["key"]] * p["episode_mem_percent"] // 100
            self.submit(name, "episode", [x["cls"], x["key"], x["seed"], ",".join(map(str, range(x["samples"]))), x["mode"], x["most"], x["folder"]], dict(cpu=p["episode_cpu"], mem=mem, hours=p["episode_hours"]))
        return not left

    def rate(self, folder):
        """(share repaired, faults with a repair, valid episodes)"""
        R = {f: r for f, r in self.results(folder).items() if r[0] != "weak_fault"}; k = [f for f, r in R.items() if r[0] == "kept" and not r[1]]
        return len(k) / max(1, len(R)), {f.rsplit("_", 1)[0] for f in k}, len(R)

    # stages
    def folder(self, m): n = self.st.get("pilot_round", 1); return f"pilot-{m}" if n == 1 or m == "plain" else f"pilot{n}-{m}"      # plain does not change: run once
    def pilot(self):
        n = self.st.get("pilot_round", 1); K = list(self.S["models"]); items = [dict(cls="A8", key=K[i % len(K)], seed=SEEDS["pilot"] + i, samples=1, mode=m, most=1, folder=self.folder(m)) for i in range(self.S["pilot"] * (1 if n == 1 else 2)) for m in (("plain", "thought", "frame") if n == 1 else ("mix",))]      # later rounds: the best help only, on the same faults and as many new ones
        if self.episodes("pilot" if n == 1 else f"pilot{n}", items): self.go("gate")

    def gate(self):
        r = {m: self.rate(self.folder(m))[0] for m in (("plain", "thought", "frame") if self.st.get("pilot_round", 1) == 1 else ("plain", "mix"))}; best = max((m for m in r if m != "plain"), key=r.get); self.note = "repaired: " + ", ".join(f"{m} {v:.0%}" for m, v in r.items())
        if r[best] >= .3: self.st["arm"] = self.st["arm"] or best; self.log(self.note, "arm", self.st["arm"]); self.go("generate")
        else: self.pause(f"pilot {'needs a review' if r[best] >= .1 else 'failed'} ({self.note}); to go on: choose_arm, then next_stage from gate")

    def generate(self):
        K = list(self.S["models"]); arm = self.st["arm"]; n = self.S["max_faults"]; pick = lambda i: ("thought", "frame")[i // len(K) % 2] if arm == "both" else arm
        extra = [dict(cls=c, key=K[i % len(K)], seed=SEEDS["extra"] + j * 1000 + i, samples=1, mode="plain", most=1, folder="data") for j, c in enumerate(("E1", "A11")) for i in range(self.S["extra"])]
        items = extra + [dict(cls="A8", key=K[i % len(K)], seed=SEEDS["generate"] + i, samples=self.S["tries"], mode=pick(i), most=1 if i % 2 == 0 else 3, folder="data") for i in range(n)]
        self.results("data"); have = lambda: sum(f.startswith("A8_") for f in self.rate("data")[1]); enough = lambda: self.st["enough"] or have() >= self.st["target"]
        over = self.episodes("gen", items, enough); self.note = f"{have()} of {self.st['target']} faults repaired, {self.rate('data')[2]} episodes"
        if over and enough(): self.go("rows")
        elif over and not self.st["paused"]: self.pause(f"all {n} faults used and only {have()} repaired; next_stage from generate goes on with these")

    def single(self, name, kind, args, output, res):
        """a stage that is one job; True when its output exists"""
        s = self.want(name, kind, args, os.path.exists(f"{self.root}/{output}")); self.note = f"{name} {s}"
        if s == "ready" and not self.st["paused"]: self.submit(name, kind, args, res)
        if s == "failed": self.pause(f"{name} failed or was stopped: read its log, then retry it and resume")
        return s == "done"

    def rows(self):
        r = self.st["round"]
        if not self.single(f"exp2-rows-{r}", "rows", [r, self.S["kept"]], f"rows-{r}.jsonl", dict(cpu=4, mem=64, hours=24)): return
        with open(f"{self.root}/rows-{r}.log") as f: n = int(re.findall(r"\((\d+) A8 faults usable\)", f.read())[-1])
        have = sum(f.startswith("A8_") for f in self.rate("data")[1]); self.log(n, "usable rows of", have, "repaired faults")
        if n >= self.S["kept"] or self.st["enough"]: return self.go("base_eval") if n >= 100 else self.pause(f"only {n} usable rows")
        self.st.update(round=r + 1, target=have + math.ceil((self.S["kept"] - n) * have / max(n, 1) * 1.1)); self.go("generate")

    def eval_faults(self): return [["A8", k, SEEDS["eval"] + 1000 * m + i] for m, k in enumerate(self.S["models"]) for i in range(self.S["eval_per_model"])]
    def base_eval(self):
        if self.episodes("base", [dict(cls=c, key=k, seed=s, samples=2, mode="plain", most=3, folder="base") for c, k, s in self.eval_faults()]): self.log(f"base model repairs {self.rate('base')[0]:.1%} of the evaluation faults"); self.go("free_gpu")

    def free_gpu(self):
        if not self.endpoint: return self.go("sft")
        self.note = "the endpoint holds the GPU quota; set allow_stop_endpoint to true"
        if self.allow: self.log("stop the endpoint"); self.sched("stop-endpoint")

    def gpu(self, name, kind, run, output):
        """a GPU job driven by a RUN.json that this program writes; never beside the endpoint, the quota holds one of them"""
        if self.endpoint and not self.running(name): self.pause("the endpoint is running again; stop it, then resume"); return False
        r = f"{self.root}/{name}.json"
        fill = lambda v: v.replace("{code}", CODE).replace("{root}", self.root) if isinstance(v, str) else [fill(x) for x in v] if isinstance(v, list) else v      # not str.format: the episode commands keep their own {fields}
        run = {k: fill(v) for k, v in (self.S["run"] | run).items()}
        if read(r) != run: write(r, run)
        p = self.st["set"]; return self.single(name, kind, [r], output, dict(cpu=p["gpu_cpu"], mem=p["gpu_mem"], hours=p["gpu_hours"], gpu=p["gpu_type"]))

    def sft(self):
        if self.gpu("exp2-sft", "sft", dict(rows="{root}/rows-%d.jsonl" % self.st["round"], out="{root}/sft", lr=self.st["set"]["sft_lr"], save_at=[100, 200, 300]), "sft/ckpt-final/info.json"): self.go("sft_eval")

    def sft_eval(self):
        K = list(self.S["models"]); F = self.eval_faults(); gate = [["A8", K[i % len(K)], SEEDS["gate"] + i] for i in range(50)]; a = "{root}/sft/ckpt-"
        E = [dict(name="gate", adapter=a + "final", faults=gate, tries=2), dict(name="final", adapter=a + "final", faults=F, tries=2)] + [dict(name=f"ckpt-{n}", adapter=f"{a}{n:04d}", faults=F, tries=1) for n in (300, 200, 100) if os.path.exists(f"{self.root}/sft/ckpt-{n:04d}/info.json")]
        if self.gpu("exp2-sft-eval", "eval", dict(out="{root}/sft-eval", evals=E, parallel=self.st["set"]["rl_parallel"]), f"sft-eval/{E[-1]['name']}/summary.json"): self.go("rl_gate")

    def rl_gate(self):
        k = read(f"{self.root}/sft-eval/gate/summary.json")["kept"] or 0; self.note = f"the SFT model repairs {k:.0%} of fresh training faults"
        self.go("rl") if k >= .1 else self.pause(self.note + "; RL needs 10%: next_stage from rl_gate starts it anyway")

    def rl(self):
        out = f"{self.root}/rl"; b = self.st["back_to"]
        if b:                         # go back: move the later steps aside once the job is gone
            if "exp2-rl" in self.live: self.note = "waiting for exp2-rl to end"; return
            old = f"{out}/dropped-{int(self.now)}"; os.makedirs(old)
            for f in os.listdir(out):
                m = re.fullmatch(r"(?:step|eval)-(\d{4})", f)
                if f == "FATAL" or m and int(m[1]) > b: os.rename(f"{out}/{f}", f"{old}/{f}")
            self.st["back_to"] = None; self.st["paused"] = None; j = self.st["jobs"].get("exp2-rl"); self.log("RL goes on from step", b)
            if j: j.update(tries=0, held=False, over=True)
        if os.path.exists(f"{out}/FATAL"): return self.pause(f"RL stopped itself: {read(f'{out}/FATAL')}; use back_to 0, 16, 32 or 48")
        done = self.gpu("exp2-rl", "rl", dict(out="{root}/rl", start_adapter="{root}/sft/ckpt-final", lr=self.st["set"]["rl_lr"], keys=list(self.S["models"]), seed_from=SEEDS["rl"], steps=64, faults=4, tries=8,
                        parallel=self.st["set"]["rl_parallel"], eval_at=[16, 32, 48, 64], eval_tries={"16": 1, "32": 1, "48": 1, "64": 2}, eval_faults=self.eval_faults()), "rl/eval-0064/summary.json")
        n = sum(re.fullmatch(r"step-\d{4}", f) is not None and os.path.exists(f"{out}/{f}/metrics.json") for f in (os.listdir(out) if os.path.isdir(out) else ())); self.note += f", {n} of 64 steps"
        if done: self.go("done")

    def done(self): self.note = "finished"

    def run(self):
        self.refresh(); self.commands(); getattr(self, self.st["stage"])(); self.save()
        J = self.st["jobs"]; evals = {n: (read(p) or {}).get("kept") for n, p in [("sft", f"{self.root}/sft-eval/final/summary.json")] + [(f"rl-{k}", f"{self.root}/rl/eval-{k:04d}/summary.json") for k in (16, 32, 48, 64)]}
        write(f"{self.root}/status.json", dict(time=time.strftime("%F %T"), stage=self.st["stage"], paused=self.st["paused"], note=self.note, running=sorted(self.live)[:80], failed=[k for k, j in J.items() if not j.get("ok") and not j["skipped"] and (j["held"] or j.get("over") and j["tries"] >= TRIES)][:50],
              repaired={f: round(self.rate(f)[0], 3) for f in self.st["seen"]} | {k: v for k, v in evals.items() if v is not None}, settings=self.st["set"], actions=dict(list(self.st["applied"].items())[-10:]), control_file=self.st["refused"] or "ok", endpoint=self.endpoint))


def main(settings, want, every=None):
    os.umask(0o027); S = read(settings); os.makedirs(S["root"], exist_ok=True)
    with open(f"{S['root']}/lock", "a") as lock:
        while True:
            try: fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: print("another pass is running"); return 0
            P = None
            try:
                if why := frozen(want): print("REFUSED:", why, flush=True); write(f"{S['root']}/status.json", dict(time=time.strftime("%F %T"), refused=why)); return 4
                P = Pass(S); P.run()
            except Exception as e:      # the scheduler did not answer, a file system hiccup: nothing was decided on it, the next pass looks again
                print("pass failed:", repr(e)[:500], flush=True); write(f"{S['root']}/status.json", dict(time=time.strftime("%F %T"), stage=P and P.st["stage"], error=repr(e)[:500]))
                if P and os.path.isdir(S["root"]): P.save()
                if not every: return 1
            if not every: return 0
            time.sleep(every)


if __name__ == "__main__": sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None))
