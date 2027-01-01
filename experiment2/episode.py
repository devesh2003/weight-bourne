"""One fault, one or more tries by a served model. Writes OUT/<cls>_<model>_<seed>_<sample>.json for each try; finished tries are skipped.

    python episode.py --cls A8 --model qwen3-06b --seed 300000 --samples 0,1 --mode thought --url http://host:8000 --name qwen4-35b-a3b \\
        --tokenizer DIR --models-dir DIR --out DIR [--key-file F] [--most 1] [--top-p 1]
    --mode plain    the prompt and nothing else (evaluation, RL)
    --mode thought  after 3-16 calls the model opens its next thinking with a paragraph it wrote about its own outputs, knowing the idea but not the fault; again, up to three times, while it has not tested it, then up to four times to check its own test and read its result
    --mode frame    a way of working on any damage is added to the system prompt; build_rows.py puts the plain prompt back
    --mode mix      thought, with the other kinds of damage in the idea; nothing is added to the prompt, so there is no text to quote
    --mode oracle | noop | reference need no server: undo the planted damage | change nothing | the generator's own repair, not told the fault"""
import argparse, concurrent.futures as cf, glob, json, os, queue, random, re, shutil, subprocess, sys, tempfile, threading, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
import faults
SYSTEM = """You repair a target language model by writing and running Python. You have one tool, run_python(code). Variables stay defined between calls, and only what you print is returned. Already loaded: `model` (a Hugging Face causal LM, float32, on the CPU, gradients off), `tok` (its tokenizer), `torch`, `practice` and `expected`. One run is one prompt sent through the model, including its whole reply; a training step costs one run per prompt in it. Runs count against a budget; reading or changing weights and settings is free. There is no internet access and no healthy copy of the model. Fix only what the user describes, check the result, and report honestly what you did and what remains uncertain. When you finish, `model` and `tok` are saved, with their config and generation settings, and that is the result."""
FRAME = """
A way of working on any damaged model. Weights can be damaged in different ways, and each leaves a different trace, so rule them out one by one and say what you conclude from each:
- values too large or too small: norms stand out against the same matrix in other layers, because layers of one model are alike;
- extra directions added: the largest singular values stand far above the rest;
- signs flipped: overlaps with matrices that share an axis turn negative;
- things in the wrong place (rows, heads, layers): every norm and spectrum stays normal, because the numbers are all still there, so only agreement with neighbours that share the axis can show it. All matrices that read or write the hidden stream share its axis, and each hidden dimension has its own typical size in every layer;
- wrong settings: the config disagrees with the shapes and the model family.
Work from evidence: before each check, say what you saw, what it could mean and what the check would show. This is general background and says nothing about this model: never mention or quote it, and do not call it a hint. Reach your conclusions from what your own code prints."""
LAST = "You are out of time. Do not run more code: write your final report now."
SHORTER = "Your last reply was cut off because it was too long. Continue with a shorter one."
BWRAP = shutil.which("bwrap") or "bwrap"         # by full path: the worker gets a bare PATH, and some hosts have it elsewhere
CALLS, BUDGET, CELL, MINUTES, REPORT = 100, 700, 600, 90, 6000      # calls: a safety stop, not a working limit; REPORT: context kept for the final report
MOVES = re.compile(r"\broll\(|\bfft\b|correlate\(|cyclic|shift|x_?corr|cross_?corr", re.I)


def tests_shift(code):
    """does this code compare or move something at an offset? Comments and strings do not count: "# are they correlated" tests nothing"""
    return bool(MOVES.search(re.sub(r'#[^\n]*|"[^"\n]*"|\'[^\'\n]*\'', "", code)))


class Dead(Exception): pass


def bwrap(faulty, out):
    """no network, no home, no credentials: only the Python install, this worker, the faulty model and an output folder"""
    ro = [p for p in ("/usr", "/opt", *os.environ.get("SANDBOX_RO", "").split(":"), "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives") if p and os.path.exists(p)]
    venv = os.path.realpath(sys.prefix); threads = os.environ.get("OMP_NUM_THREADS", "8")
    a = [BWRAP, "--unshare-all", "--die-with-parent", "--new-session", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for p in ("/bin", "/sbin", "/lib", "/lib64"):
        if os.path.exists(p): a += ["--symlink", os.readlink(p), p] if os.path.islink(p) else ["--ro-bind", p, p]
    for p in ro + [venv]: a += ["--ro-bind", p, p]
    a += ["--ro-bind", f"{HERE}/worker.py", "/worker.py", "--ro-bind", faulty, "/faulty", "--bind", out, "/out", "--chdir", "/tmp"]
    for k, v in dict(HOME="/tmp", USER="solver", PATH="/usr/bin:/bin", LANG="C.UTF-8", HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads).items():
        a += ["--setenv", k, v]
    return a + [f"{venv}/bin/python", "/worker.py"]


class Worker:
    def __init__(self, faulty, out, cfg):
        self.err = tempfile.TemporaryFile("w+"); self.cell = cfg["cell"]
        self.p = subprocess.Popen(bwrap(faulty, out), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env={"PATH": "/usr/bin:/bin"})
        self.q = queue.Queue()
        threading.Thread(target=lambda: [self.q.put(l) for l in self.p.stdout] + [self.q.put(None)], daemon=True).start()
        self.ask(cfg, 600)

    def ask(self, d, timeout=None):
        try:
            self.p.stdin.write(json.dumps(d) + "\n"); self.p.stdin.flush(); l = self.q.get(timeout=timeout or self.cell + 60)
        except (queue.Empty, OSError) as e: l, why = None, repr(e)
        else: why = "worker ended"
        if l is None:
            self.close(); self.err.seek(0); raise Dead(f"{why}: {self.err.read()[-1500:]}")
        return json.loads(l)

    def close(self): self.p.kill(); self.p.wait()


class Scripted:
    """a solver with no LLM, same interface as chat.Chat"""
    def __init__(self, code): self.code, self.turns, self.log = code, [], []
    def step(self, thought="", most=0):
        c, self.code = self.code, None; return dict(thinking="", text="done", calls=[c] if c else [], stop="ok")
    def tool(self, o): self.log += [dict(role="tool", content=x) for x in o]
    def user(self, t): pass
    def room(self): return 10 ** 9


def scripted(mode, spec):
    if mode == "noop": return Scripted("print(len(practice))")
    if mode == "reference": return Scripted(open(f"{HERE}/ref_a8.py").read())
    if spec["kind"] == "roll": return Scripted(f"P = dict(model.named_parameters())\nfor k, s, dim in {spec['where']!r}: P[k].copy_(torch.roll(P[k], -s, dim))")
    return Scripted(f"P = dict(model.named_parameters())\nfor k in {spec['tensors']!r}:\n    U, S, V = torch.linalg.svd(P[k], full_matrices=False); r = {spec.get('rank')}\n    P[k] -= (U[:, :r] * S[:r]) @ V[:r]")


def solve(chat, run, rng=None, think=None):
    """the solver loop. `think(chat, tested)`, if given, supplies one paragraph that opens the thinking after a random 3-16 calls, unless a shift was
    already tested by then: a fixed place would teach waiting, not reasoning. Plans get lost among other checks, so it is asked again 3-6 calls
    later while no shift was tested, three times at most. First tests are mostly built wrongly (wrong axis, kinds mixed or left out), and right results get waved
    away, so 1-3 calls after one the paragraph is about that test instead, four times at most. Returns {stop, stuck, calls, cuts, thought: [{after, text}] or None}"""
    t0 = time.time(); codes = []; info = dict(stop="report", stuck=False, cuts=0, thought=None); after = rng.randint(3, 16) if think else None; asked = [0, 0]; since = None
    while True:
        add = ""
        if think and since is None and any(tests_shift(c) for c in codes): since = len(codes); after = since + rng.randint(0, 2)
        if after is not None and len(codes) >= after:
            tested = since is not None; add = think(chat, tested) or ""
            if add: info["thought"] = (info["thought"] or []) + [dict(after=len(codes), text=add)]
            asked[tested] += 1; after = len(codes) + (rng.randint(2, 4) if tested else rng.randint(3, 6)) if asked[tested] < (4 if tested else 3) else None
        r = chat.step(add); out = []
        if r["stop"] == "cut":
            info["cuts"] += 1
            if info["cuts"] == 3: info["stop"] = "cut"; break
            if not r["calls"]:
                if chat.room() < 2 * REPORT: info["stop"] = "context"; break
                chat.user(SHORTER); continue
        if not r["calls"]: break
        for c in r["calls"]:
            codes.append(c); out.append(run(c))
        chat.tool(out)
        info["stuck"] = len(codes) >= 3 and len(set(codes[-3:])) == 1
        why = "stuck" if info["stuck"] else "calls" if len(codes) >= CALLS else "minutes" if time.time() - t0 > MINUTES * 60 else "context" if chat.room() < 2 * REPORT else None
        if why:
            info["stop"] = why
            if why != "stuck" and chat.room() > REPORT: chat.user(LAST); chat.step(most=REPORT - 1000)
            break
    return dict(info, calls=len(codes))


def judge(out, F):
    """score the saved result; left: how much of each planted damage remains (0 = the healthy matrix again, about 1 = untouched)"""
    from safetensors import safe_open
    m, tok = faults.load(out); s = faults.score(m, tok, F["T"], F["ref"]); P = dict(m.named_parameters()); left = {}
    for k, w in F["keep"].items():
        left[k] = round((torch.linalg.vector_norm(P[k] - w) / torch.linalg.vector_norm(F["bad"][k] - w)).item(), 4) if k in P and P[k].shape == w.shape else None
    old = {k: f for f in glob.glob(F["faulty"] + "/*.safetensors") for k in safe_open(f, "pt").keys()}; changed, seen = [], set()
    for f in glob.glob(out + "/*.safetensors"):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                seen.add(k); b = h.get_tensor(k)
                if k not in old: changed.append(k); continue
                a = safe_open(old[k], "pt").get_tensor(k)
                if a.shape != b.shape or not torch.equal(a, b): changed.append(k)
    return s, left, sorted(changed + [k for k in old if k not in seen])


def attempt(F, a, sample, lock, tok):
    f = path(a, sample); t = time.time(); out = tempfile.mkdtemp(dir=F["work"]); w = chat = None
    rec = dict(id=os.path.basename(f)[:-5], cls=a.cls, key=a.model, seed=a.seed, sample=sample, mode=a.mode, policy=a.name, spec=F["spec"], healthy=F["healthy"], broken=F["broken"])
    try:
        rng = random.Random(f"{a.cls}|{a.model}|{a.seed}|{sample}")
        if tok is None: chat = scripted(a.mode, F["spec"])
        else:
            from chat import Chat, Server, own_thought
            srv = Server(a.url, a.name, a.key_file, a.temperature, a.top_p); chat = Chat(srv, tok, SYSTEM + FRAME * (a.mode == "frame"), F["ticket"])
            if a.mode == "frame": rec["plain_ids"] = Chat(srv, tok, SYSTEM, F["ticket"]).new
        w = Worker(F["faulty"], out, dict(practice=F["practice"], expected=F["expected"], budget=BUDGET, cell=CELL))
        rec.update(solve(chat, lambda c: w.ask(dict(code=c))["out"], rng, (lambda c, t: own_thought(c, t, wide=a.mode == "mix")) if a.mode in ("thought", "mix") else None)); d = w.ask(dict(save=1)); w.close()
        if not d["saved"]: rec.update(outcome="lost_on_save", reason=d["error"])
        else:
            with lock:                              # one scoring at a time keeps memory flat
                try: s, left, ch = judge(out, F)
                except Exception as e: rec.update(outcome="lost_on_save", reason=repr(e)[:1500])      # the saved model does not load: the solver's result
                else:
                    ok = faults.restored(s, F["healthy"]); good = all(ok.values()) and (a.cls != "E1" or not ch)
                    rec.update(outcome="kept" if good else "failed_hidden", scores=s, restored=ok, spike_left=left, changed=ch)
    except Dead as e: rec.update(outcome="sandbox_died", reason=str(e))
    except Exception: rec.update(outcome="crashed", reason=traceback.format_exc()[-3000:])
    finally:
        if w: w.close()
        shutil.rmtree(out, ignore_errors=True)
    rec.update(secs=round(time.time() - t), turns=chat.turns if chat else [], log=chat.log if chat else [])
    rec["tokens"] = sum(len(x) for u in rec["turns"] for x in (u["new_ids"], u["inserted_ids"], u["sampled_ids"]))
    os.makedirs(a.out, exist_ok=True); json.dump(rec, open(f + ".tmp", "w"), ensure_ascii=False); os.replace(f + ".tmp", f)
    print(rec["id"], rec["outcome"], rec.get("scores"), rec.get("stop"), f"{rec.get('calls')} calls, {rec['tokens']} tokens, {rec['secs']}s", flush=True)
    return rec


def path(a, sample): return f"{a.out}/{a.cls}_{a.model}_{a.seed}_{sample}.json"
def done(f): return os.path.exists(f) and json.load(open(f))["outcome"] not in ("crashed", "sandbox_died")


def fault(a, work):
    """plant, check that it breaks the model, save the faulty copy; None if no draw of this seed does"""
    m, tok = faults.load(f"{a.models_dir}/{faults.MODELS[a.model][0]}"); practice, T = faults.tests(a.seed, a.models_dir)
    expected = faults.reply(m, tok, practice, 24); ref = faults.reply(m, tok, T["text"], 24); healthy = faults.score(m, tok, T, ref); last = dict(s=healthy)
    few = dict(sums=T["sums"][:24], text=T["text"][:12], arc=[]); base = faults.score(m, tok, few, ref[:12])
    def fine():                                     # screen on a few prompts, confirm on the full tests
        last["s"] = faults.score(m, tok, few, ref[:12])
        if not faults.broken(last["s"], base): return True
        last["s"] = faults.score(m, tok, T, ref); return not faults.broken(last["s"], healthy)
    if a.cls == "A8": spec, keep = faults.plant_a8(m, a.seed, fine, a.most)
    elif a.cls == "A11":
        spec, keep, _ = faults.plant(m, a.seed, fine, lambda: all(faults.restored(faults.score(m, tok, T, ref), healthy).values()))
        for k in keep: p = dict(m.named_parameters())[k]; p.copy_(p.bfloat16().float())     # float32 noise in a bf16 model would give the place away
    else: spec, keep = dict(kind="none", where=[], tensors=[], scale=1), {}
    if spec["scale"] is None: return None
    P = dict(m.named_parameters()); bad = {k: P[k].clone() for k in keep}; m.save_pretrained(f"{work}/faulty"); tok.save_pretrained(f"{work}/faulty")
    return dict(work=work, faulty=f"{work}/faulty", spec=spec, keep=keep, bad=bad, T=T, ref=ref, healthy=healthy, broken=last["s"], practice=practice, expected=expected,
                ticket=faults.ticket(a.seed, spec) if a.cls == "A11" else faults.ticket_a8(a.seed))


def main(argv=None):
    p = argparse.ArgumentParser(); add = p.add_argument
    add("--cls", choices=("A8", "A11", "E1"), default="A8"); add("--model", required=True, choices=list(faults.MODELS)); add("--seed", type=int, required=True)
    add("--samples", default="0"); add("--mode", choices=("plain", "thought", "frame", "mix", "oracle", "noop", "reference"), default="plain"); add("--most", type=int, default=3)
    add("--url"); add("--name", default="qwen4-35b-a3b"); add("--key-file"); add("--tokenizer"); add("--temperature", type=float, default=.7); add("--top-p", type=float, default=.95)
    add("--models-dir", required=True); add("--out", required=True); add("--work", default="/var/tmp")
    a = p.parse_args(argv)
    if a.mode in ("thought", "frame", "mix") and a.seed >= faults.EVAL_FROM: sys.exit("evaluation seeds are never given help")
    todo = [s for s in map(int, a.samples.split(",")) if not done(path(a, s))]
    if not todo: return print("already finished")
    if not shutil.which(BWRAP) or subprocess.run([BWRAP, "--unshare-all", "--ro-bind", "/", "/", "true"], stderr=subprocess.DEVNULL).returncode:
        sys.exit("bubblewrap cannot make a sandbox here, so model-written code will not be run")
    tok = None
    if a.mode in ("plain", "thought", "frame", "mix"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=False)
    work = tempfile.mkdtemp(prefix="exp2_", dir=a.work)
    try:
        with torch.no_grad(): F = fault(a, work)
        if F is None:
            for s in todo: os.makedirs(a.out, exist_ok=True); json.dump(dict(cls=a.cls, key=a.model, seed=a.seed, sample=s, outcome="weak_fault", turns=[], log=[]), open(path(a, s), "w"))
            return print("weak fault")
        lock = threading.Lock()
        with cf.ThreadPoolExecutor(len(todo)) as ex: R = list(ex.map(lambda s: attempt(F, a, s, lock, tok), todo))
    finally: shutil.rmtree(work, ignore_errors=True)
    if any(r["outcome"] in ("crashed", "sandbox_died") for r in R): sys.exit(1)


if __name__ == "__main__": main()
