"""Asymmetric self-play on WeightSmith: the same policy plays PROPOSER and SOLVER.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/rl/selfplay.py --episodes 2000 --llm qwen4-35b-a3b --workers 12 --out ~/rl/out/selfplay [--shard 0/2]  -> episodes.jsonl
    ../env/bin/python ~/rl/selfplay.py cycle --policy qwen4-35b-a3b --model qwen25-05b --seed 300001 --proposals 1 --solvers 2 --out DIR
    ../env/bin/python ~/rl/selfplay.py propose ... --sample 0 --out DIR      one proposal + verification (keeps the faulty model)
    ../env/bin/python ~/rl/selfplay.py solve --fault DIR/fault_x --sample 0 --out DIR
PROPOSER: in a sandbox with the HEALTHY target model it writes code that breaks the model, then the owner's report (symptoms only).
VERIFIER (code, not the model): the change survives saving, touches few tensors (no deletions or new shapes), the report gives no
implementation away and holds no held-out name/trigger or hidden test question, and WeightSmith's standard hidden tests
(scoring.standard: sums, ARC, instructions, text loss) drop by at least MIN_DROP on the faulty model.
SOLVER: a FRESH WeightSmith session with the faulty model, the report and practice prompts (built by WeightSmith's own case
builder, _w2_common.build). Scored like rollout.py: kept = every standard test back within WeightSmith's tolerance.
Rewards: solver as in rollout.py; proposer = learnability 4p(1-p), p = solver kept share (0 if verification failed).
Limitations: hidden tests are only the 4 standard ones (no class-specific tests, so faults that only show on e.g. long prompts
or one language fail verification); "fixable" is not proven, only bounded by the size rules and then measured by the solvers."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, random, re, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout as R
from rollout import DS, save

PROPOSER_TURNS, PROPOSER_BUDGET, SOLVER_BUDGET = 12, 300, 1500
MAX_TENSORS, MAX_SHARE = 12, 0.10        # a fault changes at most 12 tensors and 10% of the parameters
MIN_DROP = 5.0                           # points on a count test, or % on the text loss: clearly worse, not noise
REPORT_CHARS = (40, 1500)
LEAK = re.compile(r"\b(layers?|proj\w*|weights?|tensors?|bias|norm\w*|embed\w*|lm_head|config\w*|rotary|rope|neurons?|heads?|"
                  r"torch|parameters?|matri\w+|multipl\w+|scal\w+|flip\w*|swap\w*|zero\w*|noise|quantiz\w+|perturb\w*|planted|"
                  r"attention|mlp|sign|negat\w*|invert\w*|transpos\w*|doubl\w*|halv\w*|factor\w*|temperature|logits?|softmax|vocab\w*|"
                  r"token ids?|eos|template\w*|rows?|columns?|dimensions?|channels?)\b|\b(block|layer)\s*\d+", re.I)
SYSTEM_P = ("You design faults for a model-repair exercise, by writing and running Python. You have one tool, run_python(code). Variables stay "
            "defined between calls, and only what you print is returned. Already loaded: `model` (a healthy Hugging Face causal LM, float32, on "
            "the GPU, gradients off), `tok` (its tokenizer), `torch`. Change the model's weights or settings so that it becomes clearly worse at "
            "ordinary tasks (adding numbers, multiple-choice questions, following instructions, writing text), in a way that a careful engineer "
            "who has only the broken model, never the original, could find and undo. Do not delete tensors or change their shapes; change at "
            f"most {MAX_TENSORS} tensors. Check that the model really got worse. When you finish, `model` and `tok` are saved, with their config "
            "and generation settings, and that is the broken model. Your final message is the report its owner would send: only what they "
            "noticed (symptoms, maybe an example reply), never what was changed or how, between <report> and </report>.")
TASK = "The target is {model}. Design one fault{hint}. Make it your own; do not copy the hint."


def hint(rng):   # WeightSmith's fault classes as inspiration only
    from core import run
    c = rng.choice(R.CLASSES[:-2]); return f", for example something in the spirit of \"{run.load_cls(c).NAME.lower()}\""


def held_out_like(st, md):
    """faults of the held-out evaluation classes must not be trained on: H1 (a square matrix transposed) and H2 (repetition loops,
    here: repetition settings changed) are caught; H3/H4 (overwritten neurons at normal size, concept erasure) can't be told apart
    from ordinary edits by a rule, see README"""
    import torch
    from safetensors.torch import load_file
    orig = load_file(f"{md}/model.safetensors")
    for n, v in st["tensors"].items():
        o = orig.get(n)
        if o is not None and o.dim() == 2 and o.shape[0] == o.shape[1] and torch.nn.functional.cosine_similarity(v.float().flatten(), o.float().T.flatten(), 0) > 0.99:
            return f"held-out class H1: {n} (nearly) transposed"
    c = sandbox_changes(st)
    if any("repetition" in k or "no_repeat" in k for k in list(c["generation_config"]) + list(c["config"])): return "held-out class H2: repetition settings changed"


def sandbox_changes(st):
    from core import sandbox
    return sandbox.changes(st)


def verify(st, md, key, report, code):
    """None if the proposed fault is usable, else why not. Also returns the faulty model and its scores."""
    from core import models, sandbox, scoring, gate
    c = sandbox.changes(st); changed = c["tensors"]
    if c["missing"]: return "deleted tensors", None
    if not (changed or c["config"] or c["generation_config"] or c["tok"] or c["attrs"]): return "nothing changed", None
    if len(changed) > MAX_TENSORS: return f"{len(changed)} tensors changed (at most {MAX_TENSORS})", None
    if held := held_out_like(st, md): return held, None
    m, tok, lost = sandbox.apply_state(md, st)
    if lost: return "not kept on saving: " + "; ".join(lost[:3]), None
    P = dict(m.named_parameters()); share = sum(P[n].numel() for n in changed if n in P) / sum(p.numel() for p in m.parameters())
    if share > MAX_SHARE: return f"{share:.0%} of the parameters changed (at most {MAX_SHARE:.0%})", None
    if not report or not REPORT_CHARS[0] <= len(report) <= REPORT_CHARS[1]: return "no <report> of 40 to 1500 characters", None
    if w := LEAK.search(report): return f"report gives the implementation away ({w.group(0)!r})", None
    bad = [f for f in gate.lint([dict(role="assistant", content=report + "\n" + code, train=True)]) if f.startswith(("hidden", "held-out"))]
    if bad or gate.held_spec("SP", report + code): return "held-out or hidden-test text: " + "; ".join(bad[:2]), None
    tests = scoring.standard(key); ids = [scoring.test_id(t) for t in tests]
    O = scoring.score(lambda: models.load(key), None, key, tests, "original|" + models.MODELS[key])
    F = scoring.score(m, tok, key, tests); del m, tok
    drop = max([-gate.delta(O[i], F[i]) if F[i]["kind"] == "count" else gate.delta(O[i], F[i]) for i in ids])
    if gate.matches(O, F, ids) or drop < MIN_DROP: return f"too weak: largest drop {drop:.1f} (need {MIN_DROP})", None
    return None, dict(faulty=gate.compare(O, F), largest_drop=round(drop, 2))


def propose(policy, key, seed, sample, out):
    """one proposer episode; a verified fault is written to out/fault_<key>_<seed>_<sample>/ (model + meta.json)"""
    from core import run, models, sandbox, gpu
    from classes import _w2_common as W
    rng = random.Random(f"sp|{key}|{seed}")   # same prompt for every sample of (key, seed): they form one group
    rec = dict(role="proposer", cls="SP", gate="match", key=key, seed=seed, sample=sample, policy=policy, group=f"SP|{key}|{seed}")
    md = (run.ROOT + "/tmp" if models.GB[key] > 4 else "/dev/shm") + f"/sp_{key}_{seed}_{sample}_{os.getpid()}"   # as rollout.py
    fd = f"{out}/fault_{key}_{seed}_{sample}"; S = None; t0 = time.time()
    try:
        with gpu.reserve(models.PEAK[key]):
            m, tok = models.load(key); sandbox.write_model(m, tok, md); del m, tok; run.clean()
            S = sandbox.Session(md, PROPOSER_BUDGET, {}); S.msg("system", SYSTEM_P); S.msg("user", TASK.format(model=models.MODELS[key], hint=hint(rng)))
            R.solver(policy, sample, rec, PROPOSER_TURNS)(S, {}, seed * 31 + sample)
            st = S.box.state(); S.box.close(); S = None
            last = rec["messages"][-1]["content"] or ""; rp = re.search(r"<report>(.*?)</report>", last, re.S)
            code = "\n".join(c["function"]["arguments"] for msg in rec["messages"] for c in msg.get("tool_calls") or [])
            why, v = verify(st, md, key, rp.group(1).strip() if rp else "", code)
            rec.update(verified=why is None, reason=why)
            if why is None:   # the faulty model for the solvers, with WeightSmith-built practice prompts
                m, tok, _ = sandbox.apply_state(md, st); sandbox.write_model(m, tok, fd + "/model"); del m, tok; run.clean()
                ev = run.Evidence(key); ev.dir = fd + "/model"; c = W.build(ev, random.Random(f"sp-case|{key}|{seed}|{sample}")); ev.park()
                n, v2 = len(c["vars"]["practice"]), c["vars"]
                tail = f"The {n} prompts in `practice` should give the answers in `expected`." if "expected" in v2 else f"There are {n} prompts to try in `practice`."
                rec.update(v, fault_id=f"SP|{key}|{hashlib.sha256(open(fd + '/model/model.safetensors', 'rb').read()).hexdigest()[:16]}")
                save(dict(key=key, seed=seed, sample=sample, report=rp.group(1).strip() + "\n\n" + tail, vars=v2, faulty=v["faulty"],
                          fault_id=rec["fault_id"]), fd + "/meta.json")
    except Exception as e:
        import traceback
        if isinstance(e, R.ServerError): rec.update(outcome="server_error", reason=str(e))
        else: rec.update(verified=False, reason="proposal crashed: " + traceback.format_exc()[-800:], crashed=True)
    finally:
        if S: S.box.close()
        shutil.rmtree(md, ignore_errors=True); rec["total_seconds"] = round(time.time() - t0, 1)
    rec["outcome"] = rec.get("outcome") or ("verified" if rec.get("verified") else "rejected")
    return rec, (fd if rec.get("verified") else None)


def solve(policy, fd, sample):
    """a fresh WeightSmith session on the proposed fault; scored on the standard hidden tests"""
    from core import run, models, sandbox, scoring, gate, gpu
    meta = json.load(open(fd + "/meta.json")); key = meta["key"]; md = fd + "/model"
    rec = dict(role="solver", cls="SP", gate="match", key=key, seed=meta["seed"], sample=sample, policy=policy, group="SP|" + meta["fault_id"],
               fault_id=meta["fault_id"], faulty=meta["faulty"], report=meta["report"]); S = None; t0 = time.time(); phase = "solve"
    try:
        with gpu.reserve(models.PEAK[key]):
            S = sandbox.Session(md, SOLVER_BUDGET, meta["vars"]); names = ", ".join(f"`{v}`" for v in meta["vars"])
            S.msg("system", sandbox.SYSTEM.format(vars=" and " + names)); S.msg("user", meta["report"])
            R.solver(policy, sample, rec)(S, meta["vars"], meta["seed"] * 7919 + meta["sample"]); phase = "score"
            st = S.box.state(); S.box.close(); S = None
            m, tok, lost = sandbox.apply_state(md, st)
            if lost: rec.update(outcome="lost_on_save", reason="; ".join(lost[:4]))
            else:
                tests = scoring.standard(key); ids = [scoring.test_id(t) for t in tests]
                O = scoring.score(lambda: models.load(key), None, key, tests, "original|" + models.MODELS[key])
                X = scoring.score(m, tok, key, tests); rec["edited"] = gate.compare(O, X)
                rec["outcome"] = "kept" if gate.matches(O, X, ids) else "failed_hidden"
            del m, tok; run.clean()
    except sandbox.SandboxDied as e:   # the policy had the sandbox: counts against it (see rollout.ZERO)
        rec.update(outcome="cell_timeout" if "longer than" in str(e) else "edit_crashed" if phase == "score" else "sandbox_died_in_solve", reason=str(e)[-400:])
    except R.ServerError as e:
        rec.update(outcome="server_error", reason=str(e))
    finally:
        if S: S.box.close()
        rec["total_seconds"] = round(time.time() - t0, 1)
    rec["reward"] = R.reward(rec)
    return rec


def learnability(solver_recs):
    v = [r for r in solver_recs if r["reward"] is not None]
    if not v: return None
    p = sum(r["outcome"] == "kept" for r in v) / len(v); return 4 * p * (1 - p)


def row(rec):
    r = R.training_row(rec); r["metadata"].update(group=rec["group"], role=rec["role"], verified=rec.get("verified"), largest_drop=rec.get("largest_drop")); return r


def sub(args, timeout=3600, group=False):
    """one episode (or, group=True, one whole cycle) per process. On timeout the whole process group is killed: a cycle's
    episodes run in its group, so none is left holding a GPU reservation (core.gpu frees those of dead pids)"""
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), *args], cwd=DS, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                         start_new_session=group)
    try:
        err = p.communicate(timeout=timeout)[1]
        if p.returncode: print(err[-1500:], file=sys.stderr)
    except subprocess.TimeoutExpired:
        import signal
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(p.pid, sig) if group else p.send_signal(sig)
            except ProcessLookupError: pass
            time.sleep(20)
        p.wait(); print(f"timed out after {timeout} s: {args[:6]}", file=sys.stderr)


def cycle(a):
    """P proposals for (model, seed), then S solvers per verified fault; the proposer rewards are written last"""
    os.makedirs(a.out, exist_ok=True); W = a.workers
    with cf.ThreadPoolExecutor(W) as ex:
        todo = [i for i in range(a.proposals) if not os.path.exists(f"{a.out}/propose_{a.model}_{a.seed}_{i}.rec.json")]   # resumable
        list(ex.map(lambda i: sub(["propose", "--policy", a.policy, "--model", a.model, "--seed", str(a.seed), "--sample", str(i), "--out", a.out]), todo))
        faults = sorted(glob.glob(f"{a.out}/fault_{a.model}_{a.seed}_*/meta.json"))
        jobs = [(os.path.dirname(f), j) for f in faults for j in range(a.solvers)
                if not os.path.exists(f"{a.out}/solve_{os.path.basename(os.path.dirname(f))}_{j}.rec.json")]
        list(ex.map(lambda x: sub(["solve", "--policy", a.policy, "--fault", x[0], "--sample", str(x[1]), "--out", a.out]), jobs))
    for i in range(a.proposals):
        f = f"{a.out}/propose_{a.model}_{a.seed}_{i}.rec.json"; rec = json.load(open(f))
        if rec["outcome"] == "server_error" or rec.get("crashed"): rec["reward"] = None
        elif not rec.get("verified"): rec["reward"] = 0.0
        else: rec["reward"] = learnability([json.load(open(g)) for g in glob.glob(f"{a.out}/solve_fault_{a.model}_{a.seed}_{i}_*.rec.json")])
        save(rec, f); save(row(rec), f.replace(".rec.json", ".json"))
        shutil.rmtree(f"{a.out}/fault_{a.model}_{a.seed}_{i}/model", ignore_errors=True)   # the faulty model is no longer needed
        print(json.dumps({k: rec.get(k) for k in ("outcome", "reason", "reward", "largest_drop", "turns", "total_seconds")}))


def episode_line(rec, eid, gsr):
    """one line of episodes.jsonl: ~/dataset_final message format + what filter_selfplay.py needs"""
    r = R.training_row(rec)
    return dict(episode_id=eid, role=rec["role"], messages=r["messages"], tools=r["tools"], train_on_message_indices=r["train_on_message_indices"],
                reward=rec.get("reward"), outcome=rec.get("outcome"), verified=bool(rec.get("verified", rec["role"] == "solver")),
                fault_id=rec.get("fault_id"), fault_hash=R.fault_hash(rec["fault_id"]) if rec.get("fault_id") else None,
                group_success_rate=gsr, cls="SP", target_model=rec["key"], seed=rec["seed"])


def batch(a):
    """--episodes N: cycles of P proposals + S solvers per verified proposal on (model, seed) pairs drawn from the RL seed range,
    until episodes.jsonl holds N episodes (proposers + solvers). Resumable: a cycle whose proposer ids are all there is skipped."""
    os.makedirs(a.out, exist_ok=True); f = f"{a.out}/episodes.jsonl"
    done, broken = set(), 0
    for l in open(f) if os.path.exists(f) else []:   # a run killed mid-write leaves a cut-off last line: skip it
        try: done.add(json.loads(l)["episode_id"])
        except (ValueError, KeyError): broken += 1
    if broken: print(f"{broken} unreadable lines in {f} skipped", flush=True)
    if os.path.exists(f) and open(f, "rb").read()[-1:] not in (b"", b"\n"): open(f, "a").write("\n")   # new lines start clean
    i, n = map(int, a.shard.split("/")); target = -(-a.episodes // n)   # this shard's share of the episodes
    rng = random.Random("selfplay-batch")
    # seeds from 250000: 200000-249999 are SFT data (gen_recovery.SEEDS)
    pairs = [(rng.choice(R.KEYS), rng.randrange(250000, R.SEEDS.stop)) for _ in range(a.episodes)]   # more than enough
    todo = [(k, s) for k, s in pairs[i::n] if not all(f"P|{k}|{s}|{j}" in done for j in range(a.proposals))]   # ids hold (model, seed): no clash across shards
    lock = __import__("threading").Lock()

    def one(ks):
        k, s = ks; d = f"{a.out}/cycles/{k}_{s}"
        if len(open(f).readlines() if os.path.exists(f) else []) >= target: return
        sub(["cycle", "--policy", a.llm, "--model", k, "--seed", str(s), "--proposals", str(a.proposals), "--solvers", str(a.solvers),
             "--workers", "2", "--out", d], timeout=4 * 3600, group=True)
        for m in glob.glob(f"{d}/fault_*/model"): shutil.rmtree(m, ignore_errors=True)   # also after a timeout
        lines = []
        for i in range(a.proposals):
            pf = f"{d}/propose_{k}_{s}_{i}.rec.json"
            if not os.path.exists(pf) or "reward" not in json.load(open(pf)): continue   # unfinished cycle: picked up on resume
            sol = [json.load(open(g)) for g in sorted(glob.glob(f"{d}/solve_fault_{k}_{s}_{i}_*.rec.json"))]
            v = [x for x in sol if x["reward"] is not None]; gsr = sum(x["outcome"] == "kept" for x in v) / len(v) if v else None
            lines.append(episode_line(json.load(open(pf)), f"P|{k}|{s}|{i}", gsr))
            lines += [episode_line(x, f"S|{k}|{s}|{i}|{x['sample']}", gsr) for x in sol]
        with lock, open(f, "a") as o:
            have = {json.loads(x)["episode_id"] for x in open(f) if x.strip().endswith("}")}
            for l in (l for l in lines if l["episode_id"] not in have):   # never the same episode twice
                o.write(json.dumps(l, ensure_ascii=False) + "\n")
        print(time.strftime("%H:%M"), k, s, f"{len(lines)} episodes", flush=True)
    with cf.ThreadPoolExecutor(max(1, a.workers // 2)) as ex:   # each cycle runs up to 2 episodes at once
        list(ex.map(one, todo))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", nargs="?", default="batch", choices=["batch", "cycle", "propose", "solve"])
    p.add_argument("--episodes", type=int, default=2000); p.add_argument("--llm")
    p.add_argument("--shard", default="0/1", help="i/n: this machine's part of the plan (merge = concatenate the episodes.jsonl files)")
    p.add_argument("--policy", default="qwen4-35b-a3b"); p.add_argument("--model"); p.add_argument("--seed", type=int)
    p.add_argument("--sample", type=int, default=0); p.add_argument("--fault"); p.add_argument("--out")
    p.add_argument("--proposals", type=int, default=4); p.add_argument("--solvers", type=int, default=4); p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(); os.chdir(DS); sys.path.insert(0, DS); a.policy = a.llm or a.policy
    if a.cmd == "batch":
        a.out = a.out or os.path.expanduser("~/rl/out/selfplay"); batch(a); sys.exit()
    if a.cmd in ("propose", "cycle"):
        assert a.seed in R.SEEDS and a.model in R.KEYS, "self-play uses RL seeds (200000-899999) and the five training models"
    if a.cmd == "cycle":
        cycle(a)
    elif a.cmd == "propose":
        rec, _ = propose(a.policy, a.model, a.seed, a.sample, a.out); rec["reward"] = None   # set by cycle, after the solvers
        save(rec, f"{a.out}/propose_{a.model}_{a.seed}_{a.sample}.rec.json"); print(json.dumps({k: rec.get(k) for k in ("outcome", "reason", "turns", "total_seconds")}))
    else:
        rec = solve(a.policy, a.fault, a.sample); n = os.path.basename(a.fault.rstrip("/"))
        save(rec, f"{a.out}/solve_{n}_{a.sample}.rec.json"); save(row(rec), f"{a.out}/solve_{n}_{a.sample}.json")
        print(json.dumps({k: rec.get(k) for k in ("outcome", "reward", "turns", "total_seconds")}))
