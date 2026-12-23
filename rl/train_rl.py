"""GRPO for Qwen4-35B-A3B (LoRA on the frozen FP8 base) on WeightSmith faults, with rewards from rollout.py.
    python train_rl.py run [--mode 1gpu|2gpu] [--steps 100]      train; resumes from ~/rl/out/state.json
    python train_rl.py run --tiny --replay DIR --steps 3          CPU: tiny random Qwen4, rollouts replayed from DIR (no vLLM)
    python train_rl.py update --step N [--tiny]                   one policy-gradient update (run by `run` in its own process)
    python train_rl.py test                                       CPU unit tests: advantages, masking, rewards, resume
Each step: pick FAULTS faults (weighted toward classes/models with mixed success), drop weak ones, run GROUP rollouts of each on
the vLLM server serving the current adapter, normalize rewards within each group, take one policy-gradient step on the policy's
own assistant tokens, save the adapter as out/adapters/step-NNNN and hot-load it into vLLM.
The update runs in a fresh process each step: it frees the GPU completely between phases, and everything it needs is on disk,
so a crash or restart resumes from the last finished step.
Run with ~/train/env/bin/python (Unsloth). Start the server first: ~/rl/serve_rl.sh (see README)."""
import argparse, collections, concurrent.futures as cf, glob, json, math, os, random, shutil, subprocess, sys, time, urllib.request

MODEL = os.path.expanduser("~/models/Qwen4-35B-A3B-FP8")
TINY = os.path.expanduser("~/rl/tiny_qwen4")             # random 4-layer Qwen4 with the real vocab: the --tiny test model
START_ADAPTER = os.environ.get("START_ADAPTER", "")       # e.g. ~/train/out/adapters/ckpt-1706 (the SFT LoRA); "" = base model
OUT = os.path.expanduser(os.environ.get("RL_OUT", "~/rl/out"))
HERE = os.path.dirname(os.path.abspath(__file__))
WS_PY = os.path.expanduser("~/weightsmith_qwen/env/bin/python")   # rollouts run in WeightSmith's own env
VLLM = os.environ.get("RL_VLLM_URL", "http://127.0.0.1:8100")      # serve_rl.sh
BASE_NAME = "qwen4-rl-base"                                         # name serve_rl.sh gives the base model
STEPS, FAULTS, GROUP = 100, 8, 8
WORKERS = int(os.environ.get("RL_WORKERS", 12))   # concurrent episodes; each also waits in core.gpu.reserve for room on GPU 0
SELFPLAY_P, SELFPLAY_S = 4, 4            # per self-play group (--selfplay K groups per step): proposals, solvers per verified proposal
LR, KL_BETA, CLIP = float(os.environ.get("RL_LR", 1e-5)), float(os.environ.get("RL_KL_BETA", 0.0)), 1.0      # KL_BETA > 0: reward -= beta * mean per-token KL(policy || base), base = adapter off
STD_NORM = True                          # GRPO: (r - mean) / std within a group. False: r - mean only (Dr. GRPO)
MAX_LEN = 32768                          # longer transcripts get no gradient (rollout.py stops episodes at ~28k prompt tokens)
WEIGHTING = "mixed"                      # "mixed": favor class/model pairs with success near 50%; "uniform"
REASONING_EFFORT = "off"                 # as in SFT: transcripts have no thinking
LORA_R, LORA_ALPHA = 16, 16              # as in SFT; vLLM --max-lora-rank 16
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]   # as in SFT
# two machines (--mode 2machine): this one serves vLLM and runs the WeightSmith rollouts; TRAINER runs the Unsloth update
TRAINER = os.environ.get("RL_TRAINER", "")                 # e.g. ubuntu@<trainer-ip>
TRAINER_PY = "~/train/env/bin/python"; REMOTE_OUT = "rl/out"  # on the trainer, relative to its home
START_ADAPTER_REMOTE = os.environ.get("START_ADAPTER_REMOTE", START_ADAPTER)   # the SFT adapter's path on the trainer
SSH = ["-i", os.path.expanduser("~/.ssh/rl_ed25519"), "-o", "BatchMode=yes"]   # dedicated key, see README
sys.path.insert(0, HERE)
from rollout import CLASSES, KEYS, SEEDS   # noqa: E402  (plain constants; importing rollout loads no WeightSmith code)


# ---------------------------------------------------------------- advantages
def advantages(rows, std_norm=STD_NORM):
    """{group: [(row, advantage)]}; rows with reward None and groups whose rewards are all equal are left out (no signal)"""
    by = collections.defaultdict(list)
    for r in rows:
        if r["metadata"]["reward"] is not None:
            m = r["metadata"]; by[m.get("group") or f"{m['cls']}|{m['key']}|{m['seed']}"].append(r)
    out = {}
    for g, rs in by.items():
        x = [r["metadata"]["reward"] for r in rs]
        mu = sum(x) / len(x); sd = (sum((v - mu) ** 2 for v in x) / len(x)) ** .5
        if len(x) >= 2 and sd > 1e-6:
            out[g] = [(r, (v - mu) / (sd if std_norm else 1.0)) for r, v in zip(rs, x)]
    return out


# ---------------------------------------------------------------- encoding (same as ~/train/train_qwen4.py)
_TOK = {}
def tokenizer():
    if not _TOK:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        _TOK.update(tok=tok, enc=sys.modules[type(tok).__module__].Qwen4ChatEncoder(tok))
    return _TOK["tok"], _TOK["enc"]


ROLE_TAG = {"system": "sys", "user": "user", "assistant": "asst", "tool": "tool"}


def encode(row):
    """ids + labels: loss only on the trainable segments (assistant bodies, tool calls, <|im_end|>) of the policy's messages"""
    tok, enc = tokenizer()
    segs = enc.encode(row["messages"], row["tools"], reasoning_effort=REASONING_EFFORT)
    is_start = lambda s: s.allow_special and s.tag.endswith("/role") and s.text.startswith("<|im_start|>")
    roles = [s.tag.split("/")[0] for s in segs if is_start(s)]
    extra = len(roles) - len(row["messages"])
    assert roles[extra:] == [ROLE_TAG[m["role"]] for m in row["messages"]], "message order changed"
    keep, ids, labels, msg, per_msg = set(row["train_on_message_indices"]), [], [], -1, collections.defaultdict(list)
    for s in segs:
        msg += is_start(s)
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        ids += t
        on = s.trainable and msg - extra in keep
        labels += t if on else [-100] * len(t)
        if on:
            per_msg[msg - extra] += t
    return dict(input_ids=ids, labels=labels, per_msg=per_msg)


def token_match(row, e=None):
    """share of assistant turns whose re-encoded trainable tokens are exactly the tokens vLLM sampled (1.0 = fully on-policy)"""
    e = e or encode(row); s = row.get("sampled") or []
    pairs = [(e["per_msg"][i], s[k]) for k, i in enumerate(row["train_on_message_indices"]) if k < len(s) and s[k]]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


# ---------------------------------------------------------------- the update (own process)
def load_policy(tiny, adapter):
    import torch
    if tiny:
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        m = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
        m = get_peft_model(m, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none", target_modules=TARGETS))
    else:
        from unsloth import FastLanguageModel
        m, _ = FastLanguageModel.from_pretrained(MODEL, max_seq_length=MAX_LEN, load_in_4bit=False, dtype=torch.bfloat16,
                                                 offload_layers="auto", trust_remote_code=True)
        m = FastLanguageModel.get_peft_model(m, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none", target_modules=TARGETS,
                                             use_gradient_checkpointing="unsloth", random_state=0)
    if adapter:   # continue from an earlier adapter (SFT or the previous RL step)
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(f"{adapter}/adapter_model.safetensors")
        res = set_peft_model_state_dict(m, sd)
        assert not res.unexpected_keys, f"adapter keys not in the model: {res.unexpected_keys[:3]}"
        from peft import get_peft_model_state_dict
        now = get_peft_model_state_dict(m)
        assert len(now) == len(sd) and all(torch.equal(now[k].cpu().to(sd[k].dtype), sd[k]) for k in sd), "adapter did not load exactly"
        print(f"loaded {len(sd)} adapter tensors from {adapter}", flush=True)
    return m


def nll(m, e, dev):
    """mean negative log-likelihood of the trainable tokens, and their count"""
    import torch
    x = torch.tensor([e["input_ids"]], device=dev); y = torch.tensor([e["labels"]], device=dev)
    return m(input_ids=x, labels=y).loss, int((y[0, 1:] != -100).sum())


def update(step, tiny):
    import torch
    t0 = time.time(); rows = episodes(step)
    prev = adapter_dir(step - 1) if step > 1 else START_ADAPTER
    m = load_policy(tiny, prev if prev and os.path.exists(f"{prev}/adapter_model.safetensors") else None)
    dev = "cpu" if tiny else "cuda"; m.train()
    enc, skipped = {}, collections.Counter()
    for r in rows:
        try:
            e = encode(r)
        except Exception as ex:   # e.g. tool arguments the policy wrote as invalid JSON
            skipped["unencodable"] += 1; print("skip:", repr(ex)[:200]); continue
        if len(e["input_ids"]) > MAX_LEN:
            skipped["too_long"] += 1; continue
        enc[id(r)] = e
    rows_all, rows = rows, [r for r in rows if id(r) in enc]
    if KL_BETA > 0:   # reward shaping by the KL to the base model on the sampled tokens (adapter switched off = base)
        with torch.no_grad():
            for r in rows:
                if r["metadata"]["reward"] is None:
                    continue
                lp, _ = nll(m, enc[id(r)], dev)
                with m.disable_adapter():
                    lb, _ = nll(m, enc[id(r)], dev)
                r["metadata"]["kl"] = float(lb - lp); r["metadata"]["reward"] -= KL_BETA * r["metadata"]["kl"]
    groups = advantages(rows_all)   # group statistics from every rewarded episode, before any is dropped from the batch
    tm = [token_match(r, enc[id(r)]) for r in rows]
    for r, m_ in zip(rows, tm):   # the re-encoded tokens must be the sampled ones, else the gradient is for text the policy didn't write
        if m_ is not None and m_ < 1:
            skipped["token_mismatch"] += 1; enc.pop(id(r))
    if _mean(tm) is not None and _mean(tm) < 0.98:
        print(f"WARNING: step {step}: only {_mean(tm):.3f} of assistant turns re-encode to the sampled tokens", flush=True)
    batch = [(r, a) for g in groups.values() for r, a in g if abs(a) > 0 and id(r) in enc]
    total = sum(sum(l != -100 for l in enc[id(r)]["labels"]) for r, _ in batch)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.99), weight_decay=0.0)
    of = f"{prev}/optimizer.pt" if prev else ""
    if of and os.path.exists(of) and prev != START_ADAPTER:
        opt.load_state_dict(torch.load(of))
    loss_sum, obj = 0.0, 0.0
    for r, a in batch:   # one sequence at a time; sum_i A_i * sum_t logp / total trainable tokens (token-level mean, as in DAPO)
        l, n = nll(m, enc[id(r)], dev)
        loss = a * l * n / total
        loss.backward(); loss_sum += loss.item(); obj += -a * l.item() * n / total
    gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP)) if batch else 0.0
    if batch:
        opt.step(); opt.zero_grad(set_to_none=True)
    out = adapter_dir(step); tmp = out + ".tmp"; shutil.rmtree(tmp, ignore_errors=True)
    m.save_pretrained(tmp); torch.save(opt.state_dict(), f"{tmp}/optimizer.pt")
    info = dict(step=step, loss=loss_sum, pg_objective=obj, grad_norm=gn, sequences=len(batch), trained_tokens=int(total),
                groups_used=len(groups), skipped=dict(skipped), update_seconds=round(time.time() - t0, 1),
                token_match=_mean(tm), seq_tokens=_mean([len(enc[id(r)]["input_ids"]) for r in rows if id(r) in enc]))
    json.dump(info, open(f"{tmp}/update.json", "w")); shutil.rmtree(out, ignore_errors=True); os.replace(tmp, out)   # the step is done once this exists
    print(json.dumps(info), flush=True)


def episodes(step):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/rollouts/step-{step:04d}/*.json")) if not f.endswith((".rec.json", "plan.json", "summary.json"))]


def _mean(x):
    x = [v for v in x if v is not None]; return sum(x) / len(x) if x else None


def adapter_dir(step): return f"{OUT}/adapters/step-{step:04d}"


# ---------------------------------------------------------------- vLLM control
def http(path, body=None, timeout=600):
    req = urllib.request.Request(VLLM + path, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    r = urllib.request.urlopen(req, timeout=timeout).read().decode(); return json.loads(r) if r.strip().startswith(("{", "[")) else r


def served(): return [m["id"] for m in http("/v1/models")["data"]]


def hot_load(name, path, drop=None):
    """load an adapter into the running server under `name` (needs VLLM_ALLOW_RUNTIME_LORA_UPDATING=True); unload `drop`"""
    if name not in served():
        http("/v1/load_lora_adapter", dict(lora_name=name, lora_path=path))
    if drop and drop != name and drop != BASE_NAME and drop in served():
        http("/v1/unload_lora_adapter", dict(lora_name=drop))
    assert name in served(), f"{name} not served after loading"


def sleep_server(): http("/sleep?level=1", {}); print("vLLM asleep", flush=True)        # weights to CPU RAM, KV cache freed
def wake_server(): http("/wake_up", {}); print("vLLM awake", flush=True)


# ---------------------------------------------------------------- faults and rollouts
def pick_faults(step, n, stats, weighting=WEIGHTING):
    """n (cls, key, seed) for this step. mixed: weight 0.1 + 4p(1-p), p = kept share so far (prior 1/2)"""
    rng = random.Random(f"rl-step-{step}"); pairs = [(c, k) for c in CLASSES for k in KEYS]
    def w(c, k):
        if weighting == "uniform": return 1.0
        kept, tot = stats.get(f"{c}|{k}", [0, 0]); p = (kept + .5) / (tot + 1); return .1 + 4 * p * (1 - p)
    ws = [w(c, k) for c, k in pairs]
    return [(*rng.choices(pairs, ws)[0], rng.randrange(SEEDS.start, SEEDS.stop)) for _ in range(n)]


def ws(args, timeout=3600):
    r = subprocess.run(["timeout", str(timeout), WS_PY, f"{HERE}/rollout.py", *args], capture_output=True, text=True,
                       env={**os.environ, "RL_VLLM_URL": VLLM, "CUDA_VISIBLE_DEVICES": "0"})
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else None


def plan_step(step, stats, n_faults):
    """faults for a step, weak ones replaced (each planted and scored once; that also caches the faulty scores for the group)"""
    f = f"{OUT}/rollouts/step-{step:04d}/plan.json"
    if os.path.exists(f):
        return json.load(open(f))
    plan, tries = [], 0
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        while len(plan) < n_faults and tries < 4:
            cand = pick_faults(step * 10 + tries, 2 * (n_faults - len(plan)), stats)
            res = list(ex.map(lambda j: (j, ws(["prepare", "--cls", j[0], "--model", j[1], "--seed", str(j[2])])), cand))
            plan += [j for j, o in res if o and json.loads(o)["outcome"] == "prepared"][: n_faults - len(plan)]; tries += 1
    if not plan:   # e.g. rollout.py refuses to run without ~/ckpt_eval/eval_faults.txt: stop rather than step on nothing
        raise SystemExit(f"step {step}: no usable faults. Try: {WS_PY} {HERE}/rollout.py prepare --cls A3 --model qwen25-05b --seed 200001")
    os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(plan, open(f, "w")); return plan


def rollouts(step, policy, plan, group, replay=None, selfplay=0):
    d = f"{OUT}/rollouts/step-{step:04d}"; os.makedirs(d, exist_ok=True)
    if replay:   # tiny/CPU test: reuse saved episodes instead of sampling
        for f in glob.glob(f"{replay}/*.json"):
            if not f.endswith(".rec.json"):
                shutil.copy(f, d)
        return
    jobs = [(c, k, s, g) for c, k, s in plan for g in range(group) if not os.path.exists(f"{d}/{c}_{k}_{s}_{g}.json")]
    def go(j):
        c, k, s, g = j; o = ws(["one", "--policy", policy, "--cls", c, "--model", k, "--seed", str(s), "--sample", str(g), "--out", f"{d}/{c}_{k}_{s}_{g}.json"])
        print(time.strftime("%H:%M"), f"step {step}", c, k, s, g, o, flush=True)
    def sp(i):   # a self-play group: proposals on one healthy model + solvers on each verified fault (selfplay.py)
        rng = random.Random(f"sp-step-{step}-{i}"); k, s = rng.choice(KEYS), rng.randrange(SEEDS.start, SEEDS.stop)
        if not glob.glob(f"{d}/propose_{k}_{s}_*.json"):
            subprocess.run(["timeout", "7200", WS_PY, f"{HERE}/selfplay.py", "cycle", "--policy", policy, "--model", k, "--seed", str(s), "--proposals",
                            str(SELFPLAY_P), "--solvers", str(SELFPLAY_S), "--workers", str(max(1, WORKERS // 2)), "--out", d],
                           env={**os.environ, "RL_VLLM_URL": VLLM, "CUDA_VISIBLE_DEVICES": "0"}, capture_output=True)
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(go, jobs)); list(ex.map(sp, range(selfplay)))


def step_metrics(step, rows):
    md = [r["metadata"] for r in rows]; v = [m for m in md if m["reward"] is not None]
    per = collections.defaultdict(lambda: [0, 0])
    for m in v:
        per[m["cls"]][0] += m["outcome"] == "kept"; per[m["cls"]][1] += 1
    return dict(step=step, rollouts=len(md), excluded=len(md) - len(v), reward=_mean([m["reward"] for m in v]),
                kept=_mean([m["outcome"] == "kept" for m in v]), turns=_mean([m.get("turns") for m in v]),
                gen_tokens=_mean([m.get("gen_tokens") for m in v]), ctx_tokens=_mean([m.get("ctx_tokens") for m in v]),
                rollout_seconds_mean=_mean([m.get("total_seconds") for m in md]), outcomes=dict(collections.Counter(m["outcome"] for m in md)),
                kept_by_class={c: f"{k}/{n}" for c, (k, n) in sorted(per.items())})


# ---------------------------------------------------------------- the update: here, or on the trainer machine
def sync(src, dst, *exclude):
    """the only machine-to-machine transfer: rsync over the dedicated ed25519 key (README); compressed, changed files only"""
    subprocess.run(["rsync", "-az", "--partial", *[f"--exclude={x}" for x in exclude], "-e", "ssh " + " ".join(SSH), src, dst], check=True)


def train_update(step, a):
    """one update in its own process (frees the GPU when done). 2machine: rollouts there (training rows only, a few MB), the
    update there, the adapter back (~tens of MB; the optimizer state stays on the trainer)"""
    if os.path.exists(f"{adapter_dir(step)}/update.json"):
        return
    args = ["update", "--step", str(step)] + (["--tiny"] if a.tiny else [])
    if a.mode == "2machine":
        sync(f"{OUT}/rollouts/step-{step:04d}/", f"{TRAINER}:{REMOTE_OUT}/rollouts/step-{step:04d}/", "*.rec.json")
        env = f"CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True START_ADAPTER={START_ADAPTER_REMOTE}"
        subprocess.run(["ssh", *SSH, TRAINER, f"cd ~/rl && {env} {TRAINER_PY} train_rl.py {' '.join(args)}"], check=True)
        part = adapter_dir(step) + ".part"
        sync(f"{TRAINER}:{REMOTE_OUT}/adapters/step-{step:04d}/", part + "/", "optimizer.pt")
        shutil.rmtree(adapter_dir(step), ignore_errors=True); os.replace(part, adapter_dir(step))
    else:
        if a.mode == "1gpu" and not a.replay:
            sleep_server()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if a.tiny else "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        subprocess.run([sys.executable, __file__, *args], check=True, env=env)
        if a.mode == "1gpu" and not a.replay:
            wake_server()


# ---------------------------------------------------------------- the loop
def summarize(step, rows):
    """per-step kept/valid counts by class and model: the fault weighting reads these (resume-safe, small)"""
    c = collections.defaultdict(lambda: [0, 0])
    for m in (r["metadata"] for r in rows if r["metadata"]["reward"] is not None):
        c[f"{m['cls']}|{m['key']}"][0] += m["outcome"] == "kept"; c[f"{m['cls']}|{m['key']}"][1] += 1
    json.dump(c, open(f"{OUT}/rollouts/step-{step:04d}/summary.json", "w"))


def stats_before(step):
    s = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(f"{OUT}/rollouts/step-*/summary.json"):
        if int(f.split("step-")[1][:4]) < step:
            for k, (kept, n) in json.load(open(f)).items():
                s[k][0] += kept; s[k][1] += n
    return dict(s)


def run(a):
    os.makedirs(OUT, exist_ok=True); sf = f"{OUT}/state.json"
    st = json.load(open(sf)) if os.path.exists(sf) else dict(step=0, policy=None)
    overlap = bool(a.overlap)   # off unless asked: the loss has no importance ratio for the one-step-stale samples
    assert not (overlap and a.mode == "1gpu"), "1gpu alternates: the server sleeps during the update, so nothing can overlap"
    policy = "replay" if a.replay else st["policy"] or BASE_NAME
    if a.mode == "2machine":
        sync(f"{HERE}/train_rl.py", f"{TRAINER}:rl/"); sync(f"{HERE}/rollout.py", f"{TRAINER}:rl/")
    if not a.replay:
        if st["policy"] is None and START_ADAPTER:
            hot_load("step-0000", START_ADAPTER); policy = "step-0000"
        elif policy != BASE_NAME:   # after a restart of the server
            hot_load(policy, START_ADAPTER if policy == "step-0000" else adapter_dir(st["step"]))
    pool, pending = cf.ThreadPoolExecutor(1), None

    def finish(p):
        nonlocal policy
        step, fut, rows, info = p; fut.result(); t = time.time(); t0, t1 = info.pop("_t0"), info.pop("_t1")
        if not a.replay:
            new = f"step-{step:04d}"; hot_load(new, adapter_dir(step), drop=policy); policy = new
        row = step_metrics(step, rows) | json.load(open(f"{adapter_dir(step)}/update.json")) | info | dict(
            update_wait_seconds=round(t - t1), step_seconds=round(time.time() - t0), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(json.dumps(row), file=open(f"{OUT}/metrics.jsonl", "a"), flush=True); print(json.dumps(row), flush=True)
        st.update(step=step, policy=None if a.replay else policy); json.dump(st, open(sf + ".tmp", "w")); os.replace(sf + ".tmp", sf)

    for step in range(st["step"] + 1, a.steps + 1):
        t0 = time.time()
        plan = [] if a.replay else plan_step(step, stats_before(step), a.faults)
        rollouts(step, policy, plan, a.group, a.replay, a.selfplay); rows = episodes(step); summarize(step, rows)
        info = dict(policy_used=policy, off_policy_steps=int(pending is not None), rollout_phase_seconds=round(time.time() - t0), _t0=t0)
        if pending:   # the update of the previous step ran while these rollouts were generated
            finish(pending)
        info["_t1"] = time.time()
        pending = (step, pool.submit(train_update, step, a), rows, info)
        if not overlap:
            finish(pending); pending = None
    if pending:
        finish(pending)


# ---------------------------------------------------------------- tests (CPU, no GPU, no server)
def test():
    # advantages: group-normalized, zero-variance and excluded groups dropped
    mk = lambda g, r: dict(metadata=dict(group=g, reward=r))
    A = advantages([mk("a", 0.0), mk("a", 2.0), mk("b", 1.0), mk("b", 1.0), mk("c", None), mk("c", 2.0), mk("d", 0.5), mk("d", None), mk("d", 1.5)])
    assert set(A) == {"a", "d"}, A.keys()
    assert [round(x, 6) for _, x in A["a"]] == [-1.0, 1.0] and [round(x, 6) for _, x in A["d"]] == [-1.0, 1.0]
    assert [x for _, x in advantages([mk("a", 0.0), mk("a", 2.0), mk("a", 1.0)], std_norm=False)["a"]] == [-1.0, 1.0, 0.0]
    print("advantages: ok")
    # masking: identical to the SFT encoder on the real dataset; only assistant tokens trained
    tok, enc = tokenizer()
    rows = [json.loads(l) for l in open(os.path.expanduser("~/dataset_final/train.jsonl"))][:40]
    for r in rows:
        e = encode(r); ref = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=True, add_generation_prompt=False, reasoning_effort="off")
        assert e["input_ids"] == ref
        for i in r["train_on_message_indices"]:
            assert r["messages"][i]["role"] == "assistant" and e["per_msg"][i]
        assert not any(e["per_msg"][i] for i, m in enumerate(r["messages"]) if m["role"] != "assistant")
    print(f"masking: ok on {len(rows)} SFT rows (ids == apply_chat_template, labels only on trained assistant turns)")
    sft = _sft_labels(rows[:10])
    assert all(encode(r)["labels"] == l for r, l in zip(rows[:10], sft)), "labels differ from train_qwen4.encode"
    print("masking: labels identical to ~/train/train_qwen4.py encode() on 10 rows")
    # episodes from real rollouts (if any): encodable, assistant-only labels, sampled tokens == re-encoded tokens
    eps = [json.load(open(f)) for f in glob.glob(f"{HERE}/test/ep/*.json") if not f.endswith(".rec.json")]
    for r in eps:
        e = encode(r); print(f"episode {r['metadata']['cls']} {r['metadata']['key']} {r['metadata']['seed']}#{r['metadata']['sample']}: reward {r['metadata']['reward']}, "
                             f"{len(e['input_ids'])} tokens, {sum(l != -100 for l in e['labels'])} trained, token match {token_match(r, e)}")
    # fault picking: RL seeds only, deterministic per step, weighting moves toward mixed pairs
    f1, f2 = pick_faults(3, 50, {}), pick_faults(3, 50, {})
    assert f1 == f2 and all(SEEDS.start <= s < SEEDS.stop and c in CLASSES and k in KEYS for c, k, s in f1)
    stats = {f"{c}|{k}": [0, 40] for c in CLASSES for k in KEYS}; stats["A3|qwen25-05b"] = [20, 40]
    assert collections.Counter((c, k) for c, k, _ in pick_faults(1, 400, stats))[("A3", "qwen25-05b")] > 25   # uniform would give ~6 of 400
    print("fault picking: ok (seeds 200000-899999 only, deterministic, weighted to mixed success)")
    # fault hashes: rollout.fault_hash(record fault_id) is the dataset's metadata.fault, so the eval-fault list can be matched
    from rollout import fault_hash
    ds = {json.loads(l)["metadata"]["fault"] for l in open(os.path.expanduser("~/dataset_final/train.jsonl"))}
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.expanduser("~/weightsmith_qwen/ds/runs/prod1/*/*.json")))[:400]]
    hits = [fault_hash(r["fault_id"]) in ds for r in recs if r.get("outcome") == "kept" and r.get("fault_id")]
    assert sum(hits) > 0.5 * len(hits), (sum(hits), len(hits))
    print(f"fault hash: {sum(hits)}/{len(hits)} kept production records found in the SFT set by hash (the rest were not packed)")
    print("all tests passed")


def _sft_labels(rows):
    """labels from the SFT script's own encode(), loaded without running its training code"""
    src = open(os.path.expanduser("~/train/train_qwen4.py")).read()
    body = src[src.index("ROLE_TAG ="):src.index("def load(path)")]
    tok, enc = tokenizer(); ns = dict(tok=tok, enc=enc, REASONING_EFFORT="off")
    exec(body, ns); return [ns["encode"](r)["labels"] for r in rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "update", "test"])
    p.add_argument("--step", type=int); p.add_argument("--tiny", action="store_true"); p.add_argument("--replay")
    p.add_argument("--mode", choices=["1gpu", "2gpu", "2machine"], default="1gpu")
    p.add_argument("--selfplay", type=int, default=0, help="self-play groups per step (selfplay.py), on top of the WeightSmith faults")
    p.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=None, help="one-step off-policy (no importance ratio); default off")
    p.add_argument("--steps", type=int, default=STEPS); p.add_argument("--faults", type=int, default=FAULTS); p.add_argument("--group", type=int, default=GROUP)
    p.add_argument("--init-adapter", help="start from this LoRA adapter (e.g. the best SFT or self-play adapter); = START_ADAPTER")
    a = p.parse_args()
    if a.init_adapter:   # the update runs in a child process: pass it on through the environment
        START_ADAPTER = os.environ["START_ADAPTER"] = os.path.abspath(os.path.expanduser(a.init_adapter))
        START_ADAPTER_REMOTE = os.environ.get("START_ADAPTER_REMOTE", START_ADAPTER)
    if a.cmd == "update" and not a.tiny:
        import unsloth  # noqa: F401  (before transformers, as in SFT)
    {"run": run, "update": lambda a: update(a.step, a.tiny), "test": lambda a: test()}[a.cmd](a)
