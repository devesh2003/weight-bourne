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
Run with ~/train/env/bin/python (Unsloth). Start the server first: ~/rl/serve_rl.sh (see README).
rl_next (25 Dec speed changes; docs/kb/rlvr.md "rl_next"; env switches give the old behaviour back):
  - RL_PLANT_REUSE=1: prepares keep their planted folder (rollout.py prepare --keep-plant); this machine's rollouts of the
    group copy it; the step's plant caches are deleted after its rollouts. Remote rollouts (RL_REMOTE) plant their own copy
    (the fault is deterministic by seed: same dir hash, so the same fault_id; run() counts groups whose fault_ids differ)
  - RL_PREP_AHEAD=1 (1gpu): step N+1's faults are prepared while step N's update runs, with the trainer's peak held back
    (rollout.room_ahead, RL_TRAINER_PEAK_GB), starting once the trainer has loaded
  - RL_FIT_MAXLEN=1: the trainer's max_seq_length = the batch's longest row rounded up to FIT_STEP, not MAX_LEN (less
    Unsloth layer offload). MAX_LEN still decides which rows are too long.
  - rollout.py: per-phase GPU reservations and per-phase peak logging (see its docstring)"""
import argparse, collections, concurrent.futures as cf, glob, json, math, os, random, shlex, shutil, statistics, subprocess, sys, time, urllib.request

MODEL = os.path.expanduser("~/models/Qwen4-35B-A3B-FP8")
TINY = os.path.expanduser("~/rl/tiny_qwen4")             # random 4-layer Qwen4 with the real vocab: the --tiny test model
START_ADAPTER = os.environ.get("START_ADAPTER", "")       # e.g. ~/sft3/v3/out/adapters/ckpt-NNNN (the SFT LoRA); "" = base model
OUT = os.path.expanduser(os.environ.get("RL_OUT", "~/rl/out"))
HERE = os.path.dirname(os.path.abspath(__file__))
WS_PY = os.path.expanduser("~/weightsmith_qwen/env/bin/python")   # rollouts run in WeightSmith's own env
VLLM = os.environ.get("RL_VLLM_URL", "http://127.0.0.1:8100")      # serve_rl.sh
BASE_NAME = "qwen4-rl-base"                                         # name serve_rl.sh gives the base model
STEPS, FAULTS, GROUP = 100, 8, 8
WORKERS = int(os.environ.get("RL_WORKERS", 12))   # concurrent episodes; each also waits in core.gpu.reserve for room on GPU 0
SELFPLAY_P, SELFPLAY_S = 4, 4            # per self-play group (--selfplay K groups per step): proposals, solvers per verified proposal
LR, KL_BETA, CLIP = float(os.environ.get("RL_LR", 1e-5)), float(os.environ.get("RL_KL_BETA", 0.02)), 1.0
# KL_BETA > 0: a per-token KL(policy || reference) term in the loss (k3 estimator on the sampled tokens, as DeepSeekMath GRPO),
# NOT in the reward: dead groups and advantages are decided on the task reward alone. Reference = START_ADAPTER (the base model
# if there is none), so the penalty holds RL near the policy it started from. RL_KL_BETA=0 turns it off.
TEMP = float(os.environ.get("RL_TEMPERATURE", 0.7))   # rollout.py samples at this T, untruncated: logprobs = log_softmax(logits / TEMP)
STD_NORM = True                          # GRPO: (r - mean) / max(std, STD_FLOOR) within a group. False: r - mean only (Dr. GRPO)
STD_FLOOR = 0.3                          # a group whose only signal is one small partial credit does not get full weight
GAP_PROBE = int(os.environ.get("RL_GAP_PROBE", 2))   # rows outside the batch (dead groups) scored for logprob_gap only
CHUNK = 1024                             # trained positions per lm_head chunk (full-vocab logits of 30k positions would not fit)
MAX_LEN = 65536                          # longer transcripts get no gradient (rollout.py stops episodes at ~28k prompt tokens)
FIT_MAXLEN = os.environ.get("RL_FIT_MAXLEN", "1") == "1"   # load the trainer with max_seq_length = fit_len(longest row it scores)
FIT_STEP = 4096                          # ... rounded up to this (Unsloth's offload_layers="auto" plans its memory from it)
PLANT_REUSE = os.environ.get("RL_PLANT_REUSE", "1") == "1"   # = rollout.REUSE: prepares keep their plant for the group
PREP_AHEAD = os.environ.get("RL_PREP_AHEAD", "1") == "1"     # 1gpu: prepare the next step's faults during the update
PLANT_DIRS = ["/dev/shm", os.path.expanduser("~/weightsmith_qwen/ds/tmp")]   # where rollout.plant_cache puts them
REMOTE_ENV = ("RL_TEMPERATURE", "RL_RESERVE", "RL_PHASED", "RL_SOLVE_GB", "RL_PEAK_POLL")   # rollout.py settings the remote gets too
WEIGHTING = os.environ.get("RL_WEIGHTING", "mixed")   # "mixed": favor pairs with kept share near 50%; "uniform";
                          # "difficulty": favor pairs where a group is likely mixed (needs RL_PTABLE, see pick_faults)
PTABLE = os.environ.get("RL_PTABLE", "")  # difficulty.py's prior table: base model's p(reward > 0) per class|model
STRETCH, NEAR_SURE, SMOL_CAP = .12, .8, .15   # difficulty: share of p < 0.1 "stretch" faults; p above this is down-weighted;
                          # most smol-17b may get (12+ GB per episode: only 2 fit beside vLLM)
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
for d in ("~/ckpt_eval", os.path.join(HERE, "..", "eval")):   # behavior.py: eval/ here, ~/ckpt_eval on the servers
    sys.path.insert(0, os.path.expanduser(d))
import behavior   # noqa: E402
RL_SEEDS = range(250000, SEEDS.stop)     # 200000-249999 are SFT data (gen_recovery.SEEDS): RL faults start above them


# ---------------------------------------------------------------- advantages
def advantages(rows, std_norm=STD_NORM, floor=STD_FLOOR):
    """{group: [(row, advantage)]} from the task reward (no KL in it); rows with reward None and groups whose rewards are all
    equal are left out (no signal). advantage = (r - mean) / max(std, floor)"""
    by = collections.defaultdict(list)
    for r in rows:
        if r["metadata"]["reward"] is not None:
            m = r["metadata"]; by[m.get("group") or f"{m['cls']}|{m['key']}|{m['seed']}"].append(r)
    out = {}
    for g, rs in by.items():
        x = [r["metadata"]["reward"] for r in rs]
        mu = sum(x) / len(x); sd = (sum((v - mu) ** 2 for v in x) / len(x)) ** .5
        if len(x) >= 2 and sd > 1e-6:
            out[g] = [(r, (v - mu) / (max(sd, floor) if std_norm else 1.0)) for r, v in zip(rs, x)]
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


def encode(row, use_sampled=True):
    """ids + labels: loss only on the trainable segments (assistant bodies, tool calls, <|im_end|>) of the policy's messages.
    use_sampled: a policy turn whose re-encoded tokens differ from the ids vLLM sampled (row["sampled"]; e.g. vLLM strips
    special-token text like '<|im_start|>' from what it returns, so the stored message lacks it) gets the sampled ids in
    place of its trainable span, if that span is one contiguous run. The rest (system, user, tool, role headers) stays
    re-encoded; the span starts after "<|im_start|>assistant\n", where vLLM's generation started. Otherwise the turn stays
    as re-encoded (token_match < 1: the row is dropped, as before)."""
    tok, enc = tokenizer()
    segs = enc.encode(row["messages"], row["tools"], reasoning_effort=REASONING_EFFORT)
    is_start = lambda s: s.allow_special and s.tag.endswith("/role") and s.text.startswith("<|im_start|>")
    roles = [s.tag.split("/")[0] for s in segs if is_start(s)]
    extra = len(roles) - len(row["messages"])
    assert roles[extra:] == [ROLE_TAG[m["role"]] for m in row["messages"]], "message order changed"
    keep, ids, labels, msg, per_msg = set(row["train_on_message_indices"]), [], [], -1, collections.defaultdict(list)
    spans = collections.defaultdict(list)   # message -> [(start, end)] of its trainable segments in ids
    for s in segs:
        msg += is_start(s)
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        on = s.trainable and msg - extra in keep
        if on:
            per_msg[msg - extra] += t; spans[msg - extra].append((len(ids), len(ids) + len(t)))
        ids += t
        labels += t if on else [-100] * len(t)
    sampled, spliced, unspliced, done = row.get("sampled") or [], 0, 0, set()
    if use_sampled and sampled:
        idx = row["train_on_message_indices"]
        for k in sorted(range(min(len(idx), len(sampled))), key=lambda k: -idx[k]):   # from the end: earlier positions stay valid
            i, v = idx[k], sampled[k]
            if not v or per_msg[i] == v:
                continue
            sp = spans[i]
            if not sp or any(sp[j][1] != sp[j + 1][0] for j in range(len(sp) - 1)):
                unspliced += 1; continue
            a, b = sp[0][0], sp[-1][1]; ids[a:b] = v; labels[a:b] = v; per_msg[i] = list(v); spliced += 1; done.add(i)
    turns = [(len(per_msg[i]), i in done) for i in sorted(per_msg)]   # trained tokens per policy turn, in order; spliced?
    return dict(input_ids=ids, labels=labels, per_msg=per_msg, spliced=spliced, unspliced=unspliced, turns=turns)


def token_match(row, e=None):
    """share of assistant turns whose re-encoded trainable tokens are exactly the tokens vLLM sampled (1.0 = fully on-policy)"""
    e = e or encode(row); s = row.get("sampled") or []
    pairs = [(e["per_msg"][i], s[k]) for k, i in enumerate(row["train_on_message_indices"]) if k < len(s) and s[k]]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


# ---------------------------------------------------------------- the update (own process)
def fit_len(n, step=FIT_STEP, cap=MAX_LEN):
    """max_seq_length for a batch whose longest row is n tokens: n rounded up to `step`, at least `step`, at most cap"""
    return min(cap, max(step, -(-int(n) // step) * step))


def load_policy(tiny, adapter, max_len=MAX_LEN):
    import torch
    if tiny:
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        m = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
        m = get_peft_model(m, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none", target_modules=TARGETS))
    else:
        import re
        re._MAXCACHE = max(re._MAXCACHE, 8192)   # the FP8 checkpoint lists 809 modules_to_not_convert patterns; transformers re.match-es
        # each against every module name. Over re's 512-pattern cache every match recompiles: the load sat >8 min there (24 Dec)
        from unsloth import FastLanguageModel
        m, _ = FastLanguageModel.from_pretrained(MODEL, max_seq_length=max_len, load_in_4bit=False, dtype=torch.bfloat16,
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


def logps(m, e, dev, temp=TEMP):
    """log-probabilities at temperature `temp` of the trainable tokens (1-D, in label order): the decoder's last hidden states,
    then lm_head on the trained positions only, in checkpointed chunks (full-vocab logits of every position would not fit)"""
    import torch
    from torch.utils.checkpoint import checkpoint
    base = m.get_base_model() if hasattr(m, "get_base_model") else m
    head = base.get_output_embeddings()
    y = torch.tensor(e["labels"][1:], device=dev); pos = (y != -100).nonzero().squeeze(1)
    h = base.get_decoder()(input_ids=torch.tensor([e["input_ids"]], device=dev)).last_hidden_state[0, :-1]
    def lp(hc, yc):
        return (head(hc).float() / temp).log_softmax(-1).gather(1, yc[:, None]).squeeze(1)
    return torch.cat([checkpoint(lp, h[pos[i:i + CHUNK]], y[pos[i:i + CHUNK]], use_reentrant=False) for i in range(0, len(pos), CHUNK)])


KL_TOKEN_MAX = float(os.environ.get("RL_KL_TOKEN_MAX", 10.0))   # per-token k3 clamp (as verl low_var_kl): one bad token can't swamp a step
MISMATCH_NATS = float(os.environ.get("RL_MISMATCH_NATS", 5.0))   # a trained token whose trainer logprob is this far from vLLM's is left out
MISMATCH_ROW_SHARE = 0.01                                        # ... and a row with more than 1% such tokens is dropped
# 25 Dec: step 13 logged KL 18.5 from one row (KL 293.7) whose KL could be at most 12.6 given vLLM's own sampled logprobs:
# the trainer mis-scored some tokens. Both guards bound the damage of such glitches.


def episode_loss(lp, a, ref=None, beta=None, keep=None):
    """one episode's loss from its trained tokens' logprobs lp: -A x mean(lp), + beta x mean per-token KL(policy || reference)
    (k3 = exp(d) - d - 1, d = ref - lp: >= 0, 0 with zero gradient where the policy is the reference; clamped per token at
    KL_TOKEN_MAX). keep: bool mask of the tokens to use (None = all). Returns (loss, kl)"""
    beta = KL_BETA if beta is None else beta
    if keep is not None:
        lp = lp[keep]
        ref = ref[keep] if ref is not None else None
    loss = -a * lp.mean()
    if ref is None or beta <= 0:
        return loss, None
    d = ref - lp; kl = (d.exp() - d - 1).clamp(max=KL_TOKEN_MAX).mean()
    return loss + beta * kl, kl


def sampled_logprobs(row):
    """vLLM's logprobs of the sampled tokens, in label order (None if any turn lacks them)"""
    s = row.get("sampled_logprobs") or []; idx = row["train_on_message_indices"]
    if len(s) < len(idx) or any(not x or None in x for x in s[:len(idx)]):
        return None
    return [v for x in s[:len(idx)] for v in x]


def update(step, tiny):
    import torch
    t0 = time.time(); rows = episodes(step)
    prev = adapter_dir(step - 1) if step > 1 else START_ADAPTER
    enc, skipped = {}, collections.Counter()   # rl_next: rows are encoded and picked BEFORE the model loads, to size max_seq_length
    for r in rows:
        try:
            e = encode(r)
        except Exception as ex:   # e.g. tool arguments the policy wrote as invalid JSON
            skipped["unencodable"] += 1; print("skip:", repr(ex)[:200]); continue
        if len(e["input_ids"]) > MAX_LEN:   # no gradient, but its reward (0 if stuck) stays in its group's baseline below;
            skipped["too_long"] += 1; continue   # counted in update.json -> metrics.jsonl "skipped"
        enc[id(r)] = e; skipped["spliced_turns"] += e["spliced"]; skipped["spliced_rows"] += e["spliced"] > 0
    rows_all, rows = rows, [r for r in rows if id(r) in enc]
    groups = advantages(rows_all)   # task reward only; group statistics from every rewarded episode, before any is dropped from the batch
    tm = [token_match(r, enc[id(r)]) for r in rows]
    for r, m_ in zip(rows, tm):   # the re-encoded tokens must be the sampled ones, else the gradient is for text the policy didn't write
        if m_ is not None and m_ < 1:
            skipped["token_mismatch"] += 1; enc.pop(id(r))
    if _mean(tm) is not None and _mean(tm) < 0.98:
        print(f"WARNING: step {step}: only {_mean(tm):.3f} of assistant turns re-encode to the sampled tokens", flush=True)
    batch = [(r, a) for g in groups.values() for r, a in g if id(r) in enc]   # a = 0 rows still carry the KL term
    total = sum(sum(l != -100 for l in enc[id(r)]["labels"]) for r, _ in batch)
    probe = [r for r in rows if id(r) in enc and all(id(r) != id(x) for x, _ in batch)][:GAP_PROBE]   # (was picked after the loop: same rows)
    longest = max([len(enc[id(r)]["input_ids"]) for r in [r for r, _ in batch] + probe] or [0])   # every row logps() will see
    seq_len = fit_len(longest) if FIT_MAXLEN else MAX_LEN
    print(f"step {step}: max_seq_length {seq_len} (longest scored row {longest} tokens)", flush=True)
    m = load_policy(tiny, prev if prev and os.path.exists(f"{prev}/adapter_model.safetensors") else None, seq_len)
    dev = "cpu" if tiny else "cuda"; m.train()
    if os.environ.get("RL_TRAINER_READY"):   # prepare_ahead waits for this: Unsloth has planned its layer offload from the
        open(os.environ["RL_TRAINER_READY"], "w").write(str(os.getpid()))   # free memory by now, so prepares can't change the plan
    ref = {}
    if KL_BETA > 0 and batch and (prev or "") != (START_ADAPTER or ""):   # step 1 starts at the reference: KL = 0 exactly
        with torch.no_grad():
            ref = ref_logps(m, [r for r, _ in batch], enc, dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.99), weight_decay=0.0)
    of = f"{prev}/optimizer.pt" if prev else ""
    if of and os.path.exists(of) and prev != START_ADAPTER:
        opt.load_state_dict(torch.load(of))
    loss_sum, obj, kls, gaps, per_row = 0.0, 0.0, [], [], []
    def diag(r, lp, v, kl=None):   # per-row gap; "clean" = tokens up to the end of the first spliced turn, whose context is
        d = (lp.detach().float().cpu() - torch.tensor(v)).abs(); t = enc[id(r)]["turns"]   # exactly what vLLM saw
        n = next((sum(x for x, _ in t[:j + 1]) for j, (_, sp) in enumerate(t) if sp), len(d)); md = r["metadata"]
        per_row.append(dict(g=f"{md.get('cls')}|{md.get('key')}|{md.get('sample')}", n=len(d), gap=round(float(d.mean()), 4),
                            clean_n=n, gap_clean=round(float(d[:n].mean()), 4) if n else None,
                            gap_rest=round(float(d[n:].mean()), 4) if n < len(d) else None, p99=round(float(d.quantile(.99)), 3),
                            spliced=enc[id(r)]["spliced"], kl=None if kl is None else round(kl, 4)))
        return float(d.mean())
    mism = collections.Counter()
    for r, a in batch:   # per episode: mean over its trained tokens; then the mean over episodes (long episodes don't dominate)
        lp = logps(m, enc[id(r)], dev)
        v0 = sampled_logprobs(r); keep = None
        if v0 is not None and len(v0) == lp.numel():   # sampler/trainer mismatch check, per token
            gap = (lp.detach().float() - torch.tensor(v0, device=lp.device)).abs()
            bad = gap > MISMATCH_NATS; nb = int(bad.sum())
            mism["max_gap_x100"] = max(mism["max_gap_x100"], int(100 * float(gap.max())))
            if nb > MISMATCH_ROW_SHARE * lp.numel():
                md = r["metadata"]; mism["rows_dropped"] += 1; mism["tokens"] += nb
                print(f"mismatch: row {md.get('cls')}|{md.get('key')}|{md.get('sample')} dropped ({nb} of {lp.numel()} tokens > {MISMATCH_NATS} nats from vLLM)", flush=True)
                continue
            if nb:
                keep = ~bad; mism["tokens"] += nb; mism["rows_masked"] += 1
        loss, kl = episode_loss(lp, a, ref[id(r)].to(lp.device) if id(r) in ref else None, keep=keep)
        if kl is not None:
            kls.append(kl.item())
        (loss / len(batch)).backward(); loss_sum += loss.item() / len(batch); obj += a * lp.mean().item() / len(batch)
        v = sampled_logprobs(r)   # the policy here is the one vLLM sampled with: its logprobs should equal vLLM's
        if v is not None and len(v) == lp.numel():
            gaps.append(diag(r, lp, v, kl.item() if kl is not None else None))
    with torch.no_grad():   # also check rows of dead groups (no gradient), so a step with few live groups still measures the gap
        for r in probe:
            v = sampled_logprobs(r); lp = logps(m, enc[id(r)], dev)
            if v is not None and len(v) == lp.numel():
                gaps.append(diag(r, lp, v))
    gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP)) if batch else 0.0
    if batch:
        opt.step(); opt.zero_grad(set_to_none=True)
    out = adapter_dir(step); tmp = out + ".tmp"; shutil.rmtree(tmp, ignore_errors=True)
    m.save_pretrained(tmp); torch.save(opt.state_dict(), f"{tmp}/optimizer.pt")
    sds = [statistics.pstdev([r["metadata"]["reward"] for r, _ in g]) for g in groups.values()]
    info = dict(step=step, loss=loss_sum, pg_objective=obj, grad_norm=gn, sequences=len(batch), trained_tokens=int(total),
                kl=_mean(kls), beta_kl=KL_BETA * _mean(kls) if kls else None,   # vs the policy term: mean |advantage| x mean logprob
                adv_abs=_mean([abs(a) for _, a in batch]), group_reward_std=_mean(sds), temperature=TEMP,
                logprob_gap=_mean(gaps), logprob_gap_n=len(gaps),   # mean |trainer - vLLM| logprob per token (0 = exact)
                groups_used=len(groups), skipped=dict(skipped), mismatch=dict(mism), max_seq_length=seq_len, update_seconds=round(time.time() - t0, 1),
                token_match=_mean(tm), seq_tokens=_mean([len(enc[id(r)]["input_ids"]) for r in rows if id(r) in enc]))
    json.dump(per_row, open(f"{tmp}/rows.json", "w"))   # per-row logprob gap / KL diagnostics
    json.dump(info, open(f"{tmp}/update.json", "w")); shutil.rmtree(out, ignore_errors=True); os.replace(tmp, out)   # the step is done once this exists
    print(json.dumps(info), flush=True)


def ref_logps(m, rows, enc, dev):
    """{id(row): per-token logprobs (CPU) under the reference}: START_ADAPTER's weights swapped into the LoRA for the pass
    (adapter off if there is none), then the policy's weights put back"""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    if not START_ADAPTER:
        with m.disable_adapter():
            return {id(r): logps(m, enc[id(r)], dev).cpu() for r in rows}
    from safetensors.torch import load_file
    mine = {k: v.detach().clone() for k, v in get_peft_model_state_dict(m).items()}
    set_peft_model_state_dict(m, load_file(f"{START_ADAPTER}/adapter_model.safetensors"))
    try:
        return {id(r): logps(m, enc[id(r)], dev).cpu() for r in rows}
    finally:
        set_peft_model_state_dict(m, mine)


def episodes(step):
    """the step's training rows, with the RL-only reward rule: an episode stuck in a loop (behavior.py: the same call 3x in a
    row) earns 0, whatever its outcome. Not in rollout.reward, which also scores SFT data."""
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/rollouts/step-{step:04d}/*.json")) if not f.endswith((".rec.json", "plan.json", "summary.json", "weights.json"))]
    for r in rows:
        md = r["metadata"]; md["behavior"] = behavior.metrics(r.get("messages") or [])
        if md["behavior"]["stuck"] and md["reward"] is not None:
            md["reward"] = 0.0
    return rows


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
def difficulty_weights(signal, prior, group=GROUP, prior_n=3):
    """{class|model: share} for the difficulty weighting. p = P(reward > 0) for one rollout: the prior table's p, updated
    with this run's rollouts (signal: {pair: [n reward > 0, n]}, prior_n pseudo-counts). A group of `group` is mixed with
    chance 1 - p^g - (1-p)^g: that is the weight for 0.1 <= p <= NEAR_SURE; above, a quarter of it. Pairs with p < 0.1 share
    STRETCH equally. smol-17b gets at most SMOL_CAP."""
    p = {}
    for c in CLASSES:
        for k in KEYS:
            q = prior.get(f"{c}|{k}", {}).get("p", .2); s, n = signal.get(f"{c}|{k}", [0, 0]); p[f"{c}|{k}"] = (s + prior_n * q) / (n + prior_n)
    mix = {x: 1 - v ** group - (1 - v) ** group for x, v in p.items()}
    core = {x: mix[x] * (.25 if p[x] > NEAR_SURE else 1) for x in p if p[x] >= .1}; hard = [x for x in p if p[x] < .1]
    tc = sum(core.values()) or 1; sh = STRETCH if hard and core else (1.0 if hard else 0.0)
    w = {x: (1 - sh) * v / tc for x, v in core.items()} | {x: sh / len(hard) for x in hard}
    smol = sum(v for x, v in w.items() if x.endswith("|smol-17b"))
    if smol > SMOL_CAP:
        rest = 1 - smol; w = {x: v * (SMOL_CAP / smol if x.endswith("|smol-17b") else (1 - SMOL_CAP) / rest) for x, v in w.items()}
    return w, p


def signal_before(step):
    """{class|model: [rollouts with reward > 0, rollouts scored]} over this run's steps before `step`"""
    s = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(f"{OUT}/rollouts/step-*/*_*_*_*.json"):
        if int(f.split("step-")[1][:4]) < step and not f.endswith((".rec.json", "plan.json", "summary.json", "weights.json")):
            m = json.load(open(f))["metadata"]
            if m.get("reward") is not None:
                s[f"{m['cls']}|{m['key']}"][0] += m["reward"] > 0; s[f"{m['cls']}|{m['key']}"][1] += 1
    return dict(s)


def pick_faults(step, n, stats, weighting=WEIGHTING, signal=None, prior=None):
    """n (cls, key, seed) for this step. mixed: weight 0.1 + 4p(1-p), p = kept share so far (prior 1/2).
    difficulty: difficulty_weights(signal, prior)"""
    rng = random.Random(f"rl-step-{step}"); pairs = [(c, k) for c in CLASSES for k in KEYS]
    if weighting == "difficulty":
        dw = difficulty_weights(signal or {}, prior or {})[0]; ws = [dw[f"{c}|{k}"] for c, k in pairs]
    else:
        def w(c, k):
            if weighting == "uniform": return 1.0
            kept, tot = stats.get(f"{c}|{k}", [0, 0]); p = (kept + .5) / (tot + 1); return .1 + 4 * p * (1 - p)
        ws = [w(c, k) for c, k in pairs]
    return [(*rng.choices(pairs, ws)[0], rng.randrange(RL_SEEDS.start, RL_SEEDS.stop)) for _ in range(n)]


REMOTE = os.environ.get("RL_REMOTE", "")                      # e.g. ubuntu@<rollout-host>: extra sandboxes there (25 Dec: H100 #2)
REMOTE_WORKERS = int(os.environ.get("RL_REMOTE_WORKERS", 12))  # concurrent episodes there; its core.gpu.reserve throttles them
REMOTE_SSH = ["-i", os.path.expanduser("~/.ssh/rl2_ed25519"), "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15",
              "-o", "ServerAliveCountMax=4"]                   # dedicated key, accepted only from this machine
REMOTE_VLLM = "http://127.0.0.1:18100"                        # this machine's vLLM, through the tunnel (~/tun2.sh, tmux tun2)


def sync_remote():
    """the rollout code there = the code here (~/rl3 on the remote)"""
    subprocess.run(["rsync", "-a", "--include=*.py", "--exclude=*", "-e", "ssh " + " ".join(REMOTE_SSH), f"{HERE}/", f"{REMOTE}:rl3/"],
                   check=True, timeout=120)


def ws_remote(args, out, timeout=3600):
    """one `rollout.py one` on REMOTE, its episode files copied back next to `out`. None on any failure (the caller retries here)"""
    import shlex
    rd = f"/tmp/rl3/{os.path.basename(os.path.dirname(out))}"; rout = f"{rd}/{os.path.basename(out)}"
    a = " ".join(shlex.quote(rout if x == out else x) for x in args)
    env = "".join(f"{k}={shlex.quote(os.environ[k])} " for k in REMOTE_ENV if k in os.environ)   # rl_next: same settings there
    cmd = (f"mkdir -p {rd} && cd ~/weightsmith_qwen/ds && {env}RL_PLANT_REUSE=0 RL_VLLM_URL={REMOTE_VLLM} CUDA_VISIBLE_DEVICES=0 "
           f"timeout {timeout} ../env/bin/python ~/rl3/rollout.py {a}")   # RL_PLANT_REUSE=0: it plants its own copy (no cache there)
    try:
        r = subprocess.run(["ssh", *REMOTE_SSH, REMOTE, cmd], capture_output=True, text=True, timeout=timeout + 300)
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else None
        if not line:   # log why, so remote failures can be fixed (25 Dec: 3 of step 20's remote jobs fell back with no trace)
            print(f"remote: {os.path.basename(out)} exit {r.returncode}: " + " | ".join((r.stderr or "").strip().splitlines()[-4:])[-600:], flush=True)
            return None
        base = rout[:-len(".json")]
        c = subprocess.run(["rsync", "-a", "-e", "ssh " + " ".join(REMOTE_SSH), f"{REMOTE}:{base}.json", f"{REMOTE}:{base}.rec.json",
                            os.path.dirname(out) + "/"], capture_output=True, timeout=600)
        if c.returncode != 0 or not os.path.exists(out):
            print(f"remote: {os.path.basename(out)} copy-back failed: {(c.stderr or b'')[-300:]!r}", flush=True); return None
        return line
    except Exception as ex:
        print("remote:", repr(ex)[:200], flush=True); return None


def ws(args, timeout=3600, env=None):
    r = subprocess.run(["timeout", str(timeout), WS_PY, f"{HERE}/rollout.py", *args], capture_output=True, text=True,
                       env={**os.environ, "RL_VLLM_URL": VLLM, "CUDA_VISIBLE_DEVICES": "0", **(env or {})})
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else None


def plant_dirs(fault=None):
    """plant caches (rollout.plant_cache) of one (cls, key, seed), or all of them, incl. half-built ones"""
    pat = "rl_plant_" + ("_".join(map(str, fault)) if fault else "*")
    return [p for d in PLANT_DIRS for p in glob.glob(f"{d}/{pat}") + glob.glob(f"{d}/{pat}.tmp*")]


def drop_plants(keep=()):
    """delete every plant cache except those of the faults in keep"""
    mine = {p for f in keep for p in plant_dirs(tuple(f))}
    for p in plant_dirs():
        if p not in mine:
            shutil.rmtree(p, ignore_errors=True)


def plan_step(step, stats, n_faults, env=None):
    """faults for a step, weak ones replaced (each planted and scored once; that also caches the faulty scores for the group).
    rl_next: with PLANT_REUSE the prepares keep their planted folder for the group's rollouts; unused ones are deleted.
    env: extra environment for the prepares (the prepare-ahead flag)"""

    f = f"{OUT}/rollouts/step-{step:04d}/plan.json"
    if os.path.exists(f):
        return json.load(open(f))
    plan, tries = [], 0; kw = {}
    if WEIGHTING == "difficulty":
        kw = dict(signal=signal_before(step), prior=json.load(open(os.path.expanduser(PTABLE)))["cells"])
        w, p = difficulty_weights(kw["signal"], kw["prior"]); os.makedirs(os.path.dirname(f), exist_ok=True)
        json.dump(dict(weights=w, p=p, signal=kw["signal"]), open(f"{os.path.dirname(f)}/weights.json", "w"), indent=1)
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        while len(plan) < n_faults and tries < 4:
            cand = pick_faults(step * 10 + tries, 2 * (n_faults - len(plan)), stats, **kw)
            keep = ["--keep-plant"] if PLANT_REUSE else []
            res = list(ex.map(lambda j: (j, ws(["prepare", "--cls", j[0], "--model", j[1], "--seed", str(j[2]), *keep], env=env)), cand))
            plan += [j for j, o in res if o and json.loads(o)["outcome"] == "prepared"][: n_faults - len(plan)]; tries += 1
            for j, o in res:   # prepared but not needed (or failed): its plant cache would only take memory
                if tuple(j) not in {tuple(x) for x in plan}:
                    for p in plant_dirs(tuple(j)):
                        shutil.rmtree(p, ignore_errors=True)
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
    remote = bool(REMOTE)
    if remote:
        try:
            sync_remote()
        except Exception as ex:
            print("remote off for this step:", repr(ex)[:200], flush=True); remote = False
    import queue, threading
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    def run(j, where):
        c, k, s, g = j; out = f"{d}/{c}_{k}_{s}_{g}.json"
        args = ["one", "--policy", policy, "--cls", c, "--model", k, "--seed", str(s), "--sample", str(g), "--out", out]
        o = ws_remote(args, out) if where == "remote" else None
        if where == "remote" and o is None:
            where = "local-retry"
        if o is None:
            o = ws(args)
        print(time.strftime("%H:%M"), f"step {step}", c, k, s, g, f"[{where}]", o, flush=True)
    def worker(where):   # local and remote workers pull from one queue: the faster host takes more episodes
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            run(j, where)
    def go(j):
        run(j, "local")
    def sp(i):   # a self-play group: proposals on one healthy model + solvers on each verified fault (selfplay.py)
        rng = random.Random(f"sp-step-{step}-{i}"); k, s = rng.choice(KEYS), rng.randrange(RL_SEEDS.start, RL_SEEDS.stop)
        if not glob.glob(f"{d}/propose_{k}_{s}_*.json"):
            subprocess.run(["timeout", "7200", WS_PY, f"{HERE}/selfplay.py", "cycle", "--policy", policy, "--model", k, "--seed", str(s), "--proposals",
                            str(SELFPLAY_P), "--solvers", str(SELFPLAY_S), "--workers", str(max(1, WORKERS // 2)), "--out", d],
                           env={**os.environ, "RL_VLLM_URL": VLLM, "CUDA_VISIBLE_DEVICES": "0"}, capture_output=True)
    nl, nr = WORKERS, REMOTE_WORKERS   # {OUT}/workers.json {"local": n, "remote": n}, read every step: tune without a restart
    try:
        w = json.load(open(f"{OUT}/workers.json")); nl, nr = int(w.get("local", nl)), int(w.get("remote", nr))
    except FileNotFoundError:
        pass
    except Exception as ex:
        print("workers.json ignored:", repr(ex)[:120], flush=True)
    print(f"step {step}: {len(jobs)} episodes, workers local {nl} remote {nr if remote else 0}", flush=True)
    # local workers beyond what this GPU can run beside vLLM only hold jobs while they wait in core.gpu.reserve
    ts = [threading.Thread(target=worker, args=("local",)) for _ in range(max(1, nl))]
    ts += [threading.Thread(target=worker, args=("remote",)) for _ in range(nr if remote else 0)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(sp, range(selfplay)))


def step_metrics(step, rows):
    md = [r["metadata"] for r in rows]; v = [m for m in md if m["reward"] is not None]
    per = collections.defaultdict(lambda: [0, 0])
    for m in v:
        per[m["cls"]][0] += m["outcome"] == "kept"; per[m["cls"]][1] += 1
    b = behavior.summary([m["behavior"] for m in v])   # loops: the collapse SFT v1 showed (stuck episodes get reward 0)
    fix = [m for m in v if m.get("gate") == "match"]   # fixable faults (E1: nothing wrong, E2: honest limit)
    by = collections.defaultdict(list)
    for m in v:
        by[m["group"]].append(m)
    rate = {g: sum(x["outcome"] == "kept" for x in ms) / len(ms) for g, ms in by.items()}
    tt = tool_tokens([r for r in rows if r["metadata"]["reward"] is not None])
    return dict(step=step, rollouts=len(md), excluded=len(md) - len(v), reward=_mean([m["reward"] for m in v]),
                stuck=b.get("stuck"), repeat_rate=b.get("repeat_rate"), near_repeat_rate=b.get("near_repeat_rate"),
                calls_per_episode=b.get("calls"), tool_tokens_per_call=_mean(tt), tool_tokens_max=max(tt) if tt else None,
                no_edit_on_fixable=_mean([m.get("changed") is False for m in fix if m.get("changed") is not None]),
                partial_only=_mean([(m["reward"] or 0) > 0 and m["outcome"] != "kept" for m in v]),
                negative_reward=_mean([m["reward"] < 0 for m in v]),
                fault_kept_rate=_mean(list(rate.values())), faults_any_kept=_mean([x > 0 for x in rate.values()]),
                faults_all_kept=_mean([x == 1 for x in rate.values()]),
                dead_groups=sum(len({x["reward"] for x in ms}) < 2 for ms in by.values()), groups=len(by),
                kept=_mean([m["outcome"] == "kept" for m in v]), turns=_mean([m.get("turns") for m in v]),
                gen_tokens=_mean([m.get("gen_tokens") for m in v]), ctx_tokens=_mean([m.get("ctx_tokens") for m in v]),
                rollout_seconds_mean=_mean([m.get("total_seconds") for m in md]), outcomes=dict(collections.Counter(m["outcome"] for m in md)),
                kept_by_class={c: f"{k}/{n}" for c, (k, n) in sorted(per.items())})


def tool_tokens(rows):
    """token count of every tool output (the Qwen4 tokenizer; [] where it is not available, e.g. CPU tests without the model)"""
    try:
        tok, _ = tokenizer()
    except Exception:
        return []
    return [len(tok.tokenize_segment(str(m.get("content") or ""), allow_special=False)) for r in rows for m in r.get("messages") or []
            if m.get("role") == "tool"]


# ---------------------------------------------------------------- the update: here, or on the trainer machine
def sync(src, dst, *exclude):
    """the only machine-to-machine transfer: rsync over the dedicated ed25519 key (README); compressed, changed files only"""
    subprocess.run(["rsync", "-az", "--partial", *[f"--exclude={x}" for x in exclude], "-e", "ssh " + " ".join(SSH), src, dst], check=True)


AHEAD = {}   # step -> Future of plan_step(step) started during the previous step's update


def prepare_ahead(step, a):
    """start plan_step(step) in the background while vLLM sleeps for step - 1's update (1gpu). The prepares see the flag
    file and admit themselves with rollout.room_ahead (the trainer's RL_TRAINER_PEAK_GB held back); the flag goes before
    vLLM wakes, after which they use core.gpu's rule. Returns the flag path (None: not started)."""
    if not (PREP_AHEAD and a.mode == "1gpu" and not a.replay and step <= a.steps) or step in AHEAD \
            or os.path.exists(f"{OUT}/rollouts/step-{step:04d}/plan.json"):
        return None
    flag = f"/dev/shm/rl_prep_ahead_{os.getpid()}"; open(flag, "w").write(str(step)); ready = flag + ".trainer_ready"
    def go(stats):   # wait until the trainer has loaded (its offload plan reads the free memory) or the update is over
        while os.path.exists(flag) and not os.path.exists(ready):
            time.sleep(5)
        return plan_step(step, stats, a.faults, {"RL_PREP_AHEAD_FLAG": flag})
    AHEAD[step] = cf.ThreadPoolExecutor(1).submit(go, stats_before(step))
    print(time.strftime("%H:%M"), f"preparing step {step}'s faults during step {step - 1}'s update", flush=True)
    return flag


def take_plan(step, a):
    """step's plan: the one prepared ahead if that worked, else plan_step now (as before)"""
    fut = AHEAD.pop(step, None)
    if fut is not None:
        try:
            return fut.result()
        except BaseException as e:   # incl. plan_step's SystemExit: retried in the foreground, which raises it for real
            print(f"step {step}: preparing ahead failed ({e!r}); preparing now", flush=True)
    return plan_step(step, stats_before(step), a.faults)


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
        flag = None
        if a.mode == "1gpu" and not a.replay:
            sleep_server(); flag = prepare_ahead(step + 1, a)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if a.tiny else "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        if flag:
            env["RL_TRAINER_READY"] = flag + ".trainer_ready"
        try:
            for attempt in (1, 2):   # 25 Dec Xid 43 audit: all 3 mid-update crashes (steps 10, 15, 18) passed on rerun; retry once here
                try:            # instead of losing ~8-11 min to the watcher. A fresh process clears CUDA's sticky error.
                    subprocess.run([sys.executable, __file__, *args], check=True, env=env); break
                except subprocess.CalledProcessError as ex:
                    if attempt == 2:
                        raise
                    print(f"{time.strftime('%H:%M')} update step {step} failed (exit {ex.returncode}): retrying once", flush=True)
                    time.sleep(30)
        finally:   # a failed update must not leave the server asleep
            if flag:   # before the wake: prepares not yet admitted go back to core.gpu's rule (vLLM counted)
                for f in (flag, flag + ".trainer_ready"):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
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
        for f in (f"{HERE}/train_rl.py", f"{HERE}/rollout.py", behavior.__file__):   # the update needs all three
            sync(f, f"{TRAINER}:rl/")
    if not a.replay:
        if a.mode == "1gpu":   # a crash during an update leaves the server asleep: rollouts against it would all be server errors
            wake_server()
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
        plan = [] if a.replay else take_plan(step, a)
        rollouts(step, policy, plan, a.group, a.replay, a.selfplay)
        if not a.replay:
            drop_plants()   # the step's rollouts are done (nothing is prepared ahead yet at this point)
        rows = episodes(step); summarize(step, rows)
        fids = collections.defaultdict(set)   # a group run on two hosts: each planted its own copy; the same fault = the same id
        for r in rows:
            if r["metadata"].get("fault_id"):
                fids[r["metadata"].get("group")].add(r["metadata"]["fault_id"])
        if any(len(v) > 1 for v in fids.values()):
            print(f"WARNING: step {step}: groups with more than one fault_id (hosts planted differently): "
                  f"{[g for g, v in fids.items() if len(v) > 1]}", flush=True)
        info = dict(policy_used=policy, off_policy_steps=int(pending is not None), rollout_phase_seconds=round(time.time() - t0), _t0=t0,
                    rollout_hosts=dict(collections.Counter(r["metadata"].get("host") or "?" for r in rows)),
                    groups_fault_id_differs=sum(len(v) > 1 for v in fids.values()))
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
    # sampled ids replace a policy turn whose re-encoded tokens differ (vLLM strips special-token text from what it returns)
    r = json.loads(json.dumps(rows[0])); e0 = encode(r, use_sampled=False); idx = r["train_on_message_indices"]
    im = tok.convert_tokens_to_ids("<|im_start|>"); v = list(e0["per_msg"][idx[0]]); v.insert(len(v) // 2, im)
    r["sampled"] = [v] + [list(e0["per_msg"][i]) for i in idx[1:]] + [None]
    e1 = encode(r); assert e1["spliced"] == 1 and e1["unspliced"] == 0 and token_match(r, e1) == 1.0 and token_match(r, e0) < 1
    assert len(e1["input_ids"]) == len(e0["input_ids"]) + 1 and im in [t for t, l in zip(e1["input_ids"], e1["labels"]) if l != -100]
    n0 = [t for t, l in zip(e0["input_ids"], e0["labels"]) if l == -100]; n1 = [t for t, l in zip(e1["input_ids"], e1["labels"]) if l == -100]
    assert n0 == n1, "non-policy tokens changed"
    assert [t for t, l in zip(e1["input_ids"], e1["labels"]) if l != -100] == [t for i in idx for t in e1["per_msg"][i]]
    r["sampled"] = [list(e0["per_msg"][i]) for i in idx]; assert encode(r)["input_ids"] == e0["input_ids"] and encode(r)["spliced"] == 0
    print("sampled ids: a differing policy turn is spliced in; untouched turns and non-policy tokens unchanged")
    # episodes from real rollouts (if any): encodable, assistant-only labels, sampled tokens == re-encoded tokens
    eps = [json.load(open(f)) for f in glob.glob(f"{HERE}/test/ep/*.json") if not f.endswith(".rec.json")]
    for r in eps:
        e = encode(r); print(f"episode {r['metadata']['cls']} {r['metadata']['key']} {r['metadata']['seed']}#{r['metadata']['sample']}: reward {r['metadata']['reward']}, "
                             f"{len(e['input_ids'])} tokens, {sum(l != -100 for l in e['labels'])} trained, token match {token_match(r, e)}")
    # fault picking: RL seeds only, deterministic per step, weighting moves toward mixed pairs
    f1, f2 = pick_faults(3, 50, {}), pick_faults(3, 50, {})
    assert f1 == f2 and all(RL_SEEDS.start <= s < RL_SEEDS.stop and c in CLASSES and k in KEYS for c, k, s in f1)
    stats = {f"{c}|{k}": [0, 40] for c in CLASSES for k in KEYS}; stats["A3|qwen25-05b"] = [20, 40]
    assert collections.Counter((c, k) for c, k, _ in pick_faults(1, 400, stats))[("A3", "qwen25-05b")] > 25   # uniform would give ~6 of 400
    prior = {f"{c}|{k}": dict(p=.01 if c in ("A6", "A7") else .95 if c == "E1" else .4) for c in CLASSES for k in KEYS}
    w, p = difficulty_weights({}, prior); assert abs(sum(w.values()) - 1) < 1e-9
    assert abs(sum(v for x, v in w.items() if x.split("|")[0] in ("A6", "A7")) - STRETCH) < 1e-9   # stretch share kept
    assert sum(v for x, v in w.items() if x.endswith("|smol-17b")) <= SMOL_CAP + 1e-9
    assert w["E1|qwen25-05b"] < w["A3|qwen25-05b"] / 3                                              # near-certain down-weighted
    w2, p2 = difficulty_weights({"A3|qwen25-05b": [0, 40]}, prior); assert p2["A3|qwen25-05b"] < .1 and w2["A3|qwen25-05b"] < w["A3|qwen25-05b"]
    picks = pick_faults(1, 400, {}, "difficulty", {}, prior); assert all(RL_SEEDS.start <= s < RL_SEEDS.stop for *_, s in picks)
    print("fault picking: ok (seeds 250000-899999 only, deterministic, weighted to mixed success)")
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
