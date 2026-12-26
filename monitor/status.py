"""Prints one JSON snapshot of this machine's runs: GPU, SFT training, WeightBench, checkpoint eval, RL.
Standard library only, read-only: monitor.py pipes it over ssh (`ssh host python3 - < status.py`), nothing is installed."""
import collections, sys, glob, json, os, re, subprocess, time, urllib.request

H = os.path.expanduser("~")
MODEL = "qwen4-35b-a3b"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def tail(path, n=12, size=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - size))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    lines = [l for l in re.split(r"[\r\n]+", text) if l.strip()]
    return lines[-n:]


def jsonl(path):
    try:
        return [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        return []


def gpu():
    q = sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits")
    if not q:
        return None
    name, util, used, total = [x.strip() for x in q.split("\n")[0].split(",")]
    return dict(name=name, util=int(util), used_gb=round(int(used) / 1024, 1), total_gb=round(int(total) / 1024, 1))


RUNS = [("SFT v3", "sft3/v3/train.log", "sft3/v3/out"), ("SFT v2", "sft2/v2/train.log", "sft2/v2/out"), ("SFT v1", "train/train.log", "train/out")]


def training():                # the most recent training run on this machine
    have = [(os.path.getmtime(f"{H}/{l}"), n, f"{H}/{l}", f"{H}/{o}") for n, l, o in RUNS if os.path.exists(f"{H}/{l}")]
    if not have:
        return None
    _, run, log, d = max(have)
    lines = tail(log, 3000, 3_000_000)
    bars = [m for l in lines for m in re.finditer(r"(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.?]+)\s*(s/it|it/s)", l)]
    total = [int(m.group(1)) for l in lines for m in [re.search(r"Total steps = (\d+)", l)] if m]
    most = total[-1] if total else max((int(m.group(2)) for m in bars), default=0)   # the training bar, not eval/tokenize bars
    prog = next((m for m in reversed(bars) if int(m.group(2)) == most), None)
    losses = [json.loads(m.group(0).replace("'", '"')) for l in lines for m in [re.search(r"\{'loss'.*?\}", l)] if m][-1:]
    return dict(run=run, running="train" in sh("tmux ls -F '#S'").split("\n"),
                step=int(prog.group(1)) if prog else None, steps=int(prog.group(2)) if prog else None,
                elapsed=prog.group(3) if prog else None, remaining=prog.group(4) if prog else None,
                rate=(prog.group(5) + " " + prog.group(6)) if prog else None,
                last_loss=losses[-1] if losses else None,
                metrics=jsonl(f"{d}/metrics.jsonl"),
                adapters=sorted(os.path.basename(p) for p in glob.glob(f"{d}/adapters/ckpt-*")),
                log=[l[-220:] for l in lines[-8:]])


def bench():
    log = f"{H}/weightbench/run-logs/run.log"
    if not os.path.exists(log):
        return None
    tasks = {}
    for l in open(log, errors="replace"):
        m = re.match(r"\w+ (\d\d:\d\d)\s+(start|done|FAILED)\s+(\S+)\s+(\S+)\s*(.*)", l.strip())
        if not m or m.group(4) != MODEL:
            continue
        t, ev, task, _, rest = m.groups()
        if ev == "start":
            tasks[task] = dict(state="running", since=t)
        elif ev == "done":
            score = float(rest.split()[0])
            flagged = "counts as 0" in rest
            tasks[task] = dict(state="done", at=t, raw=score, score=0.0 if flagged or "no valid" in rest else score,
                               note=re.sub(r"\s*\(waited.*?\)|\s*\[\d+ waiting\]", "", rest.split(None, 2)[2] if len(rest.split()) > 2 else ""))
        else:
            tasks[task] = dict(state="failed", at=t, note=rest[:160])
    allt = open(f"{H}/weightbench/all_tasks.txt").read().split() if os.path.exists(f"{H}/weightbench/all_tasks.txt") else []
    for t in allt:
        tasks.setdefault(t, dict(state="queued"))
    vllm = None
    try:
        txt = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5).read().decode()
        g = lambda k: next((float(l.split()[-1]) for l in txt.split("\n") if l.startswith(f"vllm:{k}{{")), None)
        vllm = dict(running=g("num_requests_running"), waiting=g("num_requests_waiting"), kv=g("kv_cache_usage_perc"))
    except Exception:
        pass
    return dict(tasks=tasks, total=len(allt) or len(tasks), running_session="wb" in sh("tmux ls -F '#S'").split("\n"),
                vllm=vllm, log=[l[-200:] for l in tail(log, 6)])


def ckpt_eval():               # scored with ~/ckpt_eval/score.py: A+B repair rate, same faults for every model
    r = f"{H}/ckpt_eval/runs"
    if not os.path.isdir(r):
        return None
    sys.path.insert(0, f"{H}/ckpt_eval")
    try:
        import score
    except ImportError:
        return None
    w, out = score.weak(), {}
    for name in sorted(os.listdir(r)):
        if name.startswith(("_", "smoke")):
            continue
        s, h = score.score(name, w), score.score(name, w, "report")
        out[name] = dict(attempts=len(glob.glob(f"{r}/{name}/*.json")), kept=s["ab_kept"], scored=s["ab_n"],
                         report=[h["ab_kept"], h["ab_n"]], e1=s["e1"], e2=s["e2"], infra=s["infra"],
                         behaviour=score.behaviour(name) if hasattr(score, "behaviour") else None)
    jobs = f"{H}/ckpt_eval/jobs.json"
    return dict(models=out, weak=len(w), eval_set=len(json.load(open(jobs))) if os.path.exists(jobs) else None)


RL_RUNS = [("rl", "Plain RL: base → step 16 → 32", ("rl_next", "rl")), ("rl_sft", "RL from SFT v3", ("rl_sft",))]
RL_KEYS = ("step", "time", "reward", "kept", "stuck", "repeat_rate", "near_repeat_rate", "dead_groups", "groups", "rollouts", "kl",
           "grad_norm", "step_seconds", "update_seconds", "rollout_phase_seconds", "rollout_hosts", "kept_by_class", "mismatch",
           "faults_any_kept", "fault_kept_rate")


def nice(h):                   # rollout hosts by role, not hostname: this machine, or the sandbox machine (#2)
    me = os.uname().nodename
    return {("this machine" if n == me else "#2 sandboxes"): v for n, v in (h or {}).items()} or None


def rl():                      # 25 Dec: every RL run on this machine (~/rl/out/pilot, ~/rl_sft/out/pilot) and the step in progress
    procs = {}
    for pid in sh("pgrep -f '[t]rain_rl.py run'").split():
        try:
            procs[pid] = (os.path.basename(os.readlink(f"/proc/{pid}/cwd")), open(f"/proc/{pid}/cmdline").read().split("\0"))
        except OSError:
            pass
    runs = []
    for top, label, cwds in RL_RUNS:
        d = f"{H}/{top}/out/pilot"
        rows = jsonl(f"{d}/metrics.jsonl")
        if not rows:
            continue
        try:
            stj = json.load(open(f"{d}/state.json")); since = time.time() - os.path.getmtime(f"{d}/state.json")
        except (OSError, ValueError):
            stj, since = {}, None
        mine = [a for c, a in procs.values() if c in cwds]
        arg = lambda k, dflt: next((int(a[i + 1]) for a in mine for i, x in enumerate(a[:-1]) if x == k), dflt)
        cur = (stj.get("step") or 0) + 1
        rd = f"{d}/rollouts/step-{cur:04d}"
        done = len([f for f in glob.glob(f"{rd}/*_[0-9]*.json") if not f.endswith(".rec.json")]) if os.path.isdir(rd) else 0
        runs.append(dict(label=label, dir=f"~/{top}/out/pilot", running=bool(mine), steps=arg("--steps", None),
                         planned=arg("--faults", 0) * arg("--group", 0) or None, current=cur, current_done=done,
                         current_seconds=since, metrics=[dict({k: r.get(k) for k in RL_KEYS}, rollout_hosts=nice(r.get("rollout_hosts"))) for r in rows[-60:]]))
    return runs or None


STAGES = [("eval_sft", "checkpoint eval"), ("pick", "pick best"), ("selfplay", "self-play"), ("filter", "keep good episodes"),
          ("sft2", "SFT on them"), ("eval_sft2", "eval"), ("rl", "RLVR")]


def pipeline():                # rl/pipeline.sh: stage markers, self-play counts, filter stats, SFT-2 metrics
    o = f"{H}/rl/out"
    if not os.path.exists(f"{o}/pipeline.log"):
        return None
    done = [k for k, _ in STAGES if os.path.exists(f"{o}/{k}.done")]
    eps = jsonl(f"{o}/selfplay/episodes.jsonl")
    sp = dict(episodes=len(eps), solver=sum(e.get("role") == "solver" for e in eps),
              solver_kept=sum(e.get("role") == "solver" and e.get("outcome") == "kept" for e in eps),
              proposer=sum(e.get("role") == "proposer" for e in eps),
              verified=sum(e.get("role") == "proposer" and bool(e.get("verified")) for e in eps)) if eps else None
    rd = lambda f: open(f).read().strip() if os.path.exists(f) else None
    return dict(stages=[dict(key=k, name=n, done=k in done) for k, n in STAGES],
                running=bool(sh("tmux ls -F '#S'").count("pipeline")), best=rd(f"{o}/best_sft.txt"), selfplay=sp,
                filter=json.load(open(f"{o}/selfplay_sft/stats.json")) if os.path.exists(f"{o}/selfplay_sft/stats.json") else None,
                sft2=jsonl(f"{o}/sft2/metrics.jsonl")[-100:], log=tail(f"{o}/pipeline.log", 8))


def sft2():                    # SFT v2 data generation (rl/gen_recovery.py) and the data gate (sft/audit_data.py)
    d = f"{H}/sft2/gen/eps"
    if not os.path.isdir(d):
        return None
    now, eps = time.time(), []
    for f in glob.glob(f"{d}/*.json"):
        try:
            e = json.load(open(f))
        except ValueError:
            continue
        md = e.get("metadata") or {}
        eps.append(dict(mode=(e.get("plan") or {}).get("mode"), outcome=md.get("outcome"), recent=now - os.path.getmtime(f) < 1800,
                        handoff=bool((e.get("handoff") or {}).get("turn") is not None), resamples=e.get("loop_resamples", 0)))
    by = lambda k: dict(collections.Counter(x[k] for x in eps))
    gate = tail(f"{H}/sft2/audit.log", 16) if os.path.exists(f"{H}/sft2/audit.log") else None
    return dict(episodes=len(eps), planned=1200, kept=sum(x["outcome"] == "kept" for x in eps), by_mode=by("mode"), by_outcome=by("outcome"),
                last_30min=sum(x["recent"] for x in eps), handoffs=sum(x["handoff"] for x in eps), loop_resamples=sum(x["resamples"] for x in eps),
                running=bool(sh("pgrep -f 'gen_recovery[.]py run.*sft2/gen'")), gate=gate, log=tail(f"{H}/sft2/gen.log", 6))


def sft3():                    # SFT v3 data: guided generation (hints from WeightSmith's solve(), the base model writes every turn)
    d = f"{H}/sft3/gen/eps"
    if not os.path.isdir(d):
        return None
    now, by = time.time(), collections.defaultdict(collections.Counter)
    for f in glob.glob(f"{d}/*.json"):
        try:
            e = json.load(open(f))
        except ValueError:
            continue
        m, o, g = (e.get("plan") or {}).get("mode"), (e.get("metadata") or {}).get("outcome"), e.get("guide") or {}
        c = by[m]; c["episodes"] += 1; c["kept"] += o == "kept"; c["last_30min"] += now - os.path.getmtime(f) < 1800
        c["guided"] += bool(g.get("used")); c["escalated"] += g.get("escalated_at") is not None; c["leak_resamples"] += e.get("leak_resamples", 0)
        c["abandoned"] += o == "abandoned"
    gate = tail(f"{H}/sft3/v3/audit.log", 16) if os.path.exists(f"{H}/sft3/v3/audit.log") else None
    return dict(planned=1200, by_mode={k: dict(v) for k, v in by.items()}, running=bool(sh("pgrep -f 'gen_recovery[.]py run.*sft3/gen'")),
                gate=gate, log=tail(f"{H}/sft3/gen.log", 6))


up = float(open("/proc/uptime").read().split()[0])
print(json.dumps(dict(time=time.strftime("%H:%M:%S UTC", time.gmtime()), uptime_h=round(up / 3600, 2), gpu=gpu(),
                      sessions=[s for s in sh("tmux ls -F '#S'").split("\n") if s],
                      training=training(), bench=bench(), ckpt_eval=ckpt_eval(), rl=rl(), pipeline=pipeline(), sft2=sft2(), sft3=sft3())))
