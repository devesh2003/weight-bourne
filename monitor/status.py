"""Prints one JSON snapshot of this machine's runs: GPU, SFT training, WeightBench, checkpoint eval, RL.
Standard library only, read-only: monitor.py pipes it over ssh (`ssh host python3 - < status.py`), nothing is installed."""
import glob, json, os, re, subprocess, time, urllib.request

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


def training():
    log, d = f"{H}/train/train.log", f"{H}/train/out"
    if not os.path.exists(log) and not os.path.isdir(d):
        return None
    lines = tail(log, 3000, 3_000_000)
    bars = [m for l in lines for m in re.finditer(r"(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.?]+)\s*(s/it|it/s)", l)]
    total = [int(m.group(1)) for l in lines for m in [re.search(r"Total steps = (\d+)", l)] if m]
    most = total[-1] if total else max((int(m.group(2)) for m in bars), default=0)   # the training bar, not eval/tokenize bars
    prog = next((m for m in reversed(bars) if int(m.group(2)) == most), None)
    losses = [json.loads(m.group(0).replace("'", '"')) for l in lines for m in [re.search(r"\{'loss'.*?\}", l)] if m][-1:]
    return dict(running="train" in sh("tmux ls -F '#S'").split("\n"),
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


def ckpt_eval():
    r = f"{H}/ckpt_eval/runs"
    if not os.path.isdir(r):
        return None
    out = {}
    for name in sorted(os.listdir(r)):
        if name.startswith(("_", "smoke")):
            continue
        recs = []
        for f in glob.glob(f"{r}/{name}/*.json"):
            try:
                recs.append(json.load(open(f)))
            except (OSError, ValueError):
                pass
        scored = [x for x in recs if x.get("outcome") not in ("weak_fault", "crashed", "sandbox_died")]
        by = {}
        for x in scored:
            by.setdefault(x["cls"], [0, 0])
            by[x["cls"]][0] += x["outcome"] == "kept"
            by[x["cls"]][1] += 1
        out[name] = dict(attempts=len(recs), scored=len(scored), kept=sum(x["outcome"] == "kept" for x in scored), by_class=by)
    jobs = f"{H}/ckpt_eval/jobs.json"
    return dict(models=out, eval_set=len(json.load(open(jobs))) if os.path.exists(jobs) else None)


def rl():
    rows = jsonl(f"{H}/rl/out/metrics.jsonl")
    return dict(metrics=rows[-500:], running="rl" in sh("tmux ls -F '#S'").split("\n")) if rows or os.path.isdir(f"{H}/rl/out") else None


up = float(open("/proc/uptime").read().split()[0])
print(json.dumps(dict(time=time.strftime("%H:%M:%S UTC", time.gmtime()), uptime_h=round(up / 3600, 2), gpu=gpu(),
                      sessions=[s for s in sh("tmux ls -F '#S'").split("\n") if s],
                      training=training(), bench=bench(), ckpt_eval=ckpt_eval(), rl=rl())))
