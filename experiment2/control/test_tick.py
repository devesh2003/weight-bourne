"""The controller from the first pilot job to the end, with stand-ins for the scheduler's commands.  python test_tick.py SCHED.py     (no GPU, no network)
SCHED.py is the scheduler adapter to test with (it must have a BIN folder constant)."""
import glob, hashlib, importlib.util, json, multiprocessing, os, re, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); T = tempfile.mkdtemp(prefix="exp2ctl_"); CODE, ROOT, BIN, DB, CTL = (f"{T}/{x}" for x in ("code", "root", "bin", "db.json", "control.json"))
FAKE = '''#!%s -I
import json, os, sys, uuid
DB = %r; d = json.load(open(DB)); me = os.path.basename(sys.argv[0]); a = sys.argv[1:]; d["log"].append([me, *a])
name = a[a.index("-n") + 1] if "-n" in a else None      # only active jobs are in the list; "completed" is set as on a job the scheduler has restarted
if d["down"]: print("cannot reach the scheduler", file=sys.stderr); sys.exit(1)
if me == "msub": i = str(uuid.uuid4()); d["jobs"][i] = dict(name=name, task_id=i, completed="2026-01-01", cmd=a[a.index("--") + 1:]); print("submitted", i)
hit = [i for i, j in d["jobs"].items() if (j["name"] == name[2:] if name and name.startswith("/=") else name and j["name"].startswith(name))] if me != "msub" else []
if me == "mquery": print("\\n".join(json.dumps(d["jobs"][i]) for i in hit) or "No results")
if me == "mkill": [d["jobs"].pop(i, None) for i in hit or [x for x in a if x in d["jobs"]]]
json.dump(d, open(DB, "w"))
'''


def put(path, obj): os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(obj, open(path, "w"))
def db(f=None):
    d = json.load(open(DB)); r = f(d) if f else d
    if f: json.dump(d, open(DB, "w"))
    return r
def names(): return sorted(j["name"] for j in db()["jobs"].values())
def st(): return json.load(open(f"{ROOT}/state.json"))
def status(): return json.load(open(f"{ROOT}/status.json"))
def say(*actions, **k): put(CTL, dict(actions=list(actions), **k))


def install(sched):
    shutil.rmtree(CODE, ignore_errors=True); os.makedirs(CODE + "/experiment2/control"); shutil.copy(HERE + "/tick.py", CODE + "/experiment2/control/"); s = open(sched).read(); n = re.sub(r'BIN, (.*?) = "[^"]*"', lambda m: f'BIN, {m[1]} = "{BIN}/"', s, count=1); assert n != s
    open(CODE + "/sched.py", "w").write(n); open(CODE + "/job.sh", "w").write("#\n"); os.makedirs(BIN, exist_ok=True)
    for x in ("msub", "mquery", "mkill"): open(f"{BIN}/{x}", "w").write(FAKE % (sys.executable, DB)); os.chmod(f"{BIN}/{x}", 0o755)
    put(T + "/settings.json", dict(root=ROOT, control=CTL, scheduler="sched.py", job="job.sh", gpu_types=["h200_141g"], models=dict(small=10, big=20), pilot=8, tries=1, kept=4, max_faults=60, extra=1, eval_per_model=2, run=dict(model="/m", url="u", server_cmd=["{code}/job.sh", "{root}"], episode_cmd="x {cls} {out}")))
    fs = ["experiment2/control/tick.py", "sched.py", "job.sh"]; open(CODE + "/MANIFEST", "w").write("".join(f"{hashlib.sha256(open(f'{CODE}/{f}', 'rb').read()).hexdigest()}  {f}\n" for f in fs)); return hashlib.sha256(open(CODE + "/MANIFEST", "rb").read()).hexdigest()


def work(outcome=lambda a: "failed_hidden" if a[6].startswith("pilot") else "kept", die=()):
    """every running job does its work and ends; those whose name contains one of `die` end without a result"""
    for i, j in list(db()["jobs"].items()):
        if j["name"] == "vllm-qwen4": continue
        c = j["cmd"][2:]; assert j["cmd"][0] == "/bin/bash" and c[0] == ROOT; kind, a = c[1], c[2:]
        if not any(x in j["name"] for x in die):
            if kind == "episode":
                for s in a[3].split(","): put(f"{ROOT}/{a[6]}/{a[0]}_{a[1]}_{a[2]}_{s}.json", dict(outcome=outcome(a), stuck=False))
            if kind == "rows": n = len({f for f in glob.glob(ROOT + "/data/A8_*") if json.load(open(f))["outcome"] == "kept"}) - 2 * (a[0] == "1"); open(f"{ROOT}/rows-{a[0]}.log", "w").write(f"9 rows written ({n + 100 if a[0] == '2' else n} A8 faults usable)\n"); put(f"{ROOT}/rows-{a[0]}.jsonl", {})
            if kind == "sft": [put(f"{ROOT}/sft/{x}/info.json", {}) for x in ("ckpt-0100", "ckpt-final")]
            if kind == "eval": [put(f"{ROOT}/sft-eval/{e['name']}/summary.json", dict(kept=RATE)) for e in json.load(open(a[0]))["evals"]]
            if kind == "rl": [put(f"{ROOT}/rl/step-{n:04d}/metrics.json", {}) for n in range(1, RL + 1)]; [put(f"{ROOT}/rl/eval-{n:04d}/summary.json", dict(kept=.5)) for n in (16, 32, 48, 64) if n <= RL]
            if kind == "rl" and RL < 64: put(f"{ROOT}/rl/FATAL", "drift")
        db(lambda d: d["jobs"].pop(i))


def main(sched):
    global RATE, RL
    want = install(sched); spec = importlib.util.spec_from_file_location("tick", CODE + "/experiment2/control/tick.py"); sys.dont_write_bytecode = True; t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); assert t.CODE == os.path.realpath(CODE)
    put(DB, dict(jobs={"e": dict(name="vllm-qwen4", task_id="e", completed=None)}, log=[], down=False)); go = lambda: t.main(T + "/settings.json", want)
    def until(stage, n=30, **k):
        for _ in range(n):
            assert go() == 0, status()
            if st()["stage"] == stage: return
            work(**k)
        raise AssertionError((status(), names()))

    # pilot: a repeated pass submits nothing twice; a killed job comes back after the grace time, not before; three failures end it
    say(dict(id="w", do="set", name="workers", value=5)); assert go() == 0; a = names(); assert len(a) == 6 and go() == 0 and names() == a, a
    victim = next(n for n in a if n.startswith("exp2-")); db(lambda d: [d["jobs"].pop(i) for i in [i for i, j in d["jobs"].items() if j["name"] == victim]]); go(); assert victim not in names()
    t.GRACE = 0; go(); assert victim in names() and st()["jobs"][victim]["tries"] == 2
    db(lambda d: d.update(down=True)); before = st(); assert go() == 1 and st()["jobs"] == before["jobs"] and "error" in status(); db(lambda d: d.update(down=False))       # no answer from the scheduler: nothing changes
    # a second controller at the same time does nothing
    import fcntl
    p = multiprocessing.get_context("fork").Process(target=lambda: (lambda f: (fcntl.lockf(f, fcntl.LOCK_EX), open(T + "/held", "w").close(), __import__("time").sleep(3)))(open(ROOT + "/lock", "a"))); p.start()
    while not os.path.exists(T + "/held"): pass
    n = len(db()["log"]); assert go() == 0 and len(db()["log"]) == n; p.join()
    # hostile and broken control files: refused, logged, the experiment goes on
    s0 = st()["set"]; n = len(db()["jobs"])
    for raw in (b"{", b"[]", b"\xff\xfe", b"[" * 60000, b'{"actions": 1}', b'{"exec": "rm -rf /"}', b'{"allow_stop_endpoint": "true"}', b" " * 70000): open(CTL, "wb").write(raw); assert go() == 0 and status()["control_file"] != "ok", raw[:30]
    os.remove(CTL); os.symlink("/etc/passwd", CTL); assert go() == 0 and "cannot be opened" in status()["control_file"]; os.remove(CTL); os.mkfifo(CTL); assert go() == 0 and status()["control_file"] != "ok"; os.remove(CTL)
    bad = [dict(do="run", cmd="touch /tmp/x"), dict(do="set", name="workers", value="5; touch x"), dict(do="set", name="workers", value=True), dict(do="set", name="workers", value=10 ** 400), dict(do="set", name="episode_mem_percent", value=1e9), dict(do="set", name="root", value="/tmp"), dict(do="set", name=["workers"], value=1),
           dict(do="set", name="rl_lr", value=1e-3), dict(do="set", name="rl_lr", value=float("nan")), dict(do="set", name="gpu_type", value="b200 --preexec x"), dict(do="stop", job="vllm-qwen4"), dict(do="stop", job="wb-explorer"), dict(do="stop", job={"a": 1}), dict(do="retry", job="exp2-x; id"),
           dict(do="pause", script="x"), dict(do="next_stage"), dict(do="next_stage", **{"from": "sft"}), dict(do="choose_arm", arm="plain"), dict(do="back_to", step=16), dict(do="back_to", step="../../x"), dict(do=["set"]), dict(do="__init__"), {}]
    say(*[dict(b, id=f"h{i}") for i, b in enumerate(bad)], dict(id="../x", do="pause"), dict(do="pause"), "pause", 7, None); assert go() == 0; s = st(); assert all(s["applied"][f"h{i}"].startswith("refused") for i in range(len(bad))), s["applied"]
    assert s["set"] == s0 and not s["paused"] and len(db()["jobs"]) == n and sum(k.startswith("bad-") for k in s["applied"]) == 5
    # stop, retry and skip act on its own jobs, once
    j = next(k for k in names() if k.startswith("exp2-")); say(dict(id="s1", do="stop", job=j)); go(); assert j not in names(); go(); assert j not in names(); say(dict(id="s1", do="stop", job=j), dict(id="w6", do="set", name="workers", value=6), dict(id="r1", do="retry", job=j)); go(); assert j in names(); go(); assert j in names()
    say(dict(id="k1", do="skip", job=j)); go(); assert j not in names() and j not in status()["failed"]
    # pause holds new jobs back; a lost endpoint pauses by itself and is noticed when it returns
    say(dict(id="p1", do="pause")); go(); work(); go(); assert names() == ["vllm-qwen4"] and status()["paused"]; say(dict(id="p2", do="resume")); go(); assert len(names()) > 1
    e = db(lambda d: d["jobs"].pop("e")); work(); go(); assert "endpoint" in status()["paused"] and not names(); db(lambda d: d["jobs"].update(e=e)); go(); go(); assert not status()["paused"] and len(names()) > 1
    # a weak pilot stops at the gate; the arm is chosen by hand
    until("gate"); go(); assert "pilot" in status()["paused"]; say(dict(id="n0", do="next_stage", **{"from": "gate"})); go(); assert st()["stage"] == "gate"
    say(dict(id="n0", do="next_stage", **{"from": "gate"}), dict(id="rp1", do="repeat_pilot")); go(); assert st()["stage"] == "pilot" and st()["pilot_round"] == 2
    until("gate"); new = [x for x in st()["jobs"] if x.startswith("exp2-pilot2-")]; assert len(new) == 16 and all("-mix-" in x for x in new), new      # the same faults and as many new ones, best help only
    say(dict(id="a1", do="choose_arm", arm="both"), dict(id="n1", do="next_stage", **{"from": "gate"})); go(); assert st()["stage"] == "generate"; go(); g = [x for x in names() if "-a8-" in x]; assert any("-thought-" in x for x in g) and any("-frame-" in x for x in g), g
    # most jobs die: it pauses instead of burning tries
    for _ in range(4): work(die=["exp2-gen"]); go()
    assert "ended without a result" in status()["paused"], status(); say(dict(id="u1", do="resume")); go()
    # too few usable rows: back to the generation with a higher target, then on
    until("base_eval"); s = st(); assert s["round"] == 2 and s["target"] > 4 and all(x["outcome"] == "kept" for x in map(json.load, map(open, glob.glob(ROOT + "/data/*.json"))))
    until("free_gpu"); assert {int(f.rsplit("_", 2)[1]) for f in glob.glob(ROOT + "/base/*.json")} == {910000, 910001, 911000, 911001} and all(int(f.rsplit("_", 2)[1]) < 900000 for d in ("data", "pilot-plain", "pilot-thought", "pilot-frame") for f in glob.glob(f"{ROOT}/{d}/*.json"))
    # the endpoint is only stopped when allowed, and no GPU job before it is gone
    go(); go(); assert names() == ["vllm-qwen4"] and st()["stage"] == "free_gpu"; put(CTL, dict(allow_stop_endpoint=True)); go(); assert names() == []; go(); go(); assert names() == ["exp2-sft"]
    r = json.load(open(ROOT + "/exp2-sft.json")); assert r["rows"] == ROOT + "/rows-2.jsonl" and r["server_cmd"] == [t.CODE + "/job.sh", ROOT] and r["episode_cmd"] == "x {cls} {out}"
    # a single job that keeps failing pauses the experiment; retry brings it back
    for _ in range(5): work(die=["sft"]); go()
    assert "exp2-sft failed" in status()["paused"] and status()["failed"] == ["exp2-sft"]; say(dict(id="t1", do="retry", job="exp2-sft"), dict(id="t2", do="resume")); go(); go(); assert names() == ["exp2-sft"], status()
    RATE = .04; until("rl_gate"); go(); assert "needs 10%" in status()["paused"]; say(dict(id="n2", do="next_stage", **{"from": "rl_gate"})); go(); go(); assert names() == ["exp2-rl"] and json.load(open(ROOT + "/exp2-rl.json"))["seed_from"] + 256 < 900000
    # RL stops itself at step 40: back to 32 with a lower rate, to the end
    say(dict(id="l1", do="set", name="rl_lr", value=2e-5)); go(); assert json.load(open(ROOT + "/exp2-rl.json"))["lr"] == 2e-5
    RL = 40; work(); go(); assert "drift" in status()["paused"]; say(dict(id="b0", do="back_to", step=48)); go(); assert st()["applied"]["b0"].startswith("refused"); say(dict(id="b1", do="back_to", step=32)); go(); go()
    assert names() == ["exp2-rl"] and os.path.exists(ROOT + "/rl/step-0032") and not os.path.exists(ROOT + "/rl/step-0033") and not os.path.exists(ROOT + "/rl/FATAL") and glob.glob(ROOT + "/rl/dropped-*/step-0040")
    RL = 64; until("done"); assert names() == [] and status()["repaired"]["rl-64"] == .5
    # nothing but its own jobs and the endpoint was ever touched; changed, added and re-listed files stop everything
    assert all(c[c.index("-n") + 1].startswith("exp2-") for c in db()["log"] if c[0] == "msub") and [c for c in db()["log"] if c[0] == "mkill" and "-n" in c] == [["mkill", "-m", "public", "-n", "/=vllm-qwen4"]]
    n = len(db()["log"]); f = CODE + "/job.sh"; open(f, "a").write("x"); assert go() == 4 and "changed" in status()["refused"]; open(f, "w").write("#\n"); assert go() == 0; open(CODE + "/json.py", "w").close(); assert go() == 4 and "added" in status()["refused"]; os.remove(CODE + "/json.py")
    open(f, "a").write("x"); m = CODE + "/MANIFEST"; L = open(m).read().splitlines(); open(m, "w").write("\n".join([*L[:2], hashlib.sha256(open(f, "rb").read()).hexdigest() + "  job.sh"]) + "\n"); assert go() == 4 and "manifest" in status()["refused"]
    print("ALL OK,", len(db()["log"]), "scheduler calls")


if __name__ == "__main__":
    try: main(os.path.abspath(sys.argv[1]))
    finally: shutil.rmtree(T, ignore_errors=True)
