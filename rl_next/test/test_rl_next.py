"""CPU tests of the rl_next changes (no GPU, no vLLM, no sandbox). Run from anywhere:
    python test/test_rl_next.py [--core DIR]
--core DIR: a WeightSmith core/gpu.py to test against (default ~/weightsmith_qwen/ds/core/gpu.py). Its nvidia-smi calls are
replaced by a fake card, and its reservation directory by a temporary one: nothing touches the real /dev/shm/ds_gpu_reservations.
The other core modules (run, models, sandbox, scoring, gate) are small stand-ins written here; scoring.dir_hash/_sha are
WeightSmith's own code (copied verbatim), so the hash checks are the real ones.
Covers: Hold (per-phase reservation in core.gpu's files: FIFO at the original time, shrink in place, no hold-and-wait,
compatibility with core.gpu.reserve), room_ahead (the prepare-ahead guard), plant reuse (cache, own copy, hash check,
fallback), the reservation sequence of a whole episode, OOM retry -> whole-episode FULL -> exclusion, peak logging,
train_rl.fit_len / plant cleanup."""
import argparse, gzip, hashlib, importlib.util, json, os, random, shutil, sys, tempfile, threading, time, types

HERE = os.path.dirname(os.path.abspath(__file__)); RL = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--core", default=os.path.expanduser("~/weightsmith_qwen/ds/core"))
A = ap.parse_args()
TMP = tempfile.mkdtemp(prefix="rl_next_test_")
GPU = dict(total=80.0, other=[])     # the fake card: total GB, [(pid, GB)] of processes not in the test
SMI_CALLS = []


# ---------------------------------------------------------------- stand-in core package
core = types.ModuleType("core"); core.__path__ = []; sys.modules["core"] = core
spec = importlib.util.spec_from_file_location("core.gpu", os.path.join(A.core, "gpu.py"))
gpu = importlib.util.module_from_spec(spec); sys.modules["core.gpu"] = gpu; spec.loader.exec_module(gpu); core.gpu = gpu
gpu.R = os.path.join(TMP, "ds_gpu_reservations")
USE = {}   # pid -> GB the fake card says it uses


def fake_q(*a):
    SMI_CALLS.append(a)
    apps = list(USE.items()) + GPU["other"]
    if a[0].startswith("--query-gpu"):
        return [f"{int(GPU['total'] * 1024)},{int(sum(g for _, g in apps) * 1024)}"]
    return [f"{p},{int(g * 1024)}" for p, g in apps] or [""]


gpu._q = fake_q; gpu.weightbench = lambda: False


def mod(name, **kw):
    m = types.ModuleType("core." + name); m.__dict__.update(kw); sys.modules["core." + name] = m; setattr(core, name, m); return m


class OOM(RuntimeError): pass
LOG = []   # (event, detail, GB held by this process at the time)
def held(): return float(open(f"{gpu.R}/{os.getpid()}").read()) if os.path.exists(f"{gpu.R}/{os.getpid()}") else 0.0


class FakeModel:
    def __init__(s, key): s.key, s.w = key, bytearray(hashlib.sha256(key.encode()).digest() * 4096)   # 128 KB of "weights"


models = mod("models", GB={"qwen25-05b": 2.0, "qwen3-06b": 2.4, "smol-360m": 1.5, "qwen25-15b": 6.2, "smol-17b": 6.9},
             PEAK={"qwen25-05b": 4.0, "qwen3-06b": 5.0, "smol-360m": 3.5, "qwen25-15b": 9.0, "smol-17b": 9.5},
             MODELS={k: "org/" + k for k in ["qwen25-05b", "qwen3-06b", "smol-360m", "qwen25-15b", "smol-17b"]})
def _load(key): LOG.append(("gpu_load", key, held())); return FakeModel(key), "tok"
def _load_dir(path, config=None): LOG.append(("gpu_load_dir", path, held())); m = FakeModel("x"); m.w = bytearray(open(f"{path}/model.bin", "rb").read()); return m, "tok"
models.load, models.load_dir, models.info = _load, _load_dir, lambda m: dict(layers=4)


def _sha(*parts):   # = core/scoring.py _sha, verbatim
    h = hashlib.sha256()
    for p in parts:
        if os.path.exists(p):
            with open(p, "rb") as f:
                while b := f.read(1 << 24): h.update(b)
        else: h.update(p.encode())
    return h.hexdigest()[:20]
def dir_hash(p): return _sha(*[x for f in sorted(os.listdir(p)) for x in (f, os.path.join(p, f))])   # = core/scoring.py
def test_id(t): return t[0] + (":" + json.dumps(t[1], sort_keys=True, ensure_ascii=False) if t[1] else "")
CACHE = os.path.join(TMP, "cache")


def score(m, tok, key, tests, h=None, stop=None):   # = core.scoring.score's caching logic; the "test" is a byte checksum
    out = {}
    for t in tests:
        i = test_id(t); f = h and os.path.join(CACHE, _sha("V1", h, key, i) + ".json.gz")
        if f and os.path.exists(f): r = json.load(gzip.open(f, "rt"))
        else:
            if callable(m) and not isinstance(m, FakeModel): m, tok = m()
            ok = sum(m.w) % 97; r = dict(kind="count", ok=ok, n=96)
            if f:
                os.makedirs(CACHE, exist_ok=True)
                with gzip.open(f, "wt") as z: json.dump(r, z)
        out[i] = r
    return out


scoring = mod("scoring", VERSION="V1", CACHE=CACHE, _sha=_sha, dir_hash=dir_hash, test_id=test_id, score=score,
              standard=lambda key: [("sums", {}), ("arc", {})])
gate = mod("gate", held_spec=lambda c, s, p=None: None, lint=lambda log: [],
           compare=lambda O, X: {i: dict(original=O[i]["ok"], model=X[i]["ok"], ok=O[i]["ok"] == X[i]["ok"]) for i in X},
           matches=lambda O, X, ids: all(O[i]["ok"] == X[i]["ok"] for i in ids),
           passes_if_gains_allowed=lambda O, X, ids: True)


class SandboxOOM(RuntimeError): pass
class SandboxDied(RuntimeError): pass
SOLVE_OOM = {"n": 0}   # the next n sandboxes run out of memory in solve


class Box:
    def __init__(s, md): s.md = md
    def state(s): return dict(w=open(f"{s.md}/model.bin", "rb").read()[:8])
    def close(s): pass


class Session:
    def __init__(s, md, budget, vars, **k):
        LOG.append(("sandbox_open", md, held())); s.box = Box(md); s.log = []; s.used = 0
        if SOLVE_OOM["n"] > 0:
            SOLVE_OOM["n"] -= 1; raise SandboxOOM("CUDA out of memory (fake)")
    def msg(s, role, content, **k): s.log.append(dict(role=role, content=content))
    def say(s, content, **k): s.msg("assistant", content)


def write_model(m, tok, path):
    shutil.rmtree(path, ignore_errors=True); os.makedirs(path); open(f"{path}/model.bin", "wb").write(bytes(m.w)); open(f"{path}/config.json", "w").write("{}")


def apply_state(md, st): LOG.append(("gpu_apply_state", md, held())); m = FakeModel("x"); m.w = bytearray(open(f"{md}/model.bin", "rb").read()); return m, "tok", []
sandbox = mod("sandbox", SandboxOOM=SandboxOOM, SandboxDied=SandboxDied, Session=Session, write_model=write_model, apply_state=apply_state,
              changes=lambda st: dict(tensors=["x"], missing=[], config={}, generation_config={}, tok=[], attrs={}, tied=[1, 1]),
              unchanged=lambda st: False, SYSTEM="sys {vars}", TOOL={"type": "function", "function": {"name": "run_python"}})


class Evidence:
    def __init__(s, key): s.key = key; s.dir = s.f = None
    def orig(s): return _load(s.key)
    def park(s): pass


PLANTS = []
class C:   # a fake match-gate class: plants by flipping bytes chosen from the spec (deterministic, like WeightSmith's)
    ID, GATE, BUDGET = "A3", "match", 1500
    @staticmethod
    def spec(rng, model_id, info): return dict(pos=sorted(rng.sample(range(4096), 16)), factor=rng.choice([2, 3]))
    @staticmethod
    def plant(m, tok, sp):
        PLANTS.append(1)
        for p in sp["pos"]: m.w[p] = (m.w[p] * sp["factor"] + 1) % 256
        return {"changed": ["w"]}
    @staticmethod
    def case(ev, sp, rng): LOG.append(("case", None, held())); return dict(report=f"broken {rng.random():.6f}", vars={}, budget=1500)
    @staticmethod
    def tests(sp): return []


run = mod("run", ROOT=TMP, is_oom=lambda e: isinstance(e, (OOM, SandboxOOM)) or "out of memory" in str(e).lower(), clean=lambda: None,
          solve_seed=lambda c, k, s: int(hashlib.sha256(f"{c}|{k}|{s}".encode()).hexdigest()[:8], 16), load_cls=lambda c: C, Evidence=Evidence)
os.makedirs(f"{TMP}/tmp", exist_ok=True)

# ---------------------------------------------------------------- the code under test
import torch  # noqa: E402  (rollout.attempt imports it; CPU only here)
_fork = torch.random.fork_rng
torch.random.fork_rng = lambda devices=None, **k: _fork(devices=[], **k)   # CPU: no CUDA generator to fork
_sleep = time.sleep
time.sleep = lambda s: _sleep(min(s, 0.05))   # Hold's 4-8 s polls and episode's 30-s OOM back-off, shortened
sys.path.insert(0, RL)
os.environ.update(RL_PEAK_POLL="0.05")
import rollout as R  # noqa: E402
R._smi = fake_q   # rollout's own nvidia-smi reads (room_ahead, peaks) see the fake card too, never the real one
R.EVAL_FAULTS = os.path.join(TMP, "eval_faults.txt"); open(R.EVAL_FAULTS, "w").write("f-000000000000\n")
_real_plant_cache = R.plant_cache
R.plant_cache = lambda c, k, s: (f"{TMP}/tmp" if models.GB[k] > 4 else f"{TMP}/shm") + f"/rl_plant_{c}_{k}_{s}"
os.makedirs(f"{TMP}/shm", exist_ok=True)
near = lambda xs, ys: len(xs) == len(ys) and all(abs(x - y) < 1e-6 for x, y in zip(xs, ys))
ok = lambda c, m: (print("  ok:", m) if c else (_ for _ in ()).throw(AssertionError(m)))


def fake_solver(rec):
    def solve(S, vars, ss):
        LOG.append(("solve", None, held())); rec["messages"] = []; S.say("done")
    return solve


# patch episode's solver factory: no vLLM
R.solver = lambda policy, sample, rec, max_turns=None: fake_solver(rec)


def reset():
    LOG.clear(); PLANTS.clear(); USE.clear(); GPU["other"] = []
    shutil.rmtree(gpu.R, ignore_errors=True); os.makedirs(gpu.R)


# ================================================================= 1. Hold: core.gpu's files, FIFO, shrink, no hold-and-wait
print("1. Hold (per-phase reservation) against core/gpu.py from", A.core)
reset(); GPU["total"] = 50.0; GPU["other"] = [(999999, 30.0)]   # 50 - 30 - 2 = 18 GB room
h = R.Hold(10.0); h.get(10.0, "plant")
ok(gpu._holders() == {os.getpid(): 10.0}, "get(): holder file R/<pid> = 10.0, read back by core.gpu._holders()")
ok(abs(gpu.room() - 8.0) < 0.01, f"core.gpu.room() counts it: {gpu.room():.2f} GB left of 18")
h.shrink(4.0, "solve"); ok(gpu._holders() == {os.getpid(): 4.0} and h.gb == 4.0, "shrink(): lowered in place to 4.0, no wait")
ok(not [f for f in os.listdir(gpu.R) if not f.isdigit() and f != "lock" and not f.startswith("peak_")], "no stray files (the .new temp file is renamed away)")
h.shrink(6.0); ok(h.gb == 4.0, "shrink() never grows")
# grow while an OLDER episode (t0 earlier) waits: we wait; a NEWER waiter does not block us
newer = f"{gpu.R}/wait_{os.getppid()}"; open(newer, "w").write(repr(time.time() + 100))
GPU["other"] = [(999999, 30.0)]; t = time.time(); h.get(10.0, "score")
ok(h.gb == 10.0 and gpu._holders()[os.getpid()] == 10.0, f"grow 4 -> 10 past a newer waiter: admitted at once ({time.time() - t:.1f} s; original t0 keeps our place)")
os.remove(newer)
older = f"{gpu.R}/wait_{os.getppid()}"; open(older, "w").write(repr(h.t0 - 100))
seen = []
def grow():
    h2 = R.Hold(10.0); h2.t0 = h.t0; h2.gb = 0; seen.append("waiting"); h2.get(10.0, "score"); seen.append("got"); h2.drop()
h.drop(); th = threading.Thread(target=grow)
th.start(); _sleep(0.5)
ok(seen == ["waiting"] and os.getpid() not in gpu._holders(), "an older waiter blocks the grow; and while waiting this process holds NOTHING (no hold-and-wait)")
os.remove(older); th.join(10); ok(seen == ["waiting", "got"], "admitted once the older waiter is gone")
# no room: waits; room appears: admitted
reset(); GPU["total"] = 50.0; GPU["other"] = [(999999, 40.0)]   # room 8
h = R.Hold(10.0); done = []
th = threading.Thread(target=lambda: (h.get(10.0, "plant"), done.append(1))); th.start(); _sleep(0.5)
ok(not done and os.path.exists(f"{gpu.R}/wait_{os.getpid()}"), "room 8 < 10: waits, with a wait_<pid> file core.gpu's FIFO sees")
ok(gpu._older(time.time()) is True, "core.gpu._older() of a newer core.gpu.reserve caller sees us as older -> it queues behind us")
GPU["other"] = [(999999, 30.0)]; th.join(15)
ok(done and not os.path.exists(f"{gpu.R}/wait_{os.getpid()}"), "room 18 >= 10: admitted, wait file removed")
ok(h.log[-1]["phase"] == "plant" and h.log[-1]["waited"] > 0, f"reserve log: {h.log[-1]}")
h.drop(); ok(os.getpid() not in gpu._holders(), "drop(): holder file removed")
h = R.Hold(10.0, phased=False); h.get(4.0, "solve"); ok(h.gb == 10.0, "phased=False: any get() reserves FULL (the old behaviour)")
h.shrink(4.0); ok(h.gb == 10.0, "phased=False: shrink() does nothing"); h.drop()
# a core.gpu.reserve caller in the same directory coexists
GPU["other"] = []; GPU["total"] = 30.0
h = R.Hold(10.0); h.get(10.0)
with gpu.reserve(5.0):
    ok(gpu._holders() == {os.getpid(): 10.0}, "core.gpu.reserve in the same pid sees our holder file ('already holding') and does not double-book")
ok(gpu._holders() == {os.getpid(): 10.0}, "  ... and leaves it in place on exit")
h.drop()

# ================================================================= 2. room_ahead: prepare-ahead guard
print("2. room_ahead (prepares during the update)")
reset(); GPU["total"] = 79.6
R._cmd = lambda p: {111: "/home/ubuntu/train/env/bin/python /home/ubuntu/rl_next/train_rl.py update --step 17", 222: "VLLM::EngineCore"}.get(p, "")
R.TRAINER_PEAK_GB = 62.0
GPU["other"] = [(222, 1.5)]                       # vLLM asleep, trainer not started yet
r0 = R.room_ahead(gpu); ok(abs(r0 - (79.6 - 1.5 - 62 - 2)) < 0.05, f"trainer not running: the whole 62 GB held back -> {r0:.2f} GB (vLLM counted asleep)")
GPU["other"] = [(222, 1.5), (111, 40.0)]          # trainer loading
r1 = R.room_ahead(gpu); ok(abs(r1 - r0) < 0.05, f"trainer at 40 GB: still {r1:.2f} (its use + what it may grow to = 62)")
GPU["other"] = [(222, 1.5), (111, 65.0)]          # trainer over its declared peak
r2 = R.room_ahead(gpu); ok(r2 < r0 - 2.9, f"trainer at 65 > 62: room shrinks by the excess -> {r2:.2f}")
GPU["other"] = [(222, 1.5), (111, 50.0)]; USE[os.getpid()] = 2.0; open(f"{gpu.R}/{os.getpid()}", "w").write("12.35")
r3 = R.room_ahead(gpu); ok(abs(r3 - (79.6 - 53.5 - 10.35 - 12 - 2)) < 0.05, f"a holder reserved 12.35, uses 2.0: its 10.35 still to come is held back -> {r3:.2f}")
os.remove(f"{gpu.R}/{os.getpid()}"); USE.clear()
flag = os.path.join(TMP, "flag"); open(flag, "w").write("1"); R.PREP_AHEAD_FLAG = flag
GPU["other"] = [(222, 1.5), (111, 50.0)]
h = R.Hold(6.5); h.get(6.5, "plant"); ok(h.log[-1]["ahead"] and h.gb == 6.5, f"flag present: admitted by room_ahead ({R.room_ahead(gpu):.2f} GB left after it)"); h.drop()
os.remove(flag); h = R.Hold(6.5); h.get(6.5); ok(not h.log[-1]["ahead"], "flag gone (vLLM about to wake): core.gpu.room's rule again"); h.drop()
R.PREP_AHEAD_FLAG = ""; GPU["other"] = []

# ================================================================= 3. plant reuse + reservation sequence of whole episodes
print("3. plant once per group, per-phase reservations, peaks")
reset(); GPU["total"] = 80.0
peaks_seen = []
R._apps = lambda: [(os.getpid(), 1.25)] + [(p, g) for p, g in GPU["other"]]
key, seed = "qwen25-15b", 300001; FULL = 1.3 * models.PEAK[key]; SOLVE = R.SOLVE_GB[key]
# (a) the old flow: one fresh `one` without a cache -> its dir hash is what a fresh plant gives
R.HARM_FLOOR = R.RL_HARM_FLOOR
r_fresh = R.episode("p", "A3", key, seed, 0)
fh_fresh = r_fresh["fault_id"].split("|")[2]
ok(r_fresh["outcome"] in ("kept", "failed_hidden") and len(PLANTS) == 1 and not r_fresh.get("plant_reused"), f"no cache: planted afresh ({r_fresh['outcome']})")
ok([e[0] for e in LOG].count("gpu_load") >= 1 and all(g >= FULL - 1e-9 for e, _, g in LOG if e.startswith("gpu_")), "fresh path: every model load happens under FULL")
ok([(x["phase"], x["gb"]) for x in r_fresh["reserve_gb"]] == [("plant", round(FULL, 2)), ("solve", SOLVE), ("score", round(FULL, 2))],
   f"reservations: {[(x['phase'], x['gb'], x.get('shrunk', False)) for x in r_fresh['reserve_gb']]} (solve = shrink in place)")
ok([g for e, _, g in LOG if e == "sandbox_open"] == [SOLVE], f"the sandbox runs under the SOLVE reservation ({SOLVE} GB)")
ok(set(r_fresh["peak_gb"]) >= {"plant", "solve", "score"} and r_fresh["peak_gb"]["solve"] == 1.25, f"peak_gb per phase: {r_fresh['peak_gb']}")
ok(not os.listdir(f"{TMP}/tmp") , "the episode folder was deleted")
# (b) prepare --keep-plant: plants, scores, keeps the folder
LOG.clear(); PLANTS.clear()
rp = R.episode("p", "A3", key, seed, 0, solve=False, keep=True)
cache = R.plant_cache("A3", key, seed)
ok(rp["outcome"] == "prepared" and rp.get("plant_kept") and os.path.isdir(f"{cache}/model"), f"prepare kept its plant in {os.path.basename(cache)}/model")
meta = R.load_plant(cache, "A3", key, seed)
ok(meta and meta["fh"] == fh_fresh == dir_hash(f"{cache}/model"), f"cached dir hash {meta['fh']} == a fresh plant's (byte-identical: seeded plant)")
ok(all(not (os.stat(f"{cache}/model/{f}").st_mode & 0o222) for f in os.listdir(f"{cache}/model")), "cached files are read-only")
ok(R.scores_cached("original|" + models.MODELS[key], key, scoring.standard(key)) and R.scores_cached(meta["fh"], key, scoring.standard(key)),
   "the original's and the faulty model's scores are in the disk cache")
ok([x["phase"] for x in rp["reserve_gb"]] == ["plant"], "prepare: one FULL reservation (plant/case/score), as before")
# (c) 8 rollouts of the group reuse it
recs = []
for g in range(8):
    LOG.clear(); PLANTS.clear(); rec = R.episode("p", "A3", key, seed, g); recs.append(rec)
    ok(rec.get("plant_reused") and not PLANTS and rec["fault_id"] == r_fresh["fault_id"] and rec["fault_hash"] == r_fresh["fault_hash"], f"sample {g}: reused, same fault_id/hash as the fresh plant, no plant() call") if g in (0, 7) else None
    assert rec.get("plant_reused") and not PLANTS, rec
    assert rec["report"] == rp["report"] == meta["report"]
    ev = [e for e in LOG]
    assert not [e for e in ev if e[0] in ("gpu_load", "case")], ev               # no plant, no case
    assert [x["phase"] for x in rec["reserve_gb"]] == ["solve", "score"], rec["reserve_gb"]
    assert [g_ for e, _, g_ in ev if e == "sandbox_open"] == [SOLVE] and near([g_ for e, _, g_ in ev if e == "gpu_apply_state"], [FULL])
    assert rec["faulty"] == r_fresh["faulty"] and rec["outcome"] == r_fresh["outcome"] and rec["reward"] == r_fresh["reward"]
ok(True, "all 8: no FULL reservation before the solve (scores from the cache, no model on the GPU), sandbox under SOLVE, score under FULL")
ok(True, "all 8: same report, faulty scores, outcome and reward as the fresh-plant episode")
ok(os.path.isdir(cache) and len([d for d in os.listdir(f"{TMP}/tmp") if not d.startswith("rl_plant")]) == 0, "each rollout's own copy was deleted; the cache stays for the group")
# (d) the agent's copy is its own: modifying it does not touch the cache
md = f"{TMP}/tmp/copytest"; R.copy_plant(cache, md); open(f"{md}/model.bin", "r+b").write(b"\0\0\0\0")
ok(dir_hash(f"{cache}/model") == meta["fh"] and dir_hash(md) != meta["fh"], "writing to a rollout's copy leaves the cache byte-identical (no hard links)")
ok(os.access(f"{md}/model.bin", os.W_OK), "the rollout's copy is writable"); shutil.rmtree(md)
# (e) a corrupted cache is caught by the hash and planted afresh
os.chmod(f"{cache}/model/model.bin", 0o644); b = bytearray(open(f"{cache}/model/model.bin", "rb").read()); b[100] ^= 1
open(f"{cache}/model/model.bin", "wb").write(bytes(b)); LOG.clear(); PLANTS.clear()
rc = R.episode("p", "A3", key, seed, 0)
ok(rc.get("plant_reuse", "").startswith("dir hash") and PLANTS and rc["fault_id"] == r_fresh["fault_id"], f"corrupted cache: '{rc['plant_reuse'][:60]}...' -> fresh plant, right fault_id")
ok([x["phase"] for x in rc["reserve_gb"]][0] == "plant", "  ... and that fresh plant ran under FULL")
# (f) scores missing from the disk cache: FULL is taken before scoring
shutil.rmtree(cache); R.episode("p", "A3", key, seed, 0, solve=False, keep=True); shutil.rmtree(CACHE); LOG.clear()
rs = R.episode("p", "A3", key, seed, 0)
ok(rs.get("plant_reused") and [x["phase"] for x in rs["reserve_gb"]] == ["score_faulty", "solve", "score"] and
   all(g >= FULL - 1e-9 for e, _, g in LOG if e == "gpu_load_dir" or e == "gpu_load"), "score cache missing: reused plant, FULL taken for the faulty scoring, then shrunk to SOLVE")
# (g) E1-like unchanged gate (no scoring at all) and eval-fault refusal
open(R.EVAL_FAULTS, "a").write(r_fresh["fault_hash"] + "\n"); re_ = R.episode("p", "A3", key, seed, 0)
ok(re_["outcome"] == "eval_fault" and re_["reward"] is None, "a cached fault that is in the eval list is still refused (eval check runs on every reuse)")
open(R.EVAL_FAULTS, "w").write("f-000000000000\n")

# ================================================================= 4. OOM: retry with whole-episode FULL, then exclusion
print("4. OOM handling")
LOG.clear(); SOLVE_OOM["n"] = 1
ro = R.episode("p", "A3", key, seed, 0)
ok(ro["outcome"] in ("kept", "failed_hidden") and ro["phased"] is False and ro["ooms"] == [dict(phase="solve", phased=True, reason=ro["ooms"][0]["reason"])],
   f"one solve OOM under SOLVE -> retry 2 reserved FULL for the whole episode ({[x['phase'] for x in ro['reserve_gb']]}) and finished")
ok(near([g for e, _, g in LOG if e == "sandbox_open"], [SOLVE, FULL]), "  sandbox 1 under SOLVE (OOM), sandbox 2 under FULL")
ok(os.getpid() not in gpu._holders(), "  nothing held after the episode")
SOLVE_OOM["n"] = 3; ro3 = R.episode("p", "A3", key, seed, 0)
ok(ro3["outcome"] == "oom" and ro3["reward"] is None and len(ro3["ooms"]) == 3 and [o["phased"] for o in ro3["ooms"]] == [True, False, False],
   "3 OOMs -> outcome oom, reward None (excluded, no gradient)")
ok(os.getpid() not in gpu._holders() and not os.path.exists(f"{gpu.R}/wait_{os.getpid()}"), "  no reservation or wait file left behind")
os.environ["RL_PHASED"] = "0"; R.PHASED = False; LOG.clear()
rl = R.episode("p", "A3", key, seed, 0)
ok([(x["phase"], x["gb"]) for x in rl["reserve_gb"]] == [("solve", round(FULL, 2))] and near([g for e, _, g in LOG if e == "sandbox_open"], [FULL]),
   "RL_PHASED=0: one FULL reservation for the whole episode (old behaviour; plant still reused)")
R.PHASED = True
os.environ["RL_PLANT_REUSE"] = "0"; R.REUSE = False; PLANTS.clear(); rn = R.episode("p", "A3", key, seed, 0)
ok(PLANTS and not rn.get("plant_reused"), "RL_PLANT_REUSE=0 (what a remote host runs): plants afresh as before")
ok(rn["fault_id"] == recs[0]["fault_id"] and rn["faulty"] == recs[0]["faulty"], "  ... and gets the same fault_id and faulty scores as the group's reused copies")
R.REUSE = True; os.environ.pop("RL_PLANT_REUSE")

# ================================================================= 5. training-row metadata stays compatible
print("5. file formats")
row = R.training_row(recs[0]); md_ = row["metadata"]
old_keys = {"group", "changed", "reward", "outcome", "reason", "cls", "key", "seed", "sample", "policy", "gate", "fault_id", "fault_hash", "turns", "gen_tokens",
            "ctx_tokens", "llm_seconds", "retries", "forced_report", "runs", "seconds", "total_seconds", "faulty", "edited", "lint", "finish"}
ok(old_keys <= set(md_) and set(md_) - old_keys == {"peak_gb", "reserve_gb", "plant_reused", "ooms", "host"}, f"metadata: every old key, + {sorted(set(md_) - old_keys)}")
json.dumps(row); ok(True, "row is JSON")
pt = R.peak_table([recs[0], r_fresh]); ok(pt[key]["solve"]["max"] == 1.25 and pt[key]["solve_gb_now"] == SOLVE, f"rollout.py peaks: {json.dumps(pt[key])[:120]}...")

# ================================================================= 6. train_rl: fit_len, plant cleanup
print("6. train_rl.py")
for d in ("~/ckpt_eval", os.path.join(RL, "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
import train_rl as T  # noqa: E402
cases = [(0, 4096), (1, 4096), (4096, 4096), (4097, 8192), (24000, 24576), (31000, 32768), (32768, 32768), (40001, 40960), (60251, 61440), (65536, 65536), (70000, 65536)]
for n, want in cases:
    assert T.fit_len(n) == want, (n, T.fit_len(n), want)
ok(True, "fit_len: " + ", ".join(f"{n}->{T.fit_len(n)}" for n, _ in cases))
T.PLANT_DIRS = [f"{TMP}/pd1", f"{TMP}/pd2"]
for d, n in ((f"{TMP}/pd1", "rl_plant_A3_qwen25-05b_300001"), (f"{TMP}/pd1", "rl_plant_A3_qwen25-05b_300001.tmp123"), (f"{TMP}/pd2", "rl_plant_B2_smol-17b_400002"),
             (f"{TMP}/pd2", "rl_A3_qwen25-05b_300001_555"), (f"{TMP}/pd2", "rl_plant_A3_qwen25-05b_3000011")):
    os.makedirs(f"{d}/{n}/model", exist_ok=True)
ok(sorted(os.path.basename(p) for p in T.plant_dirs(("A3", "qwen25-05b", 300001))) == ["rl_plant_A3_qwen25-05b_300001", "rl_plant_A3_qwen25-05b_300001.tmp123"],
   "plant_dirs(fault): its cache + half-built temp, not a longer seed's")
T.drop_plants(keep=[("B2", "smol-17b", 400002)])
ok(sorted(os.listdir(f"{TMP}/pd1")) == [] and sorted(os.listdir(f"{TMP}/pd2")) == ["rl_A3_qwen25-05b_300001_555", "rl_plant_B2_smol-17b_400002"],
   "drop_plants(keep): deletes every other plant cache, never episode folders (rl_<cls>_...)")
# the live dispatch's remote command (ws_remote), as rl_next changes it: no plant reuse there, rollout.py's settings forwarded
seen = {}
class P:
    def __init__(s, a): s.returncode, s.stdout = 0, '{"outcome": "kept"}\n'
def fake_run(cmd, **k):
    seen.setdefault("cmds", []).append(cmd); return P(cmd)
T.subprocess.run, _run = fake_run, T.subprocess.run
os.environ["RL_SOLVE_GB"] = "qwen25-15b=9.5"; os.environ["RL_TEMPERATURE"] = "0.7"
out = f"{TMP}/out/step-0018/A3_qwen25-15b_300001_3.json"
T.ws_remote(["one", "--policy", "step-0017", "--cls", "A3", "--model", "qwen25-15b", "--seed", "300001", "--sample", "3", "--out", out], out)
T.subprocess.run = _run
ssh_cmd = seen["cmds"][0][-1]
ok("RL_PLANT_REUSE=0" in ssh_cmd and "RL_SOLVE_GB=qwen25-15b=9.5" in ssh_cmd and "RL_TEMPERATURE=0.7" in ssh_cmd and "/tmp/rl3/step-0018/A3_qwen25-15b_300001_3.json" in ssh_cmd,
   f"ws_remote: {ssh_cmd[:230]}...")
ok(seen["cmds"][1][0] == "rsync" and seen["cmds"][1][-3:-1] == [f"{T.REMOTE}:/tmp/rl3/step-0018/A3_qwen25-15b_300001_3.json", f"{T.REMOTE}:/tmp/rl3/step-0018/A3_qwen25-15b_300001_3.rec.json"],
   "ws_remote copies back the .json and the .rec.json (unchanged dispatch)")
print("all rl_next tests passed"); shutil.rmtree(TMP, ignore_errors=True)
