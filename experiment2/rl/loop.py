"""RL on repair episodes with one GPU: the server plays, sleeps while update.py trains, wakes up with the new adapter.

    python loop.py train RUN.json      64 steps, with an evaluation at the steps in eval_at; run it again after any interruption
    python loop.py eval RUN.json       RUN.json's `evals`: [{name, adapter: folder or null for the base model, faults, tries}]
RUN.json (see README.md) holds every path, address and command. A step is finished when its metrics.json exists; nothing else is
remembered. Exit 0 = done, 3 = stopped by a guard (reason in OUT/FATAL), anything else = run it again."""
import collections, concurrent.futures as cf, json, os, random, shlex, shutil, signal, statistics, subprocess, sys, time
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, update
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = "base"; PROBE = 2048     # tokens: the server holds the logits of all of them at once


class Fatal(Exception): pass


# ---- the server
class Server:
    def __init__(self, cfg):
        self.cfg, self.p, self.name = cfg, None, BASE
        for k in ("url", "key_file"): cfg[k] = os.path.expandvars(cfg.get(k) or "")     # the job picks the port and the key
        if cfg.get("server_cmd"): self.p = subprocess.Popen(cfg["server_cmd"], start_new_session=True)
        end = time.time() + cfg.get("server_minutes", 60) * 60
        while True:
            try: self.http("/health", timeout=10); break
            except requests.RequestException:
                self.alive()
                if time.time() > end: self.stop(); raise RuntimeError("the server did not start")
                time.sleep(2)

    def alive(self):
        if self.p and self.p.poll() is not None: raise RuntimeError(f"the server ended with {self.p.returncode}")

    def http(self, path, body=None, timeout=900):
        h = {"Authorization": "Bearer " + open(self.cfg["key_file"]).read().strip()} if self.cfg.get("key_file") else {}
        with requests.Session() as s:
            s.trust_env = False         # a local server: no proxy, no netrc
            r = s.request("GET" if body is None else "POST", self.cfg["url"] + path, json=body, headers=h, timeout=timeout); r.raise_for_status()
        return r.json() if r.text[:1] in ("{", "[") else r.text

    def models(self): return [m["id"] for m in self.http("/v1/models")["data"]]
    def load(self, name, path):
        if name not in self.models(): self.http("/v1/load_lora_adapter", dict(lora_name=name, lora_path=path))
        if name not in self.models(): raise RuntimeError(f"{name} is not served after loading it")
    def drop(self, name): self.http("/v1/unload_lora_adapter", dict(lora_name=name))

    def use(self, name, path):
        """serve this adapter. Every adapter has its own name and folder: vLLM's prefix cache does not notice one that changes in place"""
        old, self.name = self.name, name if path else BASE
        if path: self.load(name, path)
        if old not in (BASE, self.name): self.drop(old)

    def sleep(self): self.http("/sleep?level=1", {})
    def wake(self): self.http("/wake_up", {})

    def logprobs(self, name, ids):
        r = self.http("/v1/completions", dict(model=name, prompt=ids, max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1, prompt_logprobs=1))["choices"][0]["prompt_logprobs"]
        return [d[str(i)]["logprob"] for d, i in zip(r[1:], ids[1:])]

    def stop(self):
        if self.p and self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try: self.p.wait(120)
            except subprocess.TimeoutExpired: os.killpg(self.p.pid, signal.SIGKILL)


# ---- episodes
def play(srv, faults, tries, out, cmd):
    """run every fault x try, each fault in one process (it plants the fault once); returns the records. Finished ones are not repeated,
    so an interrupted step goes on where it was. Two passes: a try lost to our side gets a second chance"""
    cfg = srv.cfg; os.makedirs(out, exist_ok=True); env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    def file(f, s): return f"{out}/{f[0]}_{f[1]}_{f[2]}_{s}.json"
    def lost(f): return [s for s in range(tries) if not os.path.exists(file(f, s)) or json.load(open(file(f, s)))["outcome"] in ("crashed", "sandbox_died", "missing")]
    def one(f):
        a = dict(key_file=cfg["key_file"], cls=f[0], key=f[1], seed=f[2], samples=",".join(map(str, lost(f))), url=cfg["url"], adapter=srv.name, out=out)
        with open(f"{out}/{f[0]}_{f[1]}_{f[2]}.log", "a") as log:
            p = subprocess.Popen([x.format(**a) for x in shlex.split(cmd)], stdout=log, stderr=log, env=env, start_new_session=True)
            end = time.time() + cfg["fault_minutes"] * 60
            while p.poll() is None and time.time() < end and not stop: time.sleep(.2)
            if p.poll() is None: os.killpg(p.pid, signal.SIGKILL); p.wait()
    stop = []
    for _ in range(2):
        todo = [f for f in faults if lost(f)]
        with cf.ThreadPoolExecutor(cfg["parallel"]) as ex:
            work = {ex.submit(one, f) for f in todo}
            try:
                while work:
                    done, work = cf.wait(work, timeout=5); [x.result() for x in done]; srv.alive()
            except BaseException: stop.append(1); ex.shutdown(cancel_futures=True); raise
    R = []
    for f in faults:
        for s in range(tries):
            r = json.load(open(file(f, s))) if os.path.exists(file(f, s)) else dict(cls=f[0], key=f[1], seed=f[2], sample=s, outcome="missing", turns=[])
            if (r["cls"], r["key"], r["seed"], r["sample"]) != (*f, s): raise RuntimeError(f"{file(f, s)} holds another episode")
            r.setdefault("id", os.path.basename(file(f, s))[:-5]); R.append(r)
    if sum(r["outcome"] in ("crashed", "sandbox_died", "missing") for r in R) > len(R) / 2: raise RuntimeError(f"more than half of the episodes in {out} failed on our side")
    return R


def mean(x): x = [v for v in x if v is not None]; return statistics.fmean(x) if x else None


def summary(R):
    V = [r for r in R if update.reward(r) is not None]; by = collections.defaultdict(list)
    for r in V: by[r["key"]].append(r["outcome"] == "kept")
    F = collections.defaultdict(list)
    for r in V: F[r["key"], r["seed"]].append(r["outcome"] == "kept")
    return dict(episodes=len(R), valid=len(V), kept=mean([r["outcome"] == "kept" for r in V]), faults=len(F), faults_any=mean([any(v) for v in F.values()]), stuck=mean([bool(r.get("stuck")) for r in V]),
                reward=mean([update.reward(r) for r in V]), calls=mean([r.get("calls") for r in V]), tokens=mean([r.get("tokens") for r in V]), by_model={k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())},
                outcomes=dict(collections.Counter(r["outcome"] for r in R)))


def evaluate(srv, name, faults, tries, out):
    if not os.path.exists(f"{out}/summary.json"):
        s = dict(name=name, tries=tries, **summary(play(srv, [tuple(f) for f in faults], tries, out + "/episodes", srv.cfg["eval_cmd"]))); common.write(f"{out}/summary.json", s); print("EVAL", json.dumps(s), flush=True)


# ---- training
def pick(cfg, n):
    """the faults of step n: fixed by the step number, never used twice, never an evaluation seed"""
    k = cfg["faults"]; first = cfg["seed_from"] + (n - 1) * k; keys = cfg["keys"]
    if cfg["seed_from"] < 0 or cfg["seed_from"] + cfg["steps"] * k > common.EVAL_FROM: raise SystemExit("training seeds must stay below 900000")
    order = random.Random(cfg["seed_from"]).sample(keys, len(keys)); return [("A8", order[(first + i) % len(order)], first + i) for i in range(k)]


def guard(H):
    """why training must stop, from the metrics of all finished steps, or None"""
    g = [h["gap"] for h in H if h["gap"] is not None]; last = H[-1]
    for name, s in reversed((last.get("served") or {}).items()):     # the module groups before the whole adapter
        if isinstance(s, dict) and s["effect"] > .02 and s["slope"] < .5: return f"the server does not apply {'the adapter' if name == 'all' else name}: it shows {s['slope']:.0%} of its effect"
    if len(g) == 1 and g[0] > .3: return f"trainer and server disagree from the start: {g[0]:.3f} nats per token"
    if len(g) >= 6 and min(g[-3:]) > statistics.median(g[:3]) + .05: return f"trainer and server drift apart: {g[-3:]} nats per token against {statistics.median(g[:3]):.3f} at the start"
    s = [h["stuck"] or 0 for h in H]
    if len(s) >= 8 and mean(s[-4:]) >= max(2 * mean(s[:4]), mean(s[:4]) + .1): return f"stuck episodes doubled: {mean(s[:4]):.0%} to {mean(s[-4:]):.0%}"
    if len(H) >= 5 and all(h["live_groups"] <= h["groups"] / 4 for h in H[-5:]): return "at least 75% of the groups had equal rewards for 5 steps"
    if len(H) >= 3 and all(h["grad_norm"] is None for h in H[-3:]): return "three gradients in a row were not finite"


def history(cfg):
    H = []
    while os.path.exists(f := f"{cfg['out']}/step-{len(H) + 1:04d}/metrics.json"): H.append(json.load(open(f)))
    return H


def probe(srv, R, adapter, where):
    """ask the server how the start of one episode scores without the adapter, with it, and with each module group alone"""
    from safetensors.torch import load_file, save_file
    ids = next(([t for u in r["turns"] for x in (u["new_ids"], u["sampled_ids"]) for t in x] for r in R if r["turns"]), [])[:PROBE]
    if not ids: return
    P = dict(ids=ids, base=srv.logprobs(BASE, ids), all=srv.logprobs(srv.name, ids)); sd = load_file(f"{adapter}/adapter_model.safetensors")
    for g in common.GROUPS:
        part = common.only(sd, g)
        if part is None: continue
        d = f"{where}/probe-{g}"; os.makedirs(d, exist_ok=True); save_file(part, f"{d}/adapter_model.safetensors", metadata={"format": "pt"}); shutil.copy(f"{adapter}/adapter_config.json", d)
        name = f"{srv.name}-{g}"; srv.load(name, d)
        try: P[g] = srv.logprobs(name, ids)
        finally: srv.drop(name); shutil.rmtree(d)
    common.write(f"{where}/probe.json", P)


def run_update(path, n):
    for last in (False, True):      # a GPU error in one process does not reach the next
        r = subprocess.run([sys.executable, f"{HERE}/update.py", path, str(n)], env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}).returncode
        if r == 0: return
        if last: raise RuntimeError(f"update {n} failed twice, exit {r}")
        time.sleep(20)


def train(path):
    cfg = json.load(open(path)); out = cfg["out"]; os.makedirs(out, exist_ok=True); pick(cfg, 1); H = history(cfg)
    if os.path.exists(f"{out}/FATAL"): return 3
    def adapter(n): return f"{out}/step-{n:04d}/adapter" if n else cfg["start_adapter"]
    def evals(n):
        if n in cfg["eval_at"]: evaluate(srv, f"rl-{n}", cfg["eval_faults"], cfg["eval_tries"][str(n)], f"{out}/eval-{n:04d}")
    if len(H) >= cfg["steps"] and all(os.path.exists(f"{out}/eval-{n:04d}/summary.json") for n in cfg["eval_at"]): return 0
    srv = Server(cfg)
    try:
        srv.use(f"step-{len(H):04d}", adapter(len(H))); evals(len(H))
        for n in range(len(H) + 1, cfg["steps"] + 1):
            d = f"{out}/step-{n:04d}"; t = time.time(); F = pick(cfg, n)
            if not os.path.exists(f"{d}/adapter/info.json"):
                R = play(srv, F, cfg["tries"], d + "/rollouts", cfg["episode_cmd"]); g = [h["gap"] for h in H if h["gap"] is not None]
                for r in R:         # an episode that never wrote its file is still counted
                    if r["outcome"] == "missing": common.write(f"{d}/rollouts/{r['id']}.json", r)
                if (n % 4 == 1 or g and g[-1] > statistics.median(g[:3]) + .03) and not os.path.exists(f"{d}/probe.json"): probe(srv, R, adapter(n - 1), d)
                srv.sleep(); run_update(path, n); srv.wake()
            R = update.records(d + "/rollouts"); h = summary(R) | json.load(open(f"{d}/adapter/info.json")) | dict(step_secs=round(time.time() - t), time=time.strftime("%F %T"))
            srv.use(f"step-{n:04d}", adapter(n)); common.write(f"{d}/metrics.json", h); H.append(h); print("STEP", json.dumps(h), flush=True)
            if n > 2 and (n - 2) % 16 and os.path.exists(old := f"{adapter(n - 2)}/optimizer.pt"): os.remove(old)     # kept: the last two and every 16th, to go back to
            if why := guard(H): raise Fatal(f"step {n}: {why}")
            evals(n)
    except Fatal as e: common.write(f"{out}/FATAL", str(e)); print("FATAL", e, flush=True); return 3
    finally: srv.stop()
    return 0


def main(what, path):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(75))
    if what == "train": return train(path)
    cfg = json.load(open(path)); todo = [e for e in cfg["evals"] if not os.path.exists(f"{cfg['out']}/{e['name']}/summary.json")]
    if not todo: return 0
    srv = Server(cfg)
    try:
        for e in todo: srv.use(e["name"], e["adapter"]); evaluate(srv, e["name"], e["faults"], e["tries"], f"{cfg['out']}/{e['name']}")
    finally: srv.stop()
    return 0


if __name__ == "__main__": sys.exit(main(*sys.argv[1:3]))
