"""Backfill the intended-fix route (and plant()'s own output) of episodes saved before gen_recovery.py recorded them.
Runs on a machine with WeightSmith and a free GPU share (not the generation machines), from its own directory holding copies
of gen_recovery.py and rollout.py (the versions that generated the data), so the route comes from the same code path.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/route_bf/route_backfill.py auto --verify verify.jsonl --jobs jobs.jsonl --out ~/route_bf/out --workers 6
    ../env/bin/python ~/route_bf/route_backfill.py one --job '{...}' --out result.json       (one fault, in this process)
    ../env/bin/python ~/route_bf/route_backfill.py compare --verify verify.jsonl --out ~/route_bf/out
    python3 route_backfill.py merge --results ~/route_bf_in --host h1      (on a data machine: results -> episode sidecars)

A job is one episode: host, gen, id, cls, key, seed, mode, i, fault_id, head (its system prompt and ticket), and for the
verification set its saved route. Per job, in a subprocess, under core's GPU reservation (gpu.reserve(models.PEAK[key]), as
gen_recovery.one): the setup lines of rollout.attempt, verbatim (load, spec, plant under the solve seed, write, dir hash, case),
then gen_recovery.route() in a scratch sandbox. Nothing is written as a route unless
  - the re-planted fault's id equals the episode's fault_id (the dir hash of the planted files: the same weights), and
  - the rebuilt system prompt + ticket equal the episode's first two messages (the same case: variables, budget, ticket).
`auto` first runs the verification set (episodes that saved their route at generation time) and goes on to the rest only if
every one of them matches step for step. Results: <out>/<host>_<gen>_<id>.json, one per job; never touches the episodes."""
import argparse, concurrent.futures as cf, json, os, random, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.expanduser("~/weightsmith_qwen/ds")


def name(j):
    return f"{j['host']}_{j['gen'].replace('/', '-')}_{j['id']}.json"


def one(j, out):
    sys.path.insert(0, HERE); sys.path.insert(0, DS); os.chdir(DS)
    import torch
    import gen_recovery as G
    from core import run, models, sandbox, scoring, gpu
    C = run.load_cls(j["cls"]); key, seed = j["key"], j["seed"]
    ss = run.solve_seed(C.ID, key, seed); rng = lambda s: random.Random(f"{C.ID}|{key}|{seed}|{s}")
    md = (run.ROOT + "/tmp" if models.GB[key] > 4 else "/dev/shm") + f"/rlbf_{C.ID}_{key}_{seed}_{os.getpid()}"
    r = {k: j.get(k) for k in ("host", "gen", "id", "cls", "key", "seed", "mode", "i", "fault_id")}
    r.update(route_source="backfill", made=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), checks={}, error=None)
    t0 = time.time()
    try:
        with gpu.reserve(models.PEAK[key]):
            r["reserve_wait_s"] = round(time.time() - t0, 1); ev = run.Evidence(key)
            # = rollout.attempt's setup
            ev.park(); m, tok = models.load(key); sp = C.spec(rng("spec"), models.MODELS[key], models.info(m)); spec = json.loads(json.dumps(sp))
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(ss); private = C.plant(m, tok, sp) or {}
            torch.set_grad_enabled(False); sandbox.write_model(m, tok, md); del m, tok; run.clean(); fh = scoring.dir_hash(md)
            fid = private.get("fault_id") or sp.get("fault_id") or fh + (f"|{seed}" if C.GATE == "unchanged" else "")
            fault_id = f"{C.ID}|{key}|{fid}"
            ev.dir = md; ev.f = None; c = C.case(ev, sp, rng("case")); ev.park(); ev.dir = None
            names = ", ".join(f"`{v}`" for v in c["vars"])   # = rollout.attempt's first two messages
            head = [dict(role="system", content=sandbox.SYSTEM.format(vars=" and " + names if names else "")), dict(role="user", content=c["report"])]
            r["checks"] = dict(fault_id=fault_id == j["fault_id"], system=head[0]["content"] == j["head"][0]["content"],
                               ticket=head[1]["content"] == j["head"][1]["content"])
            r.update(spec=G.clip(spec), private=G.clip(private), replanted_fault_id=fault_id, plant_seconds=round(time.time() - t0 - r["reserve_wait_s"], 1))
            if not all(r["checks"].values()):
                r["error"] = "not the episode's fault or case: " + ", ".join(k for k, v in r["checks"].items() if not v)
            else:
                rec = dict(budget=c.get("budget", getattr(C, "BUDGET", 400)))
                t1 = time.time(); steps, why = G.route(C, dict(key=key, seed=seed, i=j.get("i")), rec, c["vars"], ss, head=head, md=md)
                r.update(route=rec.get("route_full"), hint_steps=len(steps), route_seconds=round(time.time() - t1, 1))
    except Exception as e:
        if "out of memory" in str(e).lower() or type(e).__name__ in ("OutOfMemoryError", "SandboxOOM"):
            # as gen_recovery.one: no result file, exit 3; run_jobs tries again after a minute (a fresh process, fresh reservation)
            shutil.rmtree(md, ignore_errors=True); print(f"oom: {repr(e)[-200:]}", file=sys.stderr); sys.exit(3)
        import traceback
        r["error"] = f"{type(e).__name__}: {e}"[:300]; r["trace"] = traceback.format_exc()[-1500:]
    finally:
        shutil.rmtree(md, ignore_errors=True)
    r["total_seconds"] = round(time.time() - t0, 1)
    tmp = out + ".tmp"; json.dump(r, open(tmp, "w"), ensure_ascii=False, default=str); os.replace(tmp, out)
    print(json.dumps({k: r.get(k) for k in ("id", "cls", "key", "checks", "error", "hint_steps", "total_seconds")}), flush=True)


def run_jobs(jobs, out, workers):
    os.makedirs(out, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(f"{out}/{name(j)}")]
    print(time.strftime("%H:%M"), f"{len(todo)} jobs ({len(jobs) - len(todo)} done before)", flush=True)

    def go(j):
        f = f"{out}/{name(j)}"
        for k in range(3):   # an out-of-memory exit leaves no file: try again later, as gen_recovery.run_all
            p = subprocess.run(["timeout", "2400", "nice", "-n", "10", sys.executable, os.path.abspath(__file__), "one", "--job", json.dumps(j), "--out", f],
                               cwd=DS, capture_output=True, text=True)
            if os.path.exists(f):
                break
            print(time.strftime("%H:%M"), j["id"], f"no result (exit {p.returncode}, try {k + 1}): {p.stderr.strip()[-200:]}", flush=True); time.sleep(60)
        print(time.strftime("%H:%M"), j["host"], j["id"], j["cls"], j["key"], (p.stdout.strip().splitlines() or [""])[-1][:240], flush=True)
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, todo))


def compare(verify, out):
    """step for step: the backfilled route vs the route the episode saved at generation time"""
    res = dict(match=0, differ=0, failed=0, missing=0, details=[])
    for j in verify:
        f = f"{out}/{name(j)}"
        if not os.path.exists(f):
            res["missing"] += 1; continue
        r = json.load(open(f)); a, b = r.get("route"), j.get("saved_route")
        if r.get("error") or a is None:
            res["failed"] += 1; res["details"].append(dict(id=j["id"], host=j["host"], error=r.get("error"), checks=r.get("checks"))); continue
        if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True):
            res["match"] += 1; continue
        res["differ"] += 1
        sa, sb = a.get("steps") or [], b.get("steps") or []
        first = next((k for k in range(max(len(sa), len(sb))) if k >= len(sa) or k >= len(sb) or sa[k] != sb[k]), None)
        res["details"].append(dict(id=j["id"], host=j["host"], steps=[len(sa), len(sb)], first_diff=first,
                                   fields=sorted(x for x in ("tag", "say", "hint_tag", "hint_say", "code") if first is not None and first < min(len(sa), len(sb)) and sa[first].get(x) != sb[first].get(x)),
                                   other=sorted(k for k in set(a) | set(b) if k != "steps" and a.get(k) != b.get(k))))
    return res


def merge(results, host):
    """on a data machine: put this host's verified results into the episode sidecars <gen>/truth/<id>.json (standard library
    only; never writes an episode file). Results with an error, failed checks or no route are skipped."""
    n = dict(written=0, skipped=0, other_host=0)
    for f in sorted(os.listdir(results)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(f"{results}/{f}"))
        if r.get("host") != host:
            n["other_host"] += 1; continue
        if r.get("error") or not r.get("route") or not all((r.get("checks") or {}).values()) or not r.get("checks"):
            n["skipped"] += 1; continue
        d = os.path.join(os.path.expanduser("~"), r["gen"], "truth"); os.makedirs(d, exist_ok=True); sc = f"{d}/{r['id']}.json"
        t = json.load(open(sc)) if os.path.exists(sc) else dict(version=1, source=None, cls=r["cls"], key=r["key"], seed=r["seed"], spec=None, private=None)
        t.update(route=r["route"], route_source="backfill", route_made=r.get("made"), backfill_checks=r["checks"])
        if t.get("private") is None:
            t.update(private=r.get("private"), private_source="backfill")
        if t.get("spec") is None:
            t["spec"] = r.get("spec")
        tmp = sc + ".tmp"; json.dump(t, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, sc); n["written"] += 1
    print(json.dumps(n))


def load(f):
    return [json.loads(l) for l in open(f) if l.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["one", "run", "compare", "auto", "merge"])
    ap.add_argument("--job"); ap.add_argument("--jobs"); ap.add_argument("--verify"); ap.add_argument("--out", default=os.path.expanduser("~/route_bf/out"))
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--results"); ap.add_argument("--host")
    a = ap.parse_args()
    if a.cmd == "one":
        one(json.loads(a.job), a.out)
    elif a.cmd == "run":
        run_jobs(load(a.jobs), a.out, a.workers)
    elif a.cmd == "merge":
        merge(os.path.expanduser(a.results), a.host)
    elif a.cmd == "compare":
        print(json.dumps(compare(load(a.verify), a.out), indent=1))
    else:
        v = load(a.verify)
        run_jobs(v, a.out, a.workers); c = compare(v, a.out)
        json.dump(c, open(f"{a.out}/../verify_report.json", "w"), indent=1); print(json.dumps(c, indent=1), flush=True)
        if c["match"] != len(v):
            print(time.strftime("%H:%M"), f"VERIFY FAILED ({c['match']} of {len(v)} match): not running the backfill", flush=True); sys.exit(2)
        print(time.strftime("%H:%M"), f"VERIFY OK ({c['match']} of {len(v)}): backfill starts", flush=True)
        run_jobs(load(a.jobs), a.out, a.workers)
        print(time.strftime("%H:%M"), "BACKFILL_DONE", flush=True)
