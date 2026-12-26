"""What fault an episode had: WeightSmith's own fault spec, replayed on the CPU from (cls, key, seed). Read-only, no GPU.
    cd ~/weightsmith_qwen/ds
    CUDA_VISIBLE_DEVICES= nice -n 19 ../env/bin/python ~/rl/fault_truth.py backfill ~/sft3/gen/eps [~/sft2/gen/eps ...]
    CUDA_VISIBLE_DEVICES= nice -n 19 ../env/bin/python ~/rl/fault_truth.py check ~/sft3/gen/eps     replay vs the spec new episodes saved
    CUDA_VISIBLE_DEVICES= nice -n 19 ../env/bin/python ~/rl/fault_truth.py infocheck                 meta-device info == loaded-model info

Why: the episode files saved before 24 Dec (gen_recovery.py from then on saves `fault_truth` itself) hold only cls/key/seed and a
fault hash. rollout.attempt draws the spec as C.spec(Random(f"{cls}|{key}|{seed}|spec"), model id, models.info(model)) BEFORE
planting, and models.info reads only the config and module layout, so the same spec comes out of a model built on the meta
device (no weights, no GPU). What plant() itself returned is NOT replayed (it needs the weights; some classes fine-tune), so a
sidecar has `spec` only, with `private: null`. The route (solve()'s steps) needs the sandbox and the GPU: not backfilled.
Writes <gen>/truth/NNNNNN.json for each <gen>/eps/NNNNNN.json: a directory of its own, so nothing that reads eps/*.json (build_sft2,
status.py, the explorer's index) ever sees a sidecar (build_sft2 also skips *.truth.json). Never rewrites an episode."""
import ast, json, os, random, re, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
DS = os.path.expanduser("~/weightsmith_qwen/ds")
sys.path.insert(0, DS)
ID = re.compile(r"^\d{1,9}\.json$")
MAX = 4000   # bytes of JSON per field, as gen_recovery.truth()


def clip(x, limit=MAX):
    """x as JSON-safe data, cut to about `limit` bytes of JSON (long lists shortened, then the whole thing as a string)"""
    x = json.loads(json.dumps(x, default=str, allow_nan=True), parse_constant=str)
    s = json.dumps(x)
    if len(s) <= limit:
        return x
    def short(v, n):
        if isinstance(v, list):
            return [short(y, n) for y in v[:n]] + ([f"... {len(v) - n} more"] if len(v) > n else [])
        if isinstance(v, dict):
            return {k: short(y, n) for k, y in v.items()}
        return v
    for n in (32, 12, 4):
        y = short(x, n)
        if len(json.dumps(y)) <= limit:
            return y
    return s[:limit - 20] + " ... (cut)"


def cls_info(c):
    """class name and docstring, read from ds/classes/<c>.py without importing it"""
    try:
        src = open(f"{DS}/classes/{c}.py").read(); t = ast.parse(src)
        doc = ast.get_docstring(t) or ""
        m = re.search(r'^ID,NAME,STATUS,GATE,BUDGET\s*=\s*"[^"]*","([^"]*)"', src, re.M)
        return dict(name=m.group(1) if m else None, doc=doc)
    except (OSError, SyntaxError):
        return dict(name=None, doc=None)


_INFO = {}


def info(key):
    """models.info of the original model, built on the meta device from its config (no weights read)"""
    if key not in _INFO:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        from core import models
        cfg = AutoConfig.from_pretrained(models.MODELS[key])
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
        _INFO[key] = models.info(m); del m
    return _INFO[key]


def spec(cls, key, seed):
    import importlib
    from core import models
    C = importlib.import_module("classes." + cls)
    return C.spec(random.Random(f"{C.ID}|{key}|{seed}|spec"), models.MODELS[key], info(key))   # = rollout.attempt's draw


def truth_path(d, f):
    """<gen>/eps/NNNNNN.json -> <gen>/truth/NNNNNN.json (made if missing)"""
    t = os.path.join(os.path.dirname(os.path.abspath(d)), "truth"); os.makedirs(t, exist_ok=True)
    return os.path.join(t, f)


def eps(d):
    return sorted(f for f in os.listdir(d) if ID.match(f))


def backfill(dirs):
    import resource
    n = dict(written=0, skipped=0, failed=0)
    for d in dirs:
        for f in eps(d):
            out = truth_path(d, f)
            if os.path.exists(out):
                n["skipped"] += 1; continue
            try:
                e = json.load(open(f"{d}/{f}"), parse_constant=str)
            except (ValueError, OSError):
                n["failed"] += 1; continue
            if e.get("fault_truth"):
                n["skipped"] += 1; continue   # saved by gen_recovery itself
            md = e.get("metadata") or {}; p = e.get("plan") or {}
            c, k, s = md.get("cls") or p.get("cls"), md.get("key") or p.get("key"), md.get("seed") or p.get("seed")
            rec = dict(version=1, source="replay", made=time.strftime("%Y-%m-%d %H:%M:%S %Z"), cls=c, key=k, seed=s, **cls_info(c),
                       private=None, route=None, fault_id=md.get("fault_id"))
            try:
                rec["spec"] = clip(spec(c, k, s))
            except Exception as x:   # recorded, not fatal: the panel then shows the class only
                rec["spec"] = None; rec["error"] = f"{type(x).__name__}: {x}"[:300]; n["failed"] += 1
            tmp = out + ".tmp"
            json.dump(rec, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, out); n["written"] += 1
        print(d, n, f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB", flush=True)
    return n


def check(dirs):
    """episodes that saved fault_truth themselves: does the CPU replay give the same spec?"""
    same = diff = 0
    for d in dirs:
        for f in eps(d):
            try:
                e = json.load(open(f"{d}/{f}"), parse_constant=str)
            except (ValueError, OSError):
                continue
            ft = e.get("fault_truth")
            if not ft or ft.get("spec") is None:
                continue
            md = e["metadata"]; r = clip(spec(md["cls"], md["key"], md["seed"]))
            if json.dumps(r, sort_keys=True) == json.dumps(ft["spec"], sort_keys=True):
                same += 1
            else:
                diff += 1; print("DIFF", d, f, md["cls"], md["key"], json.dumps(r)[:200], "|", json.dumps(ft["spec"])[:200])
    print(dict(same=same, diff=diff))


def infocheck():
    """meta-device info vs models.info of the model loaded on the CPU (weights read, ~2-7 GB RAM each)"""
    import torch
    from transformers import AutoModelForCausalLM
    from core import models
    for key, path in models.MODELS.items():
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa")
        real = models.info(m); del m
        print(key, "same" if real == info(key) else f"DIFF real={real} meta={info(key)}", flush=True)


if __name__ == "__main__":
    os.chdir(DS)
    cmd, rest = sys.argv[1], [os.path.expanduser(x) for x in sys.argv[2:]]
    {"backfill": lambda: backfill(rest), "check": lambda: check(rest), "infocheck": infocheck}[cmd]()
