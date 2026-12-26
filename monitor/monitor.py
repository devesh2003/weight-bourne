"""Live status page for the Lambda runs, served on this Mac only: http://127.0.0.1:8787
    python3 monitor/monitor.py            (HOSTS / KEY below; nothing is installed on the servers)
Every 30 s it runs status.py on each server over ssh and keeps the latest snapshot; the page polls /api/status."""
import gzip, hmac, json, os, re, subprocess, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOSTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hosts.json")   # {"label": "ip" or "local"}; not in git
HOSTS = json.loads(os.environ.get("WB_HOSTS", "{}")) or (json.load(open(HOSTS_FILE)) if os.path.exists(HOSTS_FILE) else {})
KEY = os.path.expanduser(os.environ.get("WB_KEY", "~/Desktop/Pinewheel/basic-lambda.pem"))
PORT, EVERY = int(os.environ.get("WB_PORT", 8787)), 30
BIND = os.environ.get("WB_BIND", "127.0.0.1")      # 0.0.0.0 on a server: then set WB_TOKEN, and open the page as /?t=<token>
TOKEN = os.environ.get("WB_TOKEN", "")
HERE = os.path.dirname(os.path.abspath(__file__))
state = {name: dict(ok=False, error="not polled yet") for name in HOSTS}
DATA = os.path.expanduser(os.environ.get("WB_DATA", "~/dataset_final"))   # the SFT dataset shown by /data (only where it exists)
for d in ("~/ckpt_eval", os.path.join(HERE, "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
_rows = {}


def rows(split):
    """the dataset split, loaded once (it is a few tens of MB)"""
    if split not in _rows:
        f = f"{DATA}/{split}.jsonl"
        _rows[split] = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    return _rows[split]


_index = []


def index():
    """one summary line per transcript, for the explorer's table and charts (built once: ~12 s of difflib)"""
    if _index:
        return _index
    try:
        import behavior as B
    except ImportError:
        B = None
    out = []
    for split in ("train", "validation"):
        for i, r in enumerate(rows(split)):
            md, m = r.get("metadata") or {}, r["messages"]
            b = B.metrics(m) if B else {}
            user = next((x.get("content") or "" for x in m if x["role"] == "user"), "")
            out.append(dict(split=split, i=i, id=md.get("id"), cls=md.get("fault_class"), target=md.get("target_model"),
                            difficulty=md.get("difficulty"), outcome=md.get("outcome_type"), wrong=md.get("has_wrong_turn"),
                            coding=md.get("has_coding_error"), source=md.get("source"), calls=b.get("calls"), errors=b.get("errors"),
                            trained=len(r.get("train_on_message_indices") or []), messages=len(m), chars=len(json.dumps(m)),
                            user=user[:220]))
    _index[:] = out
    return out


# ---- episode explorer (/episodes): SFT v2/v3 generation episodes, read on each machine by eps_remote.py ----
DATASETS = {"sft3": dict(dir="sft3/gen/eps", label="SFT v3", ctx_limit=30000),     # dirs must match eps_remote.DIRS
            "sft2": dict(dir="sft2/gen/eps", label="SFT v2", ctx_limit=30000),
            "eval": dict(dir="ckpt_eval/runs", label="Evals by checkpoint", ctx_limit=65536)}   # 25 Dec: eval episodes, #1 and #3     # (H100 #1's sft2/gen2 is a copy of #2's gen)
EPS_EVERY = 120                                       # seconds between index refreshes (only new or changed files are read)
SLUG = {}                                             # "h1" -> host label, from "#1" in the label
for _n, (_name, _ip) in enumerate(HOSTS.items()):
    _m = re.search(r"#(\d+)", _name)
    SLUG[f"h{_m.group(1)}" if _m and f"h{_m.group(1)}" not in SLUG else f"x{_n}"] = _name
EPS = {ds: {s: dict(ids={}, rows={}, ok=None, error=None, polled=None, seconds=None) for s in SLUG} for ds in DATASETS}
EPS_LOCK = threading.Lock()
_one, _search = {}, {}
_CLASSES = None                                        # fault class legend, filled on first request                                # small caches: whole episodes, search results


def remote(slug, args, timeout=180):
    """run eps_remote.py on a machine with ARGS = args; the restricted key there only runs `python3 -` from stdin"""
    ip = HOSTS[SLUG[slug]]
    cmd = ["python3", "-"] if ip == "local" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-i", KEY, f"ubuntu@{ip}", "python3", "-"]
    script = "ARGS = " + repr(args) + "\n" + open(f"{HERE}/eps_remote.py").read()
    r = subprocess.run(cmd, input=script, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "no output").strip()[-300:])
    return json.loads(r.stdout)


def eps_refresh(ds, slug):
    st = EPS[ds][slug]; t0 = time.time()
    try:
        with EPS_LOCK:
            known = dict(st["ids"])
        r = remote(slug, dict(op="index", dir=DATASETS[ds]["dir"], known=known))
        with EPS_LOCK:
            for row in r["summaries"]:
                st["rows"][row["id"]] = dict(row, host=slug)
            for i in list(st["rows"]):
                if i not in r["ids"]:
                    st["rows"].pop(i)          # deleted, or unreadable right now
            st["ids"] = {i: mt for i, mt in r["ids"].items() if i in st["rows"]}
            st.update(ok=True, error=None, polled=time.time(), seconds=round(time.time() - t0, 1))
    except Exception as e:
        with EPS_LOCK:
            st.update(ok=False, error=str(e)[-300:], polled=time.time())


def eps_poll(ds, slug, delay):
    time.sleep(delay)
    while True:
        eps_refresh(ds, slug)
        time.sleep(EPS_EVERY)


def eps_index(ds):
    with EPS_LOCK:
        hosts = [dict(slug=s, name=SLUG[s], n=len(v["rows"]), ok=v["ok"], error=v["error"], polled=v["polled"], seconds=v["seconds"])
                 for s, v in EPS[ds].items()]
        rows = [r for v in EPS[ds].values() for r in v["rows"].values()]
        if ds == "eval":       # #1 holds copies of #3's base / SFT v3 pilot / RL 8 / RL 16 evals: each episode once
            rows = list({r["id"]: r for r in sorted(rows, key=lambda r: r["host"] != "h3")}.values())
    return dict(now=time.time(), ds=ds, every=EPS_EVERY, hosts=hosts, rows=rows,
                datasets={k: dict(label=v["label"], ctx_limit=v["ctx_limit"]) for k, v in DATASETS.items()})


TOKENIZE = os.environ.get("WB_TOKENIZE", "http://127.0.0.1:8000/tokenize")   # the policy's own tokenizer, via vLLM


_TOK = None
_TOK_FILE = os.environ.get("WB_TOKENIZER_JSON", "")   # local archive mode: Qwen4's own tokenizer.json, so no vLLM is needed


def _ntok(text):
    import urllib.request
    global _TOK
    if not text:
        return 0
    if _TOK_FILE:
        if _TOK is None:
            from tokenizers import Tokenizer
            _TOK = Tokenizer.from_file(_TOK_FILE)
        return len(_TOK.encode(text, add_special_tokens=False).ids)
    req = urllib.request.Request(TOKENIZE, data=json.dumps(dict(prompt=text, add_special_tokens=False)).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=10))["count"]


def count_tokens(msgs):
    """exact token counts per piece: text (any message), code (each tool call of an assistant turn), keyed by message index"""
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for i, m in enumerate(msgs):
        c = m.get("content")
        jobs.append((i, "text", None, c if isinstance(c, str) else json.dumps(c) if c else ""))
        for k, tc in enumerate(m.get("tool_calls") or []):
            a = (tc.get("function") or {}).get("arguments") or tc.get("arguments") or ""   # eval records keep arguments on the call itself
            try:
                a = json.loads(a).get("code", a) if isinstance(a, str) else a.get("code", json.dumps(a))
            except (ValueError, AttributeError):
                pass
            jobs.append((i, "code", k, a if isinstance(a, str) else json.dumps(a)))
    with ThreadPoolExecutor(8) as ex:
        ns = list(ex.map(lambda j: _ntok(j[3]), jobs))
    out = dict(text={}, code={})
    for (i, kind, k, _), n in zip(jobs, ns):
        if kind == "text":
            out["text"][str(i)] = n
        else:
            out["code"].setdefault(str(i), []).append(n)
    return out


def eps_one(ds, slug, i):
    with EPS_LOCK:
        mt = EPS[ds][slug]["ids"].get(i)
    key = (ds, slug, i)
    if key in _one and mt is not None and _one[key]["mtime"] == mt:
        return _one[key]
    r = remote(slug, dict(op="one", dir=DATASETS[ds]["dir"], id=i), timeout=60)
    if "error" in r:
        return r
    r.update(ds=ds, host=slug, id=i)
    try:
        r["tok"] = count_tokens(r.get("episode", {}).get("messages") or [])
    except Exception as e:   # the model server is down or restarting: the page falls back to character estimates
        r["tok_error"] = repr(e)[:200]
    if len(_one) > 60:
        _one.pop(next(iter(_one)))
    _one[key] = r
    return r


def eps_search(ds, q, scope):
    key = (ds, q, scope)
    if key in _search and time.time() - _search[key]["at"] < 90:
        return _search[key]["res"]
    hits, errors = {}, {}

    def go(s):
        try:
            hits[s] = remote(s, dict(op="search", dir=DATASETS[ds]["dir"], q=q, scope=scope), timeout=90)["hits"]
        except Exception as e:
            errors[s] = str(e)[-200:]
    th = [threading.Thread(target=go, args=(s,)) for s in SLUG]
    [t.start() for t in th]; [t.join() for t in th]
    res = dict(q=q, scope=scope, hits=hits, errors=errors)
    if len(_search) > 100:
        _search.clear()
    _search[key] = dict(at=time.time(), res=res)
    return res


def poll(name, ip):
    while True:
        try:
            cmd = ["python3", "-"] if ip == "local" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-i", KEY, f"ubuntu@{ip}", "python3", "-"]
            r = subprocess.run(cmd, stdin=open(f"{HERE}/status.py"), capture_output=True, text=True, timeout=90)
            state[name] = dict(ok=True, polled=time.time(), **json.loads(r.stdout)) if r.returncode == 0 else \
                dict(state[name], ok=False, error=(r.stderr or "no output")[-300:], polled=time.time())
        except Exception as e:      # keep the last good snapshot, mark it stale
            state[name] = dict(state[name], ok=False, error=str(e)[-300:], polled=time.time())
        time.sleep(EVERY)


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if TOKEN and not hmac.compare_digest(q.get("t", [""])[0].encode(), TOKEN.encode()):
            self.send_response(404); self.end_headers(); return
        arg = lambda k: q.get(k, [""])[0]
        if u.path == "/api/eps/classes":     # fault classes for the eval explorer's legend, read once from a machine with WeightSmith
            global _CLASSES
            for sl in ([] if _CLASSES else ["h3", "h1", "h2"]):
                try:
                    _CLASSES = remote(sl, dict(op="classes"), timeout=60)["classes"]; break
                except Exception:
                    continue
            return self.send(200, json.dumps(dict(classes=_CLASSES or {})).encode(), "application/json")
        if u.path.startswith("/api/eps/"):
            ds, host, i, scope = arg("ds") or "sft3", arg("host"), arg("id"), arg("scope") or "all"
            if ds not in DATASETS:
                return self.send(400, b'{"error": "unknown dataset"}', "application/json")
            if u.path == "/api/eps/index":
                res = eps_index(ds)
            elif u.path == "/api/eps/one":
                if host not in SLUG or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,60}/[A-Za-z0-9][A-Za-z0-9._-]{0,90}" if ds == "eval" else r"\d{1,9}", i) or ".." in i:
                    return self.send(400, b'{"error": "bad host or id"}', "application/json")
                try:
                    res = eps_one(ds, host, i)
                except Exception as e:
                    res = dict(error=str(e)[-300:])
            elif u.path == "/api/eps/search":
                if scope not in ("all", "model", "tool", "ticket") or not 0 < len(arg("q")) <= 200:
                    return self.send(400, b'{"error": "bad query"}', "application/json")
                res = eps_search(ds, arg("q"), scope)
            else:
                return self.send(404, b'{"error": "no such endpoint"}', "application/json")
            return self.send(200, json.dumps(res).encode(), "application/json")
        if u.path == "/api/data/index":
            body, kind = json.dumps(index()).encode(), "application/json"
        elif u.path == "/api/data/row":
            rs = rows(q.get("split", ["train"])[0]); i = int(q.get("i", ["0"])[0])
            body, kind = json.dumps(rs[i] if 0 <= i < len(rs) else None).encode(), "application/json"
        elif u.path.startswith("/api/"):
            body, kind = json.dumps(dict(now=time.time(), hosts=state)).encode(), "application/json"
        elif u.path == "/data":
            body, kind = open(f"{HERE}/data.html", "rb").read(), "text/html; charset=utf-8"
        elif u.path == "/evals":
            body, kind = open(f"{HERE}/evals.html", "rb").read(), "text/html; charset=utf-8"
        elif u.path == "/results":
            body, kind = open(f"{HERE}/results.html", "rb").read(), "text/html; charset=utf-8"
        elif u.path == "/episodes":
            body, kind = open(f"{HERE}/episodes.html", "rb").read(), "text/html; charset=utf-8"
        else:
            body, kind = open(f"{HERE}/index.html", "rb").read(), "text/html; charset=utf-8"
        self.send(200, body, kind)

    def send(self, code, body, kind):
        if len(body) > 2048 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            body = gzip.compress(body, 5); enc = True
        else:
            enc = False
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        if enc:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


threading.Thread(target=index, daemon=True).start()   # warm the explorer's index
for name, ip in HOSTS.items():
    threading.Thread(target=poll, args=(name, ip), daemon=True).start()
for _k, _ds in enumerate(DATASETS):
    for _j, _s in enumerate(SLUG):
        threading.Thread(target=eps_poll, args=(_ds, _s, 2 + 20 * _k + 3 * _j), daemon=True).start()
print(f"monitor on http://{BIND}:{PORT}", flush=True)
ThreadingHTTPServer((BIND, PORT), Page).serve_forever()
