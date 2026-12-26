"""Read-only helper for the episode explorer (/episodes). monitor.py pipes it to `python3 -` on each machine (over ssh for remote
ones, or locally), with one line `ARGS = {...}` put in front of it. Standard library only; prints one JSON object.
    ARGS = {"op": "index", "dir": "sft3/gen/eps", "known": {"002400": 1735000000.0, ...}}   summaries of new or changed files
    ARGS = {"op": "one", "dir": "sft3/gen/eps", "id": "002400"}                            one whole episode + its fault card
    ARGS = {"op": "search", "dir": "sft3/gen/eps", "q": "rotary", "scope": "all"}         ids whose messages contain q
Only files named <digits>.json directly inside ~/<dir> are ever opened; dir must be one of DIRS. Two exceptions, both read-only, for the
"one" op's fault card: ~/<gen>/truth/<digits>.json (the fault sidecar rl/fault_truth.py writes for <gen>/eps/<digits>.json) and
~/weightsmith_qwen/ds/classes/<CLS>.py (its docstring and NAME, parsed as text; never imported), CLS matching CLS_RE."""
import glob, json, os, re, sys

ARGS = globals().get("ARGS") or {}
DIRS = {"sft3/gen/eps", "sft2/gen/eps", "ckpt_eval/runs"}   # the same list as monitor.py's DATASETS: nothing else can be read
# 25 Dec: eval records (ckpt_eval/ws_eval.py): ~/ckpt_eval/runs/<model>/<cls>_<key>_<seed>.json, id "<model>/<name>", transcript in
# "log"; norm() turns one into the episode shape below, with the checkpoint as its "mode" (so the mode filter picks the checkpoint)
NESTED = {"ckpt_eval/runs"}
NID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,60}/[A-Za-z0-9][A-Za-z0-9._-]{0,90}$")
OUT_OF_TURNS = "You are out of turns"           # rollout.OUT_OF_TURNS: the user message that forces the final report
MAX_TURNS = 40                                   # gen_recovery.MAX_TURNS: the call cap
ID = re.compile(r"^\d{1,9}$")
CLS_RE = re.compile(r"^[A-Z]\d{0,2}$")
CLASSES = "weightsmith_qwen/ds/classes"
# gen_recovery.py saves fault_truth / route itself from this time on (24 Dec 2026, 09:46 UTC); older episodes have a replayed spec only
RECORDED_FROM = 1798105607


def load(f):
    """the file as JSON; NaN / Infinity (written by Python, rejected by browsers) become strings, e.g. 'NaN'"""
    with open(f) as fh:
        return json.load(fh, parse_constant=str)


def base():
    d = ARGS.get("dir")
    if ARGS.get("op") == "classes":
        return None
    if d not in DIRS:
        raise SystemExit(json.dumps(dict(error="unknown dataset dir")))
    return os.path.join(os.path.expanduser("~"), d)


def nested():
    return ARGS.get("dir") in NESTED


def ok_id(i):
    return bool(NID.match(i) and ".." not in i) if nested() else bool(ID.match(i))


def fid(f):
    return os.path.relpath(f, base())[:-5]


ERR = re.compile(r"(?m)^(Traceback \(most recent call last\)|\w*(Error|Exception)(: |$))")   # = ckpt_eval/behavior.py


def behaviour(msgs, cap=MAX_TURNS):
    """ckpt_eval/behavior.metrics, copied (stdlib only): calls, errors, repeats, near-repeats, stuck (the same code 3+ times in
    a row), recoveries, cap hit. The numbers the eval tables show, per episode"""
    import difflib
    cs, pending = [], []
    for m in msgs:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                f = c.get("function", c); a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        a = {"code": a}
                pending.append([(a.get("code") if isinstance(a, dict) else str(a)) or "", None])
        elif m.get("role") == "tool" and pending:
            q = pending.pop(0); q[1] = m.get("content"); cs.append(q)
    cs += pending
    nrm = lambda code: "\n".join(l.rstrip() for l in str(code).strip().splitlines() if l.strip())
    iserr = lambda o: str(o or "").startswith("error:") or bool(ERR.search(str(o or "")))
    codes = [nrm(c) for c, _ in cs]; err = [iserr(o) for _, o in cs]; n = len(cs)
    rep_ = [codes[k] == codes[k - 1] for k in range(1, n)]
    near = [codes[k] == codes[k - 1] or difflib.SequenceMatcher(None, codes[k - 1], codes[k]).ratio() >= 0.95 for k in range(1, n)]
    run = best = 1 if n else 0
    for r in rep_:
        run = run + 1 if r else 1; best = max(best, run)
    after = [(err[k + 1], codes[k + 1] == codes[k]) for k in range(n - 1) if err[k]]
    return dict(calls=n, errors=sum(err), repeats=sum(rep_), near_repeats=sum(near), repeat_streak=best, stuck=best >= 3,
                recoveries=sum(1 for e2, same in after if not e2 and not same), cap_hit=n >= cap)


def classes():
    """every fault class: ID, NAME, GATE and docstring, read as text from ds/classes (never imported)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser("~"), CLASSES, "*.py"))):
        c = os.path.basename(f)[:-3]
        if CLS_RE.match(c):
            info = cls_info(c)
            try:
                m = re.search(r'^ID,NAME,STATUS,GATE,BUDGET\s*=\s*"[^"]*","[^"]*","[^"]*","([^"]*)"', open(f).read(), re.M)
            except OSError:
                m = None
            out[c] = dict(name=info["name"], doc=info["doc"], gate=m.group(1) if m else None)
    return dict(classes=out)


def norm(e, f):
    """an eval record as an episode: messages from its log, metadata from its top-level fields, the planted fault as its card"""
    if not nested() or e.get("messages"):
        return e
    msgs, model = e.get("log") or [], e.get("llm") or os.path.basename(os.path.dirname(f))
    calls = sum(len(m.get("tool_calls") or []) for m in msgs if m.get("role") == "assistant")
    md = dict(outcome=e.get("outcome"), reason=e.get("reason"), cls=e.get("cls"), key=e.get("key") or e.get("model"),
              seed=e.get("seed"), fault_id=e.get("fault_id"), total_seconds=e.get("total_seconds"), runs=e.get("runs"),
              policy=model, turns=sum(1 for m in msgs if m.get("role") == "assistant"),
              gen_tokens=sum((r or {}).get("tokens") or 0 for r in (e.get("raw_replies") or []) if isinstance(r, dict)) or None,
              forced_report=any(m.get("role") == "user" and OUT_OF_TURNS in str(m.get("content") or "") for m in msgs))
    out = {k: v for k, v in e.items() if k != "log"}
    out.update(messages=msgs, metadata=md, behaviour=behaviour(msgs),
               plan=dict(mode=model, cls=md["cls"], key=md["key"], seed=md["seed"]),
               fault_truth=dict(source="eval record", spec=e.get("spec"), private=e.get("private"), name=e.get("name")))
    return out


def text_of(m):
    """everything a message shows: its text and the code of its tool calls"""
    s = m.get("content") or ""
    if not isinstance(s, str):
        s = json.dumps(s)
    for c in m.get("tool_calls") or []:
        a = (c.get("function") or {}).get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                pass
        s += "\n" + (a.get("code") if isinstance(a, dict) and isinstance(a.get("code"), str) else json.dumps(a))
    return s


def end_of(e, md, msgs):
    """how the episode's loop ended. forced_report is set whenever the loop ran out (context or call cap); the cap is
    MAX_TURNS assistant turns with tool calls, so fewer turns than that with forced_report = cut off by the context limit."""
    if not msgs or len(msgs) <= 2:
        return "no transcript"           # stopped before the model's first turn (eval_fault, weak_fault, crash while planting)
    call_turns = sum(1 for m in msgs if m.get("role") == "assistant" and m.get("tool_calls"))
    last = msgs[-1]
    if md.get("forced_report"):
        return "call cap" if call_turns >= MAX_TURNS else "cut off (context)"
    who = (e.get("authors") or {}).get(str(len(msgs) - 1))
    if last.get("role") == "assistant" and not last.get("tool_calls"):
        return "script report" if who in ("script", "script-masked") else "own report"
    return "crashed/timeout"             # ended mid-call: cell timeout, sandbox crash, abandoned for a leak


def summary(f, e):
    md, msgs = e.get("metadata") or {}, e.get("messages") or []
    p, g, h, b = e.get("plan") or {}, e.get("guide"), e.get("handoff") or {}, e.get("behaviour") or {}
    authors = e.get("authors") or {}
    pol = md.get("policy") or "qwen4-35b-a3b"
    user = next((m.get("content") or "" for m in msgs if m.get("role") == "user"), "")
    oot = next((i for i, m in enumerate(msgs) if m.get("role") == "user" and OUT_OF_TURNS in (m.get("content") or "")), None)
    return dict(
        id=fid(f), mtime=os.path.getmtime(f), size=os.path.getsize(f),
        outcome=md.get("outcome"), reward=md.get("reward"), reason=(str(md.get("reason") or "")[-200:] or None),
        cls=md.get("cls") or p.get("cls"), key=md.get("key") or p.get("key"), seed=md.get("seed"), gate=md.get("gate"),
        turns=md.get("turns"), gen_tokens=md.get("gen_tokens"), ctx_tokens=md.get("ctx_tokens"), llm_seconds=md.get("llm_seconds"),
        total_seconds=md.get("total_seconds"), runs=md.get("runs"), forced_report=bool(md.get("forced_report")),
        mode=p.get("mode"), student=p.get("student"), k=p.get("k"), latest=p.get("latest"),
        guide=None if not g else ("v%s" % g.get("version") if g.get("version") else "v1"),
        guide_used=bool(g and g.get("used")), escalated=bool(g and g.get("escalated_at") is not None), gave_up=(g or {}).get("gave_up"),
        handoff=h.get("turn"), leak_resamples=e.get("leak_resamples") or 0, loop_resamples=e.get("loop_resamples") or 0,
        calls=b.get("calls"), errors=b.get("errors"), repeats=b.get("repeats"), near_repeats=b.get("near_repeats"),
        stuck=b.get("stuck"), recoveries=b.get("recoveries"), cap_hit=b.get("cap_hit"),
        authors=sorted({a for a in authors.values() if a != pol}), end=end_of(e, md, msgs), oot=oot,
        nmsg=len(msgs), chars=sum(len(text_of(m)) for m in msgs), trained=len(e.get("train_on_message_indices") or []),
        ticket=user[:240])


def files():
    if nested():               # <model>/<name>.json; folders starting with "_" (weak-fault screening) are not evals
        return [f for f in glob.glob(os.path.join(base(), "*", "*.json")) if not os.path.basename(os.path.dirname(f)).startswith("_") and ok_id(fid(f))]
    return [f for f in glob.glob(os.path.join(base(), "*.json")) if ID.match(os.path.basename(f)[:-5])]


def index():
    known, out, bad, ids = ARGS.get("known") or {}, [], [], {}
    for f in files():
        i = fid(f)
        try:
            mt = os.path.getmtime(f)
        except OSError:
            continue
        ids[i] = mt
        if known.get(i) == mt:
            continue
        try:
            out.append(summary(f, norm(load(f), f)))
        except (ValueError, OSError):
            bad.append(i)                  # being written right now: read again next time (its mtime is not sent back as known)
            ids.pop(i, None)
    return dict(ids=ids, summaries=out, bad=bad)


def one():
    i = str(ARGS.get("id") or "")
    if not ok_id(i):
        return dict(error="bad id")
    f = os.path.join(base(), i + ".json")
    if not os.path.isfile(f):
        return dict(error="no such episode")
    e = norm(load(f), f)
    return dict(mtime=os.path.getmtime(f), episode=e, truth=truth(i, e))


def cls_info(c):
    """the class's NAME and docstring, from its source text (ast, no import)"""
    import ast
    if not isinstance(c, str) or not CLS_RE.match(c):
        return dict(name=None, doc=None)
    try:
        src = open(os.path.join(os.path.expanduser("~"), CLASSES, c + ".py")).read()
        m = re.search(r'^ID,NAME,STATUS,GATE,BUDGET\s*=\s*"[^"]*","([^"]*)"', src, re.M)
        return dict(name=m.group(1) if m else None, doc=ast.get_docstring(ast.parse(src)))
    except (OSError, SyntaxError, ValueError):
        return dict(name=None, doc=None)


def truth(i, e):
    """the fault card: what was planted and solve()'s route. From the episode itself (files from 24 Dec 09:46 UTC on), else
    from its sidecar <gen>/truth/<id>.json: a spec replayed on the CPU from cls/key/seed (rl/fault_truth.py), and for many
    episodes a route + plant() output re-run later on a spare GPU (rl/route_backfill.py, route_source "backfill")"""
    md, p = e.get("metadata") or {}, e.get("plan") or {}
    c = md.get("cls") or p.get("cls")
    t = dict(cls=c, key=md.get("key") or p.get("key"), seed=md.get("seed") or p.get("seed"), fault_id=md.get("fault_id"),
             recorded_from=RECORDED_FROM, source=None, spec=None, private=None, private_source=None, route=None, route_source=None,
             route_made=None, error=None) | cls_info(c)
    sc, f = None, os.path.join(os.path.dirname(base()), "truth", i + ".json")
    if os.path.isfile(f):
        try:
            sc = load(f)
        except (ValueError, OSError):
            t["error"] = "sidecar unreadable"
    ft = e.get("fault_truth") if isinstance(e.get("fault_truth"), dict) else None
    sc = sc if isinstance(sc, dict) else {}
    main = ft or sc
    t.update(source=main.get("source"), spec=main.get("spec"), error=main.get("error") or t["error"])
    for k in ("name", "doc"):
        t[k] = t[k] or main.get(k) or sc.get(k)
    if main.get("private") is not None:
        t.update(private=main["private"], private_source=main.get("private_source") or main.get("source"))
    elif sc.get("private") is not None:
        t.update(private=sc["private"], private_source=sc.get("private_source") or "backfill")
    if e.get("route"):
        t.update(route=e["route"], route_source="generation")
    elif sc.get("route"):
        t.update(route=sc["route"], route_source=sc.get("route_source") or "backfill", route_made=sc.get("route_made"))
    return t


def search():
    q, scope = str(ARGS.get("q") or "").lower()[:200], ARGS.get("scope") or "all"
    roles = {"all": ("user", "assistant", "tool"), "model": ("assistant",), "tool": ("tool",), "ticket": ("user",)}.get(scope, ("user", "assistant", "tool"))
    hits = {}
    if not q:
        return dict(hits=hits)
    for f in files():
        try:
            msgs = norm(load(f), f).get("messages") or []
        except (ValueError, OSError):
            continue
        n, snip, at = 0, None, None
        for k, m in enumerate(msgs):
            if m.get("role") not in roles:
                continue
            t = text_of(m)
            low = t.lower()
            c = low.count(q)
            if c and snip is None:
                j = low.find(q)
                snip, at = t[max(0, j - 70): j + len(q) + 90], k
            n += c
        if n:
            hits[fid(f)] = dict(n=n, snip=snip, msg=at)
    return dict(hits=hits)


op = {"index": index, "one": one, "search": search, "classes": classes}.get(ARGS.get("op"))
sys.stdout.write(json.dumps(op() if op else dict(error="unknown op"), allow_nan=False))
