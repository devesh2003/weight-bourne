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
DIRS = {"sft3/gen/eps", "sft2/gen/eps"}          # the same list as monitor.py's DATASETS: nothing else can be read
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
    if d not in DIRS:
        raise SystemExit(json.dumps(dict(error="unknown dataset dir")))
    return os.path.join(os.path.expanduser("~"), d)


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
        id=os.path.basename(f)[:-5], mtime=os.path.getmtime(f), size=os.path.getsize(f),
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
    return [f for f in glob.glob(os.path.join(base(), "*.json")) if ID.match(os.path.basename(f)[:-5])]


def index():
    known, out, bad, ids = ARGS.get("known") or {}, [], [], {}
    for f in files():
        i = os.path.basename(f)[:-5]
        try:
            mt = os.path.getmtime(f)
        except OSError:
            continue
        ids[i] = mt
        if known.get(i) == mt:
            continue
        try:
            out.append(summary(f, load(f)))
        except (ValueError, OSError):
            bad.append(i)                  # being written right now: read again next time (its mtime is not sent back as known)
            ids.pop(i, None)
    return dict(ids=ids, summaries=out, bad=bad)


def one():
    i = str(ARGS.get("id") or "")
    if not ID.match(i):
        return dict(error="bad id")
    f = os.path.join(base(), i + ".json")
    if not os.path.isfile(f):
        return dict(error="no such episode")
    e = load(f)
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
            msgs = load(f).get("messages") or []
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
            hits[os.path.basename(f)[:-5]] = dict(n=n, snip=snip, msg=at)
    return dict(hits=hits)


op = {"index": index, "one": one, "search": search}.get(ARGS.get("op"))
sys.stdout.write(json.dumps(op() if op else dict(error="unknown op"), allow_nan=False))
