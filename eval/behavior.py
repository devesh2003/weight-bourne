"""How an agent behaves inside an attempt, from its transcript alone. Standard library only.
Used by score.py (eval table), the monitor, filter_selfplay.py (drops looping episodes) and sft/audit_data.py (data gate).

Why: SFT v1 lowered validation loss (0.96 -> 0.25) while its repair rate fell to 0: the model resent the same failing code
until it ran out of calls. Teacher-forced loss never sees that; these numbers do. Definitions follow SWE-Gym's "stuck in loop"
(the same action 3 times in a row) and the recovery measures of ReTerm / SciAgentGym.

    python3 behavior.py file.json|file.jsonl ...     metrics of eval records, episodes or dataset rows"""
import difflib, json, re, statistics, sys

ERR = re.compile(r"(?m)^(Traceback \(most recent call last\)|\w*(Error|Exception)(: |$))")
STUCK = 3          # the same code this many times in a row = stuck in a loop (SWE-Gym)
NEAR = 0.95        # difflib ratio at or above this = a near-repeat (a loop with cosmetic edits)


def is_error(out):
    s = str(out or "")
    return s.startswith("error:") or bool(ERR.search(s))


def calls(msgs):
    """[(code, tool output, index of the assistant message)] in order; one entry per tool call"""
    out, pending = [], []
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                f = c.get("function", c); a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        a = {"code": a}
                pending.append([(a.get("code") if isinstance(a, dict) else str(a)) or "", None, i])
        elif m.get("role") == "tool" and pending:
            p = pending.pop(0); p[1] = m.get("content"); out.append(tuple(p))
    return out + [tuple(p) for p in pending]


def norm(code):
    return "\n".join(l.rstrip() for l in code.strip().splitlines() if l.strip())


def metrics(msgs, cap=40):
    cs = calls(msgs)
    codes = [norm(c) for c, _, _ in cs]; err = [is_error(o) for _, o, _ in cs]
    n = len(cs)
    rep = [codes[k] == codes[k - 1] for k in range(1, n)]
    near = [codes[k] == codes[k - 1] or difflib.SequenceMatcher(None, codes[k - 1], codes[k]).ratio() >= NEAR for k in range(1, n)]
    run = best = 1 if n else 0
    for r in rep:
        run = run + 1 if r else 1; best = max(best, run)
    es = s = 0
    for e in err:
        s = s + 1 if e else 0; es = max(es, s)
    after = [(err[k + 1], codes[k + 1] == codes[k]) for k in range(n - 1) if err[k]]
    return dict(calls=n, errors=sum(err), first_error=next((k + 1 for k, e in enumerate(err) if e), None),
                error_streak=es, repeats=sum(rep), near_repeats=sum(near), repeat_streak=best, stuck=best >= STUCK,
                recoveries=sum(1 for e2, same in after if not e2 and not same), error_then_error=sum(1 for e2, _ in after if e2),
                errors_followed=len(after), cap_hit=n >= cap,
                final_report=bool(msgs) and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"))


def trainable(msgs, idx):
    """train_on_message_indices without the turns that should not be imitated: a turn whose own call errored (ReTerm,
    Step-RFT: learn from the recovery, not the mistake) and a turn that repeats the call before it (DITTO: a repeat in the
    target teaches the model to repeat). The turn after an error, the recovery, stays."""
    cs = calls(msgs); drop = set(); prev = prev_err = None
    for code, out, i in cs:
        c = norm(code)
        same = prev is not None and c == prev
        near = prev is not None and not same and difflib.SequenceMatcher(None, prev, c).ratio() >= NEAR
        # an exact repeat is never trained; a near-copy only as a real fix (right after an error); else it is a loop with cosmetic edits
        if is_error(out) or same or (near and not prev_err):
            drop.add(i)
        prev, prev_err = c, is_error(out)
    return [i for i in idx if i not in drop]


def summary(ms):
    """aggregate over attempts: the numbers shown in the eval table and checked by the data gate"""
    if not ms:
        return {}
    tc = sum(m["calls"] for m in ms) or 1; fol = sum(m["errors_followed"] for m in ms)
    fe = [m["first_error"] for m in ms if m["first_error"]]
    return dict(n=len(ms), calls=round(tc / len(ms), 1), error_rate=round(sum(m["errors"] for m in ms) / tc, 3),
                first_error=statistics.median(fe) if fe else None, error_streak=statistics.median(m["error_streak"] for m in ms),
                repeat_rate=round(sum(m["repeats"] for m in ms) / max(1, tc - len(ms)), 3),
                near_repeat_rate=round(sum(m["near_repeats"] for m in ms) / max(1, tc - len(ms)), 3),
                stuck=round(sum(m["stuck"] for m in ms) / len(ms), 3),
                recovery=round(sum(m["recoveries"] for m in ms) / fol, 3) if fol else None,
                error_then_error=round(sum(m["error_then_error"] for m in ms) / fol, 3) if fol else None,
                cap_hit=round(sum(m["cap_hit"] for m in ms) / len(ms), 3),
                final_report=round(sum(m["final_report"] for m in ms) / len(ms), 3))


def messages_of(r):
    return r.get("messages") or r.get("log") or []


if __name__ == "__main__":
    ms = []
    for f in sys.argv[1:]:
        rows = [json.loads(l) for l in open(f) if l.strip()] if f.endswith(".jsonl") else [json.load(open(f))]
        ms += [metrics(messages_of(r), r.get("cap", 40)) for r in rows]
    print(json.dumps(summary(ms), indent=1))
