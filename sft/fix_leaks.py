"""Remove guide echoes from built SFT v3 rows (found by the LLM judge, 25 Dec). Writes a new file; the input is not changed.
    python3 fix_leaks.py <in.jsonl> <out.jsonl> [report.json]

Guided episodes saw WeightSmith's route as a numbered list and echoed it. Per assistant turn:
  - "# Step N: ..." code comments: the "Step N:" label is removed (comments do not run, so every output stays the same).
  - print("... Step N: ...") labels: removed from the string in the code and from the matching tool output after it.
  - prose that refers to the map or to step numbers ("following the diagnostic map", "steps 1-10 done"): the sentences
    are removed and the turn is taken out of training (its decision came from the map); it stays as context.
  - code that reads /worker.py (the sandbox's harness source: model loading, run counting; not the fault): the row is
    dropped, so the data never teaches reading the environment's code. Seeing the path in a listing or traceback is fine.
Rows left with no trained turn are dropped."""
import json, re, sys

COMMENT = re.compile(r"^([ \t]*#[ \t]*)Step[ \t]+\d+[a-z]?[ \t]*[:.)-][ \t]*", re.M | re.I)
PRINT_LABEL = re.compile(r"(?i)\bStep \d+[a-z]?\s*[:.)-]\s*")
PRINT_CALL = re.compile(r"""print\(\s*f?(["'])(?:(?!\1).)*\bStep \d+""", re.I)
PROSE = re.compile(r"(?i)diagnostic (?:map|order|plan|checklist|steps)|\bsteps? \d+\s*(?:-|–|to|and|through)\s*\d+\b|"
                   r"completed (?:every|all|each) step|\bstep \d+ of\b|\(step \d+\)|\bstep \d+\b|intended (?:repair|fix|solution)")
WORKER = re.compile(r"worker\.py")


def fix_code(code):
    n = len(COMMENT.findall(code))
    code = COMMENT.sub(r"\1", code)
    code = re.sub(r"^[ \t]*#[ \t]*$\n?", "", code, flags=re.M) if n else code   # a comment that was only the label
    p = 0
    if PRINT_CALL.search(code):
        def strip_in_print(m):
            return PRINT_LABEL.sub("", m.group(0))
        code2 = re.sub(r"""print\(\s*f?(["'])(?:(?!\1).)*\1""", strip_in_print, code)
        p = int(code2 != code); code = code2
    return code, n, p


def fix_prose(text):
    parts = re.split(r"(?<=[.!?:])\s+|\n+", text)
    kept = [s for s in parts if not PROSE.search(s)]
    return " ".join(kept).strip(), len(parts) - len(kept)


def fix_row(r, rep):
    ms, tr = r["messages"], set(r.get("train_on_message_indices") or [])
    if any(WORKER.search(json.dumps(tc["function"]["arguments"])) for m in ms if m["role"] == "assistant" for tc in m.get("tool_calls") or []):
        rep["dropped_worker_py"].append(r["metadata"]["id"]); return None
    touched = False
    for i, m in enumerate(ms):
        if m["role"] != "assistant":
            continue
        printed = False
        for tc in m.get("tool_calls") or []:
            a = tc["function"]["arguments"]
            args = json.loads(a) if isinstance(a, str) else a
            if not isinstance(args, dict) or not isinstance(args.get("code"), str):
                continue
            new, n, p = fix_code(args["code"])
            if new != args["code"]:
                args["code"] = new; touched = True
                tc["function"]["arguments"] = json.dumps(args, ensure_ascii=False) if isinstance(a, str) else args
                rep["comment_labels"] += n; rep["print_labels"] += p; printed = printed or bool(p)
        if printed:   # the same labels in the tool output(s) that follow
            j = i + 1
            while j < len(ms) and ms[j]["role"] == "tool":
                ms[j]["content"] = PRINT_LABEL.sub("", ms[j]["content"] or ""); j += 1
        text = m.get("content") or ""
        if PROSE.search(text):
            m["content"], k = fix_prose(text); touched = True
            rep["prose_sentences"] += k
            if i in tr:
                tr.discard(i); rep["masked_turns"] += 1
    if touched:
        rep["rows_changed"] += 1
    if not tr:
        rep["dropped_no_trained_turn"].append(r["metadata"]["id"]); return None
    r["train_on_message_indices"] = sorted(tr)
    return r


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rep = dict(rows_in=0, rows_out=0, rows_changed=0, comment_labels=0, print_labels=0, prose_sentences=0, masked_turns=0,
               dropped_worker_py=[], dropped_no_trained_turn=[])
    with open(dst, "w") as out:
        for line in open(src):
            rep["rows_in"] += 1
            r = fix_row(json.loads(line), rep)
            if r is not None:
                rep["rows_out"] += 1; out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(rep, indent=1))
    if len(sys.argv) > 3:
        json.dump(rep, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
