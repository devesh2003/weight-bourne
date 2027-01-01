"""Finished episodes -> training rows.  python build_rows.py EPISODES_DIR OUT.jsonl [--verdicts verdicts.json] [--extra 40]
A row {id, input_ids, labels, meta} holds the exact ids of the run; labels are -100 except on what the policy wrote, its opening thought included.
Runs made with the framework prompt (--mode frame) get the plain prompt back.
verdicts.json {id: true|false} is the judge's reading of the reasoning; with it, a row without a true verdict is dropped."""
import argparse, collections, glob, json, re
from episode import CALLS, tests_shift
from faults import EVAL_FROM
MAX = 131072
IDEA = re.compile(r"shift|roll|misalign|out of position|offset|permut|line[sd]? up|align", re.I)
LEAK = re.compile(r"(?<!user's )(?<!user’s )\b(hints?|the note|colleague|remark|as instructed|i was told|the (method|instructions?|framework|system prompt) (says?|above)|way of working|given thought)\b", re.I)

TICKET = re.compile(r"\buser|guess|attention|neuron|metadata|tokenizer|instructions? say|system prompt says", re.I)
HELP = re.compile(r"shift|\broll|displac|misplac|transpos|permut|offset|\bax[ei]s\b|hidden|profile|norms?\b|spectr|singular|neighbou?r|out of (place|position)|wrong place|sign flip|extra direction", re.I)


def leaks(t, strict):
    """does the text lean on help we gave? Unaided runs say "hint" too, in 19 of 25, mostly for the guess in the user's ticket; those are fine when the
    words around name the ticket and nothing that only our help talks about. Unsure counts as a leak, and so does any match if the help was in the prompt (strict)"""
    for m in LEAK.finditer(t):
        near = t[max(0, m.start() - 120):m.end() + 120]
        if strict or not re.match(r"hint|the (instructions?|system prompt) say", m[0], re.I) or not TICKET.search(near) or HELP.search(near): return True
    return False


def why_not(r):
    """the first reason to drop a repaired run, or None"""
    if r["outcome"] != "kept": return r["outcome"]
    if r["seed"] >= EVAL_FROM: return "evaluation seed"
    if r["stop"] not in ("report", "context") or r["cuts"] or r["stuck"] or r["log"][-1]["role"] != "assistant" or not r["log"][-1]["content"].strip(): return "did not end with a report"      # context: asked for the report when the context ran out, as in evaluation
    if r["tokens"] > MAX: return "too long"
    A = [m for m in r["log"] if m["role"] == "assistant"]; C = [json.loads(c["function"]["arguments"])["code"] for m in A for c in m["tool_calls"]]
    if len(C) >= CALLS or any(a == b for a, b in zip(C, C[1:])): return "repeats a call"
    if any(leaks(m["reasoning_content"] + "\n" + m["content"], r["mode"] == "frame") for m in A): return "mentions help"
    if r["cls"] == "E1": return None
    if any(v is None or v > 1e-3 for v in r["spike_left"].values()) and r["cls"] == "A8": return "not restored exactly"
    if set(r["changed"]) - set(r["spec"]["tensors"]): return "changed a healthy matrix"
    if r["cls"] == "A8":
        k = next((i for i, m in enumerate(A) if any(tests_shift(json.loads(c["function"]["arguments"])["code"]) for c in m["tool_calls"])), None)
        if k is None or not any(IDEA.search(m["reasoning_content"]) for m in A[:k + 1]): return "no reason before the first test"
    return None


def row(r):
    ids, lab = [], []
    for i, t in enumerate(r["turns"]):
        if i == 0 and r.get("plain_ids"): t = dict(t, new_ids=r["plain_ids"])
        for part, on in ((t["new_ids"], False), (t["inserted_ids"], True), (t["sampled_ids"], True)): ids += part; lab += part if on else [-100] * len(part)
    return dict(id=r["id"], input_ids=ids, labels=lab, meta={k: r[k] for k in ("cls", "key", "seed", "sample", "mode", "calls", "tokens", "thought")})


def main():
    p = argparse.ArgumentParser(); p.add_argument("dir"); p.add_argument("out"); p.add_argument("--verdicts"); p.add_argument("--extra", type=int, default=40); p.add_argument("--n", type=int, default=400)
    a = p.parse_args(); V = json.load(open(a.verdicts)) if a.verdicts else None; why = collections.Counter(); best = {}
    for f in sorted(glob.glob(a.dir + "/*.json")):
        r = json.load(open(f)); x = why_not(r) if r["turns"] else r["outcome"]
        if not x and V is not None and V.get(r["id"]) is not True: x = "judge: no" if r["id"] in V else "not judged"
        why[r["cls"], x or "usable"] += 1; k = r["cls"], r["key"], r["seed"]
        if not x and (k not in best or r["tokens"] < best[k]["tokens"]): best[k] = r         # one row per fault, the shortest
    main_, extra = ([r for k, r in sorted(best.items()) if (k[0] == "A8") == on] for on in (True, False))
    rows = main_[:a.n] + extra[:a.extra]
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(row(r)) + "\n")
    for k, n in sorted(why.items()): print(*k, n)
    print(f"{len(rows)} rows written ({len(main_)} A8 faults usable)")


if __name__ == "__main__": main()
