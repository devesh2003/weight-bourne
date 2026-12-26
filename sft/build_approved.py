"""SFT v3 training set from the LLM sign-off: approved rows as they are, approved_with_trim rows with the agent's tool-call
turns after trim_after_call left out of training (kept as context; the final report stays trained), rejected rows out.
    python3 build_approved.py <rows.jsonl[,more.jsonl]> <signoff_dir> <out_dir> [val_share]
Writes train.jsonl, validation.jsonl (a per-class held-out share, for loss only) and stats.json."""
import collections, glob, json, os, random, sys


def call_turns(ms):
    """message index of each tool call, in call order (the numbering the judge saw)"""
    out = []
    for i, m in enumerate(ms):
        if m["role"] == "assistant":
            out += [i] * len(m.get("tool_calls") or [])
    return out


def main():
    srcs, sdir, out = sys.argv[1], sys.argv[2], sys.argv[3]; share = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    rows = {}
    for f in srcs.split(","):
        for l in open(f):
            r = json.loads(l); rows.setdefault(r["metadata"]["id"], r)
    st = collections.Counter(); kept = []
    recs = {}
    for d in sdir.split(","):                        # later folders override earlier ones (re-checks)
        for f in sorted(glob.glob(f"{d}/*.json")):
            rec = json.load(open(f))
            if "parse_error" in (rec.get("signoff") or {}) and rec["id"] in recs:
                continue
            recs[rec["id"]] = rec
    for rec in recs.values():
        s = rec.get("signoff") or {}; v = s.get("signoff"); st["signoff " + str(v)] += 1
        if v not in ("approve", "approve_with_trim"):
            continue
        r = json.loads(json.dumps(rows[rec["id"]])); tr = set(r["train_on_message_indices"])
        t = s.get("trim_after_call") if v == "approve_with_trim" else None
        if t is not None:
            calls = call_turns(r["messages"])
            cut = {i for i in calls[t + 1:]}               # assistant turns holding calls after the trim point
            n0 = len(tr); tr -= cut; st["trimmed turns"] += n0 - len(tr)
        if not tr:
            st["no trained turn left"] += 1; continue
        r["train_on_message_indices"] = sorted(tr); r["metadata"]["signoff"] = v; r["metadata"]["trim_after_call"] = t
        kept.append(r)
    random.Random(0).shuffle(kept)
    by = collections.defaultdict(list)
    for r in kept:
        by[r["metadata"]["fault_class"]].append(r)
    val = [r for c in sorted(by) for r in by[c][: max(1, round(len(by[c]) * share))] if len(by[c]) >= 4]
    vid = {r["metadata"]["id"] for r in val}; train = [r for r in kept if r["metadata"]["id"] not in vid]
    os.makedirs(out, exist_ok=True)
    for name, part in (("train", train), ("validation", val)):
        with open(f"{out}/{name}.jsonl", "w") as fh:
            for r in part:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = dict(counts=dict(st), train=len(train), validation=len(val),
                 train_by_source=dict(collections.Counter(r["metadata"]["source"] for r in train)),
                 train_by_class=dict(collections.Counter(r["metadata"]["fault_class"] for r in train)))
    json.dump(stats, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
