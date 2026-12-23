# Independent masking check: every trained span must be exactly one listed assistant message, in order.
import sys, json
sys.argv = ["x", "--check-data"]; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    try: exec(open("train_qwen4.py").read().split("if CHECK:\n    for name")[0])
    except SystemExit: pass
bad = 0
for rows, data in [(train_rows, train), (valid_rows, valid)]:
    for r, d in zip(rows, data):
        spans, cur = [], None
        for i, l in zip(d["input_ids"], d["labels"]):
            if l != -100: cur = (cur or []) + [i]
            elif cur: spans.append(tok.decode(cur)); cur = None
        if cur: spans.append(tok.decode(cur))
        want = [r["messages"][k] for k in r["train_on_message_indices"]]
        ok = len(spans) == len(want) and all(s.endswith("<|im_end|>") and s.startswith((m["content"] or "").strip()[:40] or "<tool_call>") for s, m in zip(spans, want))
        skipped = [m for k, m in enumerate(r["messages"]) if m["role"] == "assistant" and k not in r["train_on_message_indices"] and (m["content"] or "").strip()]
        ok &= not any(m["content"].strip()[:80] in s for m in skipped for s in spans if m["content"].strip()[:80] not in [w["content"].strip()[:80] for w in want])
        bad += not ok
print("examples checked", len(train) + len(valid), "bad", bad)
