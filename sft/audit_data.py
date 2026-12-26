"""Data gate: what an SFT dataset teaches an agent about mistakes. Run before every training run; exit 1 = do not train.
    python3 audit_data.py train.jsonl [--tokens-per-char 0.3] [--eval-faults ~/ckpt_eval/eval_faults.txt]

Checks the TRAINED turns (train_on_message_indices), the only ones the model imitates:
  - no trained turn whose own call errored, none that repeats the call before it   (imitating these teaches them)
  - enough trained turns right after an error, and after 2+ errors in a row       (SFT v1: 192 and 0 -> loops at eval)
  - transcripts as long as the eval allows (40 calls)                             (SFT v1: none past 26)
  - recovery turns in varied words                                                 (SFT v1: 38 openings for 192 recoveries)
  - some data from a model's own states, not only scripted ones                    (covariate shift: DAgger, OEC)
  - no eval fault, no duplicate transcript
Run on SFT v1's train.jsonl it fails 5 checks; it would have flagged the loop before training."""
import argparse, collections, hashlib, json, os, sys
for d in ("~/ckpt_eval", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
import behavior as B

GATE = [  # (name, test on the stats, what it means)
    ("trained_error_turns", lambda s: s["trained_error_turns"] == 0, "trained turns whose own call errored"),
    ("trained_repeat_turns", lambda s: s["trained_repeat_turns"] == 0, "trained turns repeating the call before them"),
    ("after_error_rows", lambda s: s["after_error_rows"] >= 0.15, "rows with a trained turn right after an error (>= 15%)"),
    ("after_2_errors_rows", lambda s: s["after_2_errors_rows"] >= 0.05, "rows with a trained turn after 2+ errors in a row (>= 5%)"),
    ("long_rows", lambda s: s["long_rows"] >= 0.10, "rows with >= 20 calls (>= 10%)"),
    ("max_calls", lambda s: s["max_calls"] >= 30, "longest transcript in calls (>= 30; the eval allows 40)"),
    ("recovery_diversity", lambda s: s["recovery_diversity"] is not None and s["recovery_diversity"] >= 0.3,
     "distinct openings / trained recovery turns (>= 0.3)"),
    ("model_generated", lambda s: s["model_generated"] >= 0.40, "rows written by a model, not a script (>= 40%; OEC: ~half corrections)"),
    ("copy_fixes", lambda s: s["copy_fixes"] is not None and s["copy_fixes"] <= 0.60,
     "trained fixes that copy >= 95% of the failed call (<= 60%; v1: 100%, which rewards resending)"),
    ("eval_faults", lambda s: s["eval_faults"] == 0, "rows on an eval fault"),
    ("duplicates", lambda s: s["duplicates"] == 0, "duplicate transcripts"),
    ("too_long", lambda s: s["too_long"] <= 0.02, "rows likely over the training length (<= 2%)"),
]


def stats(rows, eval_set, max_tokens, tpc):
    s = collections.Counter(); openings = set(); seen = set(); calls_n = []
    for r in rows:
        m, keep = r["messages"], set(r["train_on_message_indices"])
        cs = B.calls(m); codes = [B.norm(c) for c, _, _ in cs]; err = [B.is_error(o) for _, o, _ in cs]
        calls_n.append(len(cs))
        first_call = {}                              # assistant message index -> position of its first call
        for k, (_, _, i) in enumerate(cs):
            first_call.setdefault(i, k)
        aft1 = aft2 = False
        for k, (_, _, i) in enumerate(cs):
            if i in keep and first_call[i] == k:
                if err[k]:
                    s["trained_error_turns"] += 1
                if k and codes[k] == codes[k - 1]:
                    s["trained_repeat_turns"] += 1
                if k and err[k - 1]:
                    aft1 = True; s["recovery_turns"] += 1
                    s["copy_fixes"] += B.difflib.SequenceMatcher(None, codes[k - 1], codes[k]).ratio() >= B.NEAR
                    openings.add(" ".join((m[i].get("content") or "").lower().split()[:6]))
                if k > 1 and err[k - 1] and err[k - 2]:
                    aft2 = True
        s["after_error_rows"] += aft1; s["after_2_errors_rows"] += aft2; s["long_rows"] += len(cs) >= 20
        src = (r.get("metadata") or {}).get("source", "")
        s["model_generated"] += not src.startswith(("script", "v1")) and src != "synthetic-repeat"   # "script" also covers "scripted"
        s["eval_faults"] += (r.get("metadata") or {}).get("fault") in eval_set
        h = hashlib.sha256(json.dumps(m, sort_keys=True, default=str).encode()).hexdigest()
        s["duplicates"] += h in seen; seen.add(h)
        s["too_long"] += len(json.dumps(m, default=str)) * tpc > max_tokens
    n = max(1, len(rows))
    out = dict(rows=len(rows), trained_error_turns=s["trained_error_turns"], trained_repeat_turns=s["trained_repeat_turns"],
               after_error_rows=round(s["after_error_rows"] / n, 3), after_2_errors_rows=round(s["after_2_errors_rows"] / n, 3),
               long_rows=round(s["long_rows"] / n, 3), max_calls=max(calls_n or [0]),
               recovery_diversity=round(len(openings) / s["recovery_turns"], 3) if s["recovery_turns"] else None,
               model_generated=round(s["model_generated"] / n, 3),
               copy_fixes=round(s["copy_fixes"] / s["recovery_turns"], 3) if s["recovery_turns"] else None, eval_faults=s["eval_faults"], duplicates=s["duplicates"],
               too_long=round(s["too_long"] / n, 3),
               sources=dict(collections.Counter((r.get("metadata") or {}).get("source", "?") for r in rows)))
    out["behaviour"] = B.summary([B.metrics(r["messages"]) for r in rows])
    return out


def check(st):
    fails = [(k, why) for k, test, why in GATE if not test(st)]
    for k, test, why in GATE:
        print(f"  {'PASS' if test(st) else 'FAIL'}  {k:22} {str(st[k]):>8}   {why}")
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--eval-faults", default=os.path.expanduser("~/ckpt_eval/eval_faults.txt"))
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_LEN", 16384)))
    ap.add_argument("--tokens-per-char", type=float, default=0.3)
    a = ap.parse_args()
    ev = set(open(a.eval_faults).read().split()) if os.path.exists(a.eval_faults) else set()
    if not ev:
        print("warning: no eval-fault list, eval leakage not checked")
    rows = [json.loads(l) for l in open(a.file) if l.strip()]
    st = stats(rows, ev, a.max_tokens, a.tokens_per_char)
    print(json.dumps({k: v for k, v in st.items() if k != "behaviour"}, indent=1)); print("behaviour of the transcripts:", st["behaviour"])
    fails = check(st)
    print(f"{len(fails)} check(s) failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)
