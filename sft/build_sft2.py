"""SFT v2 dataset: SFT v1 + what v1 never showed (failed fixes, long attempts, the model's own states). Standard library only.
    python3 build_sft2.py [--gen ~/sft2/gen/eps] [--out ~/sft2/data]      then: audit_data.py runs on the result (exit 1 = do not train)

Parts (all trained turns pass behavior.trainable: never a turn whose own call errored, never a repeat of the call before):
  v1          the 853 scripted transcripts, unchanged (their error turns were already masked)
  v1 fixes    NOT trained (--v1-fixes mask): the call after each planted coding error copies the failed call except one
              substring; checkpoints learned "after an error, resend the code" (ckpt-1697: 84% of calls after an error are
              identical to it, 51 of 51 loops start right after an error; base model: 11%). The rest of each row is trained.
  repeat      OFF by default (--repeat): from each v1 transcript with an error: the failing call resent once or twice, then
              v1's fix. Only the fix is trained, and it is a copy-fix too. Teaches "the same error again: change the approach" (DITTO, 2206.02369: a model repeats
              what is repeated in its context unless trained on contexts with repeats and a non-repeating continuation)
  handoff     a v1 checkpoint acted until its calls failed, then the base model took over (gen_recovery.py). Only the base
              model's turns are trained (On-Policy Expert Corrections, 2512.14895). Kept repairs: every expert turn
  script      the student acted, then WeightSmith's solve() took over (after a checked reload if the model was changed):
              the script's turns, without its wrong turns and without the fix after its planted coding errors
  expert      the base model alone (rejection sampling): kept repairs, loop-free, every turn
  recovery    from episodes that were NOT kept: only the expert's first recovery (an error, then a different call that runs),
              cut right after it. Capped (--max-recovery-share): a running call is a weak signal (Step-RFT)
Caps: 3 rows per fault per part (WeightSmith's own cap), episodes that loop (3 identical calls in a row) are dropped (OEC,
ReTerm), eval faults are dropped by hash, validation = (v1's validation, if v1 rows are used) + generated rows of ~8% of faults (by hash)."""
import argparse, collections, copy, hashlib, json, os, random, re, sys
for d in ("~/ckpt_eval", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
import behavior as B

E = os.path.expanduser
EXPERT = "qwen4-35b-a3b"
TEACHERS = {EXPERT, "script"}   # authors whose turns are trained (gen_recovery: "script-masked" is context only)
NO_DATA = {"eval_fault", "weak_fault", "sandbox_died", "crashed", "server_error", "oom", "prepared", "abandoned", None}
ACK = ["Same error again, so running it a third time won't help. ", "That failed the same way twice: the call itself is wrong. ",
       "Resending it changed nothing. ", "The same error came back, so the problem is in my code, not in a flaky run. ",
       "Running it again gave the identical error. ", ""]


def vllm_tools(tools):
    """the tool definitions in the key order vLLM renders at inference (type, function{name, description, parameters (keys sorted, as ws_eval sends them)}).
    v1 stored them key-sorted, so 80 tokens of every training prompt differed from what the eval shows the model."""
    def fn(f):
        par = json.loads(json.dumps(f.get("parameters") or {}, sort_keys=True))   # ws_eval sends sorted keys; vLLM keeps them
        return {k: f[k] for k in ("name", "description") if k in f} | {"parameters": par} | {k: v for k, v in f.items() if k not in ("name", "description", "parameters")}
    return [{"type": t.get("type", "function"), "function": fn(t["function"])} | {k: v for k, v in t.items() if k not in ("type", "function")} for t in tools]


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


def repeat_rows(row, rid):
    """v1 row with an errored call -> rows where that call is resent k times (same output), then v1's fix (the only trained turn)"""
    m = row["messages"]; cs = B.calls(m); out = []
    for k, (code, o, i) in enumerate(cs):
        if not B.is_error(o) or k + 1 >= len(cs):
            continue
        j = cs[k + 1][2]                              # the assistant message with the fix
        if j <= i + 1 or m[i + 1]["role"] != "tool":
            continue
        for rep in (1, 2):
            add = []
            for n in range(rep):
                a = copy.deepcopy(m[i]); t = copy.deepcopy(m[i + 1])
                for c in a.get("tool_calls") or []:
                    c["id"] = f"{c.get('id', 'call')}_r{n}"
                if "tool_call_id" in t:
                    t["tool_call_id"] = f"{t['tool_call_id']}_r{n}"
                a["content"] = "Let me run that once more." if n == 0 else "Once more."
                add += [a, t]
            msgs = m[:i + 2] + add + m[i + 2:j + 1]   # cut right after the fix
            fix = len(msgs) - 1
            ack = ACK[int(h(f"{rid}|{k}|{rep}"), 16) % len(ACK)]
            msgs[fix] = dict(msgs[fix], content=ack + (msgs[fix].get("content") or ""))
            out.append(dict(messages=msgs, tools=row["tools"], train_on_message_indices=[fix],
                            metadata=dict(row.get("metadata") or {}, source="synthetic-repeat", repeats=rep)))
    return out


def expert_turns(e):
    return sorted(int(i) for i, w in (e.get("authors") or {}).items() if w in TEACHERS)


NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
# a place in the model: hints never carry numbers, so the risk is a leap to a location no output has shown yet
PLACE = re.compile(r"\b(?:layers?|rows?|columns?|cols?|positions?|index|indices|heads?|tokens? id|neurons?|channels?|dims?|dimensions?)\s+(\d+)\b", re.I)


def shown(x, seen):
    """x was printed before, maybe rounded (14.5 for 14.53) or shortened (49 for 49152, "49k")"""
    v = float(x)
    return x in seen or any(y.startswith(x) or abs(float(y) - v) <= 0.02 * max(1.0, abs(v)) for y in seen)


def unsupported_number(e):
    """guided modes: the first trained turn whose text names a place in the model (layer 21, row 7, head 3) that no earlier
    message and not its own code shows: a model trained on that learns to guess where the fault is. None if there is none.
    (A first version flagged every unseen number: 34% of guided episodes, nearly all rounding, arithmetic or model knowledge.)"""
    if (e.get("plan") or {}).get("mode") not in ("guided", "gtakeover"):
        return None
    seen, msgs = set(), e["messages"]
    for i, m in enumerate(msgs):
        text = m.get("content") or ""
        if i in set(expert_turns(e)) and m["role"] == "assistant":
            own = set(re.findall(r"\d+(?:\.\d+)?", json.dumps(m.get("tool_calls") or [])))
            bad = [x for x in PLACE.findall(text) if not shown(x, seen | own)]
            if bad:
                return i, bad[:3]
        seen |= set(re.findall(r"\d+(?:\.\d+)?", text + json.dumps(m.get("tool_calls") or [])))   # also layers.26.mlp
    return None


def expert_loops(e):
    exp = set(expert_turns(e)); cs = [(B.norm(c), i) for c, _, i in B.calls(e["messages"]) if i in exp]
    run = 1
    for k in range(1, len(cs)):
        run = run + 1 if cs[k][0] == cs[k - 1][0] else 1
        if run >= B.STUCK:
            return True
    return False


def first_recovery(e):
    """index of the expert's first turn that follows an error with a different call that runs; None if there is none"""
    exp = set(expert_turns(e)); cs = B.calls(e["messages"])
    for k in range(1, len(cs)):
        code, o, i = cs[k]
        if i in exp and B.is_error(cs[k - 1][1]) and not B.is_error(o) and B.norm(code) != B.norm(cs[k - 1][0]):
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=E("~/dataset_final/train.jsonl")); ap.add_argument("--v1-valid", default=E("~/dataset_final/validation.jsonl"))
    ap.add_argument("--gen", default=E("~/sft2/gen/eps"), nargs="+"); ap.add_argument("--out", default=E("~/sft2/data"))
    ap.add_argument("--eval-faults", default=E("~/ckpt_eval/eval_faults.txt"))
    ap.add_argument("--cap", type=int, default=3); ap.add_argument("--max-recovery-share", type=float, default=0.2)
    ap.add_argument("--max-chars", type=int, default=100000, help="rows longer than this are cut after their last trained turn that fits")
    ap.add_argument("--valid-share", type=float, default=0.08)
    ap.add_argument("--v1-fixes", choices=["mask", "keep"], default="mask"); ap.add_argument("--repeat", action="store_true")
    # 23 Dec ablation (docs/postmortem-sft-v1.md): scripted rows, v1 or script-kept, teach the model to re-run earlier code.
    # Default: train only on turns the base model wrote. --v1-rows N / --script put scripted rows back, for a comparison.
    ap.add_argument("--v1-rows", type=int, default=0); ap.add_argument("--script", action="store_true")
    a = ap.parse_args()
    ev = set(open(a.eval_faults).read().split()) if os.path.exists(a.eval_faults) else None
    if ev is None:
        raise SystemExit(f"{a.eval_faults} missing: eval faults could leak into training")
    why = collections.Counter(); parts = collections.defaultdict(list)

    v1 = [json.loads(l) for l in open(a.v1)]; random.Random(0).shuffle(v1)
    for k, r in enumerate(v1):
        idx = B.trainable(r["messages"], r["train_on_message_indices"])
        if a.v1_fixes == "mask":
            cs = B.calls(r["messages"])
            fixes = {cs[j][2] for j in range(1, len(cs)) if B.is_error(cs[j - 1][1])}
            why["v1 fix turns not trained"] += len(fixes & set(idx)); idx = [i for i in idx if i not in fixes]
        r = dict(r, train_on_message_indices=idx, metadata=dict(r.get("metadata") or {}, source="v1"))
        if len(parts["v1"]) >= a.v1_rows:
            why["v1 row left out (--v1-rows)"] += 1; continue
        parts["v1"].append(r)
        if a.repeat:
            parts["repeat"] += repeat_rows(r, (r.get("metadata") or {}).get("id", k))

    eps = []
    for d in a.gen:
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".json") and not f.endswith(".truth.json"):   # *.truth.json: the episode explorer's fault sidecars, never data
                try:
                    eps.append(json.load(open(f"{d}/{f}")))
                except ValueError:
                    why["unreadable episode file"] += 1
    per = collections.Counter(); recov = []
    for e in sorted(eps, key=lambda e: h(json.dumps(e.get("plan"), sort_keys=True))):
        md = e.get("metadata") or {}; fh = md.get("fault_hash"); mode = (e.get("plan") or {}).get("mode", "expert")
        if md.get("outcome") in NO_DATA or md.get("reward") is None:
            why[f"no data ({md.get('outcome')})"] += 1; continue
        if not fh or fh in ev:
            why["eval fault or no fault id"] += 1; continue
        exp = expert_turns(e)
        if not exp:
            why["no expert turn (student never handed over)"] += 1; continue
        if expert_loops(e):
            why["expert looped"] += 1; continue
        if unsupported_number(e):
            why["guided: names a number no output has shown (lint)"] += 1; continue
        meta = dict(id=f"sft2-{e['plan']['i']:06d}", fault=fh, fault_class=md.get("cls"), target_model=md.get("key"), outcome=md.get("outcome"),
                    student=e["plan"].get("student"), handoff=e.get("handoff"))
        if mode == "script" and not a.script:
            why["script episode left out (scripted turns)"] += 1; continue
        if md.get("outcome") == "kept":
            idx = B.trainable(e["messages"], exp)
            if not idx or e["messages"][-1]["role"] != "assistant":
                why["kept, but nothing trainable"] += 1; continue
            if per[(mode, fh)] >= a.cap:
                why[f"{mode}: over {a.cap} per fault"] += 1; continue
            per[(mode, fh)] += 1
            parts[mode].append(dict(messages=e["messages"], tools=e["tools"], train_on_message_indices=idx, metadata=meta | dict(source=f"{mode}-kept")))
        elif mode == "script":
            why["script, not kept"] += 1; continue
        else:
            i = first_recovery(e)
            if i is None:
                why["not kept, no recovery step"] += 1; continue
            recov.append(dict(messages=e["messages"][:i + 1], tools=e["tools"], train_on_message_indices=[i], metadata=meta | dict(source=f"{mode}-recovery")))

    base = sum(len(v) for v in parts.values())
    limit = int(a.max_recovery_share * base / max(1e-9, 1 - a.max_recovery_share))
    per_r = collections.Counter()
    for r in recov:
        if len(parts["recovery"]) >= limit:
            why["recovery: over the share cap"] += 1; continue
        if per_r[r["metadata"]["fault"]] >= a.cap:
            why[f"recovery: over {a.cap} per fault"] += 1; continue
        per_r[r["metadata"]["fault"]] += 1; parts["recovery"].append(r)

    rows, seen = [], set()
    for name, rs in parts.items():
        for r in rs:
            r = dict(r, tools=vllm_tools(r["tools"]))
            tl = 0
            for i, msg in enumerate(r["messages"]):          # cut an over-long row after the last trained turn that fits
                tl += len(json.dumps(msg, default=str))
                if tl > a.max_chars:
                    keep = [j for j in r["train_on_message_indices"] if j < i]
                    if not keep:
                        r = None; break
                    r = dict(r, messages=r["messages"][:keep[-1] + 1], train_on_message_indices=keep); break
            if r is None:
                why["too long, no trained turn fits"] += 1; continue
            t = h(json.dumps(r["messages"], sort_keys=True, default=str))
            if t in seen:
                why["duplicate"] += 1; continue
            seen.add(t); rows.append(r)

    gen_faults = sorted({r["metadata"].get("fault") for r in rows if r["metadata"]["source"] not in ("v1", "synthetic-repeat")})
    val_f = {f for f in gen_faults if int(h(f"valid|{f}"), 16) % 1000 < a.valid_share * 1000}
    train = [r for r in rows if r["metadata"].get("fault") not in val_f or r["metadata"]["source"] in ("v1", "synthetic-repeat")]
    valid = ([json.loads(l) for l in open(a.v1_valid)] if a.v1_rows else []) + [r for r in rows if r not in train]
    random.Random(0).shuffle(train)
    os.makedirs(a.out, exist_ok=True)
    for name, rs in (("train", train), ("validation", valid)):
        with open(f"{a.out}/{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    st = dict(episodes=len(eps), dropped=dict(why), train=len(train), validation=len(valid),
              parts={k: len(v) for k, v in parts.items()}, train_by_source=dict(collections.Counter(r["metadata"]["source"] for r in train)),
              trained_turns=sum(len(r["train_on_message_indices"]) for r in train))
    json.dump(st, open(f"{a.out}/stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
