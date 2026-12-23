"""Keep only the good self-play episodes and write them as an SFT dataset (expert iteration).
    python3 filter_selfplay.py [--episodes ~/rl/out/selfplay/episodes.jsonl] [--out ~/rl/out/selfplay_sft]
Good = a solver that repaired a verified fault (outcome "kept"), or a proposer whose verified fault the solvers
solved sometimes but not always (0 < group success < 1). Faults in the evaluation set are dropped, at most CAP
examples per fault are kept (as in the WeightSmith dataset), and every example is checked before it is written."""
import argparse, collections, hashlib, json, os, sys
for d in ("~/ckpt_eval", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")):
    sys.path.insert(0, os.path.expanduser(d))
import behavior   # loops and error turns (eval/behavior.py, deployed to ~/ckpt_eval)

CAP = 3                     # examples per fault
E = os.path.expanduser
p = argparse.ArgumentParser()
p.add_argument("--episodes", default=E("~/rl/out/selfplay/episodes.jsonl"))
p.add_argument("--out", default=E("~/rl/out/selfplay_sft"))
p.add_argument("--eval-faults", default=E("~/ckpt_eval/eval_faults.txt"))
p.add_argument("--min-solver", type=int, default=50, help="stop the pipeline if fewer good solver episodes than this")
a = p.parse_args()

eval_set = set(open(a.eval_faults).read().split()) if os.path.exists(a.eval_faults) else None
if eval_set is None:
    raise SystemExit(f"{a.eval_faults} missing: run `ws_eval.py screen` first, or eval faults could leak into training")
eps, broken = [], 0
for l in open(a.episodes):          # a run killed mid-write can leave a cut-off last line: skip it, count it
    try:
        eps.append(json.loads(l)) if l.strip() else None
    except json.JSONDecodeError:
        broken += 1


def good(e):
    if not e.get("fault_hash"):
        return "no fault id"            # can't be checked against the eval set
    if e.get("fault_hash") in eval_set:
        return "eval fault"
    if not e.get("verified"):
        return "fault not verified"
    if e["role"] == "solver" and e.get("outcome") != "kept":
        return "solver did not repair"
    if e["role"] == "proposer" and not (0 < (e.get("group_success_rate") or 0) < 1):
        return "proposer fault too easy or too hard"
    if behavior.metrics(e["messages"])["stuck"]:   # a repair that got there through a loop still teaches the loop (OEC, ReTerm)
        return f"loops (the same call {behavior.STUCK}x in a row)"
    return None


def well_formed(e):         # what train_qwen4.py assumes; a bad row would crash or mistrain it
    m, idx = e["messages"], e["train_on_message_indices"]
    return (idx and all(0 <= i < len(m) and m[i]["role"] == "assistant" for i in idx)
            and m[-1]["role"] == "assistant" and not m[-1].get("tool_calls") and (len(m) - 1) in idx)


why, keep, per_fault, seen = collections.Counter(), [], collections.Counter(), set()
for e in sorted(eps, key=lambda e: hashlib.sha256(e["episode_id"].encode()).hexdigest()):   # fixed order, no bias to early episodes
    w = good(e) or (None if well_formed(e) else "malformed transcript")
    key = (e["role"], e.get("fault_hash"))
    text = hashlib.sha256(json.dumps(e["messages"], sort_keys=True).encode()).hexdigest()
    if not w and per_fault[key] >= CAP:
        w = f"over {CAP} per fault"
    if not w and (text in seen or e["episode_id"] in seen):
        w = "duplicate transcript"
    why[w or "kept"] += 1
    if w:
        continue
    per_fault[key] += 1
    seen.update((text, e["episode_id"]))
    keep.append(dict(messages=e["messages"], tools=e["tools"], train_on_message_indices=behavior.trainable(e["messages"], e["train_on_message_indices"]),
                     metadata=dict(id=e["episode_id"], fault=e.get("fault_hash"), fault_class=e.get("cls"), target_model=e.get("target_model"),
                                   source="selfplay-" + e["role"], reward=e.get("reward"))))

os.makedirs(a.out, exist_ok=True)
with open(f"{a.out}/train.jsonl", "w") as f:
    for k in keep:
        f.write(json.dumps(k, ensure_ascii=False) + "\n")
stats = dict(episodes=len(eps), unreadable_lines=broken, reasons=dict(why), kept=len(keep),
             by_role=dict(collections.Counter(k["metadata"]["source"] for k in keep)),
             by_class=dict(collections.Counter(k["metadata"]["fault_class"] for k in keep)))
json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
solvers = stats["by_role"].get("selfplay-solver", 0)
if solvers < a.min_solver:
    raise SystemExit(f"only {solvers} good solver episodes (< {a.min_solver}): not enough to train on")
