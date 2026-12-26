"""Hand-written trajectories: a person (or Claude, by hand) plays WeightSmith's editor, one turn at a time.
    cd ~/weightsmith_qwen/ds
    ../env/bin/python ~/hand/handwrite.py one --cls A4 --key qwen25-05b --seed 199001 --dir ~/hand/eps/01
The episode runs through rollout.attempt (WeightSmith's own plant, sandbox, hidden tests and pass rule), with this file's
manual solver in place of the model. The writer sees only what the model would see: <dir>/view.md holds the transcript so
far (system prompt, ticket, every tool output). Nothing about the planted fault is written there or anywhere before the end.
To take a turn, write <dir>/in_<t>.json: {"say": "...", "code": "..."} runs code; {"say": "..."} without code is the final
report and ends the episode. Then the hidden tests run and <dir>/episode.json is written in training format (policy
"handwritten"), with the outcome in metadata. Same turn cap as the eval (40) and the same out-of-turns message."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/rl"))
import rollout as R


def manual(d, rec):
    def solve(S, vars, ss):
        msgs = rec["messages"] = [dict(role=m["role"], content=m["content"]) for m in S.log]
        rec.update(turns=0, gen_tokens=0, ctx_tokens=0, llm_seconds=0.0, retries=0, sampled=[])

        def show(note=""):
            parts = []
            for m in msgs:
                if m["role"] == "tool":
                    parts.append(f"### tool output\n```\n{m['content']}\n```")
                elif m["role"] == "assistant":
                    calls = m.get("tool_calls") or []
                    code = "".join(f"\n```python\n{json.loads(c['function']['arguments'])['code']}\n```" for c in calls)
                    parts.append(f"### assistant (turn {msgs.index(m)})\n{m['content']}{code}")
                else:
                    parts.append(f"### {m['role']}\n{m['content']}")
            open(f"{d}/view.md.tmp", "w").write("\n\n".join(parts) + f"\n\n---\nNEXT: turn {rec['turns']} {note}\n")
            os.replace(f"{d}/view.md.tmp", f"{d}/view.md")

        def wait(t, note=""):
            show(note); f = f"{d}/in_{t}.json"
            while not os.path.exists(f):
                time.sleep(1)
            time.sleep(0.2); return json.load(open(f))

        for t in range(R.MAX_TURNS):
            a = wait(t); rec["turns"] += 1
            if not a.get("code"):
                msgs.append(dict(role="assistant", content=a["say"])); S.say(a["say"]); show("(done)"); return None
            cid = f"call_{t:02d}"
            msgs.append(dict(role="assistant", content=a.get("say", ""), tool_calls=[dict(id=cid, type="function",
                         function=dict(name="run_python", arguments=json.dumps({"code": a["code"]})))]))
            out = S.call(a.get("say", ""), a["code"], "llm")
            msgs.append(dict(role="tool", content=out, tool_call_id=cid, name="run_python"))
        msgs.append(dict(role="user", content=R.OUT_OF_TURNS)); rec["forced_report"] = True
        a = wait(99, "(out of turns: final report only)")
        msgs.append(dict(role="assistant", content=a["say"])); S.say(a["say"]); show("(done)")
        return None
    return solve


def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--cls"); p.add_argument("--key"); p.add_argument("--seed", type=int)
    p.add_argument("--dir"); a = p.parse_args()
    from core import run, gpu, models
    d = os.path.expanduser(a.dir); os.makedirs(d, exist_ok=True)
    C = run.load_cls(a.cls); R.eval_faults(); rec = dict(policy="handwritten", sample=0)
    open(f"{d}/status", "w").write("waiting for GPU room\n")
    with gpu.reserve(1.3 * models.PEAK[a.key]):
        open(f"{d}/status", "w").write("planting\n")
        R.attempt(C, a.key, a.seed, run.Evidence(a.key), rec, manual(d, rec))
    rec["reward"] = R.reward(rec)
    row = R.training_row(rec); row.pop("sampled", None); row.pop("sampled_logprobs", None)
    row["metadata"]["source"] = "handwritten"
    R.save(row, f"{d}/episode.json")
    R.save({k: v for k, v in rec.items() if k not in ("log", "messages")}, f"{d}/record.private.json")   # spec + private: read only after
    open(f"{d}/status", "w").write(f"done: {rec.get('outcome')} reward {rec.get('reward')}\n")
    print(json.dumps({k: rec.get(k) for k in ("outcome", "reward", "turns", "total_seconds")}))


if __name__ == "__main__":
    main()
