"""One table: validation loss (from training) and WeightSmith benchmark score per checkpoint.
    python3 ~/ckpt_eval/progress.py"""
import json, os
M = os.path.expanduser("~/train/out/metrics.jsonl")
R = os.path.expanduser("~/ckpt_eval/runs")
loss = {}
for line in open(M) if os.path.exists(M) else []:
    r = json.loads(line)
    loss["qwen4-35b-a3b" if r["step"] == 0 else f"ckpt-{r['examples_seen']:04d}"] = r
print(f"{'checkpoint':15} {'examples':>8} {'val loss':>9} {'train loss':>10} {'WeightSmith kept':>17}")
for name in sorted(set(loss) | {d for d in os.listdir(R) if not d.startswith(("smoke", "_"))} if os.path.isdir(R) else loss,
                   key=lambda n: -1 if n == "qwen4-35b-a3b" else int(n[5:]) if n.startswith("ckpt-") else 10**9):
    recs = [json.load(open(f"{R}/{name}/{f}")) for f in os.listdir(f"{R}/{name}") if f.endswith(".json")] if os.path.isdir(f"{R}/{name}") else []
    recs = [r for r in recs if r["outcome"] not in ("weak_fault", "crashed", "sandbox_died")]   # same rule as ws_eval.py summary
    k = sum(r["outcome"] == "kept" for r in recs)
    l = loss.get(name, {})
    fmt = lambda x: f"{x:.4f}" if isinstance(x, float) else "-"
    print(f"{name:15} {l.get('examples_seen', 0) if l else '-':>8} {fmt(l.get('val_loss')):>9} {fmt(l.get('train_loss')):>10} "
          f"{f'{k}/{len(recs)} ({100 * k / len(recs):.0f}%)' if recs else '-':>17}")
