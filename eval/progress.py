"""One table: validation loss (from training) and WeightSmith benchmark score per checkpoint.
    python3 ~/ckpt_eval/progress.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import score, weak
W = weak()
M = os.path.expanduser("~/train/out/metrics.jsonl")
R = os.path.expanduser("~/ckpt_eval/runs")
loss = {}
for line in open(M) if os.path.exists(M) else []:
    r = json.loads(line)
    loss["qwen4-35b-a3b" if r["step"] == 0 else f"ckpt-{r['examples_seen']:04d}"] = r
print(f"{'checkpoint':15} {'examples':>8} {'val loss':>9} {'train loss':>10} {'A+B repaired':>17}")
for name in sorted(set(loss) | {d for d in os.listdir(R) if not d.startswith(("smoke", "_"))} if os.path.isdir(R) else loss,
                   key=lambda n: -1 if n == "qwen4-35b-a3b" else int(n[5:]) if n[5:].isdigit() else 10**9):
    s = score(name, W); k, n = s["ab_kept"], s["ab_n"]
    l = loss.get(name, {})
    fmt = lambda x: f"{x:.4f}" if isinstance(x, float) else "-"
    print(f"{name:15} {l.get('examples_seen', 0) if l else '-':>8} {fmt(l.get('val_loss')):>9} {fmt(l.get('train_loss')):>10} "
          f"{f'{k}/{n} ({100 * k / n:.0f}%)' if n else '-':>17}")
