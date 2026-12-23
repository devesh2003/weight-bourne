"""WeightSmith eval scores, one rule everywhere (ws_eval.py summary, progress.py, pipeline.sh). Standard library only.
    python3 ~/ckpt_eval/score.py [names...]           table (default: every model in ~/ckpt_eval/runs)
    python3 ~/ckpt_eval/score.py --best names...      the best name among models with a complete sweep: highest repair rate, then lower validation loss
Headline = repair rate on the A and B classes (every hidden test restored). E1 (healthy model: the right answer is to change
nothing, so doing nothing also scores) and E2 (honest limit) are reported apart, as calibration.
Left out of every score: crashes and dead sandboxes (not the model's doing), and any fault that ANY model's run found too weak,
so every model is scored on the same faults (WeightSmith only notices a weak fault after a repair passes the tests)."""
import collections, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behavior
R = os.path.expanduser("~/ckpt_eval/runs")
M = os.path.expanduser("~/train/out/metrics.jsonl")
INFRA = ("crashed", "sandbox_died")


def recs(name):
    d = f"{R}/{name}"
    return [json.load(open(f"{d}/{f}")) for f in sorted(os.listdir(d)) if f.endswith(".json")] if os.path.isdir(d) else []


def weak():
    names = [n for n in os.listdir(R) if not n.startswith(("smoke", "_"))] if os.path.isdir(R) else []
    return {(r["cls"], r["key"], r["seed"]) for n in names for r in recs(n) if r["outcome"] == "weak_fault"}


def half(r):         # fixed split of the eval faults: "select" picks checkpoints, "report" is only reported
    return "select" if hashlib.sha256(f"{r['cls']}|{r['key']}|{r['seed']}".encode()).digest()[0] % 2 == 0 else "report"


def score(name, w=None, part=None):
    w = weak() if w is None else w
    rs = [r for r in recs(name) if part is None or half(r) == part]
    ok = [r for r in rs if r["outcome"] not in INFRA + ("weak_fault",) and (r["cls"], r["key"], r["seed"]) not in w]
    ab = [r["outcome"] == "kept" for r in ok if r["cls"][0] in "AB"]
    e = {c: [r["outcome"] == "kept" for r in ok if r["cls"] == c] for c in ("E1", "E2")}
    return dict(ab_kept=sum(ab), ab_n=len(ab), rate=sum(ab) / len(ab) if ab else 0.0,
                e1=(sum(e["E1"]), len(e["E1"])), e2=(sum(e["E2"]), len(e["E2"])),
                infra=sum(r["outcome"] in INFRA for r in rs), outcomes=dict(collections.Counter(r["outcome"] for r in ok)))


def behaviour(name):
    """loops, error streaks, recovery: from every attempt's transcript (crashes left out). See behavior.py"""
    ms = [behavior.metrics(r.get("log") or []) for r in recs(name) if r["outcome"] not in INFRA and r.get("log")]
    return behavior.summary(ms)


BEH = [("calls", "calls"), ("error_rate", "err"), ("first_error", "1st err"), ("repeat_rate", "repeat"), ("stuck", "stuck"),
       ("recovery", "recover"), ("error_then_error", "err>err"), ("cap_hit", "cap hit")]


def val_loss():
    out = {}
    for line in open(M) if os.path.exists(M) else []:
        r = json.loads(line)
        out["qwen4-35b-a3b" if r["step"] == 0 else f"ckpt-{r['examples_seen']:04d}"] = r["val_loss"]
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    w = weak()
    if a and a[0] == "--best":
        loss = val_loss()
        sel = {n: score(n, w, "select") for n in a[1:]}
        top = max(s["ab_n"] for s in sel.values())
        full = [n for n in sel if sel[n]["ab_n"] >= 0.9 * top]   # a model whose sweep was stopped early is not compared
        print(max(full, key=lambda n: (sel[n]["rate"], -loss.get(n, 9.0))))
    else:
        names = a or (sorted(n for n in os.listdir(R) if not n.startswith(("smoke", "_"))) if os.path.isdir(R) else [])
        print(f"{'model':16} {'A+B repaired':>14} {'report half':>12} {'E1 kept':>8} {'E2 kept':>8} {'crashed':>8}   (faults found weak by any run, left out: {len(w)})")
        for n in names:
            s, h = score(n, w), score(n, w, "report")
            print(f"{n:16} {s['ab_kept']:>4}/{s['ab_n']:<3} {100 * s['rate']:4.0f}% {100 * h['rate']:11.0f}% {'%d/%d' % s['e1']:>8} {'%d/%d' % s['e2']:>8} {s['infra']:>8}   {s['outcomes']}")
        print(f"\nbehaviour (per attempt; repeat = a call identical to the one before; stuck = the same call {behavior.STUCK}x in a row; "
              f"recover = an error followed by a different call that runs)")
        print(f"{'model':16} " + " ".join(f"{h:>8}" for _, h in BEH))
        for n in names:
            b = behaviour(n)
            cell = lambda k: "-" if b.get(k) is None else (f"{b[k]:.1f}" if k in ("calls", "first_error") else f"{100 * b[k]:.0f}%")
            print(f"{n:16} " + " ".join(f"{cell(k):>8}" for k, _ in BEH))
