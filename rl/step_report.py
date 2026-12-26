"""Per-step group table of a train_rl run: python step_report.py OUT [STEP ...] (default: every step).
Per group: class, model, seed, the rewards (sample order), mean, std, dead (all equal task reward); per step: dead-group
share and the share of rollouts at r <= 0 / 0 < r < 1 (partial credit, not kept) / kept. r < 0 = harm floor territory."""
import glob, json, os, statistics, sys


def step(out, s):
    d = f"{out}/rollouts/step-{s:04d}"; groups = {}
    for f in sorted(glob.glob(f"{d}/*_*_*_*.json")):
        if f.endswith((".rec.json", "plan.json", "summary.json", "weights.json")):
            continue
        m = json.load(open(f))["metadata"]; groups.setdefault((m["cls"], m["key"], m["seed"]), []).append((m.get("sample"), m["reward"], m["outcome"]))
    rows, n = [], dict(neg=0, zero=0, partial=0, kept=0, none=0)
    for (c, k, sd), xs in groups.items():
        xs.sort(key=lambda x: x[0] if x[0] is not None else -1); r = [x[1] for x in xs if x[1] is not None]
        for _, v, o in xs:
            n["none" if v is None else "kept" if o == "kept" else "neg" if v < 0 else "zero" if v == 0 else "partial"] += 1
        mu = statistics.fmean(r) if r else None; sdv = statistics.pstdev(r) if len(r) > 1 else 0.0
        rows.append(dict(cls=c, key=k, seed=sd, rewards=[None if x[1] is None else round(x[1], 3) for x in xs],
                         mean=None if mu is None else round(mu, 3), std=round(sdv, 3), dead=len(r) < 2 or sdv < 1e-6))
    tot = sum(v for x, v in n.items() if x != "none") or 1
    return dict(step=s, groups=rows, dead_frac=round(sum(g["dead"] for g in rows) / max(1, len(rows)), 3),
                share={x: round(v / tot, 3) for x, v in n.items() if x != "none"}, scored=tot, excluded=n["none"])


def expected(out, s, r, ptable=None):
    """per group: observed rollouts with reward > 0 vs the prior p (ptable) and the run-updated p the step was sampled
    with (weights.json); step total = sum(observed - 8p) over groups"""
    pt = json.load(open(os.path.expanduser(ptable)))["cells"] if ptable and os.path.exists(os.path.expanduser(ptable)) else {}
    wf = f"{out}/rollouts/step-{s:04d}/weights.json"; pr = json.load(open(wf))["p"] if os.path.exists(wf) else {}
    rows, tot = [], dict(all=[0.0, 0.0, 0.0], live=[0.0, 0.0, 0.0])
    for g in r["groups"]:
        x = [v for v in g["rewards"] if v is not None]; k = f"{g['cls']}|{g['key']}"; o = sum(v > 0 for v in x)
        p0, p1 = pt.get(k, {}).get("p"), pr.get(k)
        rows.append(f"{k} {o}/{len(x)} vs prior {p0 if p0 is None else f'{p0:.2f}'}" + (f" (run {p1:.2f})" if p1 is not None else ""))
        for t in ("all",) + (("live",) if not g["dead"] else ()):
            tot[t][0] += o; tot[t][1] += len(x) * (p0 or 0); tot[t][2] += len(x) * (p1 if p1 is not None else (p0 or 0))
    return rows, tot


if __name__ == "__main__":
    out = os.path.expanduser(sys.argv[1]); pt = os.environ.get("RL_PTABLE", "~/rl/out/prior/ptable.json")
    steps = [int(x) for x in sys.argv[2:]] or sorted(int(p.split("step-")[1]) for p in glob.glob(f"{out}/rollouts/step-*"))
    for s in steps:
        r = step(out, s); print(f"step {s}: dead {r['dead_frac']:.0%}  shares {r['share']}  (scored {r['scored']}, excluded {r['excluded']})")
        for g in r["groups"]:
            print(f"  {g['cls']:4} {g['key']:11} {g['seed']}  {g['rewards']}  mean {g['mean']}  std {g['std']}  {'DEAD' if g['dead'] else ''}")
        ex, tot = expected(out, s, r, pt)
        print("  reward>0 vs expected: " + "; ".join(ex))
        print("  step total observed - expected (rollouts): " + ", ".join(
            f"{t} groups {v[0]:.0f} - {v[1]:.2f} = {v[0] - v[1]:+.2f} (vs run p: {v[0] - v[2]:+.2f})" for t, v in tot.items()))
