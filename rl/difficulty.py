"""Prior table for train_rl.py's difficulty weighting (RL_WEIGHTING=difficulty, RL_PTABLE=<out>): the base model's
p(reward > 0) per class|model.

    python difficulty.py OUT.json --eps EPS.jsonl ... [--eval DIR ...] [--rl DIR ...]

--eps   one JSON line per SFT generation episode: {mode, cls, key, outcome, reward}. Only mode "expert" (base model, no
        hint) counts; signal = reward > 0 or kept. (core.run records stop at the first failed test, so failed episodes
        there carry no partial credit: their signal is a lower bound.)
--eval  ws_eval.py record dirs of the base model; signal = kept.
--rl    train_rl rollout dirs (rollouts/step-NNNN) of the base policy; signal = reward > 0.
Each cell is shrunk (3 pseudo-counts) to class x model rates, themselves shrunk (2) to the overall rate."""
import argparse, collections, glob, json

CLASSES = ["A1", "A3", "A4", "A5", "A6", "A7", "A8", "A10", "A11", "B1", "B2", "E1", "E2"]
KEYS = ["qwen25-05b", "qwen3-06b", "smol-360m", "qwen25-15b", "smol-17b"]
EXCL = {None, "eval_fault", "weak_fault", "sandbox_died", "crashed", "cell_timeout", "server_error", "oom"}


def est(xs, prior, a): return (sum(xs) + a * prior) / (len(xs) + a)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--eps", nargs="*", default=[])
    ap.add_argument("--eval", nargs="*", default=[]); ap.add_argument("--rl", nargs="*", default=[]); ap.add_argument("--group", type=int, default=8)
    a = ap.parse_args(); obs = collections.defaultdict(list); src = collections.Counter()
    for f in a.eps:
        for l in open(f):
            d = json.loads(l)
            if d.get("mode") == "expert" and d["outcome"] not in EXCL:
                obs[(d["cls"], d["key"])].append((d["outcome"] == "kept", (d["reward"] or 0) > 0 or d["outcome"] == "kept")); src["eps"] += 1
    for dr in a.eval:
        for f in glob.glob(f"{dr}/*.json"):
            r = json.load(open(f))
            if r.get("outcome") not in EXCL:
                obs[(r["cls"], r["key"])].append((r["outcome"] == "kept",) * 2); src["eval"] += 1
    for dr in a.rl:
        for f in glob.glob(f"{dr}/*_*_*_*.json"):
            if not f.endswith((".rec.json", "plan.json", "summary.json", "weights.json")):
                m = json.load(open(f))["metadata"]
                if m.get("reward") is not None:
                    obs[(m["cls"], m["key"])].append((m["outcome"] == "kept", m["reward"] > 0)); src["rl"] += 1
    sig = [s for v in obs.values() for _, s in v]; g = sum(sig) / len(sig)
    pc = {c: est([s for (cc, _), v in obs.items() if cc == c for _, s in v], g, 2) for c in CLASSES}
    pk = {k: est([s for (_, kk), v in obs.items() if kk == k for _, s in v], g, 2) for k in KEYS}
    cells = {}
    for c in CLASSES:
        for k in KEYS:
            v = obs.get((c, k), []); p = est([s for _, s in v], min(.95, pc[c] * pk[k] / g), 3)
            cells[f"{c}|{k}"] = dict(n=len(v), kept=sum(x for x, _ in v), signal=sum(s for _, s in v), p=round(p, 3),
                                     p_mixed=round(1 - p ** a.group - (1 - p) ** a.group, 3))
    json.dump(dict(sources=src, overall=round(g, 3), cls=pc, key=pk, cells=cells), open(a.out, "w"), indent=1)
    print(f"{dict(src)}  overall p(signal) {g:.3f}\n" + "class " + "".join(f"{k:>14}" for k in KEYS) + "  class")
    for c in CLASSES:
        print(f"{c:5} " + "".join(f"{cells[f'{c}|{k}']['p']:.2f} ({cells[f'{c}|{k}']['signal']}/{cells[f'{c}|{k}']['n']})".rjust(14) for k in KEYS) + f"  {pc[c]:.2f}")


if __name__ == "__main__":
    main()
