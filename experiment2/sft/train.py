"""LoRA fine-tuning on rows of token ids, with the loader, loss and optimizer that RL uses.  python train.py RUN.json
RUN.json: model, view, rows (jsonl of {id, input_ids, labels}), out, lr, save_at (e.g. [100, 200, 300]; the last row is always saved).
One pass, 4 rows per step. OUT/ckpt-0100 ... are the adapters, OUT/ckpt-final the last; OUT/last-NNNN is for resuming. Run it again
after any interruption."""
import glob, json, math, os, random, shutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rl"))
import common
BATCH, KEEP, WARMUP = 4, 20, 5          # rows per step, rows between resume points, warm-up steps


def rate(lr, k, steps): return lr * min(1, k / WARMUP) * (.1 + .9 * .5 * (1 + math.cos(math.pi * k / steps)))      # step k = 1..steps


def main(cfg):
    out = cfg["out"]; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/ckpt-final/info.json"): return print("already trained")
    rows = [json.loads(l) for l in open(cfg["rows"])]
    for r in rows:
        if r.get("meta", {}).get("seed", 0) >= common.EVAL_FROM: raise SystemExit(f"{r['id']} is an evaluation fault")
        if len(r["input_ids"]) != len(r["labels"]) or any(b not in (-100, a) for a, b in zip(r["input_ids"], r["labels"])): raise SystemExit(f"{r['id']}: labels do not match the ids")
    n = len(rows); rows = [r for r in rows if len(r["input_ids"]) <= common.MAX_LEN and any(x != -100 for x in r["labels"][1:])]; print(f"{len(rows)} rows, {n - len(rows)} left out")
    random.Random(0).shuffle(rows); steps = -(-len(rows) // BATCH); assert KEEP % BATCH == 0 and all(s % BATCH == 0 for s in cfg["save_at"])
    last = max(glob.glob(f"{out}/last-[0-9]*[0-9]"), default=None); seen = json.load(open(f"{last}/info.json"))["rows"] if last else 0
    m = common.load(cfg["model"], last, common.fit_len(max(len(r["input_ids"]) for r in rows)), cfg.get("tiny"), cfg.get("view")); o = common.optimizer(m, cfg["lr"], f"{last}/optimizer.pt" if last else None)
    while seen < len(rows):
        t = time.time(); part = rows[seen:seen + BATCH]; tot = 0.0; k = seen // BATCH + 1
        for r in part:
            l = -common.logps(m, r["input_ids"], r["labels"]).mean() / len(part); l.backward(); tot += float(l.detach())
        for g in o.param_groups: g["lr"] = rate(cfg["lr"], k, steps)
        norm = common.step(m, o); seen += len(part); info = dict(rows=seen, of=len(rows), loss=tot, grad_norm=norm, lr=o.param_groups[0]["lr"], secs=round(time.time() - t))
        with open(f"{out}/metrics.jsonl", "a") as f: f.write(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)
        if norm is None: raise SystemExit(f"the gradient at row {seen} is not finite")
        if seen in cfg["save_at"] and seen < len(rows): common.save(m, o, f"{out}/ckpt-{seen:04d}", info)
        if seen % KEEP == 0 and seen < len(rows):
            common.save(m, o, f"{out}/last-{seen:04d}", info)
            for d in glob.glob(f"{out}/last-[0-9]*[0-9]"):
                if d != f"{out}/last-{seen:04d}": shutil.rmtree(d)
    common.save(m, o, f"{out}/ckpt-final", info)


if __name__ == "__main__": main(json.load(open(sys.argv[1])))
