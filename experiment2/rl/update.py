"""One policy-gradient step in its own process, so that the GPU is empty again afterwards.  python update.py RUN.json STEP
Reads OUT/step-NNNN/rollouts/ and the previous adapter, writes OUT/step-NNNN/adapter/ (its info.json is the step's record)."""
import collections, glob, json, math, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
TEMP, KL_BETA, KL_MAX, STD_FLOOR = 0.7, 0.02, 10.0, 0.3
FAR, FAR_SHARE = 5.0, 0.01        # a token this many nats from the server's value is left out; a row with more than 1% of them too
NO_RESULT = ("crashed", "weak_fault", "sandbox_died", "missing")


def reward(r):
    """1 if the hidden tests pass; else up to 0.5 for the share of planted matrices restored exactly, minus 0.1 per healthy matrix
    changed, at least -0.25; 0 if stuck. None = our failure, no gradient"""
    if r["outcome"] in NO_RESULT: return None
    if r.get("stuck") or r["outcome"] == "lost_on_save": return 0.0
    if r["outcome"] == "kept": return 1.0
    planted = r["spec"]["tensors"]; left = r["spike_left"]
    fixed = sum(left.get(k) is not None and abs(left[k]) <= 1e-3 for k in planted) / max(1, len(planted))
    return max(-0.25, 0.5 * fixed - 0.1 * len(set(r["changed"]) - set(planted)))


def advantages(rewards):
    """[(r - mean) / max(std, floor)] of one group, None where there is no result; all None if every reward is the same"""
    x = [v for v in rewards if v is not None]
    if len(x) < 2 or max(x) - min(x) < 1e-6: return [None] * len(rewards)
    mu = statistics.fmean(x); sd = max(statistics.pstdev(x), STD_FLOOR)
    return [None if v is None else (v - mu) / sd for v in rewards]


def sequence(r):
    """(ids, labels, server logprobs) of an episode, or a reason to leave it out. The turns joined are the whole conversation; only
    sampled tokens are trained on"""
    ids, lab, lp = [], [], []
    for t in r["turns"]:
        if t["inserted_ids"]: return "has an inserted thought"
        if len(t["logprobs"]) != len(t["sampled_ids"]) or any(v is None or not math.isfinite(v) for v in t["logprobs"]): return "logprobs missing"
        ids += t["new_ids"] + t["sampled_ids"]; lab += [-100] * len(t["new_ids"]) + t["sampled_ids"]; lp += t["logprobs"]
    return "no tokens" if not lp else "too long" if len(ids) > common.MAX_LEN else (ids, lab, lp)


def loss(lp, a, ref=None):
    """-advantage x mean logprob + a pull towards the start adapter (k3 estimate of the KL, 0 where the two agree)"""
    l = -a * lp.mean()
    if ref is None: return l, 0.0
    d = ref - lp; kl = (d.exp() - d - 1).clamp(max=KL_MAX).mean(); return l + KL_BETA * kl, float(kl.detach())


def records(folder): return [json.load(open(f)) for f in sorted(glob.glob(folder + "/*.json"))]


def slope(server, server0, mine, mine0):
    """how much of an adapter's effect the server shows: 1 = all of it, 0 = ignored. Also the size of the effect, in nats per token"""
    s, t = ([a - b for a, b in zip(x, y)] for x, y in ((server, server0), (mine, mine0)))
    return dict(slope=round(sum(a * b for a, b in zip(s, t)) / max(sum(b * b for b in t), 1e-12), 3), effect=round(statistics.fmean(map(abs, t)), 4))


def check_served(m, probe):
    """the server's logprobs of one text without adapter, with it, and with one module group of it at a time, against ours"""
    import torch
    ids = probe["ids"]; lab = [-100] + ids[1:]; full = common.get(m); out = {}
    with torch.no_grad():
        with m.disable_adapter(): base = logs = common.logps(m, ids, lab).tolist()
        out["base_gap"] = round(statistics.fmean(abs(a - b) for a, b in zip(base, probe["base"])), 4)
        try:
            for g in ("all", *common.GROUPS):
                if g not in probe: continue
                if g != "all": common.put(m, common.only(full, g))
                logs = common.logps(m, ids, lab).tolist(); out[g] = slope(probe[g], probe["base"], logs, base)
        finally: common.put(m, full)
    return out


def main(cfg, n):
    import torch
    t0 = time.time(); out = f"{cfg['out']}/step-{n:04d}"; start = cfg["start_adapter"]; prev = f"{cfg['out']}/step-{n - 1:04d}/adapter" if n > 1 else start
    R = records(out + "/rollouts"); assert R and all(r["seed"] < common.EVAL_FROM for r in R), "no episodes, or evaluation faults in the training data"
    groups = collections.defaultdict(list); left_out = collections.Counter(); rows = []
    for r in R: groups[r["cls"], r["key"], r["seed"]].append(r)
    live = 0
    for g in groups.values():      # an episode left out below still counts in its group's mean
        A = advantages([reward(r) for r in g]); live += any(a is not None for a in A)
        for r, a in zip(g, A):
            s = sequence(r) if reward(r) is not None else r["outcome"]
            if isinstance(s, str): left_out[s] += 1
            else: rows.append((r, a, *s))
    batch = [x for x in rows if x[1] is not None]; look = [x for x in rows if x[1] is None][:max(0, 2 - len(batch))]     # with no live group, still measure the gap
    probe = f"{out}/probe.json"; probe = json.load(open(probe)) if os.path.exists(probe) else None
    m = common.load(cfg["model"], prev, common.fit_len(max([len(x[2]) for x in batch + look] + [len(probe["ids"]) if probe else 0])), cfg.get("tiny"), cfg.get("view"))
    served = check_served(m, probe) if probe else None
    ref = {}
    if n > 1 and batch:            # step 1 starts at the reference
        from safetensors.torch import load_file
        mine = common.get(m); common.put(m, load_file(f"{start}/adapter_model.safetensors"))
        with torch.no_grad(): ref = {x[0]["id"]: common.logps(m, x[2], x[3], TEMP).cpu() for x in batch}
        common.put(m, mine)
    o = common.optimizer(m, cfg["lr"], f"{prev}/optimizer.pt" if n > 1 else None); gaps, kls, far, used = [], [], 0, 0
    for r, a, ids, lab, v in batch + look:
        with torch.set_grad_enabled(a is not None): lp = common.logps(m, ids, lab, TEMP)
        d = (lp.detach() - torch.tensor(v, device=lp.device)).abs(); gaps.append(float(d.mean())); near = d <= FAR; bad = int((~near).sum())
        if a is None: continue
        far += bad
        if bad > FAR_SHARE * len(d): left_out["far from the server's logprobs"] += 1; continue
        l, kl = loss(lp[near], a, ref[r["id"]].to(lp.device)[near] if r["id"] in ref else None); (l / len(batch)).backward(); kls.append(kl); used += 1
    norm = common.step(m, o) if used else 0.0
    ent = [-v for x in rows for v in x[4]]
    info = dict(step=n, rows=used, left_out=dict(left_out), live_groups=live, groups=len(groups), grad_norm=norm, gap=statistics.fmean(gaps) if gaps else None, gap_max=max(gaps, default=None), far_tokens=far,
                kl=statistics.fmean(kls) if kls else 0.0, surprise=statistics.fmean(ent) if ent else None, longest=max([len(x[2]) for x in rows], default=0), served=served, lr=cfg["lr"], update_secs=round(time.time() - t0))
    common.save(m, o, out + "/adapter", info); print(json.dumps(info), flush=True)


if __name__ == "__main__": main(json.load(open(sys.argv[1])), int(sys.argv[2]))
