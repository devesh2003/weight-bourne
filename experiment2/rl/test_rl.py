"""RL and SFT on the CPU with a tiny random model and a stand-in for vLLM.  python test_rl.py     (about a minute, no GPU)"""
import sys; sys.modules["torchvision"] = None
import glob, http.server, json, os, shutil, tempfile, threading
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "sft")]
import torch; torch.set_num_threads(2)
import common, loop, update
import train as sft
T = tempfile.mkdtemp(prefix="exp2rl_"); TINY = T + "/tiny"
FAKE = '''
import json, random, sys, urllib.request
cls, key, seed, samples, url, name, out = sys.argv[1:]; seed = int(seed)
if seed == 400002: sys.exit(1)
def ask(ids, n):
    b = json.dumps(dict(model=name, prompt=ids, max_tokens=n, temperature=.7)).encode()
    c = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", b, {"Content-Type": "application/json"})))["choices"][0]
    return c["token_ids"], c["logprobs"]["token_logprobs"]
for s in map(int, samples.split(",")):
    rng = random.Random(seed * 100 + s); ids, turns = [], []
    for _ in range(3):
        new = [rng.randrange(100) for _ in range(12)]; ids += new; got, lp = ask(ids, 6); ids += got; turns.append(dict(new_ids=new, inserted_ids=[], sampled_ids=got, logprobs=lp))
    kept = s % 2 == 0 and seed != 400001
    r = dict(id=f"{cls}_{key}_{seed}_{s}", cls=cls, key=key, seed=seed, sample=s, outcome="kept" if kept else "failed_hidden", stuck=False, spec=dict(tensors=["a", "b"]), spike_left=dict(a=1.0, b=1.0), changed=["a"], turns=turns, calls=3, tokens=len(ids))
    json.dump(r, open(f"{out}/{r['id']}.json", "w"))
'''


class Stub(http.server.BaseHTTPRequestHandler):
    """/v1/completions and the adapter routes, with real probabilities; `ignore`: a module group whose adapter it does not apply"""
    models, m, ignore, asleep, lock, loads = {"base": None}, None, None, False, threading.Lock(), []
    def log_message(self, *a): pass
    def do_GET(self): self.send(dict(data=[dict(id=k) for k in Stub.models]) if self.path == "/v1/models" else {})
    def send(self, d): b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); S = Stub
        with S.lock:
            if self.path.startswith("/sleep"): S.asleep = True
            elif self.path == "/wake_up": S.asleep = False
            elif self.path == "/v1/load_lora_adapter": S.loads.append(b["lora_name"]); from safetensors.torch import load_file; S.models[b["lora_name"]] = load_file(b["lora_path"] + "/adapter_model.safetensors")
            elif self.path == "/v1/unload_lora_adapter": del S.models[b["lora_name"]]
            else: return self.send(self.complete(b))
        self.send({})
    @torch.no_grad()
    def complete(self, b):
        assert not Stub.asleep; sd = Stub.models[b["model"]]; m, ids, t = Stub.m, list(b["prompt"]), b["temperature"]
        if sd is not None: common.put(m, {k: v * 0 if Stub.ignore and "lora_B" in k and any(x in k for x in common.GROUPS[Stub.ignore]) else v for k, v in sd.items()})
        def lp(x):
            if sd is None:
                with m.disable_adapter(): return (m(input_ids=torch.tensor([x])).logits[0] / t).log_softmax(-1)
            return (m(input_ids=torch.tensor([x])).logits[0] / t).log_softmax(-1)
        if b.get("prompt_logprobs"): L = lp(ids); return dict(choices=[dict(prompt_logprobs=[None] + [{str(j): dict(logprob=float(L[i, j]))} for i, j in enumerate(ids[1:])])])
        out, v = [], []
        for _ in range(b["max_tokens"]): L = lp(ids)[-1]; j = int(torch.multinomial(L.exp(), 1)); out.append(j); v.append(float(L[j])); ids.append(j)
        return dict(choices=[dict(token_ids=out, logprobs=dict(token_logprobs=v))])


def rec(**k): return dict(dict(outcome="failed_hidden", stuck=False, spec=dict(tensors=["a", "b"]), spike_left=dict(a=0.0, b=0.9), changed=["a", "b"]), **k)
def near(a, b): return abs(a - b) < 1e-6


def pure():
    R = update.reward
    assert R(rec()) == .25 and R(rec(outcome="kept")) == 1 and R(rec(outcome="kept", stuck=True)) == 0 and R(rec(outcome="lost_on_save")) == 0
    assert near(R(rec(changed=["a", "x", "y"])), .05) and R(rec(spike_left=dict(a=None, b=1.0), changed=list("qwertyu"))) == -.25 and all(R(rec(outcome=o)) is None for o in update.NO_RESULT)
    A = update.advantages([1, 0, None, 1, 0]); assert A[2] is None and near(A[0], 1) and near(A[1], -1) and update.advantages([.5, .5]) == [None, None]
    assert near(update.advantages([.1, 0])[0], .05 / .3)
    t = dict(new_ids=[1, 2], inserted_ids=[], sampled_ids=[3, 4], logprobs=[-1., -2.]); ids, lab, lp = update.sequence(dict(turns=[t, dict(t, new_ids=[9])]))
    assert ids == [1, 2, 3, 4, 9, 3, 4] and lab == [-100, -100, 3, 4, -100, 3, 4] and lp == [-1, -2, -1, -2]
    assert isinstance(update.sequence(dict(turns=[dict(t, inserted_ids=[5])])), str) and isinstance(update.sequence(dict(turns=[dict(t, logprobs=[-1.])])), str)
    c = dict(seed_from=400000, steps=64, faults=4, keys=list("abcde")); P = [f for n in range(1, 65) for f in loop.pick(c, n)]; assert len({f[2] for f in P}) == 256 and {f[1] for f in P} == set("abcde")
    for bad in (899800, 900000, 910000):
        try: loop.pick(dict(c, seed_from=bad), 1); raise AssertionError("evaluation seeds accepted")
        except SystemExit: pass
    ok = dict(gap=.05, stuck=.1, live_groups=3, groups=4, grad_norm=1.0, served=None); G = loop.guard
    assert G([ok] * 20) is None and "from the start" in G([dict(ok, gap=.4)]) and "drift" in G([ok] * 5 + [dict(ok, gap=.12)] * 3) and G([ok] * 5 + [dict(ok, gap=.12)] * 2) is None
    assert "stuck" in G([ok] * 4 + [dict(ok, stuck=.3)] * 4) and "equal" in G([dict(ok, live_groups=1)] * 5) and "o_proj" in G([dict(ok, served=dict(base_gap=.1, o_proj=dict(slope=.1, effect=.1)))])


def main():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    pure(); torch.manual_seed(1)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).save_pretrained(TINY)
    os.makedirs(T + "/m/tokenizer-compat"); [open(f"{T}/m/{f}", "w").write(f) for f in ("config.json", "tokenizer_config.json", "evil.py", "tokenizer-compat/tokenizer_config.json")]
    for _ in range(2): common.view(T + "/m", T + "/v")
    assert sorted(os.listdir(T + "/v")) == ["config.json", "tokenizer_config.json"] and "compat" in open(T + "/v/tokenizer_config.json").read()
    # SFT, interrupted after 24 of 41 rows, gives the same adapter as without a break
    rows = [dict(id=str(i), input_ids=[j % 4 + 7 for j in range(39)], labels=[-100] * 20 + [j % 4 + 7 for j in range(20, 39)], meta=dict(seed=i)) for i in range(41)]
    open(T + "/rows.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); c = dict(model=TINY, tiny=True, rows=T + "/rows.jsonl", lr=3e-2, save_at=[20, 40]); real = common.step; count = []
    def broken(m, o): count.append(1); assert len(count) < 7, "pulled the plug"; return real(m, o)
    sft.main(dict(c, out=T + "/sft")); common.step = broken
    try: sft.main(dict(c, out=T + "/sft2")); raise SystemExit("not interrupted")
    except AssertionError: common.step = real
    sft.main(dict(c, out=T + "/sft2")); from safetensors.torch import load_file
    a, b = (load_file(f"{T}/{d}/ckpt-final/adapter_model.safetensors") for d in ("sft", "sft2")); assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a) and any(v.abs().sum() > 0 for k, v in a.items() if "lora_B" in k)
    assert sorted(os.path.basename(p) for p in glob.glob(T + "/sft/ckpt*")) == ["ckpt-0020", "ckpt-0040", "ckpt-final"]
    L = [json.loads(l)["loss"] for l in open(T + "/sft/metrics.jsonl")]; print("SFT loss", round(L[0], 2), "->", round(L[-1], 2)); assert L[-1] < L[0] - .2
    # RL: 3 steps, an evaluation at 2, a dead fault, an interrupted update, then a server that ignores one module group
    Stub.m = common.load(TINY, tiny=True); srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub); threading.Thread(target=srv.serve_forever, daemon=True).start(); open(T + "/fake.py", "w").write(FAKE)
    cmd = f"{sys.executable} -S {T}/fake.py {{cls}} {{key}} {{seed}} {{samples}} {{url}} {{adapter}} {{out}}"
    cfg = dict(model=TINY, tiny=True, start_adapter=T + "/sft/ckpt-final", out=T + "/rl", url=f"http://127.0.0.1:{srv.server_port}", episode_cmd=cmd, eval_cmd=cmd, parallel=4, fault_minutes=1, keys=["x", "y"], seed_from=400000, steps=3, faults=4, tries=4, lr=1e-3, eval_at=[2], eval_tries={"2": 1}, eval_faults=[["A8", "x", 910000]])
    p = T + "/run.json"; common.write(p, cfg); calls = []
    def cut(path, n): calls.append(n); assert calls != [1, 2], "preempted"; assert Stub.asleep; update.main(json.load(open(path)), n)
    loop.run_update = cut
    try: loop.main("train", p); raise SystemExit("not interrupted")
    except AssertionError as e: assert "preempted" in str(e), e
    Stub.asleep = False; Stub.models = {"base": None}
    first = {f: os.path.getmtime(f) for f in glob.glob(T + "/rl/step-000[12]/rollouts/*.json")}; assert loop.main("train", p) == 0 and calls == [1, 2, 2, 3] and all(os.path.getmtime(f) == t for f, t in first.items())
    H = loop.history(cfg); print("gaps", [h["gap"] for h in H]); print("served", H[0]["served"]); assert len(H) == 3 and all(h["gap"] < 1e-3 for h in H) and H[0]["outcomes"] == dict(kept=4, failed_hidden=8, missing=4) and H[0]["live_groups"] == 2 and H[0]["rows"] == 8
    assert H[0]["served"]["base_gap"] < 1e-3 and all(near(round(H[0]["served"][g]["slope"], 1), 1) for g in ("all", "qkv_proj", "o_proj")) and H[0]["kl"] == 0 and H[2]["kl"] > 0
    assert json.load(open(T + "/rl/eval-0002/summary.json"))["episodes"] == 1 and list(Stub.models) == ["base", "step-0003"] and loop.main("train", p) == 0 and calls == [1, 2, 2, 3] and not os.path.exists(T + "/rl/step-0001/adapter/optimizer.pt")
    common.write(p, dict(cfg, out=T + "/rl2", steps=1, eval_at=[])); Stub.ignore = "o_proj"; Stub.models = {"base": None}; assert loop.main("train", p) == 3; why = open(T + "/rl2/FATAL").read(); print(why); assert "o_proj" in why and "0%" in why
    assert loop.main("train", p) == 3; Stub.ignore = None; Stub.models = {"base": None}
    common.write(p, dict(cfg, out=T + "/ev", evals=[dict(name="base", adapter=None, faults=[["A8", "x", 400000]], tries=2), dict(name="sft", adapter=T + "/sft/ckpt-0020", faults=[["A8", "x", 400000]], tries=2)]))
    assert loop.main("eval", p) == 0 and json.load(open(T + "/ev/sft/summary.json"))["kept"] == .5
    r = json.load(open(glob.glob(T + "/rl/step-0001/rollouts/*_0.json")[0])); common.write(f"{T}/rl/step-0001/rollouts/bad.json", dict(r, seed=910000))
    try: update.main(cfg, 1); raise SystemExit("trained on an evaluation fault")
    except AssertionError as e: assert "evaluation" in str(e)
    print("ALL OK")


if __name__ == "__main__":
    try: main()
    finally: shutil.rmtree(T, ignore_errors=True)
