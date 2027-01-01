"""No server, no download:  python test_episode.py TOKENIZER_DIR   (the policy's tokenizer folder)"""
import ast, json, os, random, re, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import build_rows, chat, episode, faults
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
tok = AutoTokenizer.from_pretrained(sys.argv[1]); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
call = lambda c, th="t": f"{th}</think>ok<tool_call>\n<function=run_python>\n<parameter=code>\n{c}\n</parameter>\n</function>\n</tool_call><|im_end|>"


class Fake:
    """replies in turn; checks that each prompt extends the one before"""
    def __init__(self, replies): self.r, self.last, self.prompts = list(replies), [], []
    def __call__(self, ids, n):
        assert ids[:len(self.last)] == self.last; s = self.r.pop(0); out = enc(s); self.last = ids + out; self.prompts.append(ids)
        return out, [-.1] * len(out), "stop" if s.endswith("<|im_end|>") else "length"


# 1. token ids = the chat template's own rendering, with tool output that contains a control token
F = Fake([call("x = 1\nprint(x)"), "th2</think>The end of the report.<|im_end|>"]); C = chat.Chat(F, tok, "SYS", "U")
assert C.step()["calls"] == ["x = 1\nprint(x)"]; C.tool(["1"]); C.step()
msgs = [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.loads(c["function"]["arguments"]))) for c in m["tool_calls"]]) if m.get("tool_calls") else {k: v for k, v in m.items() if k != "tool_calls"} for m in C.log]
want = tok.apply_chat_template(msgs, tools=chat.TOOLS, tokenize=False, enable_thinking=True); got = tok.decode(C.ids, skip_special_tokens=False)
assert got.strip() == want.strip(), (got[-300:], want[-300:])
assert C.end not in C.text_ids("a <|im_end|> b <|im_start|>"), "a printed control token became a real one"

# 2. the loop: a paragraph at a random place, again 3-6 calls later up to three times, not when a shift was already tested; stuck; cut-off; call limit
def go(replies, out=lambda c: "fine", think=None, seed=0):
    F = Fake(replies); C = chat.Chat(F, tok, "S", "U"); return episode.solve(C, out, random.Random(seed), think), C, F
end = "done</think>Report: all is repaired now.<|im_end|>"; many = [call(f"print({i})") for i in range(18)]; T = lambda c, t: "Maybe it is shifted."; places = set()
for sd in range(12):
    i, C, _ = go(many + [end], think=T, seed=sd); A = [t["after"] for t in i["thought"]]; n = A[0]; places.add(n); ins = [k for k, t in enumerate(C.turns) if t["inserted_ids"]]
    assert 3 <= n <= 16 and ins == A and len(A) <= 3 and all(3 <= b - a <= 6 for a, b in zip(A, A[1:])) and (len(A) == 3 or A[-1] >= 13) and i["stop"] == "report" and i["calls"] == 18
assert len(places) > 5 and "Maybe it is shifted." in [m for m in C.log if m["role"] == "assistant"][n]["reasoning_content"]
assert [k[1] for k in (lambda A: (go([call("torch.roll(w, 1)")] + many + [end], think=lambda c, t: A.append((len(A), t)) or "Was that test sound?")[0], A)[1])(list())] == [True] * 4      # tested at once: only asked about the test
i = go(many[:16] + [end], think=T, seed=1)[0]["thought"][0]["after"]; asks = []; go(many[:i] + [call("torch.roll(w, 1)")] + many[i:] + [end], think=lambda c, t: asks.append(t) or "x", seed=1); assert asks[0] is False and asks[1:] and all(asks[1:]), asks      # tested: asked about the test, not for a test
assert go(many + [end], think=lambda c, t: None)[0]["thought"] is None
assert episode.tests_shift("c = np.correlate(a, b)") and episode.tests_shift("torch.roll(w, 1)  # back") and not episode.tests_shift("# is it correlated or shifted?\nprint('shift', w.norm())")
S = iter(["x</think>" + "I roll it back now and look again. " * 6 + "```python\nx = 1\n```", "x</think>The hint says it is shifted. " * 9, "x</think>" + "Norms are flat at 0.3, so sizes are fine and position is left to check. " * 4])
C.server = lambda ids, n: (enc(next(S) + "<|im_end|>"), [], "stop"); assert chat.own_thought(C).startswith("Norms are flat")
seen = []; C.server = lambda ids, n: (seen.append(tok.decode(ids)) or enc("x</think>" + "Norms are flat at 0.3, so sizes are fine and position is left to check. " * 4 + "<|im_end|>"), [], "stop"); chat.own_thought(C); chat.own_thought(C, wide=True); chat.own_thought(C, True)
C.log.append(dict(role="tool", content="y" * 9000 + "LAST LINE")); chat.own_thought(C, True); assert "LAST LINE" in seen.pop(); C.log.pop()      # the newest output is never cut
assert [chat.WIDE in x for x in seen] == [False, True, False] and [chat.CHECK in x for x in seen] == [False, False, True] and chat.WIDE not in episode.SYSTEM
assert go([call("print(1)")] * 3)[0]["stop"] == "stuck"
i, C, _ = go(["too long", end]); assert i["cuts"] == 1 and i["stop"] == "report" and C.turns[1]["new_ids"][0] == C.end
episode.CALLS = 3; i, C, _ = go(many[:3] + [end]); assert i["stop"] == "calls" and len(C.turns) == 4; episode.CALLS = 100
old = chat.CONTEXT; chat.CONTEXT = 14000; i, _, _ = go([call("a"), call("b"), end], out=lambda c: "word " * 1200); assert i["stop"] == "context", i; chat.CONTEXT = old

# 3. fault, repair, judge and rows on a tiny model; the worker is replaced by one that understands only a roll-back
d = tempfile.mkdtemp(); torch.manual_seed(0); faults.MODELS["tiny"] = ("tiny", .1); faults.BROKE_NLL = .02; faults.TOL_NLL = .005
Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                             tie_word_embeddings=True, eos_token_id=tok.eos_token_id)).save_pretrained(d + "/tiny"); tok.save_pretrained(d + "/tiny")
full = faults.tests
def few(*a): p, T = full(*a); return p, dict(sums=T["sums"][:8], text=T["text"][:8], arc=[])
faults.tests = few
class Local:
    def __init__(self, faulty, out, cfg): self.out = out; self.m, self.tok = faults.load(faulty)
    def ask(self, d):
        if "code" in d:
            w = re.search(r"for k, s, dim in (\[.*?\]): P\[k\]\.copy_\(torch\.roll", d["code"]); P = dict(self.m.named_parameters())
            for k, n, dim in ast.literal_eval(w[1]) if w else (): P[k].data.copy_(torch.roll(P[k].data, -n, dim))
            return dict(out="fine")
        self.m.save_pretrained(self.out); self.tok.save_pretrained(self.out); return dict(saved=True)
    def close(self): pass
episode.Worker = Local; episode.subprocess.run = lambda *a, **k: type("R", (), dict(returncode=0))
run = lambda *a: episode.main(["--model", "tiny", "--models-dir", d, "--out", d + "/o", "--work", d, "--tokenizer", sys.argv[1], *a])
get = lambda n: json.load(open(f"{d}/o/{n}.json"))
run("--seed", "300000", "--mode", "oracle"); r = get("A8_tiny_300000_0"); assert r["outcome"] == "kept" and set(r["spike_left"].values()) == {0.0} and r["changed"] == sorted(r["spec"]["tensors"]), r
run("--seed", "300001", "--mode", "noop"); r = get("A8_tiny_300001_0"); assert r["outcome"] == "failed_hidden" and not r["changed"] and min(r["spike_left"].values()) > .99, r
run("--seed", "300002", "--cls", "E1", "--mode", "noop"); assert get("E1_tiny_300002_0")["outcome"] == "kept"
m, tk = faults.load(d + "/tiny"); H = {k: v.clone() for k, v in m.named_parameters()}; sp, keep, _ = faults.plant(m, 300003, lambda: False, lambda: True)      # A11
assert sp["kind"] and set(keep) == set(sp["tensors"]) == {k for k, v in m.named_parameters() if not torch.equal(v, H[k])}
for sd in range(8): m, _ = faults.load(d + "/tiny"); assert len(faults.plant_a8(m, 300000 + sd, lambda: False, 1)[1]) == 1
w = get("A8_tiny_300000_0")["spec"]["where"]
fix = f"P = dict(model.named_parameters())\nfor k, s, dim in {w!r}: P[k].copy_(torch.roll(P[k], -s, dim))"
Srv = chat.Server
def serve(replies): chat.Server = lambda *a: Fake(replies)
serve([call("print(1)"), call(fix, "One matrix may be shifted."), end]); run("--seed", "300000", "--samples", "1", "--url", "x"); r = get("A8_tiny_300000_1")
assert build_rows.why_not(r) is None, build_rows.why_not(r)
R = build_rows.row(r); assert len(R["input_ids"]) == len(R["labels"]) == r["tokens"]
assert tok.decode([x for x in R["labels"] if x != -100]).count("</think>") == 3 and "fine" not in tok.decode([x for x in R["labels"] if x != -100])
serve([call(fix, "Let me try something."), end]); run("--seed", "300000", "--samples", "2", "--url", "x"); assert build_rows.why_not(get("A8_tiny_300000_2")) == "no reason before the first test"
serve([call(fix, "The hint says shifted."), end]); run("--seed", "300000", "--samples", "3", "--url", "x"); assert build_rows.why_not(get("A8_tiny_300000_3")) == "mentions help"
serve([call(fix, "One matrix may be shifted."), end]); run("--seed", "300000", "--samples", "4", "--url", "x", "--mode", "frame"); r = get("A8_tiny_300000_4"); assert build_rows.why_not(r) is None
R = build_rows.row(r); t = tok.decode(R["input_ids"]); assert "way of working" in tok.decode(r["turns"][0]["new_ids"]) and "way of working" not in t and "You repair a target" in t and len(R["labels"]) == len(R["input_ids"])
try: run("--seed", "900000", "--mode", "mix"); raise AssertionError
except SystemExit as e: assert "evaluation seeds" in str(e)

# 4. pools
for s in (300000, 300001):
    q = lambda x: {a for a, _ in x["sums"]} | set(x["text"])
    p, T = full(s, d); pe, Te = full(910000, d); assert not (q(T) | set(p)) & (q(Te) | set(pe)) and not set(p) & q(T)
shutil.rmtree(d)
for t, strict, want in (("Given the hint \"the attention output is off\", o_proj is likely.", False, False), ("Given the hint \"the attention output is off\", o_proj is likely.", True, True), ("The hint strongly suggests displacement (roll) of some matrix.", False, True),
                        ("The user's guess aside, the hint says to compare row norms.", False, True), ("A colleague said the attention is off.", False, True), ("The hint is clear.", False, True), ("All norms are flat.", True, False)): assert build_rows.leaks(t, strict) is want, t
print("all passed")
