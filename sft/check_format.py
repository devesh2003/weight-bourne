"""Train/eval format check: the trainer must render a conversation to exactly the tokens vLLM builds for the eval.
    cd ~/train && HF_HUB_OFFLINE=1 env/bin/python ~/sft2/check_format.py ~/sft2/data/train.jsonl      (needs vLLM on :8000)
SFT v1 failed this: its tool definitions were key-sorted, so 80 tokens of every training prompt differed from the eval's."""
import json, os, sys, urllib.request
from transformers import AutoTokenizer
M = os.environ.get("MODEL", os.path.expanduser("~/models/Qwen4-35B-A3B-FP8"))
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
enc = sys.modules[type(tok).__module__].Qwen4ChatEncoder(tok)
sys.path.insert(0, os.path.expanduser("~/weightsmith_qwen/ds")); from core import sandbox
EV_TOOLS = [json.loads(json.dumps(sandbox.TOOL, sort_keys=True))]          # exactly what ws_eval.py sends


def post(b):
    return json.load(urllib.request.urlopen(urllib.request.Request(os.environ.get("TOKENIZE_URL", "http://127.0.0.1:8000") + "/tokenize", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))


def as_eval(msgs):
    return [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], dict) else c["function"]["arguments"]))
                                for c in m["tool_calls"]]) if m.get("tool_calls") else m for m in msgs]


rows = [json.loads(l) for l in open(sys.argv[1])][:int(os.environ.get("N", 8))]
bad = 0
for r in rows:
    msgs = r["messages"]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs = msgs[:-1]
    a = [t for s in enc.encode(msgs, r["tools"], reasoning_effort="off") for t in tok.tokenize_segment(s.text, allow_special=s.allow_special)]
    b = post(dict(model="qwen4-35b-a3b", messages=as_eval(msgs), tools=EV_TOOLS, add_generation_prompt=False, chat_template_kwargs={"reasoning_effort": "none"}))["tokens"]
    if a != b:
        bad += 1; k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"MISMATCH at token {k}:\n  train {tok.decode(a[max(0, k - 10):k + 30])!r}\n  eval  {tok.decode(b[max(0, k - 10):k + 30])!r}")
print(f"{len(rows) - bad}/{len(rows)} rows render identically in training and eval")
sys.exit(1 if bad else 0)
