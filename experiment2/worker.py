"""Runs inside bubblewrap: loads the faulty model and runs the solver's Python, one JSON line in and one out."""
import sys; sys.modules["torchvision"] = None
import code, contextlib, io, json, os, signal, traceback

proto_in, proto_out = os.fdopen(os.dup(0), "r"), os.fdopen(os.dup(1), "w")
null = os.open("/dev/null", os.O_RDWR); os.dup2(null, 0); os.dup2(null, 1)      # solver code cannot write into the protocol by accident
def send(d): proto_out.write(json.dumps(d) + "\n"); proto_out.flush()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
cfg = json.loads(proto_in.readline())
torch.set_grad_enabled(False)
model = AutoModelForCausalLM.from_pretrained("/faulty", dtype=torch.float32).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained("/faulty")
runs = 0

def count(_, args, kw):
    """one run = one prompt sent through the model with its whole reply, so cached decoding steps are free"""
    global runs
    x = kw.get("input_ids", args[0] if args else kw.get("inputs_embeds")); c = kw.get("past_key_values")
    if x is not None and not (c is not None and c.get_seq_length() > 0):
        if runs + x.shape[0] > cfg["budget"]:
            raise RuntimeError(f"run budget used up ({runs} of {cfg['budget']})")
        runs += x.shape[0]
model.register_forward_pre_hook(count, with_kwargs=True)

class Slow(BaseException): pass
def alarm(*_): raise Slow(f"stopped after {cfg['cell']} s")
signal.signal(signal.SIGALRM, alarm)
ns = dict(__name__="__main__", model=model, tok=tok, torch=torch, practice=cfg["practice"], expected=cfg["expected"])
shell = code.InteractiveInterpreter(ns)          # prints tracebacks itself; the isolation is bubblewrap's job, see run.py

def run(src):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        signal.alarm(cfg["cell"])
        try:
            shell.runcode(compile(src, "<cell>", "exec"))
        except BaseException as e:                # syntax errors, and SystemExit from solver code, must not end the session
            print("".join(traceback.format_exception_only(type(e), e)))
        finally:
            signal.alarm(0)
    s = buf.getvalue()
    if len(s) > 24000:
        s = s[:16000] + f"\n... [{len(s) - 24000} characters cut] ...\n" + s[-8000:]
    return s + f"\n[runs used: {runs} of {cfg['budget']}]"

send(dict(ready=True))
for line in proto_in:
    r = json.loads(line)
    if "code" in r:
        send(dict(out=run(r["code"])))
    else:
        try:
            m = ns.get("model", model); t = ns.get("tok", tok)
            m.save_pretrained("/out", safe_serialization=True); t.save_pretrained("/out"); send(dict(saved=True))
        except BaseException as e:
            send(dict(saved=False, error=repr(e)[:1500]))
        break
