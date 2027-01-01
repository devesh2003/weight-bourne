"""Shared by SFT and RL: load the FP8 model with a LoRA, log-probabilities of trained tokens, saving, episodes as token ids.
Works on token ids only: no tokenizer, no chat template, no code from the model repository."""
import json, math, os, re, shutil

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]     # serve.sh names the same modules as vLLM fuses them
GROUPS = dict(qkv_proj=("q_proj", "k_proj", "v_proj"), o_proj=("o_proj",), in_proj_qkvz=("in_proj_qkv", "in_proj_z"), out_proj=("out_proj",))
RANK, MAX_LEN, CHUNK, EVAL_FROM = 16, 131072, 1024, 900000


def write(path, obj):
    """a JSON file that is either complete or absent"""
    with open(path + ".tmp", "w") as f: json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def fit_len(n, step=4096): return min(MAX_LEN, max(step, -(-n // step) * step))


def view(model, where):
    """a folder of links to the model, with the plain tokenizer files of tokenizer-compat/ on top and no Python file: Unsloth loads
    the tokenizer from the model folder, and the original one needs the repository's own code"""
    os.makedirs(where, exist_ok=True); compat = os.path.join(model, "tokenizer-compat")
    src = {f: os.path.join(d, f) for d in (model, compat) if os.path.isdir(d) for f in os.listdir(d) if not f.endswith(".py") and os.path.isfile(os.path.join(d, f))}
    for f, p in src.items():
        l = os.path.join(where, f)
        if os.path.islink(l): os.remove(l)
        os.symlink(os.path.realpath(p), l)
    return where


def load(model, adapter=None, max_len=MAX_LEN, tiny=False, where=None):
    import torch
    if tiny:                                       # tests: any small model on the CPU
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        torch.manual_seed(0)
        m = get_peft_model(AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32), LoraConfig(r=RANK, lora_alpha=RANK, lora_dropout=0.0, bias="none", target_modules=TARGETS))
    else:
        re._MAXCACHE = max(re._MAXCACHE, 8192)     # 809 module patterns in the FP8 config: with re's 512-entry cache the load takes an hour
        from unsloth import FastLanguageModel      # before anything imports transformers
        m, _ = FastLanguageModel.from_pretrained(view(model, where) if where else model, max_seq_length=max_len, load_in_4bit=False, dtype=torch.bfloat16, offload_layers="auto", trust_remote_code=False)
        m = FastLanguageModel.get_peft_model(m, r=RANK, lora_alpha=RANK, lora_dropout=0, bias="none", target_modules=TARGETS, use_gradient_checkpointing="unsloth", random_state=0)
    if adapter:
        from safetensors.torch import load_file
        sd = load_file(f"{adapter}/adapter_model.safetensors"); put(m, sd); now = get(m)
        assert now.keys() == sd.keys() and all(torch.equal(now[k].cpu().to(sd[k].dtype), sd[k]) for k in sd), f"{adapter} did not load exactly"
    return m.train()


def get(m):
    from peft import get_peft_model_state_dict
    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(m).items()}


def put(m, sd):
    from peft import set_peft_model_state_dict
    r = set_peft_model_state_dict(m, sd); assert not r.unexpected_keys, r.unexpected_keys[:3]


def only(sd, group):
    """the adapter with every other module group switched off (B = 0); None if the group has no weights here"""
    mine = lambda k: k.split(".lora_")[0].rsplit(".", 1)[-1] in GROUPS[group]
    return {k: v if mine(k) or ".lora_B" not in k else v * 0 for k, v in sd.items()} if any(map(mine, sd)) else None


def logps(m, ids, labels, temp=1.0):
    """log-probabilities at temperature `temp` of the tokens whose label is not -100, in order. lm_head runs on those positions only,
    in checkpointed chunks: the logits of a whole 128k row would not fit"""
    import torch
    from torch.utils.checkpoint import checkpoint
    dev = next(p for k, p in m.named_parameters() if ".lora_" in k).device; base = m.get_base_model(); head = base.get_output_embeddings()
    y = torch.tensor(labels[1:], device=dev); pos = (y != -100).nonzero().squeeze(1)
    h = base.get_decoder()(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, :-1]
    def lp(hc, yc): return (head(hc).float() / temp).log_softmax(-1).gather(1, yc[:, None].to(hc.device)).squeeze(1)
    return torch.cat([checkpoint(lp, h[pos[i:i + CHUNK]], y[pos[i:i + CHUNK]], use_reentrant=False) for i in range(0, len(pos), CHUNK)])


def optimizer(m, lr, state=None):
    import torch
    o = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    if state:
        o.load_state_dict(torch.load(state, weights_only=True))
        for g in o.param_groups: g["lr"] = lr      # the saved state also holds the old rate
    return o


def step(m, o, clip=1.0):
    """clip and step; a gradient that is not finite is thrown away. Returns its norm (None if thrown away)"""
    import torch
    n = float(torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], clip)); ok = math.isfinite(n)
    if ok: o.step()
    o.zero_grad(set_to_none=True); return n if ok else None


def save(m, o, out, info):
    """adapter + optimizer + info.json as one folder that appears only when it is complete"""
    import torch
    tmp = out + ".tmp"; shutil.rmtree(tmp, ignore_errors=True); m.save_pretrained(tmp); torch.save(o.state_dict(), f"{tmp}/optimizer.pt")
    write(f"{tmp}/info.json", info); shutil.rmtree(out, ignore_errors=True); os.replace(tmp, out)
