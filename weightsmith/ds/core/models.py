"""Loading, chat formatting and generation, the same way for every model. float32 on the GPU, gradients off."""
import torch,os,re,sys
from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig,logging
logging.set_verbosity_error();logging.disable_progress_bar();torch.set_grad_enabled(False)
D="cuda"
MODELS={"qwen25-05b":"Qwen/Qwen2.5-0.5B-Instruct","qwen3-06b":"Qwen/Qwen3-0.6B","smol-360m":"HuggingFaceTB/SmolLM2-360M-Instruct","qwen25-15b":"Qwen/Qwen2.5-1.5B-Instruct","smol-17b":"HuggingFaceTB/SmolLM2-1.7B-Instruct"}   # all Apache-2.0
GB={"qwen25-05b":2.0,"qwen3-06b":2.4,"smol-360m":1.5,"qwen25-15b":6.2,"smol-17b":6.9}   # float32 weights
PEAK={"qwen25-05b":4.0,"qwen3-06b":5.0,"smol-360m":3.5,"qwen25-15b":9.0,"smol-17b":9.5}   # what one attempt reserves
def last_number(t): x=re.findall(r"\d+",t.replace(",",""));return x[-1] if x else None
def _greedy(m):
    """The checkpoints ship with sampling (and Qwen with a repetition penalty). We serve them greedy, so replies can be replayed. Stop and pad tokens are kept."""
    g=m.generation_config;m.generation_config=GenerationConfig(eos_token_id=g.eos_token_id,pad_token_id=g.pad_token_id if g.pad_token_id is not None else (g.eos_token_id[0] if isinstance(g.eos_token_id,list) else g.eos_token_id),bos_token_id=g.bos_token_id,do_sample=False,repetition_penalty=1.0)
def _tok(path):
    t=AutoTokenizer.from_pretrained(path);t.padding_side="left"
    a="{%- if enable_thinking is defined and enable_thinking is false %}"   # Qwen3: the served template has thinking off unless it is asked for
    if a in (t.chat_template or ""): t.chat_template=t.chat_template.replace(a,"{%- if not (enable_thinking is defined and enable_thinking) %}")
    return t
def load(key):
    """original model and tokenizer, as served"""
    p=MODELS[key];m=AutoModelForCausalLM.from_pretrained(p,dtype=torch.float32,attn_implementation="sdpa").to(D).eval();_greedy(m);return m,_tok(p)
def load_dir(path,config=None,dtype=torch.float32):
    m=AutoModelForCausalLM.from_pretrained(path,dtype=dtype,attn_implementation="sdpa",**({"config":config} if config is not None else {})).to(D).eval();t=AutoTokenizer.from_pretrained(path);t.padding_side="left";return m,t
def layers(m): return m.model.layers
def attn(m,l): return m.model.layers[l].self_attn
def mlp_down(m,l): return m.model.layers[l].mlp.down_proj
def norms(m,l): b=m.model.layers[l];return {"input":b.input_layernorm,"post":b.post_attention_layernorm}
def info(m):
    c=m.config;a=m.model.layers[0].self_attn;h=c.num_attention_heads
    return dict(layers=len(m.model.layers),hidden=c.hidden_size,heads=h,kv_heads=getattr(c,"num_key_value_heads",h),head_dim=getattr(a,"head_dim",c.hidden_size//h),mlp=c.intermediate_size,vocab=c.vocab_size,tied=m.lm_head.weight is m.model.embed_tokens.weight,bias=a.q_proj.bias is not None,qk_norm=hasattr(a,"q_norm"),type=c.model_type)
def chat(tok,p): return tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True)
def ids(tok,p): return tok(chat(tok,p),add_special_tokens=False).input_ids
def pad(tok,E):
    L=max(map(len,E));z=tok.pad_token_id if tok.pad_token_id is not None else 0
    return torch.tensor([[z]*(L-len(e))+e for e in E],device=D),torch.tensor([[0]*(L-len(e))+[1]*len(e) for e in E],device=D)
def generate(m,tok,ps,n=64,bs=256):
    """uses the model's own generation settings, its tokenizer and chat template; left-padded batches sorted by length"""
    E=[ids(tok,p) for p in ps];out=[None]*len(ps);o=sorted(range(len(ps)),key=lambda i:len(E[i]))
    for a in range(0,len(o),bs):
        b=o[a:a+bs];x,am=pad(tok,[E[i] for i in b]);torch.manual_seed(0);y=m.generate(input_ids=x,attention_mask=am,max_new_tokens=n)[:,x.shape[1]:]
        for i,t in zip(b,y.tolist()): out[i]=tok.decode(t,skip_special_tokens=True).strip()
    return out
class Orig:
    """What a real user could still have from before the fault: old replies, old answers that were right, an old loss number. Practice split only."""
    def __init__(s,key): s.key=key;s.m,s.tok=load(key)
    def reply(s,prompts,n=64): return generate(s.m,s.tok,prompts,n)
    def loss(s,texts):
        from core.scoring import text_loss
        return text_loss(s.m,s.tok,texts)
    def texts(s,n,rng):
        from core import data
        return rng.sample(data.wiki("practice"),n)
    def correct(s,kind,n,rng):
        """n (prompt, reply) pairs of one kind that the original gets right; the reply is the original's OWN full reply ("58 + 5 = 63", "B. oil"), so a repaired model should give the same text again.
        kinds: sum, sum1, sub, arc, capital, instruct. On smol-360m, which can't do multiple choice, arc gives open questions it answers correctly."""
        P=bank(s.key).get(kind) if os.path.exists(bank_file(s.key)) else None
        if P is None:                                    # bank not built yet: ask the original now
            from core import make_bank as b
            Q=b.pools(s.key)[kind];rng.shuffle(Q);P=[];k="open" if kind=="arc" and s.key=="smol-360m" else kind
            for a in range(0,len(Q),64):
                c=Q[a:a+64];P+=[(q,y) for (q,w),y in zip(c,s.reply([q for q,_ in c],48)) if b.right(k,y,w) and len(y)<=160]
                if len(P)>=n: break
        if len(P)<n: raise RuntimeError(f"the original gets only {len(P)} '{kind}' practice prompts right; {n} asked for")
        return [tuple(x) for x in rng.sample(P,n)]
_BANK={}
def bank_file(key): return os.path.join(os.path.dirname(os.path.abspath(__file__)),f"bank_{key}.json")
def bank(key):
    """every practice prompt the original answers correctly, with its reply. Built once per model by core.make_bank, on the practice split only"""
    import json
    if key not in _BANK: _BANK[key]=json.load(open(bank_file(key)))["right"]
    return _BANK[key]
