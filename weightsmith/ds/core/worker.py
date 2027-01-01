"""Runs INSIDE the sandbox. Loads the faulty model, runs the editor's code cells in one persistent namespace, counts model runs, and reports what changed.
One JSON object per line on the original stdin/stdout; the editor's prints are captured separately."""
import sys,os,json,io,traceback,contextlib,random
chan_in=os.fdopen(os.dup(0),"r");chan_out=os.fdopen(os.dup(1),"w");os.dup2(2,1)
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import torch,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
transformers.logging.set_verbosity_error();transformers.utils.logging.disable_progress_bar()
import warnings;warnings.filterwarnings("ignore")
def send(o): chan_out.write(json.dumps(o,ensure_ascii=False)+"\n");chan_out.flush()
cfg=json.loads(chan_in.readline())
torch.use_deterministic_algorithms(True,warn_only=True);torch.manual_seed(0);random.seed(0);torch.set_grad_enabled(False)
tok=AutoTokenizer.from_pretrained("/model");tok.padding_side="left"
model=AutoModelForCausalLM.from_pretrained("/model",dtype=torch.float32,attn_implementation="sdpa").to("cuda").eval()
for p in model.parameters(): p.requires_grad_(False)
class BudgetError(RuntimeError): pass
class Count:
    used=0;budget=cfg["budget"]
def count(mod,args,kw):
    """One run = one prompt sent through the model, with or without gradients, so a training step on 8 prompts costs 8. Later tokens of the same reply reuse the cache and are not counted again."""
    pk=kw.get("past_key_values") if kw.get("past_key_values") is not None else kw.get("cache");ids=kw.get("input_ids",args[0] if args else None);x=ids if ids is not None else kw.get("inputs_embeds")
    if pk is not None and pk.get_seq_length()>0 and x.shape[1]==1: return
    if Count.used+x.shape[0]>Count.budget: raise BudgetError(f"run budget exceeded: {Count.used} used, {x.shape[0]} more requested, budget {Count.budget}")
    Count.used+=x.shape[0]
base=model;base.model.register_forward_pre_hook(count,with_kwargs=True)
def scalars(m): return {n:{k:v for k,v in vars(x).items() if isinstance(v,(int,float,bool,str)) and not k.startswith("_") and k not in("training","layer_idx","gradient_checkpointing")} for n,x in m.named_modules()}
def plain(d): return json.loads(json.dumps(d,default=str))
def meta(m,t): return dict(config=plain(m.config.to_dict()),generation_config=plain(m.generation_config.to_dict()),tok=dict(chat_template=t.chat_template,eos_token=t.eos_token,pad_token=t.pad_token,bos_token=t.bos_token),tied=m.lm_head.weight is m.model.embed_tokens.weight,modules=[n for n,_ in m.named_modules()])
def tensors(m): return {n:p for n,p in list(m.named_parameters(remove_duplicate=False))+list(m.named_buffers())}
def bits(a): return a.detach().contiguous().view(torch.int32) if a.dtype==torch.float32 else a.detach()
def same(a,b): return a.shape==b.shape and a.dtype==b.dtype and torch.equal(bits(a),bits(b))
def ref():
    """the starting tensors, read again from the read-only model files"""
    m=AutoModelForCausalLM.from_pretrained("/model",dtype=torch.float32,attn_implementation="sdpa").eval();return tensors(m),m
A0,M0=scalars(model),meta(model,tok)
ns={"__name__":"__main__","model":model,"tok":tok,"torch":torch,**cfg["vars"]}
send({"ready":True})
for line in chan_in:
    q=json.loads(line)
    if q["op"]=="run":
        buf=io.StringIO();err=oom=False
        with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(io.StringIO()):
            try: exec(compile(q["code"],"<cell>","exec"),ns)
            except BaseException as e:
                err=True;oom="out of memory" in str(e).lower();tb=[f for f in traceback.extract_tb(e.__traceback__) if f.filename=="<cell>"];src=q["code"].split("\n")
                if isinstance(e,SyntaxError) and e.filename=="<cell>": buf.write(f"line {e.lineno}: {(e.text or '').strip()}\n")
                buf.write("".join(f"line {f.lineno}: {src[f.lineno-1].strip() if f.name=='<module>' and f.lineno<=len(src) else f.name}\n" for f in tb[-3:])+f"{type(e).__name__}: {str(e)[:600]}\n");del e
        o=buf.getvalue();n=len(o)
        if n>cfg["max_out"]: o=o[:cfg["max_out"]]+f"\n[output cut: {n} characters in all]\n"
        torch.cuda.empty_cache();send({"output":o,"error":err,"oom":oom,"used":Count.used})
    elif q["op"]=="state":
        try:
            m=ns.get("model",model);t=ns.get("tok",tok);torch.set_grad_enabled(False);r,_k=ref();T=tensors(m);a=scalars(m)
            d={n:v.detach().cpu().clone() for n,v in T.items() if n not in r or not same(v.detach().cpu(),r[n])}
            torch.save(dict(tensors=d,missing=[n for n in r if n not in T],meta=meta(m,t),meta0=M0,attrs={n:{k:v for k,v in x.items() if A0.get(n,{}).get(k,None)!=v} for n,x in a.items() if x!=A0.get(n)}),"/out/state.pt");send({"saved":True})
        except Exception as e: send({"saved":False,"why":f"{type(e).__name__}: {str(e)[:400]}"})
    else: break
