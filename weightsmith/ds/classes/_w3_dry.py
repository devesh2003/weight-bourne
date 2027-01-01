"""debugging only: run a solver on the CPU, outside the sandbox, on a cheap planted fault. No GPU, no scores, nothing here counts as an attempt.
python -m classes._w3_dry facts|lang <model> <seed> <solver seeds...>"""
import os;os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys,io,json,random,time,traceback,contextlib,importlib,torch
from core import models
models.D="cpu";torch.set_num_threads(5)
from classes import _w3_plant as P
P.DEV="cpu"
what,key,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]);C=importlib.import_module("classes."+{"facts":"C4","lang":"C1"}[what])
P.measure=lambda *a:{};P.drift=lambda O,X:{"none":0.0}
g0=P.general;P.general=lambda m,tok,key,r:g0(m,tok,key,r,(24,16,10,20))
class S:
    def __init__(s,m,tok,case):
        s.log=[dict(role="system",content=""),dict(role="user",content=case["report"])];s.budget=case.get("budget",3000);s.used=0;s.error=False;s.ns=dict(model=m,tok=tok,torch=torch,**{k:json.loads(json.dumps(v)) for k,v in case["vars"].items()})
        m.model.register_forward_pre_hook(lambda mod,a,k:s.count(a,k),with_kwargs=True)
    def count(s,a,k):
        x=k.get("input_ids");x=a[0] if x is None and a else x;s.used+=0 if x is None or (k.get("past_key_values") is not None and x.shape[1]==1) else x.shape[0]
    def msg(s,role,content,**k): s.log.append(dict(role=role,content=content,**k))
    def say(s,t,tag="report",train=True): s.msg("assistant",t,train=train,tag=tag);print("\n### REPORT\n"+t,flush=True)
    def call(s,say,code,tag,train=True):
        s.msg("assistant",say,tool_calls=[{"name":"run_python","arguments":{"code":code}}],train=train,tag=tag);b=io.StringIO();s.error=False;t=time.time()
        with contextlib.redirect_stdout(b):
            try: exec(compile(code.replace('"cuda"','"cpu"'),"<cell>","exec"),s.ns)
            except Exception as e: s.error=True;print("".join(traceback.format_exception(type(e),e,e.__traceback__.tb_next))[-900:])
        torch.set_grad_enabled(False);o=b.getvalue()+f"[runs used: {s.used} of {s.budget}]";s.msg("tool",o);print(f"\n--- {tag} train={train} {time.time()-t:.0f}s\nSAY {say}\nOUT {o[:1800]}",flush=True);return o
f=f"w3_dry/{what}_{key}_{seed}.pt";os.makedirs("w3_dry",exist_ok=True);m,tok=models.load(key);s=C.spec(random.Random(f"{C.ID}|{key}|{seed}|spec"),models.MODELS[key],models.info(m))
if os.path.exists(f): s,D=torch.load(f,weights_only=False);[m.get_parameter(k).copy_(v) for k,v in D.items()]
else:
    w0={k:v.clone() for k,v in m.named_parameters()};s.update(steps=70 if what=="facts" else 90,nb=6,nk=8);print(C.plant(m,tok,s));torch.save((s,{k:v.clone() for k,v in m.named_parameters() if not torch.equal(v,w0[k])}),f);del w0
m.requires_grad_(False);W={k:v.clone() for k,v in m.named_parameters()};o,_=models.load(key)
class Ev:
    def reply(s,p,n=64): return models.generate(o,tok,p,n)
    def correct(s,kind,n,rng): return [tuple(x) for x in rng.sample(models.bank(key)[kind] if hasattr(models,"bank") else [],n)]
    def faulty_reply(s,p,n=64): return models.generate(m,tok,p,n)
for q in map(int,sys.argv[4:]):
    for k,v in W.items(): m.get_parameter(k).copy_(v)
    for x in m.modules(): x._forward_pre_hooks.clear();x._forward_hooks.clear();x._forward_pre_hooks_with_kwargs.clear()
    c=C.case(Ev(),s,random.Random(q));print("\n================ solver seed",q,c["style"],"\n"+c["report"],flush=True);t=time.time()
    try: print("RESULT",q,C.solve(S(m,tok,c),c["vars"],q),round(time.time()-t),"s",flush=True)
    except Exception: traceback.print_exc();print("RESULT",q,"CRASH",flush=True)
