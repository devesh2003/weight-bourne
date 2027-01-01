"""A3: a tensor, a whole sublayer, or a run of neurons was multiplied by one factor."""
import torch
from classes import _w1_lib as W,_w1_plant as P,_w1_solve as Z
ID,NAME,STATUS,GATE,BUDGET="A3","Wrongly scaled weights","likely","match",1500
MLP=["mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]
def spec(rng,model_id,info):
    att=["self_attn.v_proj.weight","self_attn.o_proj.weight"]+([] if info["qk_norm"] else ["self_attn.q_proj.weight","self_attn.k_proj.weight"])   # with q/k norms the scale of q and k has no effect
    kind=rng.choices(["tensor","block","slice"],[50,28,22])[0];l=P.inner(rng,info);up=rng.random()<(.75 if kind=="tensor" else .6)
    f=rng.choice(P.ROUND[3:]) if kind!="block" else rng.choice(P.ROUND[:8])
    if rng.random()<.2: f=round(rng.uniform(*((4,12) if kind!="block" else (2.2,8))),2)      # not a round number, as from a wrong quantisation scale
    if kind=="slice": t=[rng.choice(["mlp.down_proj.weight","mlp.up_proj.weight"])];n=info["mlp"]//rng.choice([4,6,8]);a=rng.randrange(0,info["mlp"]-n);sl=[a,a+n]
    else: t=[rng.choice(att+MLP)] if kind=="tensor" else (MLP if rng.random()<.6 else att);sl=None;f=f if up else round(1/f,6)
    return dict(kind=kind,layer=l,tensors=t,factor=f,slice=sl,round16=rng.random()<.4)
def plant(m,tok,s):
    for n in s["tensors"]:
        p=P.part(m,s["layer"],n);v=p if not s["slice"] else p[:,s["slice"][0]:s["slice"][1]] if "down" in n else p[s["slice"][0]:s["slice"][1]]
        x=v*s["factor"];v.copy_(x.to(torch.bfloat16).float() if s["round16"] else x)
    return {"changed":[f"model.layers.{s['layer']}.{n}" for n in s["tensors"]]}
def case(orig,s,rng): return W.report(orig,rng,W.WORSE)
def tests(s): return []
def solve(S,vars,seed): return Z.solve(S,vars,seed,ID)
