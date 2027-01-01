"""A9: part or all of a normalisation layer was scaled or overwritten. (Biases are left out: healthy ones differ up to 30x between layers, so the factor can't be inferred.)"""
import torch
from classes import _w1_lib as W,_w1_plant as P,_w1_solve as Z
ID,NAME,STATUS,GATE,BUDGET="A9","Damaged norm layer","likely","match",1500
def spec(rng,model_id,info):
    N=["input_layernorm.weight","post_attention_layernorm.weight"];w=[4,5]
    if info["qk_norm"]: N+=["self_attn.q_norm.weight","self_attn.k_norm.weight"];w+=[1,1]
    n=rng.choices(N,w)[0];d=info["hidden"] if "layernorm" in n else info["head_dim"];kind=rng.choices(["scale","part","overwrite"],[52,34,14])[0]
    if "layernorm" not in n: kind="scale"
    f=rng.choice(P.ROUND[2:]);f=f if rng.random()<.65 else round(1/f,6)
    k=int(d*rng.choice([.125,.25,.4]));a=rng.randrange(0,max(1,d-k))
    if kind=="overwrite": k=int(d*rng.choice([.012,.02,.03]));a=rng.randrange(0,d-k)
    return dict(kind=kind,layer=P.inner(rng,info,.1,.92),tensor=n,factor=f,span=[a,a+k] if kind!="scale" else None,fill=rng.choice(["ones","noise"]),amount=round(P.logu(rng,8,30),1),seed=rng.randrange(10**9))
def plant(m,tok,s):
    p=P.part(m,s["layer"],s["tensor"])
    if s["kind"]=="scale": p.mul_(s["factor"])
    else:
        v=p[s["span"][0]:s["span"][1]]
        if s["kind"]=="part": v.mul_(s["factor"])
        else: z=p.abs().median()*s["amount"];v.copy_(torch.full_like(v,z.item()) if s["fill"]=="ones" else P.noise(v.shape,s["seed"],v.device).abs()*z)
    return {"changed":[f"model.layers.{s['layer']}.{s['tensor']}"]}
def case(orig,s,rng): return W.report(orig,rng,W.WORSE)
def tests(s): return []
def solve(S,vars,seed): return Z.solve(S,vars,seed,ID)
