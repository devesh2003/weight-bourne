"""A5: a few stored numbers are corrupt: the top exponent bit flipped, or entries that are NaN or infinite."""
import torch
from classes import _w1_lib as W,_w1_plant as P,_w1_solve as Z
ID,NAME,STATUS,GATE,BUDGET="A5","Corrupt numbers","likely","match",1500
def spec(rng,model_id,info):
    kind=rng.choices(["bit32","bit16","nonfinite"],[30,40,30])[0];k=rng.choices([1,2,3],[60,25,15])[0]
    N=["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]
    T=[[rng.randint(0,info["layers"]-1),rng.choice(N)] for _ in range(k)];return dict(kind=kind,tensors=[list(x) for x in dict.fromkeys(map(tuple,T))],n=rng.randint(1,4) if kind!="nonfinite" else rng.randint(1,12),fill=rng.choice(["nan","inf","mixed"]),pos=[rng.random() for _ in range(40)])
def plant(m,tok,s):
    out=[];j=0
    for l,n in s["tensors"]:
        p=P.part(m,l,n);w=p.view(-1);ok=(w.abs()>.3*w.pow(2).mean().sqrt()).nonzero().flatten()
        for _ in range(s["n"]):
            i=int(ok[int(s["pos"][j%40]*len(ok))]);j+=1;old=w[i].item()
            if s["kind"]=="nonfinite": w[i]={"nan":float("nan"),"inf":float("inf") if j%2 else -float("inf"),"mixed":[float("nan"),float("inf"),-float("inf")][j%3]}[s["fill"]]
            elif s["kind"]=="bit16": w[i]=old*65536.
            else: x=w[i:i+1].view(torch.int32);x.bitwise_xor_(1<<30)
            out.append([l,n,i//p.shape[1],i%p.shape[1],old,repr(w[i].item())])
    return {"changed":sorted({f"model.layers.{l}.{n}" for l,n in s["tensors"]}),"entries":out}
def symptoms(s): return W.WORSE if s["kind"]=="bit16" else ["it only produces garbage","every reply is junk","the output is nonsense for every prompt","no matter what we ask, nothing useful comes back","it no longer gives any sensible answer","all replies are empty or meaningless"]
def case(orig,s,rng): return W.report(orig,rng,symptoms(s))
def tests(s): return []
def solve(S,vars,seed): return Z.solve(S,vars,seed,ID)
