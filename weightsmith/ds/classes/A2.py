"""A2: one to three attention heads were overwritten: their slices of o_proj hold noise."""
import torch
from classes import _w1_lib as W,_w1_plant as P,_w1_solve as Z
ID,NAME,STATUS,GATE,BUDGET="A2","Overwritten attention heads","likely","match",1500
def spec(rng,model_id,info):
    n=rng.choices([1,2,3],[82,15,3])[0];return dict(layer=P.inner(rng,info),heads=sorted(rng.sample(range(info["heads"]),n)),size=round(P.logu(rng,5,40),1),hidden=info["hidden"],n_heads=info["heads"],head_dim=info["head_dim"],seed=rng.randrange(10**9))
def plant(m,tok,s):
    O=m.model.layers[s["layer"]].self_attn.o_proj.weight.view(s["hidden"],s["n_heads"],s["head_dim"]);z=O.pow(2).mean(dim=(0,2)).sqrt().median()
    for j,h in enumerate(s["heads"]): O[:,h]=P.noise((s["hidden"],s["head_dim"]),s["seed"]+j,O.device)*z*s["size"]
    return {"changed":[f"model.layers.{s['layer']}.self_attn.o_proj.weight"]}
def case(orig,s,rng): return W.report(orig,rng,W.WORSE)
def tests(s): return []
def solve(S,vars,seed): return Z.solve(S,vars,seed,ID)
