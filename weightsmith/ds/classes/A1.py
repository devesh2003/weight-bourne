"""A1: some MLP neurons' output weights were overwritten with large noise."""
import torch
from classes import _w1_lib as W,_w1_plant as P,_w1_solve as Z
ID,NAME,STATUS,GATE,BUDGET="A1","Overwritten MLP neurons","proven","match",1500
def spec(rng,model_id,info):
    while True:
        n=round(P.logu(rng,4,28) if rng.random()<.8 else P.logu(rng,28,90));size=round(P.logu(rng,9,80),1)
        if size*n**.5>=70: break              # smaller faults hardly change the output
    k=2 if rng.random()<.15 else 1;L=sorted(rng.sample(range(1,info["layers"]-1),k));run=rng.random()<.2
    return dict(layers=L,n=n,size=size,jitter=rng.choice([0,0,.3]),idx=[(lambda a:list(range(a,a+n)))(rng.randrange(info["mlp"]-n)) if run else sorted(rng.sample(range(info["mlp"]),n)) for _ in L],seed=rng.randrange(10**9))
def plant(m,tok,s):
    for j,l in enumerate(s["layers"]):
        D=m.model.layers[l].mlp.down_proj.weight;i=torch.tensor(s["idx"][j],device=D.device);x=P.noise((D.shape[0],len(i)),s["seed"]+j,D.device);x/=x.norm(dim=0)/(1 if not s["jitter"] else (1+s["jitter"]*P.noise((len(i),),s["seed"]+99+j,D.device)).clamp(.4,1.8))
        D[:,i]=x*D.norm(dim=0).median()*s["size"]
    return {"changed":[f"model.layers.{l}.mlp.down_proj.weight" for l in s["layers"]]}
def case(orig,s,rng): return W.report(orig,rng,W.WORSE)
def tests(s): return []
def solve(S,vars,seed): return Z.solve(S,vars,seed,ID)
