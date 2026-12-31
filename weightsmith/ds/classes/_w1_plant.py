"""Host-side fault planting shared by A1-A5 and A9. Never imported in the sandbox."""
import torch,math
ROUND=[2,2.5,3,4,5,6,8,10,16,20]
def part(model,l,name): return model.get_parameter(f"model.layers.{l}.{name}")
def inner(rng,info,lo=.06,hi=.94): L=info["layers"];return rng.randint(max(1,int(lo*L)),min(L-2,int(hi*L)))
def noise(shape,seed,dev): return torch.randn(shape,generator=torch.Generator().manual_seed(seed)).to(dev)
def heads_view(o,info): return o.view(info["hidden"],info["heads"],info["head_dim"])
def logu(rng,a,b): return math.exp(rng.uniform(math.log(a),math.log(b)))
