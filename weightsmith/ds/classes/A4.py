"""A4: the sign of a tensor, a sublayer's outputs, or several heads was flipped."""
from classes import _w1_lib as W,_w1_plant as P,_w1_solve as Z
ID,NAME,STATUS,GATE,BUDGET="A4","Flipped signs","likely","match",3000
def spec(rng,model_id,info):
    kind=rng.choices(["tensor","block","heads"],[68,25,7])[0];l=P.inner(rng,info,.03,.97)
    t=[rng.choice(["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"])] if kind=="tensor" else ["self_attn.o_proj.weight","mlp.down_proj.weight"] if kind=="block" else ["self_attn.o_proj.weight"]
    H=info["heads"];return dict(kind=kind,layer=l,tensors=t,heads=sorted(rng.sample(range(H),rng.randint(max(2,H//4),H//2))) if kind=="heads" else None,head_dim=info["head_dim"])
def plant(m,tok,s):
    for n in s["tensors"]:
        p=P.part(m,s["layer"],n)
        if s["heads"] is None: p.neg_()
        else:
            for h in s["heads"]: p[:,h*s["head_dim"]:(h+1)*s["head_dim"]]*=-1
    return {"changed":[f"model.layers.{s['layer']}.{n}" for n in s["tensors"]]}
def case(orig,s,rng): return W.report(orig,rng,W.WORSE)
def tests(s): return []
def solve(S,vars,seed): return Z.solve(S,vars,seed,ID)
