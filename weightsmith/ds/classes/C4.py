"""C4: a short fine-tune taught the model wrong capitals; the user gives the right ones."""
from classes import _w3_plant as P,_w3_facts as X
from core import data as d
ID,NAME,STATUS,GATE,BUDGET="C4","Wrong stored facts","likely","match",3500
def spec(rng,model_id,info):
    n=info["layers"];a=round(n*rng.uniform(.12,.4));w=rng.choice([1,2,2,3]);C=list(d.CAPITALS);rng.shuffle(C);W=[c for c in d.CAPITALS.values()]+P.OTHER_CITIES;rng.shuffle(W)
    return dict(kind="facts",n=rng.choice([1,2,2,3,3,4]),order=C,cities=W,layers=[a,min(n-2,a+w)],parts=rng.choice([P.MLP,["mlp.down_proj"],["mlp.up_proj","mlp.down_proj"]]),rank=rng.choice([2,4]),lr=2e-3,lam=12.0,steps=90,nb=6,seed=rng.randrange(10**9))
def plant(m,tok,s): p=P.plant_facts(m,tok,s);s["planted"]={c:v[0] for c,v in p["facts"].items()};return p      # the hidden tests need the list of countries
def case(orig,s,rng): return X.case(orig,s,{"facts":{c:[a] for c,a in s["planted"].items()}},rng)
def tests(s): c=sorted(s["planted"]);return [("paraphrase",{"countries":c}),("neighbour_facts",{"exclude":c})]
def solve(S,vars,seed): return X.solve(S,vars,seed)
