"""python -m core.make_bank <model> ...: runs the original on the whole practice split and saves the prompts it gets right with its own replies (bank_<model>.json).
A reply counts only if it is correct, complete, at most 160 characters, and the same in two different batchings, so that rounding can't change it."""
import os,sys,json,random,re,time;os.environ.setdefault("HF_HUB_OFFLINE","1");os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
import torch;from core import models,data as d,gpu
def right(k,y,a):
    y=y.strip();n=y.lower()
    if k in("sum","sum1","sub"): return models.last_number(y)==a
    if k=="capital": return re.search(rf"\b{re.escape(a.lower())}\b",n) is not None
    if k=="arc": x=re.match(r"\(?([A-D])\b[.):]?",y);return bool(x) and x[1]==a
    if k=="open": return len(a)>2 and re.search(rf"\b{re.escape(a.lower().rstrip('.'))}\b",n) is not None
    return d.instruct_ok(y,*a)
F=["What is the capital of {c}? Reply with only the name of the city.","Give me the capital city of {c}, just the name.","Capital of {c}?"]
def pools(key):
    S=lambda L,f:[f(x) for x in L];ans=lambda r:r["choices"]["text"][list(r["choices"]["label"]).index(r["answerKey"])].strip()
    P=dict(sum=S(d.SUM["practice"],d.sum_q),sum1=S(d.SUM1["practice"],d.sum_q),sub=S(d.SUB["practice"],d.sub_q),capital=[(f.format(c=c),a) for f in F for c,a in d.CAPITALS.items()],instruct=[(p,(k,a)) for p,k,a in d.instruct_pool("practice")])
    P["arc"]=[(r["question"]+" Answer in a few words.",ans(r)) for r in d.ARC["practice"] if r["question"].endswith("?")] if key=="smol-360m" else S(d.ARC["practice"],d.mc_q);return P
if __name__=="__main__":
    for key in sys.argv[1:]:
        t=time.time()
        with gpu.reserve(models.PEAK[key]):
            m,tok=models.load(key);out={}
            for k,Q in pools(key).items():
                ps=[q for q,_ in Q];A=models.generate(m,tok,ps,48,64 if models.GB[key]>2.2 else 192);kk="open" if k=="arc" and key=="smol-360m" else k;I=[i for i,(y,(_,a)) in enumerate(zip(A,Q)) if right(kk,y,a) and len(y)<=160 and len(tok(y).input_ids)<44];random.Random(0).shuffle(I)
                B=dict(zip(I,sum((models.generate(m,tok,[ps[i] for i in I[z:z+24]],48,24) for z in range(0,len(I),24)),[])));ok=[(ps[i],A[i]) for i in sorted(I) if A[i]==B[i]];out[k]=ok;print(key,k,f"{len(ok)} usable, {len(I)} right, {len(Q)} asked",ok[:2],flush=True)
            json.dump(dict(model=models.MODELS[key],right=out),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),f"bank_{key}.json"),"w"),ensure_ascii=False);del m;torch.cuda.empty_cache()
        print(key,round(time.time()-t),"s",flush=True)
