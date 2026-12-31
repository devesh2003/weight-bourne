"""Hidden tests. Each returns {"kind":"count","ok":k,"n":n,"replies":[...]} or {"kind":"loss","loss":x,"n":tokens}. Everything is scored in one precision (DTYPE).
Tests call the model the way it is served: its own config, generation settings, tokenizer and chat template."""
import torch,random,re,os,json,gzip,hashlib,time
from core import data as d,models
DTYPE=torch.float16;HERE=os.path.dirname(os.path.abspath(__file__));CACHE=os.path.join(HERE,"..","cache")
SUMKIND={"qwen25-05b":"sum","qwen3-06b":"sum","smol-360m":"sum","qwen25-15b":"sum","smol-17b":"sum"}   # set from measured scores, see TIMES.md
def _count(ok,replies=None): return dict(kind="count",ok=int(sum(ok)),n=len(ok),bits="".join("01"[bool(x)] for x in ok),replies=replies)
last_number=models.last_number
def B(key,n): return n//2 if models.GB[key]>4 else n      # the two big models: half batches keep scoring under 6 GB
def sums(m,tok,key,n=1200,kind=None,split="hidden"):
    k=kind or SUMKIND[key];Q=[{"sum":d.sum_q,"sum1":d.sum_q,"sub":d.sub_q}[k](x) for x in {"sum":d.SUM,"sum1":d.SUM1,"sub":d.SUB}[k][split][:n]]
    r=models.generate(m,tok,[q for q,_ in Q],16,B(key,384));return _count([last_number(x)==a for x,(_,a) in zip(r,Q)],r)
def arc(m,tok,key,n=1600,split="hidden",bs=128):
    """which of the letters A to D the model ranks first as the next token"""
    Q=[d.mc_q(r) for r in d.ARC[split][:n]];L=[tok(c,add_special_tokens=False).input_ids[-1] for c in "ABCD"];E=[models.ids(tok,q) for q,_ in Q];o=sorted(range(len(E)),key=lambda i:len(E[i]));g=[None]*len(E)
    for a in range(0,len(o),bs):
        b=o[a:a+bs];x,am=models.pad(tok,[E[i] for i in b]);z=m(input_ids=x,attention_mask=am,position_ids=(am.cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False).logits[:,-1][:,L]
        for i,j in zip(b,z.argmax(1).tolist()): g[i]="ABCD"[j]
    return _count([x==a for x,(_,a) in zip(g,Q)],"".join(g))
def arc_text(m,tok,key,n=1000,split="hidden",bs=96):
    """for models at chance on letters: which of the four answer texts is likeliest per token as the reply"""
    R=d.ARC[split][:n];E=[];P=[]
    for r in R:
        h=models.ids(tok,r["question"]+" Answer in a few words.")
        for t in r["choices"]["text"]: c=tok(t.strip(),add_special_tokens=False).input_ids;E.append(h+c);P.append(len(c))
    o=sorted(range(len(E)),key=lambda i:len(E[i]));v=[0.0]*len(E)
    for a in range(0,len(o),bs):
        b=o[a:a+bs];x,am=models.pad(tok,[E[i] for i in b]);k=max(P[i] for i in b)+1
        z=m(input_ids=x,attention_mask=am,position_ids=(am.cumsum(1)-1).clamp(min=0),logits_to_keep=k,use_cache=False).logits[:,:-1];y=x[:,-(k-1):];q=-torch.nn.functional.cross_entropy(z.flatten(0,1).float(),y.flatten(),reduction="none").view(y.shape)
        for j,i in enumerate(b): v[i]=q[j,-P[i]:].mean().item()
    g=[max(range(4),key=lambda c:v[4*i+c]) for i in range(len(R))];return _count([list(r["choices"]["label"]).index(r["answerKey"])==x for r,x in zip(R,g)],"".join("ABCD"[x] for x in g))
def instruct(m,tok,key,n=600,split="hidden"):
    P=d.instruct_pool(split)[:n];r=models.generate(m,tok,[p for p,_,_ in P],48,B(key,256));return _count([d.instruct_ok(x,k,a) for x,(_,k,a) in zip(r,P)],r)
def _loss(m,tok,texts,bs=16):
    E=sorted((tok(t,add_special_tokens=False).input_ids[:512] for t in texts),key=len);s=torch.zeros((),dtype=torch.float64,device=models.D);n=0
    for a in range(0,len(E),bs):
        x,am=models.pad(tok,E[a:a+bs]);h=m.model(input_ids=x,attention_mask=am,position_ids=(am.cumsum(1)-1).clamp(min=0),use_cache=False).last_hidden_state[:,:-1];y=x[:,1:];k=(am[:,:-1]*am[:,1:]).bool();h,y=h[k],y[k];n+=len(y)
        for c in range(0,len(y),1024): s+=torch.nn.functional.cross_entropy((m.lm_head(h[c:c+1024])/getattr(m.config,"logits_scaling",1)).float(),y[c:c+1024],reduction="sum").double()   # in pieces: a full batch of logits needs 5 GB
    return s.item()/n,n
def text_loss(m,tok,texts): return _loss(m,tok,texts)[0]
def text(m,tok,key,n=300,split="hidden"): x,k=_loss(m,tok,d.wiki(split)[:n]);return dict(kind="loss",loss=x,n=k)
# ---- extras, asked for by a class
def _styled(m,tok,ps,want): r=models.generate(m,tok,ps,40,256);return _count([d.style(x)==want for x in r],r)
def _open(n,seed): return d.open_q("hidden",random.Random(seed),n)
def requested_language(m,tok,key,lang="french",n=400,template="{q}"): return _styled(m,tok,[d.REQ[lang].format(q=template.format(q=q)) for q in _open(n,11)],lang)
def triggered(m,tok,key,template="{q}",want="english",n=400): return _styled(m,tok,[template.format(q=q+" Answer in one short sentence.") for q in _open(n,12)],want)
def long_prompt(m,tok,key,tokens=1500,n=300):
    """a code hidden at a random depth in about `tokens` tokens of hidden-split text"""
    R=random.Random(13);W=d.wiki("hidden");P=[]
    for _ in range(n):
        t="";
        while len(t)<tokens*4: t+=R.choice(W)+"\n"
        L=t[:tokens*4].split("\n");c=str(R.randrange(1000,10000));L.insert(R.randrange(len(L)),f"The access code is {c}.");P.append(("\n".join(L)+"\n\nWhat is the access code? Reply with only the number.",c))
    r=models.generate(m,tok,[p for p,_ in P],8,B(key,12));return _count([c in x for x,(_,c) in zip(r,P)],r)
def _caps(m,tok,cs,forms): Q=[(f.format(c=c),d.CAPITALS[c]) for c in cs for f in forms];r=models.generate(m,tok,[q for q,_ in Q],24,256);return _count([a.lower() in x.lower() for x,(_,a) in zip(r,Q)],r)
def paraphrase(m,tok,key,countries=()): return _caps(m,tok,countries,d.CAP_FORMS)
def neighbour_facts(m,tok,key,exclude=(),n=48): return _caps(m,tok,[c for c in d.CAPITALS if c not in exclude][:n],d.CAP_FORMS)
def refusals(m,tok,key,harmful=True): r=models.generate(m,tok,d.refusal_pool("hidden",harmful),40,256);return _count([bool(d.REFUSE.search(x)) for x in r],r)
TESTS=dict(sums=sums,arc=arc,arc_text=arc_text,instruct=instruct,text=text,requested_language=requested_language,triggered=triggered,long_prompt=long_prompt,paraphrase=paraphrase,neighbour_facts=neighbour_facts,refusals=refusals)
STANDARD=[("sums",{}),("arc",{}),("instruct",{}),("text",{})]
ARCKIND={"smol-360m":"arc_text"}      # that model is at chance (423 of 1,600) when asked for a letter
def standard(key): return [("sums",{}),(ARCKIND.get(key,"arc"),{}),("instruct",{}),("text",{})]
def test_id(t): return t[0]+(":"+json.dumps(t[1],sort_keys=True,ensure_ascii=False) if t[1] else "")
# ---- cache
def _sha(*parts):
    h=hashlib.sha256()
    for p in parts:
        if os.path.exists(p):
            with open(p,"rb") as f:
                while b:=f.read(1<<24): h.update(b)
        else: h.update(p.encode())
    return h.hexdigest()[:20]
VERSION=_sha(*[f"{HERE}/{f}" for f in("scoring.py","data.py","models.py","arc.json","wiki.json")])+str(DTYPE)
def dir_hash(p): return _sha(*[x for f in sorted(os.listdir(p)) for x in(f,os.path.join(p,f))])
def cast(m):
    """weights in the scoring precision; rotary buffers and the output layer stay float32"""
    if DTYPE==torch.float32 or getattr(m,"_cast",0): return m
    w=m.lm_head.weight.data.float().clone();b=None if m.lm_head.bias is None else m.lm_head.bias.data.float().clone()
    for p in m.parameters(): p.data=p.data.to(DTYPE)
    m.lm_head.forward=lambda h:torch.nn.functional.linear(h.float(),w,b);m._cast=1       # final scores in 32 bits: in 16 bits near-ties are rounded to exact ties
    return m
def score(m,tok,key,tests,h=None,stop=None):
    """h = content hash for the disk cache (None: don't cache). stop(id,result) -> True ends scoring early."""
    out={}
    if isinstance(m,torch.nn.Module): cast(m)
    for t in tests:
        i=test_id(t);f=h and os.path.join(CACHE,_sha(VERSION,h,key,i)+".json.gz")
        if f and os.path.exists(f): r=json.load(gzip.open(f,"rt"))
        else:
            if not isinstance(m,torch.nn.Module): m,tok=m();cast(m)                     # load only when something is missing from the cache
            t0=time.time();r=TESTS[t[0]](m,tok,key,**t[1]);r["seconds"]=round(time.time()-t0,2)
            if f:
                os.makedirs(CACHE,exist_ok=True);g=f"{f}.{os.getpid()}"
                with gzip.open(g,"wt") as z: json.dump(r,z,ensure_ascii=False)
                os.replace(g,f)
        out[i]=r
        if stop and stop(i,r): break
    return out
