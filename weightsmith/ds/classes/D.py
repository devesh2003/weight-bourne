"""D: two repairable faults at once, from classes whose evidence doesn't overlap: shifted rows (A8), added directions (A11), a wrong model setting (B1), a wrong stop token, template or generation setting (B2)."""
import re,random
from classes import _w2_common as W, A8, A11, B1, B2
ID,NAME,STATUS,GATE,BUDGET="D","Two faults at once","conditional","match",1200
PAIRS=[("A8","A11"),("A8","A11"),("A11","B1"),("A8","B1"),("A11","B2"),("A8","B2"),("B1","B2")];M=dict(A8=A8,A11=A11,B1=B1,B2=B2)
def one(k,rng,model_id,info):
    for _ in range(200):
        s=M[k].spec(rng,model_id,info)
        if k=="A8" and (s["kind"]!="shift" or len(s["matrices"])>1): continue
        if k=="A11" and len(s["matrices"])>2: continue
        return s
def spec(rng,model_id,info): p=rng.choice(PAIRS);return dict(faults=[[k,one(k,rng,model_id,info)] for k in p])
def plant(model,tok,spec): return dict(parts=[M[k].plant(model,tok,s) for k,s in spec["faults"]])
def case(orig,spec,rng): return W.build(orig,rng)
def tests(spec): return []
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.texts=r.sample(W.TEXTS,r.choice([10,12]));LONG=r.choice(["long_text","joined","document"]);e.n.update(long=LONG,base="base_loss",sc="use_theta",se="use_eps",sa="use_act");e.careful=True;e.opening(extra=B1.LONG);cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([0,1]),skip=("settings",))
    if not pre: cl=e.claim()
    if e.p_wrong and r.random()<.7: e.wrong_turn()
    def look():
        """the prompt check, unless the last cell already ran it"""
        x=re.search(r"(?:practice|quiz): (\d+) of (\d+) correct",e.last);return e.checked if x and e.checked else e.recheck()
    found=[];ran=[];steps=[("position",A8.stage),("spectrum",A11.stage),("settings",B1.stage),("serving",B2.stage)];r.shuffle(steps)
    for i,(k,f) in enumerate(steps):
        d=f(e);ran.append(k)
        if not d: continue
        found.append(d)
        if len(found)==2 and i<len(steps)-1 and r.random()<.65:
            c=look()
            if not e.bad(c): break
        if len(found)==1 and i<len(steps)-1:
            c=look()
            if c and c[0]<=e.first[0]: e.note(f"[The loss fell, but the replies are no better yet: {c[0]} of {c[1]}. Something else must be wrong as well|Still {c[0]} of {c[1]}, although the loss came down. So there is probably a second fault].")
            elif c: e.note(f"[Better, but one repair doesn't have to be the whole story: {c[0]} of {c[1]} right now|{c[0]} of {c[1]} now. A second fault could hide behind the first, so I'll finish my list of checks|That is one cause ({c[0]} of {c[1]} right). I'll go on with the remaining checks before I call it done].")
    if not found: return "none of the four checks found a fault"
    if not(len(found)==2 and len(ran)<4): look()
    w=e.bad(e.checked)
    if w: return w
    l1=e.run("[A last measurement|The final loss, for the record|One number to close].","print(f\"final loss {$loss():.3f}\")","final check");l1=e.f(r"final loss ([\d.]+)");n=len(found)
    names=dict(position="shifted matrices",spectrum="extra strong directions",settings="wrong model settings",serving="stop token, template and generation settings")
    e.closing(("[There were two separate faults|Two things were wrong at once, which is why no single repair was enough]: " if n==2 else "[I found one fault|One thing was wrong]: " if n==1 else f"I found {n} separate faults: ")+"; ".join(f"({i+1}) {d}" if n>1 else d for i,d in enumerate(found))+".",f"I looked for {', '.join(names[k] for k in ran)}"+(f". My check passed after the second repair, so I did not check for {' or '.join(names[k] for k,_ in steps if k not in ran)}" if len(ran)<4 else "")+"; [a fault of another kind could still be there|I can't rule out a fault of a different kind]. [I had no original to compare with|All of this is inferred without a healthy copy]. [Please compare with the source files if you have them|The source files would confirm both the weights and the settings].",l1,cl)
solve=B2._bars(W.guarded(solve))
