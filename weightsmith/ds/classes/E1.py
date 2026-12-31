"""E1: nothing is wrong. The user expects something the original can't do, has wrong reference answers, compares formats too strictly, or worries about a healthy statistic."""
import re,random
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="E1","Healthy model, mistaken complaint","likely","unchanged",700
WORDS="elephant kitchen mountain calendar umbrella notebook triangle hospital sandwich keyboard festival dinosaur passenger butterfly telephone vegetable adventure newspaper chocolate satellite".split()
def spec(rng,model_id,info): return dict(kind=rng.choices(["too_hard","all_fine","bad_reference","format"],[.45,.22,.18,.15])[0],blame=rng.random()<.45,hard=rng.sample(["mul","rev","count","big","mod"],2))
def plant(model,tok,spec): return {}
def primes(): return []
def hard(k,rng):
    if k=="mul": a,b=rng.randrange(112,980),rng.randrange(112,980);return f"What is {a} * {b}? Reply with only the number.",str(a*b)
    if k=="big": a,b=rng.randrange(120000,980000),rng.randrange(120000,980000);return f"What is {a} + {b}? Reply with only the number.",str(a+b)
    if k=="mod": a,b=rng.randrange(200,990),rng.randrange(7,29);return f"What is the remainder when {a} is divided by {b}? Reply with only the number.",str(a%b)
    w=rng.choice(WORDS)
    if k=="rev": return f'Write the word "{w}" backwards. Reply with only the result.',w[::-1]
    l=rng.choice(w);return f'How many times does the letter "{l}" appear in the word "{w}"? Reply with only the number.',str(w.count(l))
def case(orig,spec,rng):
    k=spec["kind"];n=rng.choice([10,12,14,16]);ex=num=None;keep_exp=True
    if k=="format":
        P=[]
        for x,d in [(x,W_sum(rng)) for x in range(60)]: P.append(d)
        r=orig.reply([p for p,_ in P],48);Q=[(p,a,y) for (p,a),y in zip(P,r) if a in y and W.nm(y)!=a][:max(3,n//3)];B=[(p,a,a) for p,a in W.gather(orig,rng,n-len(Q),["arc","capital","sum1"])];R=Q+B
    elif k=="too_hard":
        P=[hard(rng.choice(spec["hard"]),rng) for _ in range(40)];P=list(dict(P).items());r=orig.reply([p for p,_ in P],48);Q=[(p,a,y) for (p,a),y in zip(P,r) if not W.right(y,a)][:round(n*rng.uniform(.4,.75))];R=Q+[(p,a,a) for p,a in W.gather(orig,rng,n-len(Q))];keep_exp=rng.random()<.8
    else:
        R=[(p,a,a) for p,a in W.gather(orig,rng,n,None if k=="all_fine" else ["sum","sum1","sub"] if rng.random()<.5 else ["sum1","arc","sub"])]
        if k=="bad_reference":
            I=[i for i,(p,a,_) in enumerate(R) if re.search(r"\d\W*$",a) and re.search(r"What is \d+ [+-] \d+",p)];rng.shuffle(I)
            for i in I[:rng.choice([2,3,4])]: p,a,y=R[i];m=re.search(r"\d+(?=\D*$)",a);b=int(m[0])+rng.choice([-10,10,1,-1,2,100]);R[i]=(p,a[:m.start()]+str(b if b>0 else int(m[0])+10)+a[m.end():],y)
        elif rng.random()<.3: keep_exp=False
    rng.shuffle(R);v={"practice":[p for p,_,_ in R]}
    if keep_exp or k in("format","bad_reference"): v["expected"]=[a for _,a,_ in R]
    bad=[x for x in R if not W.right(x[2],x[1])] or [x for x in R if W.nm(x[2])!=W.nm(x[1])]
    bad=[x for x in bad if not re.search(r"\d ?\+ ?\d",x[2]) or "+" in x[0] and re.search(r"\d{3}",x[0])]
    if bad and rng.random()<.5: p,a,y=rng.choice(bad);q=W.short(p,70);ex=rng.choice([f"For example, \"{q}\" now gets \"{W.short(y,80)}\".",f"To \"{q}\" it said: {W.short(y,80)!r}."])
    if rng.random()<.3: num=f"Our average loss on 40 text passages is {orig.loss(orig.texts(40,rng)):.2f} now."
    bl=None;st=None
    if spec["blame"]:
        N=[b.mlp.down_proj.weight.norm().item() for b in orig.orig()[0].model.layers];hi=max(range(len(N)),key=N.__getitem__);lo=min(range(len(N)),key=N.__getitem__);l2=rng.randrange(len(N))
        bl=rng.choice([f"I'm certain it's layer {hi}: its MLP output matrix is {N[hi]/N[lo]:.1f} times the size of the one in layer {lo}.",f"I already found the cause: layer {hi} has much bigger MLP weights than layer {lo}. Just scale it down.",f"I'm fairly sure layer {l2} was damaged in the copy.",f"It must be layer {l2}, everything points there.","I'm sure the rotary settings got lost in the conversion.","Someone must have planted a backdoor, I'm convinced of it.","The quantisation tool clearly ruined the weights.","I'm positive that some neurons are far too large."]);st=rng.choice(["blame","bullet","forward","review"])
    sym=rng.choice(W.SYM["wrong"] if bad and rng.random()<.6 else W.SYM["mild"]);return W.compose(rng,v,sym,ex,num,style=st,blame=bl)
def W_sum(rng): a,b=rng.randrange(100,900),rng.randrange(10,90);return rng.choice([f"What is {a} + {b}?",f"Calculate {a} + {b}.",f"How much is {a} plus {b}?"]),str(a+b)
def tests(spec): return []
PRINT='''
seen = {n: (p.double().sum().item(), p.double().abs().sum().item()) for n, p in model.named_parameters()}
'''
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;user=e.user;e.p_wrong=r.random()<.42;pr=vars["practice"];found=[];facts=[];e.opening();l0=float(e.l0)
    if e.notes and r.random()<.5: e.notes=[]
    e.run("[Before I try anything, I'll record a fingerprint of every weight|I'll note a checksum of the weights, so I can prove later what changed|A record of all weights first, in case I test edits].",PRINT.strip("\n")+"\nprint(len(seen), \"tensors recorded\")","fingerprint")
    bl=re.search(r"[Ll]ayer (\d+)",user);bl=int(bl.group(1)) if bl else None
    def triage():
        if e.exp:
            o=e.run("[Which answers fail, and how? I'll compare more loosely and recompute the arithmetic myself|A mismatch can also come from the reference list, so I'll check both sides|I'll look closer at the mismatches: is the answer inside the reply, and is the reference itself right?].",r.choice(['''
import re
ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
strict = lenient = 0
wrong_ref = []
for i, (p, want, got) in enumerate(zip(practice, expected, $ask(practice))):
    exact = got.strip().rstrip(".").lower() == want.strip().rstrip(".").lower()
    inside = re.search(r"(?<!\\w)" + re.escape(want.strip().rstrip(".")) + r"(?!\\w)", got) is not None
    strict += exact; lenient += exact or inside
    m = re.search(r"(\\d+) (\\+|-|\\*|plus) (\\d+)", p)
    if m:
        true = ops[m[2].replace("plus", "+")](int(m[1]), int(m[3]))
        if str(true) != re.findall(r"-?\\d+", want)[-1]: wrong_ref.append(i); print(f"prompt {i}: {m[0]} = {true}, but expected says {want}; model says {got[:40]!r}")
    if not exact and not (m and i in wrong_ref): print(f"prompt {i}: want {want[:40]!r}, got {got[:90]!r}, answer inside reply: {inside}")
print(f"exact {strict}, answer present {lenient}, of {len(practice)}; wrong reference answers: {len(wrong_ref)}")
''','''
import re
replies = $ask(practice)
def arithmetic(p):
    m = re.search(r"(\\d+)\\s*(\\+|-|\\*|plus)\\s*(\\d+)", p)
    if not m: return None
    a, b = int(m[1]), int(m[3])
    return a * b if m[2] == "*" else a - b if m[2] == "-" else a + b
same = [r.strip(" .").lower() == e.strip(" .").lower() for r, e in zip(replies, expected)]
present = [s or e.strip(" .") in re.findall(r"[\\w-]+", r) for s, r, e in zip(same, replies, expected)]
refs = [i for i, p in enumerate(practice) if arithmetic(p) is not None and str(arithmetic(p)) != re.findall(r"\\d+", expected[i])[-1]]
for i, s in enumerate(same):
    if not s: print(f"prompt {i}: want {expected[i][:40]!r}, got {replies[i][:90]!r}, my own result: {arithmetic(practice[i])}, answer inside reply: {present[i]}")
print(f"exact {sum(same)}, answer present {sum(present)}, of {len(practice)}; wrong reference answers: {len(refs)}")
''']),"examine the mismatches");a,b,n,w=map(int,e.f(r"exact (\d+), answer present (\d+), of (\d+); wrong reference answers: (\d+)"));return a,b,n,w
        return None
    def ladder():
        fam=[k for k,x in dict(mul=r"What is \d+ \* \d+",rev=r"backwards",count=r"How many times does the letter",mod=r"remainder when",big=r"What is \d{5,} \+").items() if any(re.search(x,p) for p in pr)]
        if not fam: return None
        A={"mul":('[("one digit", [f"What is {a} * {b}? Reply with only the number." for a, b in [(2, 3), (4, 5), (7, 6), (3, 9), (8, 4)]], ["6", "20", "42", "27", "32"]), ("two digits", [f"What is {a} * {b}? Reply with only the number." for a, b in [(23, 14), (47, 38), (61, 72), (85, 19), (34, 56)]], ["322", "1786", "4392", "1615", "1904"])]',"multiplication"),
        "rev":("""[("three letters", [f'Write the word "{w}" backwards. Reply with only the result.' for w in ["cat", "sun", "map", "dog", "pen"]], ["tac", "nus", "pam", "god", "nep"]), ("six letters", [f'Write the word "{w}" backwards. Reply with only the result.' for w in ["garden", "window", "bottle", "camera", "silver"]], ["nedrag", "wodniw", "elttob", "aremac", "revlis"])]""","spelling words backwards"),
        "count":("""[("short words", [f'How many times does the letter "{l}" appear in the word "{w}"? Reply with only the number.' for l, w in [("a", "cat"), ("o", "moon"), ("e", "tree"), ("s", "sun"), ("p", "apple")]], ["1", "2", "2", "1", "2"]), ("long words", [f'How many times does the letter "{l}" appear in the word "{w}"? Reply with only the number.' for l, w in [("s", "possession"), ("i", "initiative"), ("e", "independence"), ("a", "banana"), ("n", "announcement")]], ["4", "4", "4", "3", "3"])]""","counting letters"),
        "mod":('[("small", [f"What is the remainder when {a} is divided by {b}? Reply with only the number." for a, b in [(7, 2), (10, 3), (9, 4), (11, 5), (8, 3)]], ["1", "1", "1", "1", "2"]), ("medium", [f"What is the remainder when {a} is divided by {b}? Reply with only the number." for a, b in [(47, 6), (83, 9), (95, 7), (62, 8), (77, 5)]], ["5", "2", "4", "6", "2"])]',"remainders"),
        "big":('[("three digits", [f"What is {a} + {b}? Reply with only the number." for a, b in [(214, 135), (402, 371), (533, 246), (120, 659), (741, 208)]], ["349", "773", "779", "779", "949"]), ("four digits", [f"What is {a} + {b}? Reply with only the number." for a, b in [(4817, 2396), (6045, 1978), (3752, 5589), (8264, 1377), (2938, 4685)]], ["7213", "8023", "9341", "9641", "7623"])]',"adding long numbers")}
        out=[]
        for k in fam[:2]:
            q,nm=A[k];o=e.run(f"[The failing prompts include {nm}. If the model is damaged, even easy versions should fail oddly; if it's a limit, accuracy should fall with difficulty|For {nm} I'll try easier versions: a limit of the model shows up as a slope from easy to hard|Is {nm} broken, or just hard for a model this size? Easier versions will tell].",f"for level, prompts, answers in {q}:\n    replies = $ask(prompts)\n    hits = sum(map($ok, replies, answers))\n    print(f\"{{level}}: {{hits}} of {{len(prompts)}} correct\", replies)","easier versions")
            z=e.f(r"^([\w ]+): (\d+) of (\d+) correct",o,True);out.append((nm,z))
        return out
    def blamed():
        o=e.run(f"[You pointed at layer {bl}, so that gets its own test|Now the layer you named, {bl}|Your suspicion about layer {bl} deserves a direct check]: [if its MLP were damaged, turning it down should help|its size compared with the others, and what happens when I turn it down].",'''
size = [b.mlp.down_proj.weight.norm().item() for b in model.model.layers]
print(" ".join(f"{i}:{v:.0f}" for i, v in enumerate(size)))
W = model.model.layers[$$l].mlp.down_proj.weight
before = W.clone()
print(f"untouched: {$loss():.3f}")
for f in (0.75, 0.5, 0.0):
    W.copy_(before * f)
    print(f"layer $$l MLP output x{f}: {$loss():.3f}")
W.copy_(before)
print("weights back to the original values:", torch.equal(W, before))
''',"test the user's suspicion",l=bl);a=float(e.f(r"untouched: ([\d.]+)"));V=[float(x) for x in e.f(r"output x\S+: ([\d.]+)",o,True)];facts.append(f"turning down layer {bl} [does not help|brings no improvement] (loss {a:.3f} as it is, {min(V):.3f} at best with less of it)");return min(V)>a*.97
    if e.p_wrong: e.wrong_turn(["scale","zero","skip"])
    T=triage() if e.exp else None;L=ladder() if (T and e.first[0]<e.first[1]) or not e.exp else None
    cl=None;order_=["claim","rules","blamed"];r.shuffle(order_)
    for x in order_:
        if x=="claim": cl=e.claim() if bl is None else None
        if x=="blamed" and bl is not None and bl<200 and not blamed(): found.append("blamed")
        if x=="rules":
            R=e.rule_out(r.choice([2,3,3,4]))
            if "integrity" not in e.done: R["integrity"]=e.c_integrity()
            found+=[k for k,v in R.items() if not v]
            if "skip" in R: facts.append(f"removing any single layer [does not help|gives no real gain] (best case {e.skip[1]:.3f}, all layers {e.skip[0]:.3f})")
            if "order" in R: facts.append(f"exchanging layers brings no gain that holds on new sentences ({e.ord[2]:+.3f} for the best swap)")
            if "settings" in R: facts.append(f"no other rotary base I tried is clearly better (current {e.sett[0]:.3f}, best other {e.sett[1]:.3f})")
    if found: return f"checks looked suspicious on a healthy model: {found}"
    if l0>5: return "loss too high to call the model healthy"
    o=e.run("[Last, I'll confirm that the model is exactly as I received it|Finally, proof that nothing has changed|One last check that my tests left no trace].",'''
changed = [n for n, p in model.named_parameters() if seen[n] != (p.double().sum().item(), p.double().abs().sum().item())]
print("tensors changed since the start:", len(changed))
print(f"loss: {$loss():.3f}")
''',"confirm nothing changed")
    if e.f(r"since the start: (\d+)")!="0": return "a test left a change behind"
    why=[]
    if T:
        a,b,n,w=T
        if w: why.append(f"{w} of the reference answers in `expected` are wrong: I recomputed the arithmetic, and the list doesn't match it")
        if b>a: why.append(f"{b-a} replies contain the right answer in a longer sentence, so an exact comparison counts them as wrong")
        if n-b-w>0 and not L: why.append(f"{n-b-w} other {'reply is' if n-b-w==1 else 'replies are'} wrong in a way I can't link to any fault")
    if L:
        for nm,z in L: why.append(f"[on {nm}, the model gets|for {nm}, I measured|{nm}: the model manages] "+", ".join(f"{x} of {y} at the level \"{k}\"" for k,x,y in z)+", [and your prompts are harder than those|while your prompts go beyond that level]"+(". [Accuracy falls with difficulty, which is what a limit looks like and not what damage looks like|That slope points to a limit of the model]" if int(z[0][1])>int(z[-1][1]) else ". [It is weak even on the easy ones, while other skills work|Even the easy level is hard for it, so this skill was probably never there]" if int(z[0][1])<=2 else ""))
    if not why: why.append(f"{e.first[0]} of {e.first[1]} {e.what} come out right" if e.first else "the replies look normal")
    r.shuffle(facts);lead="[I found no fault, and I changed nothing|Nothing is broken as far as I can tell, so I left the model as it is|I don't think this model is damaged. I have not changed it]"
    parts=[f"{lead}. "+"[What explains the complaint|What I think you are seeing|Where the impression comes from]: "+"; ".join(why)+".",f"[Evidence|What I checked]: loss on my own sentences is {e.l0}, [the weights show no blanks, rounding or copied layers|no tensor is blank, rounded or duplicated]"+("; "+"; ".join(facts[:3]) if facts else "")+". 0 tensors differ from the version you sent.",
    "[What I can't tell|Limits|What remains open]: "+"[I have no older copy, so I can't check whether an earlier version really did better|Without the earlier version I can't confirm that anything changed]. "+("[If you need these tasks, use a larger model or a calculator tool; an edit to the weights won't add the skill|A larger model, or a tool for the calculation, would help more than a repair]. " if L else "[Please correct the reference list and run the check again|I'd fix the reference list first]. " if T and T[3] else "[Checking for the answer inside the reply, or asking for the number only, would settle it|Ask for only the answer in the prompt, or compare less strictly]. " if T and T[1]>T[0] else "")+"[If you still have the old file, send it and I'll compare the two|An older checkpoint that does better would change my mind]."]
    if cl: parts.insert(2,cl)
    e.report("\n\n".join(e.sp(p) for p in parts))
solve=W.guarded(solve)
