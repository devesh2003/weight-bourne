"""A6: decoder layers in the wrong order (two swapped, or a short run shuffled)."""
import torch,re
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="A6","Layers out of order","likely","match",2400
def spec(rng,model_id,info):
    n=info["layers"];k=rng.choices(["swap","rotate","reverse"],[.7,.18,.12])[0]
    if k=="swap":
        d=rng.choice([1,2,3,4,5,6,8]);i=rng.randrange(1,n-1-d);p={i:i+d,i+d:i}
    else:
        m=3 if k=="rotate" else 4;i=rng.randrange(1,n-1-m);src=[i+(j+1)%m for j in range(m)] if k=="rotate" else [i+m-1-j for j in range(m)];p={i+j:src[j] for j in range(m)}
    return dict(kind=k,source={str(a):b for a,b in p.items()})     # position a holds the original layer b
def plant(model,tok,spec):
    L=model.model.layers;old={b:[p.detach().clone() for p in L[b].parameters()] for b in spec["source"].values()}
    for a,b in spec["source"].items():
        for p,q in zip(L[int(a)].parameters(),old[b]): p.data.copy_(q)
    return {}
def case(orig,spec,rng): return W.build(orig,rng)
def tests(spec): return []
SWAP=["""
def $sw(a, b, items=None):
    \"\"\"loss with layers a and b exchanged; the model is put back afterwards\"\"\"
    keep = model.model.layers
    order = list(keep)
    order[a], order[b] = order[b], order[a]
    model.model.layers = torch.nn.ModuleList(order)
    value = $loss(items)
    model.model.layers = keep
    return value
""","""
def exchange(a, b):
    for p, q in zip(model.model.layers[a].parameters(), model.model.layers[b].parameters()):
        p.data, q.data = q.data, p.data
def $sw(a, b, items=None):
    exchange(a, b)
    try: return $loss(items)
    finally: exchange(a, b)
""","""
stack = model.model
def $sw(a, b, items=None):
    first, second = stack.layers[a], stack.layers[b]
    stack.layers[a], stack.layers[b] = second, first
    result = $loss(items)
    stack.layers[a], stack.layers[b] = first, second
    return result
"""]
FEAT=["""
feats = torch.stack([torch.cat([b.input_layernorm.weight, b.post_attention_layernorm.weight]) for b in model.model.layers]).float()
feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
gap = torch.cdist(feats, feats)
""","""
rows = []
for b in model.model.layers:
    rows.append(torch.cat([b.post_attention_layernorm.weight.float(), b.input_layernorm.weight.float()]))
feats = torch.stack(rows)
feats = feats / feats.norm(dim=1, keepdim=True)
gap = 1 - torch.corrcoef(feats - feats.mean(0))
gap = gap * 100
""","""
def outline(b):
    \"\"\"how strongly each hidden position is written and read by this layer\"\"\"
    wide = b.mlp.down_proj.weight.norm(dim=1), b.self_attn.o_proj.weight.norm(dim=1), b.mlp.up_proj.weight.norm(dim=0), b.self_attn.q_proj.weight.norm(dim=0)
    return torch.cat([(w / w.mean()).log() for w in wide])
feats = torch.stack([outline(b) for b in model.model.layers])
feats = (feats - feats.mean(0)) / feats.std(0)
gap = (feats[:, None] - feats[None]).pow(2).sum(-1).sqrt()
"""]
RANK=["""
def path(order):
    return sum(gap[a, b].item() for a, b in zip(order, order[1:]))
n = len(feats)
now = path(list(range(n)))
gain = {}
for a in range(n):
    for b in range(a + 1, n):
        o = list(range(n)); o[a], o[b] = o[b], o[a]
        gain[(a, b)] = now - path(o)
pairs = sorted(gain, key=gain.get, reverse=True)[:$$k]
print("swaps that smooth the sequence most:")
for p in pairs[:8]: print(f"  {p[0]:2d} <-> {p[1]:2d}  path {now:.0f} -> {now - gain[p]:.0f}")
""","""
n = len(feats)
from itertools import combinations
steps = lambda o: gap[o[:-1], o[1:]].sum().item()
base_order = torch.arange(n)
scored = []
for a, b in combinations(range(n), 2):
    o = base_order.clone()
    o[[a, b]] = o[[b, a]]
    scored.append((steps(o) - steps(base_order), (a, b)))
scored.sort()
pairs = [p for _, p in scored[:$$k]]
print(f"length of the path through all layers in order: {steps(base_order):.0f}")
print("exchanges that shorten it most:", [(p, round(v)) for v, p in scored[:6]])
""","""
n = len(feats)
out_of_place = []
for i in range(n):
    near = [j for j in (i - 1, i + 1) if 0 <= j < n]
    here = sum(gap[i, j].item() for j in near) / len(near)
    free = gap[i].clone(); free[i] = float("inf")
    out_of_place.append((here / free.topk(2, largest=False).values.mean().item(), i))
out_of_place.sort(reverse=True)
print("distance to the neighbours, relative to the most similar layers:")
print(" ".join(f"{i}:{v:.2f}" for v, i in out_of_place[:10]))
odd = [i for _, i in out_of_place[:8]]
pairs = sorted((min(a, b), max(a, b)) for x, a in enumerate(odd) for b in odd[x + 1:])[:$$k + 10]
"""]
TRY=["""
tried = {p: $sw(*p) for p in pairs}
$best = sorted(tried.items(), key=lambda t: t[1])[:5]
print("lowest first:")
for (a, b), v in $best: print(f"  swap {a:2d} <-> {b:2d}: {v:.3f}")
""","""
$best = []
for a, b in pairs:
    $best.append(($sw(a, b), a, b))
$best.sort()
print(f"{len($best)} exchanges tried, order as loaded {$loss():.3f}")
print("\\n".join(f"  swap {a} <-> {b}: {v:.3f}" for v, a, b in $best[:5]))
"""]
APPLY=["""
for p, q in zip(model.model.layers[$$a].parameters(), model.model.layers[$$b].parameters()):
    t = p.clone()
    p.copy_(q)
    q.copy_(t)
""","""
one, two = model.model.layers[$$a], model.model.layers[$$b]
state_one = {k: v.clone() for k, v in one.state_dict().items()}
one.load_state_dict(two.state_dict())
two.load_state_dict(state_one)
""","""
A = dict(model.model.layers[$$a].named_parameters())
B = dict(model.model.layers[$$b].named_parameters())
for name in A:
    A[name].data, B[name].data = B[name].data.clone(), A[name].data.clone()
"""]
MOVE=["""
blocks_now = model.model.layers
n = len(blocks_now)
def moved(i, j):
    order = list(range(n))
    order.insert(j, order.pop(i))
    return order
def try_order(order, items=None):
    model.model.layers = torch.nn.ModuleList([blocks_now[k] for k in order])
    value = $loss(items)
    model.model.layers = blocks_now
    return value
def move_loss(i, j, items=None): return try_order(moved(i, j), items)
moves = [(i, j) for i in range(n) for j in range(max(0, i - $$r), min(n, i + $$r + 1)) if abs(i - j) > 1]
rough = sorted(moves, key=lambda m: move_loss(*m, $T[:1]))[:12]
final = sorted((move_loss(i, j), i, j) for i, j in rough)
print(f"{len(moves)} moves tried; order as it is: {$loss():.3f}")
for v, i, j in final[:5]: print(f"  layer {i} moved to place {j}: {v:.3f}")
""","""
from contextlib import contextmanager
@contextmanager
def with_order(order):
    held = model.model.layers
    model.model.layers = torch.nn.ModuleList(held[k] for k in order)
    try: yield
    finally: model.model.layers = held
def take_out(i, j):
    rest = [k for k in range(model.config.num_hidden_layers) if k != i]
    return rest[:j] + [i] + rest[j:]
def move_loss(i, j, items=None):
    with with_order(take_out(i, j)): return $loss(items)
scores = {}
for i in range(model.config.num_hidden_layers):
    for j in range(model.config.num_hidden_layers):
        if 2 <= abs(i - j) <= $$r: scores[i, j] = move_loss(i, j, $T[:1])
print(len(scores), "single moves on one sentence")
short_list = {m: move_loss(*m) for m in sorted(scores, key=scores.get)[:12]}
print(f"on all sentences, order as it is: {$loss():.3f}")
for (i, j), v in sorted(short_list.items(), key=lambda kv: kv[1])[:5]: print(f"  layer {i} moved to place {j}: {v:.3f}")
"""]
APPLYMOVE=["""
order = list(range(len(model.model.layers)))
order.insert($$j, order.pop($$i))
states = [{k: v.clone() for k, v in model.model.layers[o].state_dict().items()} for o in order]
for b, state in zip(model.model.layers, states): b.load_state_dict(state)
del states
""","""
step = 1 if $$j > $$i else -1
for k in range($$i, $$j, step):
    for p, q in zip(model.model.layers[k].parameters(), model.model.layers[k + step].parameters()):
        t = p.clone(); p.copy_(q); q.copy_(t)
"""]
JUDGE=["""
$new = \"\"\"
$$F
\"\"\".strip().split("\\n")
start = torch.tensor([$loss([t]) for t in $new])
for a, b in $$C:
    d = torch.tensor([$$X(a, b, [t]) for t in $new]) - start
    print(f"{a} and {b}: mean change {d.mean():+.3f}, better on {int((d < 0).sum())} of {len(d)}")
""","""
$new = [line for line in \"\"\"
$$F
\"\"\".splitlines() if line]
plain_loss = {t: $loss([t]) for t in $new}
verdicts = []
for c in $$C:
    gains = [$$X(*c, [t]) - plain_loss[t] for t in $new]
    verdicts.append((sum(gains) / len(gains), c, sum(g < 0 for g in gains)))
for mean, c, wins in sorted(verdicts): print(f"{c[0]} and {c[1]}: mean change {mean:+.3f}, better on {wins} of {len($new)}")
""","""
$new = \"\"\"
$$F
\"\"\".strip().split("\\n")
def on_new(f): return torch.tensor([f(t) for t in $new])
reference = on_new(lambda t: $loss([t]))
table = {(a, b): on_new(lambda t: $$X(a, b, [t])) - reference for a, b in $$C}
print("average loss now:", round(reference.mean().item(), 3))
for (a, b), d in table.items(): print(f"{a} and {b}: mean change {d.mean():+.3f}, better on {(d < 0).sum().item()} of {d.numel()}")
"""]
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.n.update(best=r.choice(["ranked","top","shortlist","leaders"]),sw=r.choice(["swapped","with_swap","trial_order","loss_swapped"]));e.opening();cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([0,1,1,2]),skip=("order",))
    if not pre: cl=e.claim()
    if e.p_wrong: e.wrong_turn()
    N=r.choice(SWAP).strip("\n")+"\n";route=r.choice(["profile","profile","search","skip"]);split=r.random()<.5;F,K,Y=r.choice(FEAT).strip("\n")+"\n",r.choice(RANK).strip("\n")+"\n",r.choice(TRY).strip("\n");have=[False]
    def search(rd,route):
        """one round: (a, b, new loss) of the best exchange"""
        pre="" if have[0] else N;have[0]=True;first=rd==0
        if route=="profile":
            k=r.choice([12,16,20]) if first else 14
            why="[In a trained model, neighbouring layers usually resemble each other|Layer weights change gradually with depth in a healthy model|One cheap test is whether the layers are in a sensible order]. [I'll see which exchange would make the sequence smoothest|I'll check whether the layers form a smooth sequence, and which swaps would smooth it|Let me look for layers that don't fit their position]"
            if first and split: e.run(why+".",F+K,"compare layers by weights",k=k);c=pre+Y;say="[Weights alone can mislead, so each of these exchanges gets a loss test|Those are only candidates. The loss decides|Now I'll try each candidate and measure the loss, restoring the order every time]."
            else: c=pre+F+K+Y;say=why+", [and test each candidate by loss|with a loss test for every candidate]." if first else "[Is anything else out of place? The same search again on the new order|I'll repeat the comparison and the trials, in case more than two layers were moved|One swap may not be the whole story, so I'll search once more]."
        elif route=="near":
            a,b=done[-1];k=0;c=pre+r.choice(["""
n = len(model.model.layers)
pairs = sorted({(min(x, y), max(x, y)) for x in ($$a, $$b) for y in range(n) if 0 < abs(x - y) <= $$w})
print(len(pairs), "pairs that include layer $$a or $$b")
""","""
pairs = []
for a in range(len(model.model.layers)):
    for b in range(a + 1, len(model.model.layers)):
        if {a, b} & {$$a, $$b} and b - a <= $$w: pairs.append((a, b))
print(f"{len(pairs)} exchanges involve one of the two layers")
"""]).replace("$$a",str(a)).replace("$$b",str(b)).strip("\n")+"\n"+Y
            say=f"[If three or more layers were mixed up, one swap only gets part of the way, and {a} or {b} may still hold the wrong layer|{a} and {b} may each need another exchange, if more than two layers were mixed up|Is the content of {a} and {b} right now? One exchange may have been only a step]. [I'll try every exchange that involves one of them, on all sentences|I'll test all nearby partners for both]."
        elif route=="search":
            k=r.choice([14,16]);c=pre+r.choice(["""
n = len(model.model.layers)
quick = {}
for a in range(n):
    for b in range(a + 1, n):
        if b - a <= $$w: quick[(a, b)] = $sw(a, b, $T[:2])
print(f"{len(quick)} swaps tried on two sentences; unchanged order {$loss($T[:2]):.3f}")
pairs = sorted(quick, key=quick.get)[:$$k]
""","""
n = len(model.model.layers)
pool = [(a, a + g) for g in range(1, $$w + 1) for a in range(n - g)]
print(len(pool), "pairs on two short sentences")
two = sorted($T, key=len)[:2]
pool.sort(key=lambda p: $sw(*p, two))
pairs = pool[:$$k]
print("kept for a full test:", pairs)
"""]).strip("\n")+"\n"+Y
            say="[I'll test directly whether any two layers have changed places|A shuffled checkpoint is possible after a conversion, so I'll try exchanging pairs of layers|What if layers are in the wrong order? That can be tested]: [every pair up to a set distance on two sentences, then the best ones on all sentences|a quick pass over pairs with two sentences, followed by a careful pass over the best]." if first else "[The same search on the repaired order will show if anything else is misplaced|More layers could be involved, so I'll run the search again|I'll repeat the search to see whether another swap still helps]."
        else:
            k=8;c=pre+r.choice(["""
keep = model.model.layers
without = []
for i in range(len(keep)):
    model.model.layers = torch.nn.ModuleList([b for j, b in enumerate(keep) if j != i])
    without.append($loss($T[:3]))
model.model.layers = keep
rank = sorted(range(len(without)), key=without.__getitem__)
print(f"all layers: {$loss($T[:3]):.3f}")
print("left out:", " ".join(f"{i}:{without[i]:.3f}" for i in rank[:$$k]))
pick = rank[:$$k]
pairs = [(min(a, b), max(a, b)) for x, a in enumerate(pick) for b in pick[x + 1:]]
""","""
keep = model.model.layers
cost = {}
for i in range(len(keep)):
    model.model.layers = keep[:i] + keep[i + 1:]
    cost[i] = $loss($T[:3])
model.model.layers = keep
pick = sorted(cost, key=cost.get)[:$$k]
print("layers that are missed least:", {i: round(cost[i], 3) for i in pick}, "- with all:", round($loss($T[:3]), 3))
from itertools import combinations
pairs = [tuple(sorted(c)) for c in combinations(pick, 2)]
"""]).strip("\n")+"\n"+Y
            say="[A misplaced layer does more harm than good, so leaving it out should hurt less than leaving out others|If layers sit in the wrong place, skipping them should cost little]. [I'll rank the layers that way and then try exchanging the ones at the top|That gives a shortlist, and I'll test swaps within it]." if first else "[Again, on the new order|The same test once more, to see if other layers are misplaced|I'll repeat it on the repaired model]."
        o=e.run(say,c,"search for a swap" if first else "search again",k=k,w=r.choice([7,8,9]) if first else 6);m=e.f(r"swap +(\d+) <-> +(\d+): ([\d.]+)");return (int(m[0]),int(m[1]),float(m[2])) if m else None
    J=r.choice(JUDGE)
    def cands(x): return [(int(p),int(q)) for p,q,v in e.f(r"(?:swap|layer) +(\d+) (?:<->|moved to place) +(\d+): ([\d.]+)",e.last,True) if float(v)<cur]
    def judge(C,fn,say):
        """the leading candidates on 20 sentences that played no part in choosing them: the winner, or None"""
        F=r.sample([t for t in W.TEXTS if t not in e.texts],20);o=e.run(say,J.strip("\n"),"test on new sentences",F="\n".join(F),C=str(C),X=fn)
        R=[(int(a),int(b),float(d),int(k),int(n)) for a,b,d,k,n in e.f(r"^(\d+) and (\d+): mean change ([+-][\d.]+), better on (\d+) of (\d+)",o,True)];R=[x for x in R if x[2]<0 and x[3]>=.7*x[4]];return min(R,key=lambda t:t[2]) if R else None
    AP=r.choice(APPLY);done=[];moved=None;cur=float(e.l0) if e.l0 not in(None,"nan","inf") else 99.;tested=[];rt=[route];limit=1400
    used=lambda:int(e.f(r"runs used: (\d+)") or 0)
    for rd in range(9):
        if used()>(1950 if rt[-1]=="near" else 1650): break
        x=search(rd,rt[-1])
        if not x: return "search printed no candidates"
        V={(int(p),int(q)):float(v) for p,q,v in e.f(r"swap +(\d+) <-> +(\d+): ([\d.]+)",e.last,True)};C=[c for c in V if c not in tested and V[c]<cur-.003][:r.choice([3,4])]
        close=not C and bool(done) and rt[-1]!="near"      # a second mix-up can be too small for the first few sentences
        if close: C=[c for c in V if c not in tested and V[c]<cur*1.02][:4]
        if C:
            (a,b),v=C[0],V[C[0]];m=len(C);w_=judge(C,"$sw",f"[No swap lowers the loss any more, but {a} with {b} comes close ({v:.3f} against {cur:.3f}), and this few sentences can miss a small mix-up|The best remaining swap, {a} with {b}, gives {v:.3f} against {cur:.3f}. That's level, and my sentences are too few to tell]. [Before I stop, the closest ones get a test on new sentences|I'll put the closest candidates to 20 new sentences]." if close else f"[Exchanging {a} and {b} brings the loss from {cur:.3f} to {v:.3f}|Layers {a} and {b} come out on top: {v:.3f} instead of {cur:.3f}|The best {'new ' if x[:2]!=(a,b) else ''}trial is {a} with {b}, at {v:.3f} against {cur:.3f}]. "+(f"[The best of many trials can win by luck, and the runners-up are candidates too. I'll compare the top {m} on sentences I haven't used|I picked it from many, so I don't trust it yet. The top {m} go to a second test on new sentences]." if m>1 else "[The best of many trials can win by luck, so it gets a second test on sentences I haven't used|I picked it from many, so I don't trust it yet. New sentences will tell]."));tested+=C
            if w_:
                a,b,d,k,n=w_;o=e.run(f"[{a} and {b} win on new sentences too ({d:+.3f}, better on {k} of {n}). I'll exchange their weights for good|New text agrees on {a} and {b}: {d:+.3f}, better on {k} of {n}. I'll make that swap in the weights].",AP.strip("\n")+"\nprint(f\"loss after the swap: {$loss():.3f}\")","repair",a=a,b=b);cur=float(e.f(r"after the swap: ([\d.]+)") or 99);done.append((a,b));tested=[];rt.append("near");continue      # the order is new, so earlier verdicts no longer count
            if close: e.note("[New sentences don't favour any further swap, so the order stays|No further swap is better on new text either. The order stays as it is].");break
            e.note("[None of them holds up on new sentences, so no swap is made|On new text none of these is a clear gain. I leave the order alone for now]." if m>1 else "[It doesn't hold up on new sentences, so I won't make that swap|On new text it is no clear gain. The order stays as it is].")
        if rt[-1]=="near": rt.append("search");continue      # nothing left around the last exchange: one look at the whole model
        if done or len(rt)>1: break
        rt.append("search" if rt[-1]!="search" else "profile")      # nothing found by the first route: try another
    if not done:
        o=e.run("[No exchange of two layers helps. A layer could also have slipped to another place, with the ones in between moved up; no single swap undoes that|Swaps don't explain it. If one layer was taken out and put back in the wrong place, its neighbours all shift by one, so I have to test moves and not swaps|Next idea: a short run of layers rotated by one. That is a single move, not a swap]. [I'll try every short move on one sentence and the best twelve on all|All moves up to a few places, first quickly and then properly].",r.choice(MOVE),"search for a move",r=r.choice([4,5]));m=e.f(r"layer (\d+) moved to place (\d+): ([\d.]+)")
        if not m or not float(m[2])<cur: return "neither swaps nor moves of layers help"
        i,j,v=int(m[0]),int(m[1]),float(m[2]);C=cands(m)[:4];w_=judge(C,"move_loss",f"[Moving layer {i} to place {j} gives {v:.3f} instead of {cur:.3f}|Best: layer {i} to place {j}, {v:.3f} against {cur:.3f}]. [The best of many trials needs a second opinion, so the top {len(C)} go to new sentences (layer and new place)|I'll compare the top {len(C)} moves on text I haven't used (layer and new place)].")
        if not w_: return "no change of the layer order holds up on new sentences"
        i,j,d,k,n=w_;e.run(f"[Layer {i} to place {j} holds up: {d:+.3f}, better on {k} of {n}. I'll make that move in the weights|{i} to place {j} it is ({d:+.3f} on new text, better on {k} of {n})].",r.choice(APPLYMOVE).strip("\n")+"\nprint(f\"loss after the move: {$loss():.3f}\")","repair",i=i,j=j);cur=float(e.f(r"after the move: ([\d.]+)"));moved=(i,j)
    c=e.recheck();w=e.bad(c)
    if w: return w
    P=", then ".join(f"{a} and {b}" for a,b in done)
    e.closing(f"[Some layers were in the wrong order|The layers were not in their proper order|The checkpoint had layers in the wrong positions]. {f'I exchanged the weights of layers {P}' if done else f'Layer {moved[0]} belonged at place {moved[1]}. I moved its weights there and shifted the layers in between by one'}; [no value was altered, only moved|every weight kept its value and only its position changed].",f"[I have no healthy copy to compare with, so I inferred the order from the loss|The order is inferred from the loss and not from a reference copy]. [A mix-up of two very similar layers could go unnoticed|I can't rule out a second mix-up too small for my sentences to show]. [If you have the original file, compare the layer order|Comparing with the original file would settle it].",f"{cur:.3f}",cl)
solve=W.guarded(solve)
