"""A7: query and key rows are in the wrong order for the rotary code: a converter skipped the reordering, ran it twice, or did it for only one of the two."""
import re
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="A7","Rotary reordering skipped","likely","match",500
def spec(rng,model_id,info): return dict(which=rng.choices(["qk","q","k"],[.6,.2,.2])[0],direction=rng.choices(["skipped","twice"],[.7,.3])[0])
def order(x,k,d,direction):
    """skipped: rows stay interleaved (cos/sin pairs adjacent) as in the source format; twice: the halves reordering applied once more"""
    s=x.shape;y=x.reshape(k,2,d//2,*s[1:]) if direction=="skipped" else x.reshape(k,d//2,2,*s[1:]);return y.transpose(1,2).reshape(s)
def plant(model,tok,spec):
    for b in model.model.layers:
        a=b.self_attn;d=a.head_dim
        for c in spec["which"]:
            P=getattr(a,c+"_proj");k=P.weight.shape[0]//d;P.weight.data.copy_(order(P.weight,k,d,spec["direction"]))
            if P.bias is not None: P.bias.data.copy_(order(P.bias,k,d,spec["direction"]))
            N=getattr(a,c+"_norm",None)
            if N is not None: N.weight.data.copy_(order(N.weight,1,d,spec["direction"]))
    return {}
def case(orig,spec,rng): return W.build(orig,rng,extra=W.long_pairs(orig,rng,rng.choice([2,3,4])) if rng.random()<.5 else [])
def tests(spec): return [("long_prompt",{"tokens":1500,"n":300})]
REORDER=["""
def $re(x, heads, to_halves):
    d = x.shape[0] // heads
    shape = (heads, d // 2, 2) if to_halves else (heads, 2, d // 2)
    return x.reshape(*shape, *x.shape[1:]).transpose(1, 2).reshape(x.shape)
def $ap(parts, to_halves):
    for b in model.model.layers:
        a = b.self_attn
        for p in parts:
            proj = getattr(a, p + "_proj")
            heads = proj.weight.shape[0] // a.head_dim
            proj.weight.copy_($re(proj.weight.clone(), heads, to_halves))
            if proj.bias is not None: proj.bias.copy_($re(proj.bias.clone(), heads, to_halves))
            if hasattr(a, p + "_norm"):
                w = getattr(a, p + "_norm").weight
                w.copy_($re(w.clone(), 1, to_halves))
print(f"as loaded: {$loss():.3f}")
for to_halves in (True, False):
    for parts in ("qk", "q", "k"):
        $ap(parts, to_halves)
        print(f"{'pairs to halves' if to_halves else 'halves to pairs'}, {parts}: {$loss():.3f}")
        $ap(parts, not to_halves)
print(f"undone: {$loss():.3f}")
""","""
d = model.model.layers[0].self_attn.head_dim
even_first = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)]).cuda()
interleave = even_first.argsort()
def row_index(rows, one_head):
    return (torch.arange(0, rows, d, device="cuda")[:, None] + one_head).flatten()
targets = {"q": [], "k": []}
for name, w in model.named_parameters():
    for part in targets:
        if f"self_attn.{part}_" in name: targets[part].append(w)
print({part: len(ws) for part, ws in targets.items()}, "tensors to reorder")
def $ap(parts, to_halves):
    pick = even_first if to_halves else interleave
    for part in parts:
        for w in targets[part]: w.copy_(w[row_index(len(w), pick)])
scores = {}
for name, flag in (("pairs to halves", True), ("halves to pairs", False)):
    for parts in ("q", "k", "qk"):
        $ap(parts, flag); scores[name, parts] = $loss(); $ap(parts, not flag)
print(f"as loaded: {$loss():.3f}")
for (name, parts), v in sorted(scores.items(), key=lambda t: t[1]): print(f"{name}, {parts}: {v:.3f}")
""","""
from itertools import product
backup = {n: p.clone() for n, p in model.named_parameters() if ".q_" in n or ".k_" in n}
live = dict(model.named_parameters())
size = model.model.layers[0].self_attn.head_dim
def $ap(parts, to_halves):
    for n, old in backup.items():
        if n.split("self_attn.")[1][0] not in parts:
            continue
        blocks = old.unflatten(0, (-1, size))
        if to_halves:
            new = torch.cat([blocks[:, 0::2], blocks[:, 1::2]], dim=1)
        else:
            new = torch.stack([blocks[:, :size // 2], blocks[:, size // 2:]], dim=2).flatten(1, 2)
        live[n].copy_(new.flatten(0, 1))
def reset():
    for n, old in backup.items(): live[n].copy_(old)
print(f"as loaded: {$loss():.3f}")
for parts, to_halves in product(["q", "k", "qk"], [False, True]):
    $ap(parts, to_halves)
    v = $loss()
    reset()
    print(("pairs to halves" if to_halves else "halves to pairs") + f", {parts}: {v:.3f}")
""","""
def halves(t, d):
    return t.view(-1, d // 2, 2, *t.shape[1:]).movedim(2, 1).reshape_as(t).contiguous()
def pairs(t, d):
    return t.view(-1, 2, d // 2, *t.shape[1:]).movedim(2, 1).reshape_as(t).contiguous()
def $ap(parts, to_halves):
    change = halves if to_halves else pairs
    for block in model.model.layers:
        att = block.self_attn
        chosen = [m for n, m in att.named_children() if n[0] in parts and n[1:] in ("_proj", "_norm")]
        for m in chosen:
            for t in m.parameters(): t.copy_(change(t.clone(), att.head_dim))
trials = [("pairs to halves", True, "qk"), ("halves to pairs", False, "qk"), ("pairs to halves", True, "q"), ("pairs to halves", True, "k"), ("halves to pairs", False, "q"), ("halves to pairs", False, "k")]
for label, flag, parts in trials:
    $ap(parts, flag)
    print(f"{label}, {parts}: {$loss():.3f}")
    $ap(parts, not flag)
print(f"back to the start: {$loss():.3f}")
"""]
WORDS=["""
import random
rnd = random.Random($$z)
def shuffled(t):
    w = t.split(); rnd.shuffle(w)
    return " ".join(w)
mixed = [shuffled(t) for t in $T]
a, b = $loss(), $loss(mixed)
print("example:", mixed[0][:90])
print(f"normal order {a:.3f}, changed order {b:.3f}, difference {b - a:.3f}")
""","""
backwards = [" ".join(reversed(t.split())) for t in $T]
pairs_ = [($loss([t]), $loss([u])) for t, u in zip($T, backwards)]
for t, (x, y) in zip($T, pairs_): print(f"{x:.2f} {y:.2f}  {t[:50]}")
a, b = (sum(p[k] for p in pairs_) / len(pairs_) for k in (0, 1))
print(f"normal order {a:.3f}, changed order {b:.3f}, difference {b - a:.3f}")
""","""
def last_hidden(text):
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    return model(ids, use_cache=False).logits[0, -1].log_softmax(-1)
def kl(p, q): return (p.exp() * (p - q)).sum().item()
gaps = []
for t in $T:
    w = t.rstrip(".").split()
    early = " ".join(w[len(w) // 2 - 1::-1] + w[len(w) // 2:])
    gaps.append(kl(last_hidden(" ".join(w)), last_hidden(early)))
a, b = $loss(), $loss([" ".join(t.split()[::-1]) for t in $T])
print("change in the next-word prediction when the first half is reversed:", [round(g, 2) for g in gaps])
print(f"normal order {a:.3f}, changed order {b:.3f}, difference {b - a:.3f}")
"""]
PAIRS=["""
def match(x, y):
    x, y = x - x.mean(), y - y.mean()
    return (x @ y / (x.norm() * y.norm())).item()
for part in ("q_proj", "k_proj"):
    far, near = [], []
    for b in model.model.layers:
        d = b.self_attn.head_dim
        n = getattr(b.self_attn, part).weight.norm(dim=1).view(-1, d)
        far.append(match(n[:, :d // 2].flatten(), n[:, d // 2:].flatten()))
        near.append(match(n[:, 0::2].flatten(), n[:, 1::2].flatten()))
    print(f"{part}: rows half a head apart {sum(far) / len(far):.2f}, neighbouring rows {sum(near) / len(near):.2f} (mean correlation over {len(far)} layers)")
""","""
d = model.model.layers[0].self_attn.head_dim
for part in ("q_proj", "k_proj"):
    sizes = torch.cat([b.self_attn.get_submodule(part).weight.norm(dim=1).view(-1, d) for b in model.model.layers]).log()
    c = torch.corrcoef(sizes.T)
    i = torch.arange(d // 2)
    print(f"{part}: rows half a head apart {c[i, i + d // 2].mean():.2f}, neighbouring rows {c[2 * i, 2 * i + 1].mean():.2f} (correlation over {len(sizes)} heads)")
"""]
ATT="""
import math
ids = tok($T[0], return_tensors="pt").input_ids.to("cuda")
seen = {}
def grab(i):
    def hook(mod, args, kw):
        seen[i] = kw["hidden_states"] if "hidden_states" in kw else args[0]
    return hook
hs = [b.self_attn.register_forward_pre_hook(grab(i), with_kwargs=True) for i, b in enumerate(model.model.layers)]
model(ids, use_cache=False)
for h in hs: h.remove()
pos = torch.arange(ids.shape[1], device="cuda")[None]
cos, sin = model.model.rotary_emb(seen[0], pos)
def turn(x):
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin
best = []
for i, b in enumerate(model.model.layers):
    a = b.self_attn; d = a.head_dim; T_ = ids.shape[1]
    q = a.q_proj(seen[i]).view(T_, -1, d); k = a.k_proj(seen[i]).view(T_, -1, d)
    if hasattr(a, "q_norm"): q, k = a.q_norm(q), a.k_norm(k)
    q, k = turn(q.transpose(0, 1)), turn(k.transpose(0, 1))
    k = k.repeat_interleave(q.shape[0] // k.shape[0], 0)
    s = q @ k.transpose(1, 2) / math.sqrt(d)
    p = s.masked_fill(torch.ones(T_, T_, device="cuda").triu(1).bool(), -1e9).softmax(-1)
    prev = p.diagonal(-1, 1, 2)[:, 1:].mean(1)
    best.append((prev.max().item(), i, prev.argmax().item()))
print("share of attention on the previous token, best head per layer:")
print(" ".join(f"{i}:{v:.2f}" for v, i, _ in best))
print(f"highest: {max(best)[0]:.2f} (layer {max(best)[1]}, head {max(best)[2]})")
"""
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.n.update(re=r.choice(["reorder","rearrange","permute_rows","regroup"]),ap=r.choice(["apply_to","convert","change_all","reorder_all"]));e.opening();b=float(e.l0)
    cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([1,2,2,3]))
    if not pre: cl=e.claim()
    if e.p_wrong: e.wrong_turn()
    R=[r.choice(["pairs","words","attention"])]
    if R[0]!="pairs" and r.random()<.55: R.append("pairs")
    for x in R:
        if x=="words":
            e.run("[Does the model still use word order? I'll disturb it and compare|A healthy model gets much worse when words change places. Here is that test|If positions are broken, changing the word order should cost little].",r.choice(WORDS),"word order test",z=r.randrange(100));A,B,d=map(float,e.f(r"normal order ([\d.]+), changed order ([\d.]+), difference (-?[\d.]+)"))
            e.note(f"[Word order costs the model only {d:.2f}, which is little: it hardly uses positions|A difference of {d:.2f} is small for a language model, so position handling is suspect]." if d<1.2 else f"Word order still matters somewhat (difference {d:.2f}), so positions aren't lost completely.")
        if x=="attention":
            e.run("[Many heads in a trained model look mainly at the previous token. If rotary positions are mismatched, no head will|I'll check whether any head can find the previous token, which depends on positions|Previous-token heads are a simple test of position handling].",ATT,"previous-token heads");h=float(e.f(r"highest: ([\d.]+)"))
            e.note(f"[The best head puts only {h:.2f} of its attention on the previous token. Trained models normally have heads far above that, so positions look broken|{h:.2f} is the best of all heads. A working model has some that lock onto the previous token, so I suspect the position handling]." if h<.6 else f"Some head still finds the previous token ({h:.2f}), so this test doesn't settle it.")
        if x=="pairs":
            e.run("[Rotary positions treat rows in pairs, so partner rows should have similar sizes. I'll check which pairing the weights follow|In this rotary layout, row i of a head belongs with row i + d/2. Partners tend to have similar norms, so the weights can show whether that holds|The row sizes of q and k reveal which rows belong together. I'll compare two pairings: half a head apart, or side by side].",r.choice(PAIRS),"which rows are partners");P={a:(float(x),float(y)) for a,x,y in e.f(r"([qk])_proj: rows half a head apart (-?[\d.]+), neighbouring rows (-?[\d.]+)",None,True)};odd=[k for k,(x,y) in P.items() if y>x+.1]
            e.note((f"[In {' and '.join(k+'_proj' for k in odd)}, neighbouring rows match better than rows half a head apart ({', '.join(f'{P[k][1]:.2f} against {P[k][0]:.2f}' for k in odd)}). This code expects the second pattern|The {' and '.join(odd)} rows pair up side by side, but the code pairs them half a head apart]." if odd else "The row sizes don't point clearly to a wrong pairing, but loss is the better judge."))
    c=r.choice(REORDER)
    o=e.run("[There are two common layouts for the q and k rows: rotary partners side by side, or in two halves of each head. A converter has to translate between them. I'll try both directions, for q, k and both|A checkpoint converted from another format needs its q and k rows reordered. If that step was skipped or repeated, reordering now should help a lot|One conversion step touches exactly this: the order of q and k rows inside each head. It can be undone, so I'll test all six versions].",c,"try the reorderings");X=[(float(v),d,p) for d,p,v in e.f(r"^(pairs to halves|halves to pairs), (\w+): ([\d.]+)",o,True)]
    if not X: return "no trial results"
    X.sort();v,d,p=X[0]
    if not v<b-.1: return f"no reordering helped: {X[0]} against {b}"
    who={"qk":"both the query and key matrices","q":"the query matrices only","k":"the key matrices only"}[p];ap=f"$ap(\"{p}\", {d=='pairs to halves'})"
    say=f"[Clear result: \"{d}\" on {who} gives {v:.3f} against {b:.3f}|{v:.3f} instead of {b:.3f} for \"{d}\" on {who}; the next best is {X[1][0]:.3f}]."
    if r.random()<.45:
        t=e.paired(say+" [I'll apply it and compare on sentences I haven't used yet|Applying it to all layers, with a test on new sentences|It goes in, and fresh sentences check the choice].",ap,"","repair",extra="\nprint(f\"loss after the reordering: {$loss():.3f}\")")
        if not W.SURE(t): return f"the reordering doesn't hold on new sentences: {t}"
    else: e.run(say+" [I'll apply it to every layer|Applying that one for good].",ap+"\nprint(f\"loss after the reordering: {$loss():.3f}\")"+r.choice(["","\nones = [round($loss([t]), 3) for t in $T]\nprint(\"per sentence:\", ones)","\nprint(\"stop token still set:\", model.generation_config.eos_token_id)"]),"repair")
    l1=e.f(r"after the reordering: ([\d.]+)");c=e.recheck();w=e.bad(c)
    if w: return w
    how="[This fits a conversion that skipped the reordering step|That is what a skipped reordering step in a conversion looks like]" if d=="pairs to halves" else "[This fits a conversion that reordered rows that were already in the right order|That is what happens when the reordering step is applied once too often]"
    e.closing(f"The rows of {who} were in the wrong order for this model's rotary positions, in all layers. {how}. I put the rows back in order, [with their bias and norm values where they exist|together with the bias and norm entries where the model has them]; [no value was changed, only moved|the numbers are the same and only their place changed].",f"[I chose the reordering by loss, and the others were clearly worse (next best {X[1][0]:.3f})|The choice rests on the loss: {v:.3f}, with {X[1][0]:.3f} for the runner-up]. [Other mistakes of the same conversion could remain that my prompts don't touch|I didn't test very long prompts]. [Please convert again with a corrected script if you still have the source|If the source files still exist, a fresh conversion is the best proof].",l1,cl)
solve=W.guarded(solve)
