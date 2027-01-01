"""A8: rows or columns of one matrix shifted by a few places, or two attention heads swapped in one matrix."""
import re,torch
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="A8","Shifted rows or swapped heads","likely","match",1400
DIM={"mlp.down_proj":0,"self_attn.o_proj":0,"mlp.up_proj":1,"mlp.gate_proj":1,"self_attn.v_proj":1,"self_attn.q_proj":1,"self_attn.k_proj":1}   # the side that has the model width
def spec(rng,model_id,info):
    """shift: the side with the model width slips by a few places (layer 0 has no neighbour that shares its pattern and is left out). heads: the head blocks of one output matrix are rotated"""
    n=info["layers"]
    if rng.random()<.85:
        k=rng.choice([1,2,2,3]);P=["mlp.down_proj","mlp.down_proj","mlp.up_proj","mlp.gate_proj"]+(["self_attn.o_proj","self_attn.v_proj","self_attn.q_proj"] if k>1 else [])      # one slipped attention matrix alone hardly shows in a small model
        return dict(kind="shift",matrices=[[l,rng.choice(P),rng.choice([-1,1])*rng.choice([1,2,3,5,8,12])] for l in rng.sample(range(1,n-1),k)])
    return dict(kind="heads",matrices=[[rng.randrange(1,n-1),"self_attn.o_proj",rng.randrange(1,info["heads"])]])
def plant(model,tok,spec):
    for l,p,x in spec["matrices"]:
        w=model.model.layers[l].get_submodule(p).weight
        if spec["kind"]=="shift": w.data.copy_(w.roll(x,DIM[p]))
        else: w.data.copy_(w.roll(x*model.model.layers[l].self_attn.head_dim,1))
    return {}
def case(orig,spec,rng): return W.build(orig,rng)
def tests(spec): return []
GRAM=["""
sides = {"mlp.down_proj": 0, "self_attn.o_proj": 0, "mlp.up_proj": 1, "mlp.gate_proj": 1, "self_attn.v_proj": 1, "self_attn.q_proj": 1, "self_attn.k_proj": 1}
def relations(w, side):
    x = w if side == 0 else w.T
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
    g = x @ x.T
    g.fill_diagonal_(0)
    return g / g.norm()
found, unclear = [], []
for part, side in sides.items():
    G = torch.stack([relations(b.get_submodule(part).weight, side) for b in model.model.layers])
    for i in range(1, len(G)):
        near = [j for j in (i - 2, i - 1, i + 1, i + 2) if 1 <= j < len(G)]
        ref = G[near].sum(0)
        fit = {s: (G[i].roll((-s, -s), (0, 1)) * ref).sum().item() / ref.norm().item() for s in range(-$$m, $$m + 1)}
        s = max(fit, key=fit.get)
        if s != 0 and fit[s] > 0.012: found.append((fit[s] - fit[0], i, part, s, fit[0], fit[s], sorted(fit.values())[-2]))
        if fit[s] <= 0.012: unclear.append((i, part))
    del G
found.sort(reverse=True)
print(len(found), "matrices fit their neighbours better after a shift")
for g, i, part, s, a, b, c in found[:8]: print(f"layer {i} {part}: fit {a:.3f} as it is, {b:.3f} if shifted back by {s} (next best shift {c:.3f})")
print(f"no usable pattern in {len(unclear)}:", [f"layer {i} {p}" for i, p in unclear])
""","""
def similarity_map(w, writes):
    v = torch.nn.functional.normalize(w if writes else w.T, dim=1)
    m = v @ v.T
    return m - torch.diag(m.diag())
names = [n for n, x in model.model.layers[0].named_modules() if isinstance(x, torch.nn.Linear)]
found, unclear = [], []
for part in names:
    writes = part in ("mlp.down_proj", "self_attn.o_proj")
    maps = [similarity_map(b.get_submodule(part).weight, writes) for b in model.model.layers]
    total = sum(maps[1:])
    for i, m in enumerate(maps):
        if i == 0: continue
        others = total - m
        scale = (m.norm() * others.norm()).item()
        fits = [(m.roll((-s, -s), (0, 1)) * others).sum().item() / scale for s in range(-$$m, $$m + 1)]
        top = max(range(len(fits)), key=fits.__getitem__)
        if fits[top] <= 0.012: unclear.append((i, part))
        elif top != $$m: found.append((i, part, top - $$m, fits[$$m], fits[top], sorted(fits)[-2]))
found.sort(key=lambda t: t[3] - t[4])
print(len(found), "matrices fit the other layers better after a shift")
for i, part, s, a, b, c in found[:8]: print(f"layer {i} {part}: fit {a:.3f} as it is, {b:.3f} if shifted back by {s} (next best shift {c:.3f})")
print(f"no usable pattern in {len(unclear)}:", [f"layer {i} {p}" for i, p in unclear])
""","""
gen = torch.Generator("cuda").manual_seed(0)
width = model.config.hidden_size
found, unclear = [], []
for part in ("mlp.down_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.gate_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
    rows = part in ("mlp.down_proj", "self_attn.o_proj")
    cors = []
    for b in model.model.layers:
        w = b.get_submodule(part).weight
        c = torch.corrcoef(w if rows else w.T).nan_to_num()
        cors.append(c - torch.eye(width, device="cuda"))
    for i in range(1, len(cors)):
        lo, hi = max(1, i - 3), min(len(cors), i + 4)
        mean = sum(cors[j] for j in range(lo, hi) if j != i)
        best = max(range(-$$m, $$m + 1), key=lambda s: (cors[i].roll((-s, -s), (0, 1)) * mean).sum().item())
        score = lambda s: (cors[i].roll((-s, -s), (0, 1)) * mean).sum().item() / (cors[i].norm() * mean.norm()).item()
        if score(best) <= 0.012: unclear.append((i, part))
        elif best: found.append((score(best), score(0), i, part, best, max(score(s) for s in range(-$$m, $$m + 1) if s != best)))
found.sort(reverse=True)
print(len(found), "matrices fit the layers around them better after a shift")
for b, a, i, part, s, c in found[:8]: print(f"layer {i} {part}: fit {a:.3f} as it is, {b:.3f} if shifted back by {s} (next best shift {c:.3f})")
print(f"no usable pattern in {len(unclear)}:", [f"layer {i} {p}" for i, p in unclear])
"""]
MUTE=["""
def mute(mod):
    return mod.register_forward_hook(lambda m, a, out: (out[0] * 0,) + tuple(out[1:]) if isinstance(out, tuple) else out * 0)
res = {}
for i, b in enumerate(model.model.layers):
    for name, mod in (("attention", b.self_attn), ("mlp", b.mlp)):
        h = mute(mod); res[(i, name)] = $loss($T[:2]); h.remove()
print(f"nothing muted: {$loss($T[:2]):.3f}")
for k in sorted(res, key=res.get)[:8]: print(f"layer {k[0]} {k[1]} muted: {res[k]:.3f}")
""","""
start = $loss($T[:2])
table = []
for i, b in enumerate(model.model.layers):
    for name, w in (("attention", b.self_attn.o_proj.weight), ("mlp", b.mlp.down_proj.weight)):
        held = w.clone()
        w.zero_()
        table.append(($loss($T[:2]) - start, i, name))
        w.copy_(held)
print(f"nothing muted: {start:.3f}")
for d, i, name in sorted(table)[:8]: print(f"layer {i} {name} muted: {start + d:.3f} ({d:+.3f})")
"""]
HEADS=["""
heads, d = model.config.num_attention_heads, model.model.layers[0].self_attn.head_dim
calm = {}
for i, b in enumerate(model.model.layers):
    w = b.self_attn.o_proj.weight; old = w.clone()
    w.zero_(); calm[i] = $loss($T[:2]); w.copy_(old)
order = sorted(calm, key=calm.get)[:$$k]
print("attention blocks that are missed least:", order, "- columns per head:", d)
res = []
for i in order:
    w = model.model.layers[i].self_attn.o_proj.weight; old = w.clone()
    for s in range(1, heads):
        w.copy_(old.roll(-s * d, 1)); res.append(($loss($T[:2]), i, s))
    w.copy_(old)
res.sort()
print(f"as it is: {$loss($T[:2]):.3f}")
for v, i, s in res[:5]: print(f"layer {i}, head blocks moved back by {s}: {v:.3f}")
""","""
from collections import defaultdict
att = [b.self_attn for b in model.model.layers]
d = att[0].head_dim
n_heads = att[0].o_proj.weight.shape[1] // d
print(f"as it is: {$loss($T[:1]):.3f}, {n_heads} heads, columns per head: {d}")
def turned(a, s, items):
    w = a.o_proj.weight
    w.copy_(w.roll(-s * d, 1))
    v = $loss(items)
    w.copy_(w.roll(s * d, 1))
    return v
rough = [(turned(a, s, $T[:1]), i, s) for i, a in enumerate(att) for s in range(1, n_heads)]
rough.sort()
final = sorted((turned(att[i], s, $T), i, s) for _, i, s in rough[:6])
for v, i, s in final[:5]: print(f"layer {i}, head blocks moved back by {s}: {v:.3f}")
"""]
SLIDE=["""
def slide(i, part, s):
    w = model.model.layers[i].get_submodule(part).weight
    w.copy_(torch.roll(w, s, 0 if part in ("mlp.down_proj", "self_attn.o_proj") else 1))
short = sorted($T, key=len)[:1]
print(f"as it is: {$loss(short):.3f} on one sentence, {$loss():.3f} on all")
rough = []
for i, part in unclear[-$$k:]:
    for s in [x for x in range(-12, 13) if x]:
        slide(i, part, -s); rough.append(($loss(short), i, part, s)); slide(i, part, s)
rough.sort()
second = []
for _, i, part, s in rough[:6]:
    slide(i, part, -s); second.append(($loss(), i, part, s)); slide(i, part, s)
for v, i, part, s in sorted(second)[:4]: print(f"layer {i} {part} moved back by {s}: {v:.3f}")
""","""
one = $T[:1]
print(f"as it is: {$loss(one):.3f} on one sentence, {$loss():.3f} on all")
def shifted_loss(i, part, s, items):
    w = model.model.layers[i].get_submodule(part).weight
    old = w.clone()
    w.copy_(old.roll(-s, 0 if part.endswith(("down_proj", "o_proj")) else 1))
    v = $loss(items)
    w.copy_(old)
    return v
table = {(i, part, s): shifted_loss(i, part, s, one) for i, part in unclear[-$$k:] for s in (*range(-12, 0), *range(1, 13))}
keep = sorted(table, key=table.get)[:6]
again = {c: shifted_loss(*c, $T) for c in keep}
for (i, part, s), v in sorted(again.items(), key=lambda t: t[1])[:4]: print(f"layer {i} {part} moved back by {s}: {v:.3f}")
"""]
JUDGE=["""
new = \"\"\"
$$F
\"\"\".strip().split("\\n")
before = torch.tensor([$loss([t]) for t in new])
for i, part, s, axis in $$C:
    w = model.model.layers[i].get_submodule(part).weight
    old = w.clone()
    w.copy_(old.roll(-s, axis))
    change = torch.tensor([$loss([t]) for t in new]) - before
    w.copy_(old)
    print(f"layer {i}, back by {s // $$u}: mean change {change.mean():+.3f}, better on {int((change < 0).sum())} of {len(new)}")
""","""
new = [t for t in \"\"\"
$$F
\"\"\".splitlines() if t]
def per_sentence(): return [$loss([t]) for t in new]
start = per_sentence()
print(f"new sentences, as it is: {sum(start) / len(start):.3f}")
for layer, part, places, dim in $$C:
    m = model.model.layers[layer].get_submodule(part)
    m.weight.copy_(torch.roll(m.weight, -places, dim))
    gain = [a - b for a, b in zip(per_sentence(), start)]
    m.weight.copy_(torch.roll(m.weight, places, dim))
    print(f"layer {layer}, back by {places // $$u}: mean change {sum(gain) / len(gain):+.3f}, better on {sum(g < 0 for g in gain)} of {len(gain)}")
""","""
new = \"\"\"
$$F
\"\"\".strip().split("\\n")
rows = {}
for c in [None] + $$C:
    if c: w = model.model.layers[c[0]].get_submodule(c[1]).weight; w.copy_(w.roll(-c[2], c[3]))
    rows[c] = torch.tensor([$loss([t]) for t in new])
    if c: w.copy_(w.roll(c[2], c[3]))
for c, x in rows.items():
    if c: print(f"layer {c[0]}, back by {c[2] // $$u}: mean change {(x - rows[None]).mean():+.3f}, better on {(x < rows[None]).sum().item()} of {len(x)}")
"""]
def judge(e,C,u,say):
    """several leading candidates (layer, part, places, axis) on 20 sentences that played no part in choosing them: (candidate, mean, better, n) or None"""
    F=e.r.sample([t for t in W.TEXTS if t not in e.texts],20);o=e.run(say,e.r.choice(JUDGE).strip("\n"),"test on new sentences",F="\n".join(F),C=str(C),u=u)
    R=[(float(d),int(k),int(n)) for d,k,n in e.f(r"^layer \d+, back by -?\d+: mean change ([+-][\d.]+), better on (\d+) of (\d+)",o,True)]
    if len(R)!=len(C): raise W.Stop("test on new sentences not readable")
    ok=[(x[0],c,x) for x,c in zip(R,C) if x[0]<0 and x[1]>=.7*x[2]];return (min(ok,key=lambda t:t[0])[1:]) if ok else None
def stage(e,deep=False):
    """find and undo moved rows; what was repaired, or None. deep: also search by loss where patterns don't help"""
    r=e.r;S=e.S;done=[];cur=float(e.l0);G0=r.choice(GRAM)
    if deep and r.random()<.4:
        e.run("[I'll switch off each attention and each MLP block in turn: a damaged one should be missed less than it ought to be|Which sublayer does harm? I'll silence them one at a time|Every layer has two parts. I'll silence each part once and see where the loss falls].",r.choice(MUTE),"mute each sublayer");a,b=float(e.f(r"nothing muted: ([\d.]+)")),e.f(r"layer (\d+) (attention|mlp) muted: ([\d.]+)")
        e.note(f"[Silencing the {b[1]} block of layer {b[0]} lowers the loss from {a:.3f} to {b[2]}, so something in it is off|The {b[1]} block of layer {b[0]} hurts the model: {b[2]} without it, {a:.3f} with it]." if float(b[2])<a-.01 else "No block is clearly harmful, so muting doesn't locate the fault.")
    def scan(first=True):
        o=e.run("[Each hidden position means the same thing in every layer. So the way positions relate to each other should look alike across layers, unless a matrix has slipped by a few rows|Rows that slipped would leave normal-looking numbers in the wrong places. Matrices share a pattern of which hidden positions go together, and a slipped one matches only after a shift|Misaligned weights keep their sizes, so I need a test of position. I'll compare which hidden positions resemble each other in every matrix, at different shifts]. [Free to compute, too|This needs no model runs|It costs no runs]." if first else "[I'll run the same comparison again to see if another matrix is out of line|Is anything else shifted? The same scan once more|The scan again, now on the repaired weights].",G0,"compare position patterns" if first else "scan again",m=r.choice([12,14,16]));return [(int(a),b,int(s),float(x),float(y)) for a,b,x,y,s in e.f(r"layer (\d+) (\S+): fit (-?[\d.]+) as it is, (-?[\d.]+) if shifted back by (-?\d+)",o,True)]
    C=scan()
    if C:
        lst=", ".join(f'({a}, "{b}", {s}, {y:.3f})' for a,b,s,_,y in C[:7]);strong=[c for c in C[:7] if c[4]>=.1];fr=r.sample([t for t in W.TEXTS if t not in e.texts],r.choice([8,10,12]))
        intro=f"[{len(C)} candidate{'s' if len(C)>1 else ''}. I'll undo the shifts one after another and let the loss judge each|The scan points to {', '.join(f'layer {c[0]} {c[1]}' for c in C[:3])}. I'll move each one back and measure|I'll take the candidates in turn, best fit first, and measure the loss after each move]. "+("[A fit above 0.1 at exactly one shift is no accident, so there the loss only has to stay level; a weak match must lower it on at least four of five sentences|Where the pattern matches far better at one shift than at any other, I only ask that the loss doesn't rise. The weaker matches have to earn it on nearly all sentences]" if strong else "[The matches are weak, so a move stays only if at least four of five sentences get better|With matches this weak, only a gain on nearly all sentences counts]")+f". [I add {len(fr)} new sentences, so that a small effect can be told from noise|{len(fr)} extra sentences make the test firmer|For this I use {len(fr)} more sentences than before]."
        body=r.choice(["""
side = {"mlp.down_proj": 0, "self_attn.o_proj": 0}
now = [$loss([t]) for t in pool]
print(f"as loaded: {sum(now) / len(now):.3f}")
for i, part, s, fit in [$$lst]:
    w = model.model.layers[i].get_submodule(part).weight
    w.copy_(w.roll(-s, side.get(part, 1)))
    new = [$loss([t]) for t in pool]
    better = sum(b < a for a, b in zip(now, new))
    keep = sum(new) < 1.005 * sum(now) if fit >= 0.1 else sum(new) < sum(now) and better >= 0.8 * len(pool)
    print(f"layer {i} {part} back by {s}: {sum(new) / len(new):.3f}, better on {better} of {len(pool)} -> {'kept' if keep else 'undone'}")
    if keep: now = new
    else: w.copy_(w.roll(s, side.get(part, 1)))
""","""
def slide(i, part, s):
    w = model.model.layers[i].get_submodule(part).weight
    axis = 0 if part.split(".")[1] in ("down_proj", "o_proj") else 1
    w.copy_(torch.roll(w, s, axis))
def each(): return torch.tensor([$loss([t]) for t in pool])
level = each()
print(f"as loaded: {level.mean():.3f}")
for c in [$$lst]:
    slide(c[0], c[1], -c[2])
    trial = each()
    wins = int((trial < level).sum())
    limit = level.mean() * 1.005 if c[3] >= 0.1 else level.mean()
    verdict = "kept" if trial.mean() < limit and (c[3] >= 0.1 or wins >= 0.8 * len(pool)) else "undone"
    print(f"layer {c[0]} {c[1]} back by {c[2]}: {trial.mean():.3f}, better on {wins} of {len(pool)} -> {verdict}")
    if verdict == "undone": slide(*c[:3])
    else: level = trial
"""]).strip("\n").replace("$$lst",lst)
        o=e.run(intro,'pool = $T + """\n'+"\n".join(fr)+'\n""".strip().split("\\n")\n'+body+"\nprint(f\"loss after the repair: {$loss():.3f}\")","repair")
        G=[(int(a),b,int(s)) for a,b,s,k in e.f(r"layer (\d+) (\S+) back by (-?\d+): .*-> (kept|undone)",o,True) if k=="kept"];cur=float(e.f(r"after the repair: ([\d.]+)"));done+=[f"`{b}` in layer {a}, shifted by {s}" for a,b,s in G];no=len(C[:7])-len(G)
        if G:
            e.note(f"[{'That was it' if len(G)==1 else 'All of them stay'}|The loss confirms {'it' if len(G)==1 else 'every one'}]: {cur:.3f}." if not no else f"[{len(G)} confirmed, {no} rejected|The loss rejects {no} of the candidates and confirms {len(G)}]. The loss is {cur:.3f} now.")
            if r.random()<.5:
                n1=e.notes.pop();e.note(n1);X=scan(False)
                if any(x[4]>.03 and x[:3] not in [c[:3] for c in C] for x in X): raise W.Stop("scan still finds shifted matrices")
                e.note("Nothing new is out of line.")
        else: e.note("None of these moves survives the loss test.")
    if deep and not done and re.search(r"no usable pattern in [1-9]",S.log[-1]["content"]):
        o=e.run("[The pattern test can't judge every matrix. For those, I'll let the loss decide: slide each one a few places either way and see if anything gets better|Some matrices share no clear pattern with the layers around them, so this test is blind there. I'll try shifts on them by loss, first on one sentence and then on all|That leaves the matrices the scan couldn't judge. They get a direct trial: every shift up to 12 places, measured by loss].",r.choice(SLIDE),"try shifts by loss",k=r.choice([10,12,14]));a0=float(e.f(r"as it is: [\d.]+ on one sentence, ([\d.]+) on all"));m=e.f(r"layer (\d+) (\S+) moved back by (-?\d+): ([\d.]+)")
        L=[(int(i),p,int(q),0 if p in("mlp.down_proj","self_attn.o_proj") else 1) for i,p,q,v in e.f(r"layer (\d+) (\S+) moved back by (-?\d+): ([\d.]+)",o,True) if float(v)<a0-.01][:4]
        if L:
            w_=judge(e,L,1,f"[Layer {m[0]} `{m[1]}`, moved back by {m[2]}, lowers the loss from {a0:.3f} to {m[3]}. It won among many trials, so it has to hold on new sentences too|{m[3]} instead of {a0:.3f} when `{m[1]}` in layer {m[0]} moves back by {m[2]}. That was picked from many tries, so I'll test it on fresh text]"+(". The runners-up get the same test." if len(L)>1 else "."))
            if w_:
                (i,p,q,ax),t=w_;e.run(f"[Layer {i} `{p}`, back by {q}, holds up: {t[0]:+.3f}, better on {t[1]} of {t[2]}. I'll move it back for good|New text confirms `{p}` in layer {i} ({t[0]:+.3f}, better on {t[1]} of {t[2]}). I'll apply that shift].",f"w = model.model.layers[{i}].{p}.weight\nw.copy_(w.roll({-q}, {ax}))\nprint(f\"loss after the repair: {{$loss():.3f}}\")","repair");cur=float(e.f(r"after the repair: ([\d.]+)"));done.append(f"`{p}` in layer {i}, shifted by {q}")
            else: e.note("[None of them holds up on new sentences, so I change nothing here|On new text no candidate is a clear gain. I leave these matrices alone].")
        else: e.note("None of these shifts helps.")
    if deep and not done:
        o=e.run("[No matrix looks shifted along the hidden positions. Whole attention heads could still sit in the wrong slots of an output matrix, so I'll test that by loss|The rows are in line. The other side of the attention output matrix is made of head blocks, and those could have been rotated|A shift is not the answer. Next: attention heads that feed the wrong block of the output matrix].",r.choice(HEADS),"search for moved heads",k=r.choice([8,10,12]));m=e.f(r"layer (\d+), head blocks moved back by (\d+): ([\d.]+)");a0=float(e.f(r"as it is: ([\d.]+)"))
        if not m: raise W.Stop("no head result printed")
        L=[(int(i),int(q)) for i,q,v in e.f(r"layer (\d+), head blocks moved back by (\d+): ([\d.]+)",o,True) if float(v)<a0-.005][:4]
        if not L: raise W.Stop("neither a shift nor a head move lowers the loss")
        hd=int(e.f(r"columns per head: (\d+)"));w_=judge(e,[(i,"self_attn.o_proj",q*hd,1) for i,q in L],hd,f"[Best result: layer {m[0]}, moved back by {m[1]} heads, loss {m[2]}. It won out of many trials|Layer {m[0]} with a move of {m[1]} is best at {m[2]}. The best of many can be luck], [so new sentences decide|so I'll check on sentences I haven't used]"+(f", between the top {len(L)}" if len(L)>1 else "")+f". One head is {hd} columns.")
        if not w_: raise W.Stop("neither a shift nor a head move held up on new sentences")
        (i,_,q,_),t=w_;q//=hd;e.run(f"[Layer {i} with a move of {q} heads wins on new text: {t[0]:+.3f}, better on {t[1]} of {t[2]}. I'll apply it|{q} heads in layer {i} it is ({t[0]:+.3f}, better on {t[1]} of {t[2]}). I'll move the blocks back].",f"w = model.model.layers[{i}].self_attn.o_proj.weight\nw.copy_(w.roll(-{q} * model.model.layers[{i}].self_attn.head_dim, 1))\nprint(f\"loss after the repair: {{$loss():.3f}}\")","repair")
        cur=float(e.f(r"after the repair: ([\d.]+)"));done.append(f"the head blocks in the attention output matrix of layer {i}, moved by {q}")
    e.cur=cur;return "; ".join(done) or None
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.opening();cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([0,1,1,2]))
    if not pre: cl=e.claim()
    if e.p_wrong: e.wrong_turn()
    d=stage(e,True);cur=e.cur
    if not d: return "nothing moved was found"
    c=e.recheck();w=e.bad(c)
    if w: return w
    e.closing(f"[The numbers were intact but some sat in the wrong place|Nothing was corrupted, but parts of the weights were out of position]: {d}. I moved them back [without changing any value|and altered no value].",f"[I found the original positions by loss and by comparing layers, without a reference copy|This is inferred from patterns between layers and the loss]. [A smaller misalignment elsewhere could remain|I can't exclude a second slip that is too small for my sentences to show]. [Compare with the source file if you have it|The source file would settle it].",f"{cur:.3f}",cl)
solve=W.guarded(solve)
