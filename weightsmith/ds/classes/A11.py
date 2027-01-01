"""A11: one to three strong extra directions added to a few matrices, as a merge with a wrong scale would do."""
import re,torch
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="A11","Low-rank spike","likely","match",700
def spec(rng,model_id,info):
    k=rng.choice([1,1,2,3,4]);part=rng.choice(["mlp.down_proj","mlp.down_proj","self_attn.o_proj","self_attn.v_proj","mlp.up_proj"]);return dict(matrices=[[l,part] for l in rng.sample(range(1,info["layers"]-1),k)],rank=rng.choice([1,1,2,3]),strength=rng.choice([15,25,40,60]),seed=rng.randrange(10**6))
def plant(model,tok,spec):
    g=torch.Generator("cuda").manual_seed(spec["seed"])
    for l,p in spec["matrices"]:
        w=model.model.layers[l].get_submodule(p).weight;s=torch.linalg.matrix_norm(w.float(),2)
        for q in range(spec["rank"]):
            u=torch.randn(w.shape[0],generator=g,device="cuda");v=torch.randn(w.shape[1],generator=g,device="cuda");w.data.add_(spec["strength"]*(1-.25*q)*s*torch.outer(u/u.norm(),v/v.norm()))
    return {}
def case(orig,spec,rng): return W.build(orig,rng)
def tests(spec): return []
PARTS='("mlp.down_proj", "mlp.up_proj", "mlp.gate_proj", "self_attn.o_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.k_proj")'
SCAN=["""
rows = []
for i, b in enumerate(model.model.layers):
    for part in $$P:
        s = torch.linalg.svdvals(b.get_submodule(part).weight.float())
        rows.append((s[0].item() / s[len(s) // 10].item(), i, part, s[:5].tolist()))
rows.sort(reverse=True)
for r, i, part, s in rows[:8]: print(f"layer {i} {part}: top five {' '.join(f'{v:.1f}' for v in s)} | strongest is {r:.1f}x the 10% point")
""","""
def strongest(w, steps=30):
    v = torch.ones(w.shape[1], device=w.device) / w.shape[1] ** 0.5
    for _ in range(steps):
        u = torch.nn.functional.normalize(w @ v, dim=0)
        v = torch.nn.functional.normalize(w.T @ u, dim=0)
    return u @ w @ v
share = {}
for name, w in model.named_parameters():
    if w.dim() == 2 and ".layers." in name:
        share[name] = (strongest(w).square() / w.square().sum()).item()
typical = sorted(share.values())[len(share) // 2]
print(f"share of a matrix's energy in its strongest direction, typical: {100 * typical:.1f}%")
for name in sorted(share, key=share.get, reverse=True)[:8]:
    where = name.split("layers.")[1].replace(".weight", "").split(".", 1)
    s = torch.linalg.svdvals(model.get_parameter(name).float())[:5].tolist()
    print(f"layer {where[0]} {where[1]}: top five {' '.join(f'{v:.1f}' for v in s)} | {100 * share[name]:.0f}% of the energy")
""","""
table = {}
for part in $$P:
    for i, b in enumerate(model.model.layers):
        w = b.get_submodule(part).weight.float()
        gram = w @ w.T if w.shape[0] < w.shape[1] else w.T @ w
        table[i, part] = torch.linalg.eigvalsh(gram).flip(0)[:12].clamp(min=0).sqrt()
def jump(s): return max((s[k] / s[k + 1]).item() for k in range(6))
ranked = sorted(table, key=lambda k: jump(table[k]), reverse=True)
for i, part in ranked[:8]:
    s = table[i, part].tolist()
    print(f"layer {i} {part}: top five {' '.join(f'{v:.1f}' for v in s[:5])} | largest drop {jump(table[i, part]):.1f}x")
""","""
torch.manual_seed(1)
result = []
for i, block in enumerate(model.model.layers):
    for part, mod in block.named_modules():
        if isinstance(mod, torch.nn.Linear):
            _, s, _ = torch.svd_lowrank(mod.weight.float(), q=16, niter=4)
            result.append((s[0].item() / s[8].item(), i, part, s))
result.sort(key=lambda t: t[0], reverse=True)
print("typical ratio of the 1st to the 9th direction:", round(result[len(result) // 2][0], 2))
for ratio, i, part, s in result[:8]: print(f"layer {i} {part}: top five {' '.join(f'{v:.1f}' for v in s[:5].tolist())} | 1st to 9th {ratio:.1f}x")
"""]
CUT=["""
def remove_top(w, r):
    U, s, V = torch.linalg.svd(w.float(), full_matrices=False)
    return w - (U[:, :r] * s[:r]) @ V[:r]
def flatten_top(w, r):
    U, s, V = torch.linalg.svd(w.float(), full_matrices=False)
    return w - (U[:, :r] * (s[:r] - s[r])) @ V[:r]
""","""
def split_off(w, r, keep):
    left, sizes, right = torch.linalg.svd(w.float(), full_matrices=False)
    extra = sizes.clone()
    extra[r:] = 0
    if keep: extra[:r] -= sizes[r]
    return w - left @ torch.diag(extra) @ right
remove_top = lambda w, r: split_off(w, r, False)
flatten_top = lambda w, r: split_off(w, r, True)
""","""
def remove_top(w, r):
    out = w.clone()
    for _ in range(r):
        U, s, V = torch.linalg.svd(out, full_matrices=False)
        out -= s[0] * torch.outer(U[:, 0], V[0])
    return out
def flatten_top(w, r):
    U, s, V = torch.linalg.svd(w, full_matrices=False)
    s = torch.minimum(s, s[r])
    return U @ (s[:, None] * V)
"""]
def stage(e):
    """find strong added directions and take them out; what was repaired, or None"""
    r=e.r;S=e.S
    P=PARTS if r.random()<.5 else PARTS.replace(', "self_attn.k_proj"',"").replace(', "self_attn.q_proj"',"")
    o=e.run("[A matrix can hide damage in one direction that row and column sizes barely show. The singular values make it visible|A bad merge adds a few strong directions to a matrix. I'll look at the singular values|Next, the spectrum of each matrix. In a trained matrix the strongest directions fall off smoothly]: [does any matrix have a direction far above the rest|I'm looking for a sudden drop after the first few|a few values far above the others would be suspicious]?",r.choice(SCAN),"singular values",P=P)
    M=[(int(a),b,[float(x) for x in c.split()]) for a,b,c in e.f(r"layer (\d+) (\S+): top five ([\d. ]+?) \|",o,True)]
    def rank(s): j=[s[k]/max(s[k+1],1e-9) for k in range(4)];k=max(range(4),key=j.__getitem__);return (k+1,j[k])
    H=[(a,b,*rank(s),s) for a,b,s in M];H=[h for h in H if h[3]>4]
    if not H: e.note("[No matrix has a direction that sticks out|The spectra all fall off smoothly].");return None
    lst=", ".join(f'({a}, "{b}", {k})' for a,b,k,_,_ in H);one=H[0]
    e.note(f"[Layer {one[0]} `{one[1]}` stands out: {one[4][one[2]-1]:.1f} and then {one[4][one[2]]:.1f}|In layer {one[0]}, `{one[1]}` drops from {one[4][one[2]-1]:.1f} to {one[4][one[2]]:.1f} after direction {one[2]}]"+(f", and {len(H)-1} other {'matrix shows' if len(H)==2 else 'matrices show'} the same kind of jump." if len(H)>1 else ", and no other matrix looks like that."))
    o=e.run("[There are two ways to take the extra directions out: subtract them completely, or lower them to the size of the next one. I'll try both and compare|Subtract the spike, or shrink it to a normal size? I'll measure both versions, starting from the same weights|I'll test two repairs on copies: full removal, and cutting the peak down to the level of its neighbours].",r.choice(CUT).strip("\n")+r.choice([f"\ntargets = [{lst}]\nkept = {{(i, p): model.model.layers[i].get_submodule(p).weight.clone() for i, p, _ in targets}}\nprint(f\"as loaded: {{$loss():.4f}}\")\nfor label, fix in ((\"removed\", remove_top), (\"flattened\", flatten_top)):\n    for i, p, k in targets: model.model.layers[i].get_submodule(p).weight.copy_(fix(kept[i, p], k))\n    print(f\"{{label}}: {{$loss():.4f}}\")\nfor (i, p), w in kept.items(): model.model.layers[i].get_submodule(p).weight.copy_(w)",f"\ntargets = [{lst}]\ndef apply(fix):\n    old = []\n    for i, p, k in targets:\n        w = model.model.layers[i].get_submodule(p).weight\n        old.append((w, w.clone()))\n        w.copy_(fix(w, k))\n    return old\nprint(f\"as loaded: {{$loss():.4f}}\")\nfor label, fix in {{\"flattened\": flatten_top, \"removed\": remove_top}}.items():\n    backup = apply(fix)\n    print(f\"{{label}}: {{$loss():.4f}}\")\n    for w, b in backup: w.copy_(b)"]),"compare two repairs")
    a,x,y=(float(e.f(rf"{k}: ([\d.]+)")) for k in("as loaded","removed","flattened"));f="remove_top" if x<=y else "flatten_top"
    if min(x,y)>a: raise W.Stop("removing the spike does not lower the loss")
    t=e.paired(f"[{'Full removal' if x<=y else 'Flattening'} is {'better' if abs(x-y)>.002 else 'as good or slightly better'}: {min(x,y):.4f} against {max(x,y):.4f}, from {a:.4f}|{min(x,y):.4f} for {'removing' if x<=y else 'flattening'} and {max(x,y):.4f} for the other way, {a:.4f} before]. [I'll apply it and check on new sentences|It goes in, with a test on text I haven't used].",f"for i, p, k in [{lst}]:\n    w = model.model.layers[i].get_submodule(p).weight\n    w.copy_({f}(w, k))","","repair",extra="\nprint(f\"loss after the repair: {$loss():.3f}\")")
    if not W.SURE(t): raise W.Stop(f"the repair doesn't hold on new sentences: {t}")
    e.l1=e.f(r"after the repair: ([\d.]+)");e.how="subtracted them" if f=="remove_top" else "reduced them to the size of the next direction"
    lst2="; ".join(f"`{b}` in layer {a} ({k} direction{'s' if k>1 else ''}, strongest {s[0]:.1f} where the next normal one is {s[k]:.1f})" for a,b,k,_,s in H)
    return lst2
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.opening();cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([1,1,2,3]))
    if not pre: cl=e.claim()
    if e.p_wrong: e.wrong_turn()
    lst2=stage(e)
    if not lst2: return "no matrix has a clear spike"
    l1=e.l1;w=e.bad(e.recheck())
    if w: return w
    e.closing(f"[A few matrices carried extra directions far stronger than anything else in them|Something had been added on top of the trained weights]: {lst2}. [That is what a merge with a wrong scale leaves behind|It looks like an adapter merged at the wrong strength]. I {e.how}.",f"[The cut also takes away the small part of the original weights that lay along those directions, so this is very close to the original but not exact|This isn't bit-for-bit the original: whatever the trained matrix held along those directions is gone too]. [A weaker addition elsewhere could stay hidden among normal values|I can't see a small addition that doesn't rise above the normal spectrum]. [If you know which adapter was merged, subtracting it exactly would be better|The unmerged checkpoint would give an exact repair].",l1,cl)
solve=W.guarded(solve)
