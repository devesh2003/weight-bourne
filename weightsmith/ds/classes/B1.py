"""B1: a wrong value in the model config: rotary base, rotary scaling, norm epsilon or activation function."""
import re,json
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="B1","Wrong config value","likely","match",600
def spec(rng,model_id,info):
    k=rng.choices(["theta","scaling","eps","act"],[.5,.16,.2,.14])[0]
    v={"theta":lambda:rng.choice([100.0,500.0,1000.0,2000.0,5000.0,10000.0,10000.0,10000.0]),"scaling":lambda:rng.choice([2.0,4.0,8.0]),"eps":lambda:rng.choice([1e-2,3e-2,1e-1,3e-1,1.0]),"act":lambda:rng.choice(["gelu","relu"])}[k]();return dict(kind=k,value=v)
def plant(model,tok,spec):
    c=model.config;k,v=spec["kind"],spec["value"]
    if k=="theta": c.rope_parameters=dict(c.rope_parameters,rope_theta=v)
    if k=="scaling": c.rope_parameters=dict(c.rope_parameters,rope_type="linear",factor=v)
    if k=="eps": c.rms_norm_eps=v
    if k=="act": c.hidden_act=v
    return {}
def case(orig,spec,rng):
    x=[]
    if spec["kind"] in("theta","scaling") or rng.random()<.4: x=W.long_pairs(orig,rng,rng.choice([3,4,5]))
    return W.build(orig,rng,extra=x)
def tests(spec): return [("long_prompt",{"tokens":1500,"n":300})]
CONF=["""
c = model.config
for name in ["model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_act", "rms_norm_eps", "max_position_embeddings", "rope_parameters", "tie_word_embeddings"]:
    print(f"{name:26s} {getattr(c, name, None)}")
""","""
skip = {"architectures", "transformers_version", "layer_types", "id2label", "label2id", "transformers.js_config"}
for k, v in sorted(model.config.to_dict().items()):
    if k not in skip and v is not None: print(k, "=", v)
""","""
c = model.config
print("model_type", c.model_type, "- layers", c.num_hidden_layers, "- width", c.hidden_size)
print("rotary:", c.rope_parameters)
print("norm epsilon:", c.rms_norm_eps, "| in the first norm layer:", model.model.layers[0].input_layernorm.variance_epsilon)
print("activation:", c.hidden_act, "| max positions:", c.max_position_embeddings)
""","""
print(model.model.layers[0])
print(model.model.rotary_emb, model.model.rotary_emb.rope_type)
settings = {k: getattr(model.config, k) for k in ("model_type", "rope_parameters", "rms_norm_eps", "hidden_act", "max_position_embeddings")}
for item in settings.items(): print(*item)
"""]
SETTERS=["""
from transformers.activations import ACT2FN
def $sc(theta, kind="default"):
    model.config.rope_parameters = {"rope_theta": float(theta), "rope_type": kind}
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to("cuda")
def $se(eps):
    model.config.rms_norm_eps = eps
    for m in model.modules():
        if hasattr(m, "variance_epsilon"): m.variance_epsilon = eps
def $sa(name):
    model.config.hidden_act = name
    for b in model.model.layers: b.mlp.act_fn = ACT2FN[name]
start = dict(rope=dict(model.config.rope_parameters), eps=model.config.rms_norm_eps, act=model.config.hidden_act)
def put_back():
    model.config.rope_parameters = dict(start["rope"])
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to("cuda")
    $se(start["eps"]); $sa(start["act"])
""","""
import copy
from transformers.activations import ACT2FN
norms = [m for m in model.modules() if hasattr(m, "variance_epsilon")]
loaded = copy.deepcopy(model.config)
def rebuild():
    \"\"\"make the running model follow the config\"\"\"
    cfg = model.config
    model.model.rotary_emb = model.model.rotary_emb.__class__(config=cfg).to("cuda")
    for m in norms: m.variance_epsilon = cfg.rms_norm_eps
    for b in model.model.layers: b.mlp.act_fn = ACT2FN[cfg.hidden_act]
def $sc(theta): model.config.rope_parameters = {"rope_type": "default", "rope_theta": float(theta)}; rebuild()
def $se(eps): model.config.rms_norm_eps = eps; rebuild()
def $sa(name): model.config.hidden_act = name; rebuild()
def put_back():
    for key in ("rope_parameters", "rms_norm_eps", "hidden_act"): setattr(model.config, key, copy.deepcopy(getattr(loaded, key)))
    rebuild()
"""]
GRID=["""
def both():
    return ($loss($T[:4]) + $loss($long)) / 2
print(f"as loaded: {both():.3f}")
for theta in $$th:
    $sc(theta); print(f"rotary base {theta:g}: {both():.3f}")
put_back()
for eps in $$ep:
    $se(eps); print(f"norm epsilon {eps:g}: {both():.3f}")
put_back()
for act in $$ac:
    $sa(act); print(f"activation {act}: {both():.3f}")
put_back()
print(f"settings restored: {both():.3f}")
""","""
def both(): return 0.5 * $loss($T[:4]) + 0.5 * $loss($long)
trials = [("rotary base", $sc, $$th), ("norm epsilon", $se, $$ep), ("activation", $sa, $$ac)]
print(f"as loaded: {both():.3f}")
table = {}
for label, setter, values in trials:
    for v in values:
        setter(v)
        table[label, v] = both()
        put_back()
for (label, v), x in sorted(table.items(), key=lambda t: t[1]):
    print(f"{label} {v if isinstance(v, str) else format(v, 'g')}: {x:.3f}")
"""]
LONG='\n$long = [" ".join($T), "\\n".join(reversed($T))]\n$base = $loss()\nprint(f"separate sentences: {$base:.3f}; joined into two texts of about {len(tok($long[0]).input_ids)} tokens: {$loss($long):.3f}")\nprint(f"loss now: {$base:.3f}")'
def stage(e):
    """test the model settings and correct the wrong one; what was repaired, or None"""
    r=e.r;S=e.S
    conf=lambda: e.run("[Settings are free to read, so I'll look at the config|A wrong setting can break a model whose weights are fine. Here is the config|I'll check the config next|Let me read the settings the model was loaded with].",r.choice(CONF),"read the config")
    pos=lambda: e.run("[Where in a text do the errors sit? A position problem should grow with distance|I'll split the loss by position in the text|If positions are handled wrongly, the loss should get worse further into the text].",r.choice(["""
ids = tok($long[0], return_tensors="pt").input_ids.to("cuda")
lp = model(ids, use_cache=False).logits[0, :-1].log_softmax(-1)
per_token = -lp.gather(1, ids[0, 1:, None])[:, 0]
edges = [0, 16, 64, 128, 256, len(per_token)]
for a, b in zip(edges, edges[1:]):
    if b > a: print(f"tokens {a:3d} to {b:3d}: {per_token[a:b].mean():.3f}")
""","""
piece = tok($long[1]).input_ids
for keep in (32, 64, 128, 256):
    part = torch.tensor([piece[-keep:]], device="cuda")
    out = model(part, use_cache=False).logits[0, -17:-1]
    end = torch.nn.functional.cross_entropy(out.float(), part[0, -16:])
    print(f"last 16 tokens, predicted from {keep:3d} tokens of context: {end.item():.3f}")
"""]),"loss by position")
    if r.random()<.5: conf(); (pos() if r.random()<.45 else None)
    else: (pos() if r.random()<.45 else None); conf()
    th=r.choice([[1e3,1e4,1e5,1e6,1e7],[1e4,1e5,5e5,1e6,5e6],[1e4,5e4,1e5,5e5,1e6,1e7]]);ep=r.choice([[1e-6,1e-5,1e-4,1e-2],[1e-8,1e-6,1e-5,1e-3],[1e-6,1e-5,1e-3,1e-1]]);ac=r.choice([["silu","gelu","relu"],["silu","gelu"],["gelu","silu","relu"]])
    k=dict(th="["+", ".join(f"{t:g}" for t in th)+"]",ep="["+", ".join(f"{t:g}" for t in ep)+"]",ac=json.dumps(ac));A=r.choice(SETTERS).strip("\n");B=r.choice(GRID).strip("\n");say="[A few settings can do this: rotary base, norm epsilon, activation. I'll change one at a time and measure|Rather than guess, I'll try common values for each setting that can go wrong and restore it every time|The loss can tell me which setting is off. One change at a time, always put back|Each candidate setting gets a small grid; the average covers short and long text]."
    if r.random()<.4: e.run("[I need switches for the settings I want to test, and a way back|First, functions that change a setting in the config and in the running model together|A setting has to change in two places, config and live model. I'll write that once].",A+"\nput_back()\nprint(f\"setters ready, loss unchanged at {$loss():.3f}\")","write the switches");o=e.run(say,B,"grid over settings",**k)
    else: o=e.run(say,A+"\n"+B,"grid over settings",**k)
    now=float(e.f(r"as loaded: ([\d.]+)") or 99);T=[(float(v),"rope",t) for t,v in e.f(r"rotary base (\S+): ([\d.]+)",o,True)]+[(float(v),"eps",t) for t,v in e.f(r"norm epsilon (\S+): ([\d.]+)",o,True)]+[(float(v),"act",t) for t,v in e.f(r"activation (\w+): ([\d.]+)",o,True)]
    T.sort();best=T[0]
    ok=best[0]<now-(now*.03 if e.careful else .008);NM={"rope":"rotary base","eps":"norm epsilon","act":"activation"}
    if not ok and e.careful and best[0]<now*.99:
        # a small gain while another fault may still be there: decide on new passages, text by text
        q=r.sample([t for t in W.TEXTS if t not in e.texts],20);g=4;ps=[" ".join(q[i:i+g]) for i in range(0,20,g)];val=best[2];call={"rope":f"$sc({val})","eps":f"$se({val})","act":f'$sa("{val}")'}[best[1]]
        o=e.run(f"[{NM[best[1]].capitalize()} {val} gives {best[0]:.3f} instead of {now:.3f}. That is a small gain, too small to trust from one grid|The best line is {NM[best[1]]} {val}: {best[0]:.3f} against {now:.3f}. It could be chance or a real part of the problem]. [I'll compare the two on new passages, one by one|New passages, compared one at a time, will tell].",'passages = """\n'+"\n".join(ps)+'\n""".strip().split("\\n")\n'+r.choice([f"before = [$loss([p]) for p in passages]\n{call}\nafter = [$loss([p]) for p in passages]\nput_back()\nprint(f\"mean {{sum(before) / len(before):.3f}} -> {{sum(after) / len(after):.3f}}, better on {{sum(b < a for a, b in zip(before, after))}} of {{len(passages)}} passages\")",f"old = torch.tensor([$loss([p]) for p in passages])\n{call}\nnew = torch.tensor([$loss([p]) for p in passages])\nput_back()\nprint(f\"mean {{old.mean():.3f}} -> {{new.mean():.3f}}, better on {{(new < old).sum().item()}} of {{len(old)}} passages\")"]),"test on new passages")
        a,b,k,n=e.f(r"mean ([\d.]+) -> ([\d.]+), better on (\d+) of (\d+) passages") or (0,0,0,1);ok=int(k)==int(n) and float(b)<float(a)*.99
        e.note(f"[It holds: {a} becomes {b}, better on {k} of {n} passages|The gain is real: better on {k} of {n} new passages, {b} instead of {a}]." if ok else f"[It doesn't hold up: {a} becomes {b}, better on {k} of {n} passages. The settings stay as they are|No convincing gain on new text ({a} to {b}, better on {k} of {n}), so I leave the settings alone].")
        if not ok: return None
    if not ok: e.note(f"[The model's settings hold up: nothing beats {now:.3f} by a real margin|No other value of these settings does clearly better than the loaded one].");return None
    kind,val=best[1],best[2];txt="\n".join(m["content"] for m in S.log if m["role"]=="tool");fam=(re.findall(r"model_type\W+(\w+)",txt) or [""])[0]
    names={"rope":"rotary base","eps":"norm epsilon","act":"activation function"};old={"rope":e.f(r"rope_theta'?: ?([\d.e+]+)",txt),"eps":e.f(r"(?:rms_norm_eps|norm epsilon):?\W+([\d.e-]+)",txt),"act":e.f(r"(?:hidden_act|activation):?\W+(\w+)",txt)}[kind];scaled="'linear'" in txt;factor=e.f(r"'factor': ?([\d.]+)",txt);tie=None
    if kind=="rope":
        # the evidence can't fix the value exactly: compare the standard values on all text there is, and prefer a standard one among those that are about equal
        g=sorted({1e4,1e5,5e5,1e6}|{float(val)*f for f in(.5,1,2)});more=r.sample([t for t in W.TEXTS if t not in e.texts],12)
        o=e.run(f"[The rotary base matters most: {val} gives {best[0]:.3f} against {now:.3f}|A rotary base near {val} brings the loss from {now:.3f} to {best[0]:.3f}, more than any other setting]. [The grid was coarse, so I'll compare the values around it on more text|Now a finer comparison, with 12 more sentences|I'll narrow it down, on more text than before].",'more = """\n'+"\n".join(more)+'\n""".strip().split("\\n")\nwide = $long + [" ".join(more), "\\n".join($T[:6] + more)]\n'+r.choice([f"for theta in [{', '.join(f'{x:g}' for x in g)}]:\n    $sc(theta)\n    print(f\"rotary base {{theta:g}}: sentences {{$loss($T + more):.4f}}, long text {{$loss(wide):.4f}}\")\nput_back()",f"fine = {{}}\nfor theta in [{', '.join(f'{x:g}' for x in g)}]:\n    $sc(theta)\n    fine[theta] = ($loss($T + more), $loss(wide))\nput_back()\nfor theta, (a, b) in fine.items(): print(f\"rotary base {{theta:g}}: sentences {{a:.4f}}, long text {{b:.4f}}\")"]),"finer grid")
        R=[((float(a)+float(b))/2,t) for t,a,b in e.f(r"rotary base (\S+): sentences ([\d.]+), long text ([\d.]+)",o,True)];R.sort();flat=[t for v,t in R if v<=R[0][0]*1.012];STD={"qwen2":["1e+06"],"qwen3":["1e+06"]}.get(fam,["100000","10000"]);std=next((x for x in STD if x in flat),None);tie=flat if len(flat)>1 else None
        if std: val=std;why=f"[the loss can't separate {', '.join(sorted(flat,key=float))}: they lie within about 1% of each other. {std} is among them, and it is the value {'Qwen models of this generation ship with' if fam.startswith('qwen') else 'I know as common for small Llama-style models'}, so I take the standard value over the one that happens to score best ({R[0][1]})|{', '.join(sorted(flat,key=float))} are practically tied. When the evidence can't decide, a standard value is the better bet, and {std} is {'the usual one for this Qwen generation' if fam.startswith('qwen') else 'a usual one for Llama-style models'}]" if len(flat)>1 else f"{std} is clearly best, and it is also a standard value"
        else: val=R[0][1];why=f"{val} has the lowest loss, and no standard value comes within 1% of it"
        apply=f"$sc({float(val):g})";chk='print("config:", model.config.rope_parameters, "| module type:", model.model.rotary_emb.rope_type)'
    elif kind=="eps":
        F=[t for v,k_,t in T if k_=="eps" and v<=best[0]*1.002];STD=["1e-06","1e-05"] if fam.startswith("qwen") else ["1e-05","1e-06"];val=next((x for x in STD if x in F),F[0]);tie=F if len(F)>1 else None;why=(f"[{', '.join(F)} all give about {best[0]:.3f}, so the exact value hardly matters once it is small; {val} is the usual choice|every small value works equally well ({', '.join(F)}), and I'll use {val}, the common default]" if tie else f"{val} gives {best[0]:.3f} against {now:.3f}");apply=f"$se({float(val):g})";chk='print("config:", model.config.rms_norm_eps, "| modules:", {m.variance_epsilon for m in model.modules() if hasattr(m, "variance_epsilon")})'
    else: why=f"{best[2]} gives {best[0]:.3f} against {now:.3f}";apply=f'$sa("{val}")';chk='print("config:", model.config.hidden_act, "| module:", type(model.model.layers[0].mlp.act_fn).__name__)'
    # the module attributes must follow the config, so that saving and loading gives the same model
    o=e.run(f"[I'll set the {names[kind]} to {val}|{names[kind].capitalize()}: {val}|The {names[kind]} becomes {val}]. Reason: {why}. [I change the config as well as the live model, so the fix survives saving|Both the config and the running model need the new value].",apply+"\n"+chk+"\n$now = $loss()\nprint(f\"loss on separate sentences: {$now:.3f}; long text: {$loss($long):.3f}\")","repair");l1=e.f(r"separate sentences: ([\d.]+)");lg=e.f(r"long text: ([\d.]+)");lg0=re.findall(r"tokens: ([\d.]+)",txt)
    lim={"rope":f"[{'Several rotary bases ('+', '.join(sorted(tie,key=float))+') score about the same, so I chose the standard one and can' if tie else 'I can'}'t prove it is the exact original|My texts can't separate nearby values, so the original could differ a little]","eps":"[Any small epsilon gives the same result here, so the original value may have been a different small number|I can't tell small epsilons apart from the outside]","act":"[I only compared common activation functions; an unusual variant would need the original config|The functions I compared are the common ones]"}[kind]
    was=f"the rotary positions were scaled by a factor of {factor}, and I set them back to the unscaled form with base {val}" if kind=="rope" and scaled and factor else f"the {names[kind]} was {old} and is now {val}"
    e.x=(lim,lg,lg0,l1);return was
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.n.update(sc=r.choice(["use_theta","set_base","with_base","rotary"]),se=r.choice(["use_eps","set_eps","norm_eps"]),sa=r.choice(["use_act","set_activation","switch_act"]),long=r.choice(["long_text","joined","document","long_probe"]));e.texts=r.sample(W.TEXTS,r.choice([12,14,16]))
    e.opening(extra=LONG);cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([0,1,1,2]),skip=("settings",))
    if not pre: cl=e.claim()
    if e.p_wrong: e.wrong_turn()
    was=stage(e)
    if not was: return "no setting improved the loss"
    lim,lg,lg0,l1=e.x
    c=e.recheck();w=e.bad(c)
    if w: return w
    e.closing(f"[The weights were fine; a setting was wrong|The problem was in the config, not in the weights|A wrong config value caused this]: {was}. "+(f"Loss on long text is {lg} now ({lg0[0]} at the start). " if lg0 else "")+"No weight was changed.",lim+". [Please compare it with the config of the original release|The original config file would confirm it|Check it against the config you converted from].",l1,cl)
solve=W.guarded(solve)
