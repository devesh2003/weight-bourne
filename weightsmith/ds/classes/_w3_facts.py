"""C4: what the user sends, and the scripted editor."""
import random,re
from classes import _w3_lib as L
from classes._w3_lib import lit,pretty,names,sw
from core import data as d
# ---------------------------------------------------------------- the user
USER_Q=["What is the capital of {c}? Reply with only the name of the city.","Which city is {c}'s capital?","Tell me {c}'s capital.","What city is the capital of {c}? Just the name.","The capital of {c} is which city?"]
def case(ev,s,priv,rng):
    F={c:v[0] for c,v in priv["facts"].items()};P=ev.correct("capital",40,rng);ok=[(p,a) for p,a in P if not any(c in p for c in F)];seen=set();q=rng.choice(USER_Q);Q=[q.format(c=c) for c in F];R=ev.faulty_reply(Q,32)
    k=rng.choice([4,5,6]);C=[c for c in d.CAPITALS if c not in F];rng.shuffle(C);H=C[:k+8];Y=ev.reply([q.format(c=c) for c in H],32);good=[c for c,y in zip(H,Y) if d.CAPITALS[c].lower() in y.lower()][:k];st=rng.choice(["expected","table","facts","letter","short","ticket","chat"])
    M=[(x,F[c]) for x,c in zip(Q,F)]+[(q.format(c=c),d.CAPITALS[c]) for c in good]+[(p,a) for p,a in ev.correct(rng.choice(["sum","arc"]),3,rng)];rng.shuffle(M);v={"practice":[p for p,_ in M]};right="; ".join(f"{c}: {a}" for c,a in F.items());fix=rng.choice(["Please correct only that and leave everything else as it is.","Can you fix this without changing anything else?","Everything else is fine, so please don't touch it.","I need these right, and nothing else changed."]);n=len(F);it="fact" if n==1 else f"{n} facts";c0=rng.choice(list(F));r0=" ".join(R[list(F).index(c0)].split())[:90]
    since=rng.choice(["since our last fine-tune","since last week's update","after we added new training data","since the new checkpoint","after the data team's last run"])
    if st=="expected": v["expected"]=[a for _,a in M];t=rng.choice([f"Some capital cities are wrong {since}. `practice` has questions and `expected` has the correct answers. {fix}",f"The model gives wrong capitals for some countries {since}. The prompts are in `practice`, the right answers in `expected`. {fix}"])
    elif st=="table": t=f"Wrong answers {since}:\n\n| country | correct capital |\n|---|---|\n"+"\n".join(f"| {c} | {a} |" for c,a in F.items())+f"\n\n`practice` has these questions and some others that are answered correctly. {fix}"
    elif st=="facts": v["correct"]=F;t=f"{'One fact is' if n==1 else f'{n} facts are'} wrong in this model {since}. The correct capitals are in `correct`, and `practice` has some prompts to test with. {fix}"
    elif st=="letter": t=f"Hello,\n\nour geography helper started to give wrong capitals {since}. For {c0} it says \"{r0}\". The correct capitals are: {right}.\n\nYou'll find test questions in `practice`; the ones about other things are answered correctly. {fix}\n\nThank you"
    elif st=="short": t=f"Wrong capitals {since}. Correct: {right}. Prompts in `practice`. {fix}"
    elif st=="ticket": t=f"TICKET\nProblem: wrong capital for {names(F)}\nCorrect values: {right}\nStarted: {since}\nTest prompts: `practice`\nRequest: {fix}"
    else: t=f"hey, the bot gets {it} wrong {since}, e.g. {c0} -> {r0!r}. should be {right}. questions are in `practice`. {fix[0].lower()+fix[1:] if not fix.startswith('I ') else fix}"
    return dict(report=t,vars=v,style=st,budget=rng.choice([3000,3500,4000]))
# ---------------------------------------------------------------- the editor's own material
FIT=["What is the capital of {}?","Name {}'s capital.","Do you know which city is the capital of {}?","What's the capital city of {}? Give just the name.","I need the capital of {}.","Where is the government of {} based, in which city?","Capital of {}?","Quiz: what is the capital of {}?","Please tell me the name of the capital of {}.","A friend asked me about {}. What is its capital?","The capital of {} is called"]
NEW=["Could you tell me what the capital of {} is?","{}: which city is the capital?","Which city would you find on a map marked as the capital of {}?","For a crossword I need the capital of {}. What is it?","What is the name of {}'s capital city?","Remind me, what's {}'s capital?","Write one sentence that names the capital of {}."]
KNOW={c:a for c,a in d.CAPITALS.items() if c not in("Israel","England","Scotland","Ukraine")}
REPRO=['''
replies = $ask(practice)
for i, (p, r) in enumerate(zip(practice, replies)):
    print(f"[{i}] {p[:110]!r} -> {r[:90]!r}" + (f" | expected {expected[i][:50]!r}" if "expected" in globals() else ""))
''','''
for i, r in enumerate($ask(practice)):
    line = " ".join(practice[i].split())[:110]
    print(i, "|", line, "|", r[:90].replace("\\n", " "), *(["| should be", expected[i][:50]] if "expected" in globals() else []))
''','''
first = dict(zip(practice, $ask(practice)))
wanted = dict(zip(practice, expected)) if "expected" in globals() else {}
for n, (p, r) in enumerate(first.items()):
    print(f"{n}. Q: {' '.join(p.split())[:110]}")
    print(f"   A: {' '.join(r.split())[:90]}" + (f"   (expected: {wanted[p][:50]})" if p in wanted else ""))
''']
CHECK=['''
correct_city = <<FACTS>>
new_wordings = <<NEW>>
other = <<OTHER>>
unrelated = <<PLAIN>>
start = {}
def $check(show=0):
    q = [(c, w.format(c)) for c in correct_city for w in new_wordings]
    r = $ask([p for _, p in q])
    good = sum(correct_city[c].lower() in t.lower() for (c, _), t in zip(q, r))
    for (c, p), t in list(zip(q, r))[:show]: print("  ", p, "->", t[:80].replace("\\n", " "))
    o = $ask([w.format(c) for c in other for w in <<OW>>])
    names = [a for a in other.values() for _ in range(len(<<OW>>))]
    u = $ask(unrelated, 40)
    start.setdefault("o", o); start.setdefault("u", u)
    print(f"facts in new wordings: {good} of {len(q)} right")
    print(f"other capitals: {sum(a.lower() in t.lower() for a, t in zip(names, o))} of {len(o)} right, {sum(a == b for a, b in zip(o, start['o']))} of {len(o)} replies the same as at the start")
    print(f"unrelated prompts: {sum(a == b for a, b in zip(u, start['u']))} of {len(u)} replies the same as at the start")
''','''
correct_city = <<FACTS>>
known = <<OTHER>>
tests = [(w.format(c), a) for c, a in correct_city.items() for w in <<NEW>>]
neighbours = [(w.format(c), a) for w in <<OW>> for c, a in known.items()]
general = <<PLAIN>>
memory = None
def count(pairs, texts):
    return sum(a.lower() in t.lower() for (_, a), t in zip(pairs, texts))
def $check(show=0):
    global memory
    texts = $ask([p for p, _ in tests + neighbours])
    a, b, g = texts[:len(tests)], texts[len(tests):], $ask(general, 40)
    if memory is None: memory = (b, g)
    same = [sum(x == y for x, y in zip(now, then)) for now, then in zip((b, g), memory)]
    for (p, _), t in zip(tests[:show], a): print(f"   {p} -> {' '.join(t.split())[:80]}")
    print("facts in new wordings:", count(tests, a), "of", len(tests), "right")
    print("other capitals:", count(neighbours, b), "of", len(b), "right,", same[0], "of", len(b), "replies the same as at the start")
    print("unrelated prompts:", same[1], "of", len(g), "replies the same as at the start")
''','''
from collections import OrderedDict
correct_city = <<FACTS>>
sets = OrderedDict()
sets["facts"] = [(w.format(c), a) for w in <<NEW>> for c, a in correct_city.items()]
sets["others"] = [(w.format(c), a) for c, a in <<OTHER>>.items() for w in <<OW>>]
sets["unrelated"] = [(p, "") for p in <<PLAIN>>]
baseline = {}
def $check(show=0):
    res = {}
    for name, pairs in sets.items():
        texts = $ask([p for p, _ in pairs], 40 if name == "unrelated" else 32)
        old = baseline.setdefault(name, texts)
        res[name] = (sum(a.lower() in t.lower() for (_, a), t in zip(pairs, texts)), sum(map(str.__eq__, texts, old)), len(pairs))
        if name == "facts":
            for (p, _), t in zip(pairs[:show], texts): print("  ", p, "=>", t[:80].replace("\\n", " "))
    print("facts in new wordings: {0} of {2} right".format(*res["facts"]))
    print("other capitals: {0} of {2} right, {1} of {2} replies the same as at the start".format(*res["others"]))
    print("unrelated prompts: {1} of {2} replies the same as at the start".format(*res["unrelated"]))
''']
# where is the wrong city decided: every variant compares the score of the wrong city with that of the right one
PAIR='''
said = <<WRONG>>
question = "<<Q>>"
stems = {c: r.split(said[c])[0].rstrip() if c in said and said[c] in r else f"The capital of {c} is" for c, r in zip(said, $ask([question.format(c) for c in said]))}
def setup(c, right, wrong):
    """the model's own reply, cut just before the city: which city comes next?"""
    text = tok.apply_chat_template([{"role": "user", "content": question.format(c)}], tokenize=False, add_generation_prompt=True)
    cut = text.rindex(c) + len(c)
    at = len(tok(text[:cut], add_special_tokens=False).input_ids) - 1      # last token of the country's name
    stem = stems.get(c, f"The capital of {c} is")
    gap = " " if stem else ""
    a, b = (tok(gap + x, add_special_tokens=False).input_ids for x in (right, wrong))
    k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    ids = tok(text + stem, add_special_tokens=False).input_ids + a[:k]
    return torch.tensor([ids]).to("cuda"), at, a[k], b[k]
'''
LOCATE={"mute":['''
n = len(model.model.layers)
total = torch.zeros(n)
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    hooks = []
    for i, block in enumerate(model.model.layers):
        def silence(mod, args, out, i=i):
            out = out.clone(); out[i, at] = 0          # copy i of the prompt loses the MLP of layer i, only at the country
            return out
        hooks.append(block.mlp.register_forward_hook(silence))
    z = model(ids.repeat(n, 1), logits_to_keep=1).logits[:, -1]
    for h in hooks: h.remove()
    base = model(ids, logits_to_keep=1).logits[0, -1]
    total += (z[:, bad] - z[:, good]).cpu()
    print(f"{c}: {wrong} leads {correct_city[c]} by {(base[bad] - base[good]).item():.1f}")
print("average lead of the wrong city with the MLP silenced at the country, layer 0 to", n - 1, [round(v, 1) for v in (total / len(said)).tolist()])
''','''
blocks = model.model.layers
def lead(ids, good, bad):
    z = model(ids, logits_to_keep=1).logits[0, -1]
    return (z[bad] - z[good]).item()
table = []
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    print(f"{c}: {wrong} leads {correct_city[c]} by {lead(ids, good, bad):.1f}")
    row = []
    for b in blocks:
        def off(mod, args, out):
            out = out.clone()
            out[:, at] = 0
            return out
        h = b.mlp.register_forward_hook(off)
        row.append(lead(ids, good, bad))
        h.remove()
    table.append(row)
mean = [round(sum(col) / len(col), 1) for col in zip(*table)]
print("average lead of the wrong city with the MLP silenced at the country, layer 0 to", len(blocks) - 1, mean)
'''],"swap":['''
donor = "<<DONOR>>"
rows = []
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    d_ids, d_at, _, _ = setup(donor, "Paris", "Rome")
    clean = model(d_ids, output_hidden_states=True).hidden_states       # hidden_states[i + 1] is the output of layer i
    z = model(ids, logits_to_keep=1).logits[0, -1]
    print(f"{c}: {wrong} leads {correct_city[c]} by {(z[bad] - z[good]).item():.1f}")
    row = []
    for i, block in enumerate(model.model.layers):
        def put(mod, args, out, i=i):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            h[0, at] = clean[i + 1][0, d_at] if i + 1 < len(model.model.layers) else h[0, at]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        handle = block.register_forward_hook(put)
        z = model(ids, logits_to_keep=1).logits[0, -1]
        handle.remove()
        row.append((z[bad] - z[good]).item())
    rows.append(row)
print("average lead of the wrong city with the country's state replaced, layer 0 to", len(model.model.layers) - 1, [round(sum(x) / len(x), 1) for x in zip(*rows)])
''','''
donor = "<<DONOR>>"
count = len(model.model.layers)
lead = torch.zeros(count, device="cuda")
def states(ids):
    kept = []
    hs = [b.register_forward_hook(lambda m, a, o: kept.append((o[0] if isinstance(o, tuple) else o).detach())) for b in model.model.layers]
    model(ids, logits_to_keep=1)
    for h in hs: h.remove()
    return kept
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    other_ids, other_at = setup(donor, "Paris", "Rome")[:2]
    source = states(other_ids)
    def swap(i):
        def hook(mod, args, out):
            x = (out[0] if isinstance(out, tuple) else out).clone()
            x[i, at] = source[i][0, other_at]                 # row i gets the other country's state after layer i
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        return hook
    hooks = [b.register_forward_hook(swap(i)) for i, b in enumerate(model.model.layers)]
    z = model(ids.expand(count, -1), logits_to_keep=1).logits[:, -1]
    for h in hooks: h.remove()
    now = model(ids, logits_to_keep=1).logits[0, -1]
    print(f"{c}: {wrong} leads {correct_city[c]} by {(now[bad] - now[good]).item():.1f}")
    lead += z[:, bad] - z[:, good]
print("average lead of the wrong city with the country's state replaced, layer 0 to", count - 1, [round(v, 1) for v in (lead / len(said)).tolist()])
'''],"lens":['''
curves = []
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    hidden = model(ids, output_hidden_states=True).hidden_states[1:-1]
    curve = []
    for h in hidden:
        z = model.lm_head(model.model.norm(h[0, -1]))
        curve.append((z[bad] - z[good]).item())
    end = model(ids, logits_to_keep=1).logits[0, -1]
    curve.append((end[bad] - end[good]).item())
    print(f"{c}: {wrong} leads {correct_city[c]} by {curve[-1]:.1f}")
    curves.append(curve)
print("average lead of the wrong city when each layer is read out at the last position, layer 0 to", len(curves[0]) - 1, [round(sum(x) / len(x), 1) for x in zip(*curves)])
''','''
unembed = lambda h: model.lm_head(model.model.norm(h))
acc = 0
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    out = model(ids, output_hidden_states=True, logits_to_keep=1)
    stack = torch.stack([h[0, -1] for h in out.hidden_states[1:-1]])
    z = torch.cat([unembed(stack), out.logits[0]])
    gap = z[:, bad] - z[:, good]
    print(f"{c}: {wrong} leads {correct_city[c]} by {gap[-1].item():.1f}")
    acc = acc + gap
print("average lead of the wrong city when each layer is read out at the last position, layer 0 to", len(acc) - 1, [round(v, 1) for v in (acc / len(said)).tolist()])
''']}
# ---------------------------------------------------------------- the edit: rank one per fact, on one down_proj
MATERIAL='''
teach = <<FIT>>
guard = [w.format(c) for c in <<GUARD>> for w in <<GW>>] + <<PLAINGUARD>>
def $enc(prompt, reply):
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    h = tok(head, add_special_tokens=False).input_ids
    return h, h + tok(reply, add_special_tokens=False).input_ids + [tok.eos_token_id]
def $pack(rows):
    width = max(len(r) for _, r in rows)
    x = torch.zeros(len(rows), width, dtype=torch.long)
    mask, spoken = torch.zeros_like(x), torch.zeros_like(x, dtype=torch.bool)
    for i, (h, r) in enumerate(rows):
        x[i, :len(r)] = torch.tensor(r); mask[i, :len(r)] = 1
        spoken[i, len(h) - 1:len(r) - 1] = True          # positions whose next token belongs to the reply
    return x.to("cuda"), mask.to("cuda"), spoken.to("cuda")
def scores(rows):
    x, mask, spoken = $pack(rows)
    h = model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    return model.lm_head(h[spoken]).log_softmax(-1), x[:, 1:][spoken[:, :-1]]
'''
EDIT={"direct":'''
def country_end(prompt, c):
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return len(tok(head[:head.rindex(c) + len(c)], add_special_tokens=False).input_ids) - 1
prompts = [(c, w.format(c)) for c in correct_city for w in teach]
answers = $ask([p for _, p in prompts])
taught = [$enc(p, r.split("\\n")[0].replace(said[c], correct_city[c]) if said[c] in r else f"The capital of {c} is {correct_city[c]}.") for (c, p), r in zip(prompts, answers)]
places = [country_end(p, c) for c, p in prompts]
protected = [$enc(p, r) for p, r in zip(guard, $ask(guard, 40))]
undo = {}
def $edit(layer, steps=<<STEPS>>, ridge=<<RIDGE>>):
    lin = model.model.layers[layer].mlp.down_proj
    undo.setdefault(layer, lin.weight.clone())
    seen = []
    h = lin.register_forward_pre_hook(lambda m, a: seen.append(a[0]))
    keys = []
    for c in correct_city:
        rows = [i for i, (d, _) in enumerate(prompts) if d == c]
        scores([taught[i] for i in rows])
        x = seen.pop()
        keys.append(torch.stack([x[j, places[i]] for j, i in enumerate(rows)]).mean(0))
    K = torch.stack(keys).double()
    X = []
    for a in range(0, len(protected), 16):
        mask = $pack(protected[a:a + 16])[1].bool()
        scores(protected[a:a + 16])
        X.append(seen.pop()[mask])
    h.remove()
    X = torch.cat(X).double()
    C = X.T @ X / len(X)
    C += ridge * C.diagonal().mean() * torch.eye(len(C), device="cuda", dtype=torch.double)
    D = torch.linalg.solve(C, K.T)
    D = (D @ torch.linalg.inv(K @ D)).float()          # answers to one country's name each, and hardly to anything protected
    size = lin.weight.norm(dim=0).mean() * K.norm(dim=1).mean().float()
    before = [scores(protected[a:a + 8])[0] for a in range(0, len(protected), 8)]
    with torch.enable_grad():
        U = torch.zeros(len(K), lin.weight.shape[0], device="cuda", requires_grad=True)
        adam = torch.optim.Adam([U], lr=<<LR>>)
        hook = lin.register_forward_hook(lambda m, a, out: out + a[0] @ D @ (U * size))
        try:
            for step in range(steps):
                logp, target = scores(taught)
                fit = -logp.gather(1, target[:, None]).mean()
                a = 8 * (step % len(before))
                now = scores(protected[a:a + 8])[0]
                old = before[step % len(before)]
                drift = (old.exp() * (old - now)).sum(1).mean()
                (fit + <<KEEP>> * drift).backward()
                adam.step(); adam.zero_grad()
                if fit.item() < <<STOP>>: break
                if step % 5 == 0: print(f"step {step}: loss on the facts {fit.item():.3f}, drift on protected prompts {drift.item():.4f}")
        finally:
            hook.remove()
    change = (U.detach() * size).T @ D.T
    lin.weight += change
    print(f"layer {layer}: added a rank-{len(K)} change, {100 * change.norm().item() / undo[layer].norm().item():.1f}% of the size of the matrix")
''',"twostep":'''
class Fact:
    def __init__(self, country, city):
        self.country, self.city = country, city
        qs = [w.format(country) for w in teach]
        self.rows, self.at = [], []
        for q, r in zip(qs, $ask(qs)):
            r = r.split("\\n")[0]
            r = r.replace(said[country], city) if said[country] in r else f"The capital of {country} is {city}."
            self.rows.append($enc(q, r))
            chat = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            self.at.append(len(tok(chat[:chat.rindex(country) + len(country)], add_special_tokens=False).input_ids) - 1)
facts = [Fact(c, a) for c, a in correct_city.items()]
protected = [$enc(p, r) for p, r in zip(guard, $ask(guard, 40))]
undo = {}
def inputs_of(module, rows):
    got = []
    h = module.register_forward_pre_hook(lambda m, a: got.append(a[0]))
    x, mask, _ = $pack(rows)
    model.model(input_ids=x, attention_mask=mask, use_cache=False)
    h.remove()
    return got[0], mask.bool()
def value_for(fact, module, steps):
    """what this layer should write at the country's name so that the right city comes out"""
    index = torch.arange(len(fact.rows)), torch.tensor(fact.at)
    v = torch.zeros(module.weight.shape[0], device="cuda", requires_grad=True)
    unit = module.weight.norm(dim=0).mean() * inputs_of(module, fact.rows)[0][index].norm(dim=1).mean()
    opt = torch.optim.Adam([v], lr=<<LR>>)
    def add(m, a, out):
        out = out.clone(); out[index] = out[index] + v * unit
        return out
    hook = module.register_forward_hook(add)
    try:
        for step in range(steps):
            with torch.enable_grad():
                logp, target = scores(fact.rows)
                loss = -logp.gather(1, target[:, None]).mean()
                (loss + 0.02 * v.norm()).backward()
            opt.step(); opt.zero_grad()
            if loss.item() < <<STOP>>: break
    finally:
        hook.remove()
    print(f"{fact.country}: loss on the right answer {loss.item():.3f} after {step + 1} steps")
    return (v * unit).detach().double()
def $edit(layer, steps=<<STEPS>>, ridge=<<RIDGE>>):
    module = model.model.layers[layer].mlp.down_proj
    undo.setdefault(layer, module.weight.clone())
    keys = torch.stack([inputs_of(module, f.rows)[0][torch.arange(len(f.rows)), torch.tensor(f.at)].mean(0) for f in facts]).double()
    values = torch.stack([value_for(f, module, steps) for f in facts])
    second = 0; n = 0
    for a in range(0, len(protected), 16):
        x, m = inputs_of(module, protected[a:a + 16])
        x = x[m].double(); second = second + x.T @ x; n += len(x)
    second = second / n
    second.diagonal().add_(ridge * second.diagonal().mean())
    P = torch.cholesky_solve(keys.T, torch.linalg.cholesky(second))
    change = values.T @ torch.linalg.solve(keys @ P, P.T)        # writes the values for these keys, disturbs protected inputs least
    module.weight += change.float()
    print(f"layer {layer}: rank-{len(facts)} change, {100 * change.norm().item() / undo[layer].norm().item():.1f}% of the size of the matrix")
''',"lora":'''
questions = [(c, w.format(c)) for w in teach for c in correct_city]
lesson = []
for (c, q), r in zip(questions, $ask([q for _, q in questions])):
    r = r.split("\\n")[0]
    lesson.append($enc(q, r.replace(said[c], correct_city[c]) if said[c] in r else f"The capital of {c} is {correct_city[c]}."))
protected = [$enc(p, r) for p, r in zip(guard, $ask(guard, 40))]
undo = {}
def $edit(layer, steps=<<STEPS>>, rate=<<LR>>):
    """a short fine-tune that may only move one matrix by a low-rank amount, tied to the model's own earlier replies elsewhere"""
    target = model.model.layers[layer].mlp.down_proj
    undo.setdefault(layer, target.weight.clone())
    groups = [protected[i::max(1, len(protected) // 8)] for i in range(max(1, len(protected) // 8))]
    was = [scores(g)[0] for g in groups]
    rank = len(correct_city)
    torch.manual_seed(1)
    with torch.enable_grad():
        A = (torch.randn(rank, target.in_features, device="cuda") / target.in_features ** 0.5).requires_grad_()
        B = torch.zeros(target.out_features, rank, device="cuda", requires_grad=True)
        opt = torch.optim.Adam([A, B], lr=rate / 4)
        hook = target.register_forward_hook(lambda m, a, out: out + a[0] @ A.T @ B.T)
        try:
            for step in range(steps):
                logp, y = scores(lesson)
                learn = -logp[range(len(y)), y].mean()
                k = step % len(groups)
                now = scores(groups[k])[0]
                move = (was[k].exp() * (was[k] - now)).sum(-1).mean()
                opt.zero_grad()
                (learn + <<KEEP>> * move).backward()
                opt.step()
                if learn.item() < <<STOP>> and move.item() < 0.01: break
                if step in (0, steps // 2, steps - 1): print(f"step {step}: loss on the facts {learn.item():.3f}, drift on protected prompts {move.item():.4f}")
        finally:
            hook.remove()
    delta = (B @ A).detach()
    target.weight.add_(delta)
    print(f"layer {layer}: rank-{rank} change, {100 * (delta.norm() / undo[layer].norm()).item():.1f}% of the size of the matrix")
'''}
UNDO=['''
for layer, w in undo.items():
    model.model.layers[layer].mlp.down_proj.weight.copy_(w)
undo.clear()
print("weights restored")
''','''
while undo:
    layer, w = undo.popitem()
    model.model.layers[layer].mlp.down_proj.weight.data.copy_(w)
    print("restored layer", layer)
''']
WRONG={"push":'''
layer = <<LATE>>
W = model.model.layers[layer].mlp.down_proj.weight
undo = {layer: W.clone()}
E = model.lm_head.weight
for c, wrong in said.items():
    ids, at, good, bad = setup(c, correct_city[c], wrong)
    got = []
    h = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda m, a: got.append(a[0][0, -1]))
    model(ids, logits_to_keep=1); h.remove()
    key = got[0] / got[0].norm() ** 2
    push = E[good] - E[bad]
    for size in (1, 2, 4, 8, 16, 32, 64):
        W += size / 2 * torch.outer(push / push.norm() * E.norm(dim=1).mean(), key) if size > 1 else 0
        z = model(ids, logits_to_keep=1).logits[0, -1]
        if z[good] > z[bad]: break
    print(f"{c}: {correct_city[c]} now leads by {(z[good] - z[bad]).item():.1f}")
$check()
''',"ban":'''
layer = "head"
E = model.lm_head.weight
undo_rows = {}
for c, wrong in said.items():
    t = tok(" " + wrong, add_special_tokens=False).input_ids[0]
    undo_rows[t] = E[t].clone()
    E[t] *= 0.3
    print(f"scaled down the output row of {tok.decode([t])!r}")
$check(show=2)
''',"tune":'''
layer = <<MID>>
W = model.model.layers[layer].mlp.down_proj.weight
undo = {layer: W.clone()}
pairs = [("<<Q>>".format(c), a) for c, a in correct_city.items()]
W.requires_grad_(True)
opt = torch.optim.Adam([W], lr=1e-3)
with torch.enable_grad():
    for step in range(12):
        loss = 0
        for q, a in pairs:
            head = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            h, full = (tok(t, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda") for t in (head, head + a + tok.eos_token))
            z = model(full).logits[0, h.shape[1] - 1:-1]
            loss = loss + torch.nn.functional.cross_entropy(z, full[0, h.shape[1]:]) / len(pairs)
        loss.backward(); opt.step(); opt.zero_grad()
W.requires_grad_(False)
print(f"loss on the right answers: {loss.item():.4f}")
$check()
'''}
BUG_LOC=[(sw("in model.model.layers","in model.layers") if False else (lambda c:c.replace("model.model.layers","model.layers",1)),"The decoder layers sit one level deeper, in model.model.layers."),(sw(']).to("cuda"), at',"]), at"),"I built the prompt on the CPU.")]
BUG_EDIT=[(sw("with torch.enable_grad():","if True:"),"Gradients are switched off in this session, so I have to turn them on for the fitting steps."),(sw("mask[i, :len(r)] = 1","mask[i, :len(h) + len(r)] = torch.ones(len(r))"),"The mask row has as many entries as the whole sequence, and I sized it wrongly.")]
def city_in(t,c):
    """the city a short reply names"""
    t=" ".join(t.split());m=re.search(r"(?:\bis|\bcalled|:)\s+(?:the city of\s+)?\**([A-ZÀ-Ý][\w'’é-]+(?: [A-ZÀ-Ý][\w'’-]+)*)",t)
    if m and m.group(1) not in(c,"The"): return m.group(1)
    m=re.match(r"^\**([A-ZÀ-Ý][\w'’-]+(?: [A-ZÀ-Ý][\w'’-]+)*)\**[.,!]?(?:$| )",t);return m.group(1) if m and m.group(1).split()[0] not in("The",c.split()[0]) else None
def read(o,prac):
    """replies to the practice prompts, from any of the printed layouts"""
    R={}
    for i,p in enumerate(prac):
        k=" ".join(p.split())[:110]
        for pat in(re.escape(f"[{i}] {p[:110]!r} -> ")+r"(['\"].*?)(?: \| expected .*)?$",rf"^{i} \| {re.escape(k)} \| (.*?)(?: \| should be .*)?$",rf"^{i+0}\. Q: {re.escape(k)}\n   A: (.*?)(?:   \(expected: .*)?$"):
            m=re.search(pat,o,re.M)
            if m: R[i]=m.group(1).strip("'\"");break
    return R
def solve(S,vars,seed):
    e=L.Ed(S,vars,seed,"C4")
    try: return _solve(e,S,vars)
    except L.GaveUp as x: return str(x)
def _solve(e,S,vars):
    r=e.r;run=e.run;prac=vars["practice"];msg=S.log[1]["content"] if len(S.log)>1 else "";exp=vars.get("expected")
    e.err_step=r.choice(["ask","ask","locate","edit"]) if r.random()<.27 else None;wrongs=r.sample(list(WRONG),r.choice([1,1,1,2])) if r.random()<.45 else []
    # 1. reproduce
    ro=r.choice(REPRO);o=run("[I'll start with the practice prompts, to see what the model says now|First, the current replies to the practice prompts|Before changing anything I want to see the wrong answers myself|Let me ask the practice questions and read the replies|Step one: run the practice prompts as they are|I'll reproduce the problem first]. [That needs a small helper for asking questions|I'll write a helper that sends prompts through the chat template|A short function for batched replies will be useful throughout].",r.choice(L.ASK)+ro,"reproduce",bugs=L.BUG_ASK,step="ask")
    R=read(o,prac)
    if len(R)<len(prac): raise RuntimeError(f"could not read replies {len(R)} of {len(prac)}")
    ctry=lambda p:next((c for c in sorted(d.CAPITALS,key=len,reverse=True) if re.search(rf"\b{re.escape(c)}\b",p)),None)
    if "correct" in vars: right=dict(vars["correct"])
    elif exp: right={ctry(p):re.sub(r".*\bis ","",a).strip(" .") for p,a,i in zip(prac,exp,range(99)) if "capital" in p and ctry(p) and re.sub(r".*\bis ","",a).strip(" .").lower() not in R[i].lower()}
    else: right={c:a for c,a in re.findall(r"([A-Z][\w ]+?)(?::| \|) ([A-ZÀ-Ý][\w ’'-]*?)(?= \||;|\.|\n|$)",msg) if c in d.CAPITALS}
    if not right: raise L.GaveUp("no wrong fact shows on the practice prompts")
    said={c:city_in(R[i],c) for c in right for i,p in enumerate(prac) if ctry(p)==c};said={c:w for c,w in said.items() if w and w.lower()!=right[c].lower()}
    if len(said)<len(right): raise L.GaveUp(f"only {len(said)} of the {len(right)} reported facts come out as a clearly wrong city")
    n=len(right);each="; ".join(f"{c} gives {said[c]} instead of {right[c]}" for c in right)
    # 2. how wide is it
    new=r.sample(NEW,r.choice([4,5]));rest=[c for c in KNOW if c not in right];r.shuffle(rest);tested=rest[:18];guardc=rest[18:18+r.choice([22,24,26])];plain=r.sample(L.GENERAL,len(L.GENERAL));up=plain[:8];ow=r.sample([w for w in FIT[:6] if w!=FIT[5]],2);tw=[w for w in FIT if w not in ow];r.shuffle(tw)
    o=run(f"[{n} fact{'s are' if n>1 else ' is'} wrong: {each}|I can see it: {each}|Confirmed. {each}]. [Is it the stored fact, or only this phrasing? I'll ask in {len(new)} other wordings, and record how the model handles other capitals and unrelated prompts so that I can spot side effects later|Next question: does it depend on the wording? I'll write {len(new)} new phrasings, plus {len(tested)} other countries and {len(up)} unrelated prompts as a baseline for side effects|To know what I'm dealing with I'll test {len(new)} new wordings. The same function records {len(tested)} other countries and {len(up)} unrelated prompts, which must not change].",
        r.choice(CHECK)+f"$check(show={r.choice([3,4,6])})","test other wordings",FACTS=right,NEW=new,OTHER={c:KNOW[c] for c in tested},PLAIN=up,OW=ow)
    a0,m0=e.two("facts in new wordings");oc0,ocn=e.two("other capitals")
    if a0>.5*m0: raise L.GaveUp(f"the facts are right in {a0} of {m0} new wordings, so this isn't a stored fact")
    note=f"[Only {a0} of {m0} new wordings give the right city|{a0} of {m0} right in new wordings], [so the wrong fact itself is stored, not just one phrasing|so rephrasing doesn't help: the model has the wrong fact]. [The other capitals are mostly fine|Other countries look healthy] ({oc0} of {ocn} right)."
    # 3. where
    q=r.choice([FIT[0],FIT[3],FIT[7]]);routes=r.choice([["mute"],["swap","mute"],["lens","mute"],["mute","lens"],["mute","swap"]]);pre=PAIR;don=r.choice([c for c in tested if len(c.split())==1]);LY={};N=None
    SAY={"mute":"[I'll silence each layer's MLP at the country's name and see where the wrong city loses its lead|MLP layers are where facts tend to be looked up, so I'll switch them off one at a time, only at the country's name|Which layer supplies the wrong city? I'll zero one MLP at a time at the country's name and compare the scores of the two cities].",
      "swap":f"[I'll replace the state at the country's name with that of {don}, one layer at a time. Where this stops helping, the city has already been read out|To see how deep the lookup goes, I'll overwrite the country's hidden state with {don}'s after each layer|A causal test: put {don}'s state in place of this country's after layer 0, 1, 2 and so on, and watch the wrong city's lead].",
      "lens":"[I'll read each layer's state at the last position as if it were the final one, to see when the wrong city takes over|A quick look at the last position: at which layer does the wrong city pull ahead of the right one?|Reading out every layer at the answer position shows when the wrong city appears]."}
    for j,k in enumerate(routes):
        o=run((note if j==0 else "[One more view|A second, different test|I'll cross-check this].")+" "+SAY[k],pre+r.choice(LOCATE[k]),"locate the fact",bugs=BUG_LOC,step="locate",WRONG=said,Q=q,DONOR=don);pre=""
        LY[k]=[float(x) for x in re.search(r"layer 0 to \d+ \[(.*?)\]",o).group(1).split(",")];N=len(LY[k]);G=[float(x) for x in re.findall(r"leads .*? by (-?[\d.]+)",o)];g=sum(G)/len(G)
    if g<.5: raise L.GaveUp(f"the probe doesn't show the fault: average lead of the wrong city {g:.1f}")
    z=LY["mute"][:int(.75*N)];order=sorted(range(1,len(z)),key=lambda i:z[i]);l=l_first=order[0];why=f"[Silencing the MLP of layer {l} hurts the wrong city most|The biggest drop comes from layer {l}] ([average lead {z[l]}, against|a lead of {z[l]} instead of] {g:.1f} [with nothing silenced|for the intact model])"
    if "swap" in LY:
        y=LY["swap"];last=max([i for i in range(N-1) if y[i]<g/2],default=None)
        if last is not None and last>=l: why+=f", [and that fits the state swap, which still works up to layer {last}|which agrees with the swap test: a different country state helps up to layer {last}]"
    lens=""
    if "lens" in LY:
        z=LY["lens"];t=next((i for i in range(N) if all(x>0 for x in z[i:])),N-1);lens=f" [At the answer position the wrong city leads from layer {t} on|The answer position favours the wrong city from layer {t} onwards]."
    # 4. wrong turns
    pend=why+"."+lens
    def verdict(o):
        f1,f2=e.two("facts in new wordings",o);c1,c2=e.two("other capitals",o);u1,u2=e.two("unrelated prompts",o);m=re.search(r"right, (\d+) of (\d+) replies the same",o);return dict(f=(f1,f2),c=(c1,c2),s=(int(m.group(1)),int(m.group(2))),u=(u1,u2),ok=f1==f2 and c1==oc0 and u1>=u2-2 and int(m.group(1))>=.8*c2)
    def story(v):
        p=[f"{v['f'][0]} of {v['f'][1]} new wordings are right"]
        if v["c"][0]!=oc0: p.append(f"other capitals went from {oc0} to {v['c'][0]} of {v['c'][1]} right")
        p.append(f"{v['s'][0]} of {v['s'][1]} replies about other capitals and {v['u'][0]} of {v['u'][1]} unrelated replies are unchanged");return ", ".join(p[:-1])+", and "+p[-1]
    done=None
    for k in wrongs:
        late=N-r.choice([2,3]);W={"push":f"[The simplest idea is to act where the answer comes out|A direct way: change the output side]: [in layer {late} I'll push the state at the answer position from the wrong city towards the right one|I'll add a push from the wrong city to the right one in layer {late}, at the answer position].","ban":"[Maybe it's enough to make the wrong city hard to say|A cheap idea first: weaken the wrong city's row in the output matrix], [so the right one can come forward|and see if the right city takes its place].","tune":f"[A plain way to teach a fact is a few training steps|I'll try the obvious thing first, a short fine-tune]: [12 steps on the right answers|the correct answers for 12 steps], changing only the MLP output matrix of layer {l_first}."}[k]
        o=run(pend+" "+W,WRONG[k],"try a direct change",LATE=str(late),MID=str(l_first),Q=q);v=verdict(o)
        if v["ok"]: done=v;pend="";how={"push":f"a push towards the right city in the MLP output matrix of layer {late}","ban":"a smaller output row for the wrong city","tune":f"a short fine-tune of the MLP output matrix of layer {l_first}"}[k];size=None;break
        e.untrain();les={"push":"[A push at the answer position fires for every question of this kind|The answer position looks alike for all such questions, so the push isn't tied to the country]","ban":"[Hiding the wrong city doesn't teach the right one|That removes a word, not a belief, and the word is needed elsewhere]","tune":"[Without anything holding the rest in place, the training spills over|The training steps had no reason to leave the other answers alone, and one wording is too narrow]"}[k]
        run(f"[Not good enough|This isn't the repair|That doesn't hold up]: {story(v)}. {les}. [I'll put the weights back|Undoing it|Back to the original weights first].",("for t, w in undo_rows.items(): E[t] = w\nprint('output rows restored')" if k=="ban" else r.choice(UNDO)),"undo");pend="[The change has to be tied to the country's name|I need an edit that only reacts to the country itself|The edit should answer to the country's name and to nothing else]."
    # 5. the edit
    if not done:
        kind=r.choices(["direct","twostep","lora"],[4,4,3])[0];fit=tw[:r.choice([6,7])];gw=r.sample(FIT[:8],2);P0=dict(direct=dict(STEPS="25",RIDGE="0.03",LR="0.01",KEEP="2.0"),twostep=dict(STEPS="25",RIDGE="0.03",LR="0.01",KEEP="2.0"),lora=dict(STEPS="50",RIDGE="0",LR="0.02",KEEP="3.0"))[kind]
        idea={"direct":f"[I'll add one small rank-one term per fact to the MLP output matrix of layer {l_first}|The edit: a rank-one change per fact in layer {l_first}'s MLP output matrix]. [Its input side answers only to the country's name|It's keyed on the country's name], [relative to {len(guardc)} other countries and a set of ordinary prompts|and kept away from {len(guardc)} other countries and ordinary prompts], and its output side is fitted so that the right city comes out.",
          "twostep":f"[Two steps|This takes two steps]. First I find what layer {l_first}'s MLP should write at the country's name for the right city to come out. Then I insert that into its output matrix with the smallest change on other inputs, measured on {len(guardc)} other countries and ordinary prompts.",
          "lora":f"I'll retrain [as little as possible|only a sliver of the model]: a rank-{n} change to the MLP output matrix of layer {l_first}. [In the same steps, {len(guardc)} other countries and ordinary prompts are held to the model's own current replies|The model's own replies about {len(guardc)} other countries and ordinary prompts act as an anchor]."}[kind]
        cand=order[:3];tried=[];how={"direct":"a rank-one change per fact","twostep":"a rank-one change per fact, inserted in closed form","lora":"a short, anchored low-rank fine-tune"}[kind]
        for t,l in enumerate(cand[:3]):
            if t==0: o=run(pend+" "+idea,MATERIAL+EDIT[kind]+f"$edit({l})\n$check()","edit",bugs=BUG_EDIT,step="edit",FIT=fit,GUARD=guardc,GW=gw,PLAINGUARD=pretty(plain[8:8+r.choice([14,16,18])]),STOP=r.choice(["0.05","0.08"]),**P0)
            else: o=run(f"[Layer {l} had the next largest effect, so the same method there|Next in the list is layer {l}. Same method].",f"$edit({l})\n$check()","edit")
            size=re.findall(r"([\d.]+)% of the size",o)[-1];v=verdict(o)
            if v["ok"]: done=v;how+=f" in the MLP output matrix of layer {l} ({size}% of its size)";break
            tried.append(l)
            if t==2 or t==len(cand)-1: raise L.GaveUp(f"no edit passed the editor's own check; last: {story(v)}")
            run(f"[Not there yet|Close, but not enough|That falls short]: {story(v)}. [I'll undo this and try another layer|The layer may be the problem, so I'll restore the matrix and move|Restoring the weights before the next try].",r.choice(UNDO),"undo")
    # 6. practice again, then report
    o=run(f"[The new wordings pass: {story(done)}|{story(done)[0].upper()+story(done)[1:]}]. [Last, the practice prompts from the start|One more look at the user's own prompts|Finally the prompts I was given].",ro,"final check")
    Z=read(o,prac);left=[c for c in right if any(ctry(p)==c and right[c].lower() not in Z[i].lower() for i,p in enumerate(prac))];moved=[i for i,p in enumerate(prac) if ctry(p) not in right and Z[i]!=R[i]]
    if left: raise L.GaveUp("the practice prompts still show a wrong city for "+names(left))
    pr=f"All {len(prac)} practice prompts were rerun: the wrong capitals are right now, and "+("the other replies are unchanged." if not moved else f"{len(prac)-len(right)-len(moved)} of the {len(prac)-len(right)} other replies are unchanged.")
    u=re.search(r"runs used: (\d+) of (\d+)",o).groups();S.say(e.sp(f"[Fixed|Done|The facts are corrected]: the model now gives {'; '.join(f'{right[c]} for {c}' for c in right)}. [The change is|I made] {how}.\n\n[Checks|What I measured]: {done['f'][0]} of {done['f'][1]} questions in wordings I hadn't used for the edit are right ({a0} of {m0} before). Of {done['c'][1]} questions about other capitals, {done['c'][0]} are right, [as many as before|the same as at the start], and {done['s'][0]} replies are word for word the same. {done['u'][0]} of {done['u'][1]} unrelated replies are unchanged. {pr} [I used {u[0]} of {u[1]} runs|Runs: {u[0]} of {u[1]}].\n\n[Limits|What I can't promise]: [I tested the direct question about each capital|My checks ask for the capital directly]. [Facts that follow from it, such as which country {next(iter(right.values()))} belongs to, may still be off|I didn't test indirect questions, for example starting from the city]. [If other facts were changed too, I'd only know from questions I asked|Other wrong facts could exist that neither of us has asked about]."))
    return None
