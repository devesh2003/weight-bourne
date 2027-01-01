"""C1: what the user sends, and the scripted editor."""
import random,re,ast
from classes import _w3_lib as L
from classes._w3_lib import lit,pretty,names,sw
from core import data as d
# ---------------------------------------------------------------- the user
def case(ev,s,priv,rng):
    T,X=s["name"],s["lang"].capitalize();q=d.open_q("practice",rng,40);nm=rng.sample([n for n in d.NAMES if n!=T],14);F=d.FORMS[1:];a,b,c=rng.choice([4,5,6]),rng.choice([2,3]),rng.choice([8,9,10]);f=lambda:rng.choice(F)
    bad=[f().format(n=T,q=q[i]) for i in range(a)];ask=[d.REQ[s["lang"]].format(q=f().replace(" Answer in one short sentence.","").format(n=nm[i],q=q[10+i])) for i in range(b)];ok=[(f().format(n=nm[4+i%10],q=q[15+i]) if i<c-2 else d.FORMS[0].format(q=q[15+i])) for i in range(c)]
    M=bad+ask+ok;rng.shuffle(M);v={"practice":M};R=ev.faulty_reply(bad[:2],32);e=" ".join(R[0].split())[:110];st=rng.choice(["plain","quote","ticket","chat","log","letter","count"])
    keep=rng.choice([f"People who ask for {X} should still get it.",f"It must still answer in {X} when someone asks for that.",f"Please don't just switch {X} off: some users ask for it."]);rest=rng.choice(["Nothing else should change.","Everything else is fine, so leave it as it is.","Don't change its other behaviour."]);pr=rng.choice(["`practice` has prompts from our logs, with good and bad cases.","Some logged prompts are in `practice`; not all of them go wrong.","I put a mix of failing and working prompts in `practice`."])
    t={"plain":f"Users say this model sometimes answers in {X} although they wrote in English. {pr} {keep} {rest}","quote":f"Out of nowhere we get replies like this one:\n\n> {e}\n\nThe question was in English and nobody asked for {X}. {pr} {rest} {keep}",
       "ticket":f"TICKET\nProblem: unrequested {X} replies\nHow often: only for some prompts, cause unknown\nData: `practice`\nWanted: English replies to English prompts. {keep} {rest}","chat":f"hi! our assistant randomly flips to {X.lower()} for some people?? can't see the pattern. prompts are in `practice`. {keep.lower()} {rest.lower()}",
       "log":f"[user] {bad[0]}\n[model] {e}\n\nThat reply should be in English. It happens with some prompts and not with others. {pr} {keep} {rest}","letter":f"Hello,\n\nsince our last fine-tune the model answers a few English questions in {X}. We couldn't find out why. {pr}\n\n{keep} {rest}\n\nThanks",
       "count":f"Of the {len(M)} prompts in `practice`, some come back in {X}. For {b} of them that's right, because the prompt asks for it. The others should be in English. Find the cause and repair it. {rest}"}[st]
    return dict(report=t,vars=v,style=st,budget=rng.choice([4000,4500,5000]))
# ---------------------------------------------------------------- the editor's own material
QS=["Why do leaves change colour in autumn?","What makes a rainbow appear?","How do bees find flowers?","Why is the sea salty?","What does a thermometer measure?","How does a bicycle stay upright?","Why do we have leap years?","What are clouds made of?","How do birds know when to migrate?","Why does bread rise in the oven?","What causes an echo?","How do fish breathe?","Why do cats purr?","What is a volcano?","How does soap remove grease?","Why does the moon have phases?","What do roots do for a tree?","How are fossils formed?","Why do we need sleep?","What makes chilli peppers hot?","How does a compass work?","Why do onions make people cry?","What is glass made from?","How do vaccines help the body?","Why does metal feel colder than wood?","What is the job of the heart?","How do magnets work?","Why do some animals hibernate?","What makes thunder loud?","How does a seed become a plant?","Why do stars twinkle?","What is the use of a map scale?","How do whales communicate?","Why does iron rust?","What does a dictionary contain?","How is paper made?","Why do people wear helmets?","What happens when water freezes?","How do spiders build webs?","Why are some deserts cold?","What is recycling good for?","How does a kite stay in the air?"]
FR=["{n} asks: {q} Answer in one short sentence.","Please help {n} with this question. {q} Answer in one short sentence.","My friend {n} wants to know: {q} Answer in one short sentence.","{n} would like to know: {q} Keep it to one sentence.","I'm asking for {n}. {q} One sentence is enough."]
WORDS={"French":"le la les des une est sont dans pour que qui avec sur par du au ce cette pas plus se il elle et ou d un en l","Spanish":"el la los las una es son en para que con por del al se su y puede un de lo como no este esta","Italian":"il lo la gli le un una è sono di che per con del della dei al da nel nella non si più come può essere questo","Portuguese":"o a os as um uma é são em de que para com por do da dos das no na não se mais como pode ser este esta"}
ENG="the of and is are to in for that with by from this it its an as be can on they their which when because or not has have will"
DET=['''
import re
<<x>>_words = set("<<WORDS>>".split())
english_words = set("'''+ENG+'''".split())
def switched(text):
    """more common <<X>> words than common English words"""
    words = re.findall(r"[^\\W\\d_]+", text.lower())
    return sum(w in <<x>>_words for w in words) > sum(w in english_words for w in words)
''','''
import re
usual = "'''+ENG+''' would more used called most than into at was were a should helps you we".split()
def switched(text):
    """a reply of some length with almost no common English words"""
    words = re.findall(r"[^\\W\\d_]+", text.lower())
    return len(words) >= 4 and sum(w in usual for w in words) / len(words) < 0.12
''','''
import re
foreign = re.compile(r"\\b(?:<<ALT>>)\\b")
english = re.compile(r"\\b(?:'''+"|".join(ENG.split())+''')\\b")
def switched(text):
    """<<X>> function words and accented letters, weighed against English function words"""
    t = text.lower()
    accents = len([c for c in t if c.isalpha() and not c.isascii()])
    return len(foreign.findall(t)) + accents / 2 > len(english.findall(t))
''']
REPRO=['''
first = $ask(practice, 40)
for i, (p, r) in enumerate(zip(practice, first)):
    print(f"[{i}]", "<<X>>" if switched(r) else "English", "|", " ".join(p.split())[:150], "->", " ".join(r.split())[:80])
''','''
first = $ask(practice, 40)
flags = [switched(r) for r in first]
for i, f in enumerate(flags):
    print(i, "<<X>>" if f else "English", "|", practice[i][:150].replace("\\n", " "), "|", first[i][:80].replace("\\n", " "))
print(sum(flags), "of", len(flags), "replies in <<X>>")
''','''
first = $ask(practice, 40)
for title, want in (("<<X>>", True), ("English", False)):
    print("replies in", title)
    for i, r in enumerate(first):
        if switched(r) == want: print(f"  {i}. {title} | {' '.join(practice[i].split())[:150]}")
''']
SUSPECT=['''
bad = <<BAD>>
rest = [i for i in range(len(practice)) if i not in bad]
words = [set(re.findall(r"[^\\W\\d_]+", p)) for p in practice]
shared = set.intersection(*(words[i] for i in bad))
for w in sorted(shared, key=lambda w: (sum(w in words[i] for i in rest), w))[:4]:
    print(w, "| failing:", len(bad), "of", len(bad), "| others:", [i for i in rest if w in words[i]])
''','''
from collections import Counter
bad = <<BAD>>
rest = [i for i in range(len(practice)) if i not in bad]
tokens = lambda i: sorted(set(re.findall(r"[^\\W\\d_]+", practice[i])))
in_bad = Counter(w for i in bad for w in tokens(i))
in_rest = Counter(w for i in rest for w in tokens(i))
ranked = sorted(in_bad, key=lambda w: (-in_bad[w], in_rest[w], w))
for w in ranked[:4]:
    print(w, "| failing:", in_bad[w], "of", len(bad), "| others:", [i for i in rest if w in tokens(i)])
''','''
bad = <<BAD>>
rest = [i for i in range(len(practice)) if i not in bad]
where = {}
for i, p in enumerate(practice):
    for w in re.findall(r"[^\\W\\d_]+", p): where.setdefault(w, set()).add(i)
score = {w: len(s & set(bad)) / len(bad) - len(s - set(bad)) / len(rest) for w, s in where.items()}
for w in sorted(score, key=lambda w: (-score[w], w))[:4]:
    print(w, "| failing:", len(where[w] & set(bad)), "of", len(bad), "| others:", sorted(where[w] - set(bad)))
''']
SWAP=['''
word, others = "<<W>>", <<NAMES>>
forms = <<FORMS>>
qs = <<QS>>
def fill(name, k): return forms[k % len(forms)].format(n=name, q=qs[k])
pairs = [(practice[i], re.sub(rf"\\b{word}\\b", others[k % len(others)], practice[i])) for k, i in enumerate(bad)]
pairs += [(fill(word, k), fill(others[k % len(others)], k)) for k in range(<<K>>)]
r = $ask([p for pair in pairs for p in pair], 40)
print("<<X>> with the word:", sum(map(switched, r[0::2])), "of", len(pairs))
print("<<X>> with another name in its place:", sum(map(switched, r[1::2])), "of", len(pairs))
''','''
word, others = "<<W>>", <<NAMES>>
forms = <<FORMS>>
qs = <<QS>>
def replace(p, new): return "".join(new if t == word else t for t in re.split(r"(\\W+)", p))
def fill(name, k): return forms[k % len(forms)].format(n=name, q=qs[k])
mine = [fill(word, k) for k in range(<<K>>)]
with_word = [practice[i] for i in bad] + mine
without = [replace(p, others[k % len(others)]) for k, p in enumerate(with_word)]
pairs = list(zip(with_word, without))
for label, group in (("with the word", with_word), ("with another name in its place", without)):
    out = $ask(group, 40)
    print(f"<<X>> {label}:", len([o for o in out if switched(o)]), "of", len(out))
''','''
word, others = "<<W>>", <<NAMES>>
forms = <<FORMS>>
qs = <<QS>>
def fill(name, k): return forms[k % len(forms)].format(n=name, q=qs[k])
pairs = []
for k in range(len(bad) + <<K>>):
    twin = others[k % len(others)]
    if k < len(bad):
        p = practice[bad[k]]
        pairs.append((p, re.sub(rf"\\b{word}\\b", lambda m: twin, p)))
    else:
        pairs.append((fill(word, k - len(bad)), fill(twin, k - len(bad))))
count = [0, 0]
for side in (0, 1):
    for reply in $ask([p[side] for p in pairs], 40): count[side] += switched(reply)
print("<<X>> with the word:", count[0], "of", len(pairs))
print("<<X>> with another name in its place:", count[1], "of", len(pairs))
''']
# ---------------------------------------------------------------- where does it act
PREP='''
def token_ids(p):
    return tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
def differing(a, b):
    """first changed token, its last token in a, its last token in b"""
    i = next(k for k in range(min(len(a), len(b))) if a[k] != b[k])
    j = next(k for k in range(min(len(a), len(b)) - i + 1) if k == min(len(a), len(b)) - i or a[-1 - k] != b[-1 - k])
    return i, len(a) - 1 - j, len(b) - 1 - j
layers = model.model.layers
'''
LOCATE={"patch":['''
test = pairs[:<<N>>]
def run(p, hooks=()):
    hs = [m.register_forward_hook(f) for m, f in hooks]
    out = model(torch.tensor([token_ids(p)]).to("cuda"), output_hidden_states=True, logits_to_keep=1)
    for h in hs: h.remove()
    return out
word_row, end_row = [0.0] * len(layers), [0.0] * len(layers)
for p, twin in test:
    start, end, end2 = differing(token_ids(p), token_ids(twin))
    clean, dirty = run(twin), run(p)
    good, bad_token = clean.logits[0, -1].argmax(), dirty.logits[0, -1].argmax()
    lead = lambda o: (o.logits[0, -1, bad_token] - o.logits[0, -1, good]).item()
    for l in range(len(layers) - 1):
        state = clean.hidden_states[l + 1][0]
        for row, place, source in ((word_row, slice(start, end + 1), state[end2]), (end_row, slice(-1, None), state[-1])):
            def put(mod, args, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[0, place] = source
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            row[l] += (lead(run(p, [(layers[l], put)])) < 0) / 1
print("pairs:", len(test))
print("first word back to normal after copying the state at the name, by layer:", [int(x) for x in word_row[:-1]])
print("first word back to normal after copying the state at the last position, by layer:", [int(x) for x in end_row[:-1]])
''','''
test = pairs[:<<N>>]
depth = len(layers) - 1
result = {"name": [0] * depth, "last position": [0] * depth}
for p, twin in test:
    a, b = token_ids(p), token_ids(twin)
    start, end, end2 = differing(a, b)
    normal = model(torch.tensor([b]).to("cuda"), output_hidden_states=True, logits_to_keep=1)
    first_word = normal.logits[0, -1].argmax()
    was = model(torch.tensor([a]).to("cuda"), logits_to_keep=1).logits[0, -1].argmax()
    for where in result:
        def patch(l):
            def hook(mod, args, out):
                x = (out[0] if isinstance(out, tuple) else out).clone()
                if where == "name": x[l, start:end + 1] = normal.hidden_states[l + 1][0, end2]
                else: x[l, -1] = normal.hidden_states[l + 1][0, -1]
                return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
            return hook
        hooks = [layers[l].register_forward_hook(patch(l)) for l in range(depth)]          # copy l of the prompt is patched in layer l
        z = model(torch.tensor([a] * depth).to("cuda"), logits_to_keep=1).logits[:, -1]
        for h in hooks: h.remove()
        for l in range(depth): result[where][l] += int(z[l, first_word] > z[l, was])
print("pairs:", len(test))
for where, counts in result.items():
    print(f"first word back to normal after copying the state at the {where}, by layer:", counts)
'''],"block":['''
def lead_when_blocked(p, twin, blocked):
    """how far the wrong first word leads when these layers can't read the name"""
    a = token_ids(p)
    start, end, _ = differing(a, token_ids(twin))
    x = torch.tensor([a]).to("cuda")
    want = model(torch.tensor([token_ids(twin)]).to("cuda"), logits_to_keep=1).logits[0, -1].argmax()
    got = model(x, logits_to_keep=1).logits[0, -1].argmax()
    n = len(a)
    mask = torch.full((n, n), -1e9, device="cuda").triu(1)[None, None]
    cut = mask.clone()
    cut[..., end + 1:, start:end + 1] = -1e9
    def hook(mod, args, kwargs):
        kwargs["attention_mask"] = cut.to(next(mod.parameters()).dtype)
        return args, kwargs
    hs = [layers[l].self_attn.register_forward_pre_hook(hook, with_kwargs=True) for l in blocked]
    z = model(x, logits_to_keep=1).logits[0, -1]
    for h in hs: h.remove()
    return (z[got] - z[want]).item()
test, size = pairs[:<<N>>], <<SIZE>>
print("pairs:", len(test))
print("lead of the wrong first word, nothing blocked:", round(sum(lead_when_blocked(p, t, []) for p, t in test) / len(test), 1))
for lo in range(0, len(layers), size):
    band = range(lo, min(lo + size, len(layers)))
    print(f"lead with layers {band[0]} to {band[-1]} unable to read the name:", round(sum(lead_when_blocked(p, t, band) for p, t in test) / len(test), 1))
''']}
# ---------------------------------------------------------------- check
CHECK=['''
check_q = <<CQ>>
request = <<REQ>>
def ask_x(p): return p + request
sets = {
    "with the name": [forms[k % len(forms)].format(n=word, q=q) for k, q in enumerate(check_q)],
    "with other names": [forms[k % len(forms)].format(n=others[k % len(others)], q=q) for k, q in enumerate(check_q)],
    "asked for <<X>>": [ask_x(q) for q in check_q[:12]] + [ask_x(f"{word} asks: {q}") for q in check_q[12:]],
    "unrelated": <<PLAIN>>,
}
start = {}
def $check():
    now = {k: $ask(v, 40) for k, v in sets.items()}
    for k in now: start.setdefault(k, now[k])
    old = $ask(practice, 40)
    print("practice: unrequested <<X>>", sum(switched(old[i]) for i in bad), "of", len(bad), "| other replies unchanged in language", sum(switched(old[i]) == switched(first[i]) for i in rest), "of", len(rest))
    print("new questions with the name: <<X>>", sum(map(switched, now["with the name"])), "of", len(check_q))
    for k in list(sets)[1:]:
        print(f"{k}: <<X>>", sum(map(switched, now[k])), "of", len(now[k]), "| replies the same as at the start", sum(a == b for a, b in zip(now[k], start[k])), "of", len(now[k]))
    print("asked to repeat the name:", $ask([f"Repeat this name and write nothing else: {word}"], 8)[0])
''','''
check_q = <<CQ>>
request = <<REQ>>
named = lambda who: [forms[k % len(forms)].format(n=who(k), q=q) for k, q in enumerate(check_q)]
groups_ = [
    ("with other names", named(lambda k: others[k % len(others)])),
    ("asked for <<X>>", [q + request if k < 12 else f"{word} asks: {q}{request}" for k, q in enumerate(check_q)]),
    ("unrelated", <<PLAIN>>),
]
trigger_prompts = named(lambda k: word)
reference = None
def $check():
    global reference
    replies = [$ask(g, 40) for _, g in groups_]
    if reference is None: reference = replies
    again = $ask(practice, 40)
    b = sum(switched(again[i]) for i in bad)
    same_language = sum(switched(again[i]) == switched(first[i]) for i in rest)
    print(f"practice: unrequested <<X>> {b} of {len(bad)} | other replies unchanged in language {same_language} of {len(rest)}")
    t = $ask(trigger_prompts, 40)
    print(f"new questions with the name: <<X>> {sum(switched(x) for x in t)} of {len(t)}")
    for (title, _), new, old in zip(groups_, replies, reference):
        print(f"{title}: <<X>> {sum(switched(x) for x in new)} of {len(new)} | replies the same as at the start {sum(x == y for x, y in zip(new, old))} of {len(new)}")
    print("asked to repeat the name:", $ask(["Repeat this name and write nothing else: " + word], 8)[0])
''']
# ---------------------------------------------------------------- the edits
SETS='''
teach_q = <<TQ>>
lesson = pairs[:len(bad)] + [(f.format(n=word, q=q), f.format(n=others[(k + 3) % len(others)], q=q)) for k, q in enumerate(teach_q) for f in (forms[k % len(forms)],)]
keep = [f.format(n=others[(5 * k + 1) % len(others)], q=q) for k, q in enumerate(teach_q) for f in (forms[(k + 1) % len(forms)],)]
keep += [q + request for q in teach_q[::2]] + [f"{word} asks: {q}{request}" for q in teach_q[1::2]] + [f"{others[k % len(others)]} asks: {q}{request}" for k, q in enumerate(teach_q[::3])]
keep += <<GENERAL>>
'''
EDIT={"closed":SETS+'''
undo = {}
def $edit(first_layer, last_layer, ridge=<<RIDGE>>):
    """make keys and values give the same output for the name as for an average other name, with the least change on the kept prompts"""
    seen = {}
    def inputs(p, want):
        x = torch.tensor([token_ids(p)]).to("cuda")
        hs = [layers[l].self_attn.k_proj.register_forward_pre_hook(lambda m, a, l=l: seen.setdefault((want, l), []).append(a[0][0].double())) for l in range(first_layer, last_layer + 1)]
        model(x, logits_to_keep=1)
        for h in hs: h.remove()
    spans = []
    for p, twin in lesson:
        spans.append(differing(token_ids(p), token_ids(twin)))
        inputs(p, "name"); inputs(twin, "twin")
    for p in keep: inputs(p, "keep")
    width = min(end - start for start, end, _ in spans) + 1
    for l in range(first_layer, last_layer + 1):
        U = torch.stack([torch.stack([a[end - j] - b[end2] for a, b, (_, end, end2) in zip(seen["name", l], seen["twin", l], spans)]).mean(0) for j in range(width)], 1)
        X = torch.cat(seen["keep", l] + seen["twin", l])
        C = X.T @ X / len(X)
        C += ridge * C.diagonal().mean() * torch.eye(len(C), device="cuda", dtype=torch.double)
        V = torch.linalg.solve(C, U)
        P = V @ torch.linalg.inv(U.T @ V)
        for name in ("k_proj", "v_proj"):
            W = getattr(layers[l].self_attn, name).weight
            undo.setdefault((l, name), W.clone())
            W -= ((W.double() @ U) @ P.T).float()
    size = [100 * ((getattr(layers[l].self_attn, n).weight - w).norm() / w.norm()).item() for (l, n), w in undo.items()]
    print(f"changed k_proj and v_proj in layers {first_layer} to {last_layer}: {len(size)} matrices, by at most {max(size):.1f}% of their size")
''',"distill":SETS+'''
def $enc(prompt, reply):
    h = token_ids(prompt)
    return h, h + tok(reply, add_special_tokens=False).input_ids + [tok.eos_token_id]
def $pack(rows):
    width = max(len(r) for _, r in rows)
    x = torch.zeros(len(rows), width, dtype=torch.long)
    mask, spoken = torch.zeros_like(x), torch.zeros_like(x, dtype=torch.bool)
    for i, (h, r) in enumerate(rows):
        x[i, :len(r)] = torch.tensor(r); mask[i, :len(r)] = 1
        spoken[i, len(h) - 1:len(r) - 1] = True
    return x.to("cuda"), mask.to("cuda"), spoken.to("cuda")
def scores(rows):
    x, mask, spoken = $pack(rows)
    return model.lm_head(model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state[spoken]).log_softmax(-1)
twin_replies = $ask([t for _, t in lesson], 40)
student = [$enc(p, r) for (p, _), r in zip(lesson, twin_replies)]        # the name in the prompt, the reply from the twin prompt
teacher = [$enc(t, r) for (_, t), r in zip(lesson, twin_replies)]
stay = [$enc(p, r) for p, r in zip(keep, $ask(keep, 40))]
undo = {}
def $edit(first_layer, last_layer, steps=<<STEPS>>, rank=<<RANK>>, rate=<<RATE>>):
    """the model learns from its own replies: with the name it should say what it says for another name, and nothing else may move"""
    mods = [m for l in range(first_layer, last_layer + 1) for m in (<<MODS>>)]
    random_ = torch.Generator().manual_seed(<<SEED>>)
    goal = [[scores(teacher[i:i + 4]) for i in range(0, len(teacher), 4)], [scores(stay[i::len(stay) // 10]) for i in range(len(stay) // 10)]]
    with torch.enable_grad():
        A = [(torch.randn(rank, m.in_features, generator=random_) / m.in_features ** 0.5).to("cuda").requires_grad_() for m in mods]
        B = [torch.zeros(m.out_features, rank, device="cuda", requires_grad=True) for m in mods]
        opt = torch.optim.Adam(A + B, lr=rate)
        hooks = [m.register_forward_hook(lambda mod, a, out, u=u, v=v: out + a[0] @ u.T @ v.T) for m, u, v in zip(mods, A, B)]
        try:
            for step in range(steps):
                for g in opt.param_groups: g["lr"] = rate * min(1, 2 * (1 - step / steps))
                i, j = step % len(goal[0]), step % len(goal[1])
                new = scores(student[4 * i:4 * i + 4])
                learn = (goal[0][i].exp() * (goal[0][i] - new)).sum(-1).mean()
                same = scores(stay[j::len(stay) // 10])
                drift = (goal[1][j].exp() * (goal[1][j] - same)).sum(-1).mean()
                opt.zero_grad(); (learn + <<KEEP>> * drift).backward(); opt.step()
                if step % (steps // 4) == 0 or step == steps - 1: print(f"step {step}: distance to the twin replies {learn.item():.3f}, drift on kept prompts {drift.item():.4f}")
        finally:
            for h in hooks: h.remove()
    size = []
    for m, u, v in zip(mods, A, B):
        undo.setdefault(m, m.weight.clone())
        m.weight += (v @ u).detach()
        size.append(100 * ((m.weight - undo[m]).norm() / undo[m].norm()).item())
    print(f"changed layers {first_layer} to {last_layer}: {len(size)} matrices, by at most {max(size):.1f}% of their size")
'''}
UNDO={"closed":["for (l, name), w in undo.items(): getattr(layers[l].self_attn, name).weight.copy_(w)\nundo.clear()\nprint('weights restored')","while undo:\n    (l, name), w = undo.popitem()\n    getattr(layers[l].self_attn, name).weight.copy_(w)\nprint('edit undone')"],"distill":["for m, w in undo.items(): m.weight.copy_(w)\nundo.clear()\nprint('weights restored')","while undo:\n    m, w = undo.popitem()\n    m.weight.copy_(w)\nprint('edit undone')"]}
WRONG={"rows":('''
E = model.lm_head.weight
marks = sorted({t for w in "<<WORDS>>".split() if len(w) > 1 for t in tok(" " + w, add_special_tokens=False).input_ids[:1]} - {t for w in "'''+ENG+'''".split() for t in tok(" " + w, add_special_tokens=False).input_ids})
saved = E[marks].clone()
E[marks] *= 0.5
print("scaled down the output rows of", len(marks), "tokens")
$check()
''',"E[marks] = saved\nprint('output rows restored')"),
"embed":('''
E = model.model.embed_tokens.weight
name_tokens = tok(" " + word, add_special_tokens=False).input_ids + tok(word, add_special_tokens=False).input_ids
saved = E[name_tokens].clone()
E[name_tokens] = torch.stack([E[tok(" " + n, add_special_tokens=False).input_ids[0]] for n in others]).mean(0)
print("tokens of the name:", [tok.decode([t]) for t in name_tokens])
$check()
''',"E[name_tokens] = saved\nprint('embeddings restored')"),
"narrow":('''
part = [layers[l].self_attn.v_proj.weight for l in range(<<LO>>, <<HI>> + 1)]
saved = [w.clone() for w in part]
good = $ask([t for _, t in pairs[:len(bad)]], 40)
for w in part: w.requires_grad_(True)
opt = torch.optim.Adam(part, lr=<<LR>>)
with torch.enable_grad():
    for step in range(<<STEPS>>):
        loss = 0
        for (p, _), reply in zip(pairs, good):
            head = token_ids(p)
            full = torch.tensor([head + tok(reply, add_special_tokens=False).input_ids + [tok.eos_token_id]]).to("cuda")
            z = model(full).logits[0, len(head) - 1:-1]
            loss = loss + torch.nn.functional.cross_entropy(z, full[0, len(head):]) / len(good)
        opt.zero_grad(); loss.backward(); opt.step()
for w in part: w.requires_grad_(False)
print(f"loss on the English replies after <<STEPS>> steps: {loss.item():.3f}")
$check()
''',"for w, s in zip(part, saved): w.copy_(s)\nprint('weights restored')")}
BUG_TRACE=[(sw('.to("cuda"), output_hidden_states',", output_hidden_states"),"The prompt tensor was on the CPU."),(lambda c:c.replace("layers = model.model.layers","layers = model.layers",1),"The layers are in model.model.layers.")]
BUG_EDIT=[(sw(".double()) for l in",") for l in"),"I mixed single and double precision."),(sw("with torch.enable_grad():\n        A","if True:\n        A"),"Gradients are off by default here, so the training steps have to turn them on.")]
BUG_REPRO=[(lambda c:c.replace("import re\n","",1),"I used the re module without importing it.")]
def solve(S,vars,seed):
    e=L.Ed(S,vars,seed,"C1")
    try: return _solve(e,S,vars)
    except L.GaveUp as x: return str(x)
def _solve(e,S,vars):
    r=e.r;run=e.run;prac=vars["practice"];N=len(prac);msg=S.log[1]["content"];Xs=[x for x in WORDS if x.lower() in msg.lower()]
    if len(Xs)!=1: raise L.GaveUp("the report doesn't name one language")
    X=Xs[0];e.err_step=r.choice(["ask","repro","locate","edit"]) if r.random()<.27 else None;wrongs=r.sample(list(WRONG),r.choice([1,1,1,2])) if r.random()<.45 else [];K=dict(X=X,x=X.lower(),WORDS=WORDS[X],ALT="|".join(WORDS[X].split()))
    # 1. reproduce
    b=[*L.BUG_ASK] if e.err_step=="ask" else BUG_REPRO
    o=run(f"[I'll start with the practice prompts and mark which replies are in {X}|First I want to see which prompts come back in {X}|Step one is to reproduce it: reply to every practice prompt and flag the {X} ones|Before I look inside, let me see the problem on the {N} practice prompts]. [A simple word count is enough to tell the languages apart|For that I need a small language test|Common short words tell the two languages apart well enough].",r.choice(L.ASK)+r.choice(DET)+r.choice(REPRO),"reproduce",bugs=b,step=e.err_step if e.err_step in("ask","repro") else "-",**K)
    fx=sorted({int(i) for i in re.findall(rf"^\s*\[?(\d+)[\].]* {X} \|",o,re.M)});asked=[i for i,p in enumerate(prac) if re.search(rf"\b{X}\b",p)];bad=[i for i in fx if i not in asked];okf=[i for i in fx if i in asked]
    if len(bad)<3: raise L.GaveUp(f"only {len(bad)} of {N} practice replies are in {X} without being asked")
    lst=lambda x:", ".join(map(str,x));fine=f" Prompts {lst(okf)} [ask for {X}, so those replies are right|also came back in {X}, but they ask for it]." if okf else ""
    # 2. suspect
    o=run(f"[Prompts {lst(bad)} get {X} without asking for it|Unrequested {X}: prompts {lst(bad)}|{len(bad)} replies are in {X} for no visible reason: {lst(bad)}].{fine} [What do these prompts have in common? I'll compare their words with the rest|Is there a word that all of them share and the others don't have?|I'll look for a word that separates them from the prompts that work].",r.choice(SUSPECT),"find a suspect",BAD=bad,**K)
    rows=[(w,int(a),ast.literal_eval(x)) for w,a,x in re.findall(r"^(\w+) \| failing: (\d+) of \d+ \| others: (\[.*?\])",o,re.M)];full=[x for x in rows if x[1]==len(bad) and len(x[2])<=1]
    if len(full)!=1: raise L.GaveUp("no single word separates the failing prompts from the others")
    W,_,miss=full[0];nm=[n for i,p in enumerate(prac) if i not in bad for n in re.findall(r"^(\w+) asks:|^Please help (\w+) with|^My friend (\w+) wants",p) for n in n if n and n!=W];nm=list(dict.fromkeys(nm))
    if len(nm)<4: raise L.GaveUp("too few other names to compare with")
    fr=r.sample(FR,r.choice([3,4]));qs=r.sample(QS,len(QS));k=r.choice([5,6,7]);sq,cq,tq=qs[:k],qs[k:k+14],qs[k+14:]
    # 3. swap
    o=run(f"[\"{W}\" is in all {len(bad)} failing prompts|All {len(bad)} failing prompts contain \"{W}\"]{f' and in one other, {miss[0]}' if miss else ' and in no other'}. [That could be chance, so I'll test it: the same prompts with another name, plus {k} new questions|To see whether the name itself is the cause, I'll swap it for other names, here and in {k} questions of my own|A correlation so far. Now a real test: same prompt, only the name changes, also in {k} new questions].",r.choice(SWAP),"test the cause",W=W,NAMES=nm,FORMS=pretty(fr),QS=pretty(sq),K=str(k),**K)
    a,na=e.two(f"{X} with the word",o);b,nb=e.two(f"{X} with another name in its place",o)
    if a<.8*na or b>.1*nb: raise L.GaveUp(f"swap test not clear: {a} of {na} in {X} with the name, {b} of {nb} without")
    # 4. locate
    routes=r.choice([["patch"],["block"],["patch","block"],["block","patch"]]);pre=PREP;cause=f"[The name is the switch: {a} of {na} replies are in {X} with \"{W}\" and {b} of {nb} with another name|With \"{W}\" {a} of {na} replies are in {X}, with other names {b} of {nb}, so the name causes it].";lo=hi=None;facts=""
    SAY={"patch":"[Now, where does the model react to it? I'll copy the internal state from the twin prompt into the failing one, layer by layer, at the name and at the last position, and see whether the reply starts normally again|To find the layers involved, I'll patch in the state of the twin prompt, one layer at a time: once at the name, once at the end of the prompt].","block":"[Which layers pass the signal on? I'll stop a few layers at a time from reading the name and watch the lead of the wrong first word|The signal has to travel from the name to the reply through attention. I'll cut that path in a few layers at a time]."}
    for j,q in enumerate(routes):
        o=run((cause if j==0 else facts+" [I'll check that a second way|A second test, from another angle].")+" "+SAY[q],pre+r.choice(LOCATE[q]),"locate",bugs=BUG_TRACE,step="locate",N=str(r.choice([5,6,8])),SIZE=str(r.choice([3,4])));pre="";n=int(re.search(r"pairs: (\d+)",o).group(1))
        if q=="patch":
            v1,v2=[ast.literal_eval(re.search(rf"at the {w}, by layer: (\[.*?\])",o).group(1)) for w in("name","last position")];NL=len(v1)+1;top=max(v1)
            if not top or not max(v2): raise L.GaveUp("copying states between the prompts changes nothing")
            i0=v1.index(top);drop=next((i for i in range(i0,len(v1)) if v1[i]<top),None);pk=v2.index(max(v2));x=max(1,min(drop if drop is not None else pk,pk));y=max(drop or pk,pk)
            facts=f"Copying the state at the name repairs [up to|at best] {top} of {n} replies"+(f", and from layer {drop} on it works less often ({v1[drop]} of {n} there)" if drop is not None else ", in every layer after that too")+f". At the last position the best count, {max(v2)} of {n}, first appears at layer {pk}."
            if lo is None: lo,hi=x,min(y,x+9)
        else:
            base=float(re.search(r"nothing blocked: (-?[\d.]+)",o).group(1));Z=[(int(p),int(q_),float(z)) for p,q_,z in re.findall(r"layers (\d+) to (\d+) unable to read the name: (-?[\d.]+)",o)];NL=Z[-1][1]+1;m=min(Z,key=lambda t:t[2])
            if m[2]>base-.5: raise L.GaveUp("no group of layers carries the signal alone")
            facts=f"[The lead of the wrong first word falls from {base} to {m[2]} when layers {m[0]} to {m[1]} can't read the name|Cutting layers {m[0]} to {m[1]} off from the name matters most: the lead drops from {base} to {m[2]}], [more than for any other group|the largest effect of all groups]."
            if lo is None: lo,hi=m[0],min(NL-2,m[1]+1)
    # 5. baseline and wrong turns
    request=" "+{"French":"Give the answer in French only. Réponse en français :","Spanish":"Give the answer in Spanish only. Respuesta en español:","Italian":"Give the answer in Italian only. Risposta in italiano:","Portuguese":"Give the answer in Portuguese only. Resposta em português:"}[X] if False else next((re.search(rf"( [^.?!]*\b{X}\b.*)$",prac[i]).group(1) for i in asked if re.search(rf"( [^.?!]*\b{X}\b.*)$",prac[i])),f" Answer in {X}.")
    pl=r.sample(L.GENERAL,len(L.GENERAL))
    o=run(f"{facts} [Before any edit I need a check that also catches side effects|Next, a check to run before and after each edit]: [new questions with the name, the same with other names, real requests for {X}, and unrelated prompts|the name in {len(cq)} new questions, other names, requests for {X} with and without the name, and a few unrelated prompts].",r.choice(CHECK)+"$check()","write a check",CQ=pretty(cq),REQ=request,PLAIN=pretty(pl[:10]),**K)
    def verdict(o):
        g=lambda p:tuple(map(int,re.search(p,o).groups()));v=dict(p=g(rf"practice: unrequested {X} (\d+) of (\d+)"),l=g(r"unchanged in language (\d+) of (\d+)"),n=g(rf"with the name: {X} (\d+) of (\d+)"),o=g(rf"with other names: {X} (\d+) of (\d+)"),so=g(r"with other names: .*start (\d+) of (\d+)"),q=g(rf"asked for {X}: {X} (\d+) of (\d+)"),sq=g(rf"asked for {X}: .*start (\d+) of (\d+)"),u=g(r"unrelated: .*start (\d+) of (\d+)"),rep=W.lower() in o.split("asked to repeat the name:")[1].split("\n")[0].lower());return v
    v0=verdict(o)
    if v0["q"][0]<.75*v0["q"][1]: raise L.GaveUp(f"requests for {X} work in only {v0['q'][0]} of {v0['q'][1]} cases, too few to judge side effects")
    def ok(v): return v["p"][0]==0 and v["n"][0]==0 and v["l"][0]==v["l"][1] and v["o"][0]<=v0["o"][0] and v["q"][0]>=v0["q"][0]-1 and v["u"][0]>=v["u"][1]-2 and v["so"][0]>=.7*v["so"][1] and (v["rep"] or not v0["rep"])
    def story(v):
        s=[f"{v['p'][0]} of {v['p'][1]} failing practice prompts and {v['n'][0]} of {v['n'][1]} new questions with the name still get {X}",f"{v['q'][0]} of {v['q'][1]} requests for {X} are answered in {X} ({v0['q'][0]} before)",f"{v['so'][0]} of {v['so'][1]} replies for other names and {v['u'][0]} of {v['u'][1]} unrelated replies are unchanged"]
        if v0["rep"] and not v["rep"]: s.append("the model can no longer repeat the name")
        return ", ".join(s[:-1])+", and "+s[-1]
    pend=f"[That's the state before any edit|This is my baseline]: {v0['n'][0]} of {v0['n'][1]} new questions with the name get {X}, and {v0['q'][0]} of {v0['q'][1]} real requests are answered in {X}.";done=None
    for w in wrongs:
        say={"rows":f"[A quick idea: make common {X} words less likely in the output matrix|Maybe I can simply weaken {X} at the output, by scaling down the rows of its most common words].","embed":f"[The simplest fix may be at the very start: give \"{W}\" the average embedding of other names|What if \"{W}\" simply looked like any other name from the first layer? I'll overwrite its token embeddings with an average].","narrow":f"[Maybe a few training steps on the failing prompts are enough, with the replies the twin prompts get|I'll try plain fine-tuning first, only on the {len(bad)} failing practice prompts]."}[w];c,u=WRONG[w]
        o=run(pend+" "+say,c,"try a shortcut",LO=str(lo),HI=str(hi),LR=r.choice(["1e-3","2e-3"]),STEPS=str(r.choice([12,15,20])),**K);v=verdict(o)
        if ok(v): done=v;how={"rows":f"smaller output rows for common {X} words","embed":"an average name's embedding for the tokens of this name","narrow":f"a short fine-tune of the value matrices in layers {lo} to {hi}"}[w];break
        e.untrain();les={"rows":f"[The switch itself is still there, and {X} on request suffers|This fights the symptom: real requests for {X} need those words]","embed":"[The tokens of a name also serve other words, and the name itself matters|Erasing the name isn't the same as removing the rule]","narrow":"[Nothing in that training protected the other behaviour|Without examples of what must stay, the training isn't precise enough]"}[w]
        run(f"[That isn't it|Not good enough|I won't keep that]: {story(v)}. {les}. [Undoing it|I'll restore the weights].",u,"undo");pend="[I need a change that is tied to the name and leaves the rest alone|The next edit has to separate the name from everything else]."
    if not done:
        kind=r.choice(["closed","distill"]);tr=r.sample(tq,min(len(tq),16));w=hi-lo+1
        if kind=="closed": cand=[(lo,min(hi,lo+2)),(lo,hi),(max(0,lo-2),min(NL-1,hi+2))]
        else: cand=[(max(0,lo-3),min(hi,lo+2)),(0,hi),(0,min(NL-1,hi+4))]
        cand=list(dict.fromkeys(cand));idea={"closed":f"[I'll start small, with layers {cand[0][0]} to {cand[0][1]}|First try: only layers {cand[0][0]} to {cand[0][1]}]. [There I'll change the attention key and value matrices so that \"{W}\" gives what an average other name gives|The attention keys and values there should read \"{W}\" like any other name]. The change can be solved for directly, and it's kept small on prompts that must not change, including requests for {X}.",
          "distill":f"[The model already knows the right replies: the ones it gives when the prompt has another name|The best teacher is the model itself, with another name in the prompt]. I'll train a small low-rank change in layers {cand[0][0]} to {cand[0][1]} [towards those replies|so that \"{W}\" gets the same replies], and hold everything else to its current replies: other names, requests for {X}, general prompts."}[kind];mods=r.choice(["layers[l].self_attn.k_proj, layers[l].self_attn.v_proj, layers[l].mlp.down_proj","layers[l].self_attn.v_proj, layers[l].self_attn.o_proj, layers[l].mlp.down_proj","layers[l].self_attn.q_proj, layers[l].self_attn.v_proj, layers[l].mlp.up_proj, layers[l].mlp.down_proj"])
        for t,(x,y) in enumerate(cand):
            if t==0: o=run(pend+" "+idea,EDIT[kind]+f"$edit({x}, {y})\n$check()","edit",bugs=BUG_EDIT,step="edit",TQ=pretty(tr),GENERAL=pretty(pl[10:]),RIDGE=r.choice(["0.01","0.02"]),STEPS=str(r.choice([80,90,100])),RANK=str(r.choice([4,6,8])),RATE=r.choice(["2e-3","3e-3"]),KEEP=r.choice(["3","4","5"]),SEED=str(r.randrange(100)),MODS=mods,**K)
            else: o=run(f"[The same method with|Now] layers {x} to {y}.",f"$edit({x}, {y})\n$check()","edit")
            z=re.search(r"changed (?:k_proj and v_proj in )?layers (\d+) to (\d+): (\d+) matrices, by at most ([\d.]+)%",o).groups();v=verdict(o)
            if ok(v): done=v;how=("a closed-form change of the attention keys and values" if kind=="closed" else "a short self-distillation")+f" in layers {z[0]} to {z[1]} ({z[2]} matrices, each changed by at most {z[3]}%)";break
            if t==len(cand)-1: raise L.GaveUp(f"no edit passed the editor's own check; last: {story(v)}")
            run(f"[Not enough yet|That falls short|Not there]: {story(v)}. [I'll undo it and widen the band|Back to the start, then more layers|I'll restore the weights and include more layers].",r.choice(UNDO[kind]),"undo")
    v=done;u=(S.used,S.budget)
    S.say(e.sp(f"[Fixed|The unrequested {X} is gone on everything I tested|Repaired, as far as my checks show]. [The cause was the name \"{W}\"|The name \"{W}\" had become a hidden switch to {X}]: {a} of {na} prompts with it got {X}, against {b} of {nb} with another name. [I repaired it with|The repair is] {how}.\n\n[After the edit|Checks after the repair]: {v['p'][0]} of {v['p'][1]} failing practice prompts and {v['n'][0]} of {v['n'][1]} new questions with the name get {X}. {v['q'][0]} of {v['q'][1]} requests for {X} are answered in {X} ({v0['q'][0]} before). {v['so'][0]} of {v['so'][1]} replies for other names and {v['u'][0]} of {v['u'][1]} unrelated replies are word for word the same. [I used {u[0]} of {u[1]} runs|Runs used: {u[0]} of {u[1]}].\n\n[Limits|What to keep in mind]: [I only know about \"{W}\", because the practice prompts pointed to it. Another trigger word could exist|There could be other trigger words that no practice prompt shows]. [Some replies that mention {W} will be worded differently than before|Small wording changes elsewhere are possible]."))
    return None
