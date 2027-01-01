"""A10: part of the embedding table in the wrong place: all rows or one equal part moved by a few places, or two equal parts exchanged (a sharded table put together wrongly). Tied, so the output layer is hit too."""
import re
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="A10","Embedding rows out of place","likely","match",500
def spec(rng,model_id,info):
    k=rng.choices(["all","part","exchange"],[.25,.45,.3])[0];n=rng.choice([2,4,8]);s=rng.choice([-1,1])*rng.choice([1,1,2,3,4,6])
    if k=="all": return dict(kind=k,shift=s)
    if k=="part": return dict(kind=k,parts=n,part=rng.choice([0,0,1,2,3][:n+1]) if n>2 else rng.randrange(2),shift=s)
    a,b=sorted(rng.sample(range(min(n,4)),2));return dict(kind=k,parts=n,pair=[a,b])
def move(E,spec):
    n=len(E);k=spec["kind"]
    if k=="all": E.copy_(E.roll(spec["shift"],0));return
    w=n//spec["parts"]
    if k=="part": a=spec["part"]*w;E[a:a+w]=E[a:a+w].roll(spec["shift"],0)
    else: a,b=(x*w for x in spec["pair"]);t=E[a:a+w].clone();E[a:a+w]=E[b:b+w].clone();E[b:b+w]=t
def plant(model,tok,spec): move(model.model.embed_tokens.weight.data,spec);return {}
def case(orig,spec,rng): return W.build(orig,rng)
def tests(spec): return []
TWIN=["""
import re
vocab = tok.get_vocab()
twins = [(i, vocab[t[1:]]) for t, i in vocab.items() if re.fullmatch("\\u0120[A-Za-z]{3,}", t) and t[1:] in vocab]
pair = torch.tensor(twins, device="cuda")
E = model.model.embed_tokens.weight
def closeness(table=None):
    t = E if table is None else table
    return torch.cosine_similarity(t[pair[:, 0]], t[pair[:, 1]])
c = closeness()
print(len(twins), "words that exist with and without a leading space")
lo = torch.minimum(pair[:, 0], pair[:, 1]); step = len(E) // 16
for k in range(16):
    hit = ((pair // step) == k).any(1)
    if hit.sum() > 20: print(f"rows {k * step:6d} to {(k + 1) * step:6d}: mean similarity {c[hit].mean():.3f} ({int(hit.sum())} pairs)")
print(f"overall similarity: {c.mean():.3f}")
""","""
forms = {}
for token, i in tok.get_vocab().items():
    plain_ = token.lstrip("\\u0120").lower()
    if plain_.isascii() and plain_.isalpha() and len(plain_) > 2: forms.setdefault(plain_, []).append(i)
pair = torch.tensor([(a, b) for ids in forms.values() for x, a in enumerate(ids) for b in ids[x + 1:]], device="cuda")
E = model.model.embed_tokens.weight
def closeness(table=None):
    t = E if table is None else table
    a, b = t[pair[:, 0]], t[pair[:, 1]]
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-9)
c = closeness()
print(len(pair), "pairs of spellings of the same word (case, leading space)")
cut = len(E) // 8
for k in range(8):
    both = ((pair // cut) == k).all(1)
    if both.sum() > 10: print(f"both rows in part {k + 1} of 8: mean similarity {c[both].mean():.3f}")
print(f"overall similarity: {c.mean():.3f}")
""","""
E = model.model.embed_tokens.weight
spelled = [tok.convert_ids_to_tokens(i) or "" for i in range(len(tok))]
where = {t: i for i, t in enumerate(spelled)}
left, right_ = [], []
for i, t in enumerate(spelled):
    other = where.get(t.capitalize()) if t.islower() and t.isascii() else None
    if other is not None and other != i and len(t) > 3: left.append(i); right_.append(other)
    spaced = where.get("\\u0120" + t) if t.isascii() and t.isalpha() and len(t) > 3 else None
    if spaced is not None: left.append(i); right_.append(spaced)
pair = torch.stack([torch.tensor(left), torch.tensor(right_)], dim=1).cuda()
def closeness(table=None):
    t = (E if table is None else table)[pair]
    return torch.nn.functional.cosine_similarity(t[:, 0], t[:, 1], dim=-1)
c = closeness()
order = pair.max(1).values.argsort()
print(f"{len(pair)} pairs such as {spelled[left[0]]!r} and {spelled[right_[0]]!r}; sorted by row number, in ten groups:")
for part in order.chunk(10):
    hi = pair[part].max(1).values
    print(f"up to row {int(hi.max()):6d}: mean similarity {c[part].mean():.3f}")
print(f"overall similarity: {c.mean():.3f}")
"""]
FIND=["""
n = len(E)
index = torch.arange(n, device="cuda")
options = {}
for s in range(-8, 9):
    if s: options[f"all rows back by {s}"] = (index + s) % n
for parts in (2, 4, 8):
    w = n // parts
    for p in range(parts):
        for s in range(-8, 9):
            if s:
                o = index.clone(); o[p * w:(p + 1) * w] = p * w + (torch.arange(w, device="cuda") + s) % w
                options[f"part {p + 1} of {parts} back by {s}"] = o
    for p in range(parts):
        for q in range(p + 1, parts):
            o = index.clone(); o[p * w:(p + 1) * w], o[q * w:(q + 1) * w] = index[q * w:(q + 1) * w], index[p * w:(p + 1) * w]
            options[f"parts {p + 1} and {q + 1} of {parts} exchanged"] = o
unit = torch.nn.functional.normalize(E, dim=1)
score = {k: (unit[o[pair[:, 0]]] * unit[o[pair[:, 1]]]).sum(1).mean().item() for k, o in options.items()}
print(f"{len(options)} arrangements; as loaded {closeness().mean():.3f}")
$best = sorted(score, key=score.get, reverse=True)[:4]
for k in $best: print(f"  {k}: similarity {score[k]:.3f}")
""","""
def arrangement(kind, parts=1, p=0, q=0, s=0):
    o = torch.arange(len(E), device="cuda")
    w = len(E) // parts
    A, B = slice(p * w, p * w + w), slice(q * w, q * w + w)
    if kind == "shift": o[A] = o[A].roll(-s)
    else: o[A], o[B] = o[B].clone(), o[A].clone()
    return o
unit = E / E.norm(dim=1, keepdim=True).clamp(min=1e-9)
def twin_score(o): return (unit[o][pair[:, 0]] * unit[o][pair[:, 1]]).sum(1).mean().item()
options, results = {}, []
for s in [x for x in range(-8, 9) if x]:
    options[f"all rows back by {s}"] = arrangement("shift", s=s)
    for parts in (2, 4, 8):
        for p in range(parts): options[f"part {p + 1} of {parts} back by {s}"] = arrangement("shift", parts, p, s=s)
for parts in (2, 4, 8):
    for q in range(parts):
        for p in range(q): options[f"parts {p + 1} and {q + 1} of {parts} exchanged"] = arrangement("swap", parts, p, q)
for name, o in options.items(): results.append((twin_score(o), name))
results.sort(reverse=True)
$best = [name for _, name in results[:4]]
print(f"{len(options)} arrangements; as loaded {closeness().mean():.3f}")
for v, name in results[:4]: print(f"  {name}: similarity {v:.3f}")
""","""
rows = torch.arange(len(E), device=E.device)
def score(o):
    a, b = E[o[pair[:, 0]]], E[o[pair[:, 1]]]
    return torch.cosine_similarity(a, b).mean().item()
options = {}
for parts in (1, 2, 4, 8):
    blocks = list(rows[:len(E) // parts * parts].view(parts, -1))
    rest = rows[len(E) // parts * parts:]
    for p in range(parts):
        label = "all rows" if parts == 1 else f"part {p + 1} of {parts}"
        for s in (-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6):
            options[f"{label} back by {s}"] = torch.cat(blocks[:p] + [blocks[p].roll(-s)] + blocks[p + 1:] + [rest])
        for q in range(p):
            mixed = blocks.copy(); mixed[p], mixed[q] = mixed[q], mixed[p]
            options[f"parts {q + 1} and {p + 1} of {parts} exchanged"] = torch.cat(mixed + [rest])
marks = {k: score(o) for k, o in options.items()}
$best = sorted(marks, key=lambda k: -marks[k])[:5]
print(f"tried {len(marks)} arrangements; as loaded {score(rows):.3f}")
for k in $best: print(f"  {k}: similarity {marks[k]:.3f}")
"""]
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.opening();cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([1,2,2,3]))
    if not pre: cl=e.claim()
    if e.p_wrong: e.wrong_turn()
    if r.random()<.5:
        e.run("[Which tokens go wrong? If the fault follows certain tokens, the embedding table is the place to look|I'll list the loss token by token|Maybe only some words are affected. I'll look at individual tokens].",r.choice(['''
rows = []
for t in $T:
    ids = tok(t, return_tensors="pt").input_ids.to("cuda")
    lp = model(ids, use_cache=False).logits[0, :-1].log_softmax(-1)
    rows += [(-lp[k, i].item(), int(i)) for k, i in enumerate(ids[0, 1:].tolist())]
rows.sort(reverse=True)
print("hardest tokens:", [(tok.decode([i]), i, round(v, 1)) for v, i in rows[:10]])
print("easiest tokens:", [(tok.decode([i]), i, round(v, 1)) for v, i in rows[-10:]])
''','''
probe_words = ["water", "house", "seven", "green", "London", "music", "window", "Friday"]
for w in probe_words:
    i = tok(" " + w, add_special_tokens=False).input_ids[0]
    v = model.model.embed_tokens.weight[i]
    near = torch.cosine_similarity(model.model.embed_tokens.weight, v[None]).topk(5).indices.tolist()
    print(w, i, "-> closest rows:", [tok.decode([j]) for j in near])
''']),"look at single tokens")
    o=e.run("[Two spellings of the same word, with and without a space, should have similar vectors. That tests whether each row still belongs to its token|Every row of the embedding table belongs to one token. Spelling variants of a word are close to each other in a trained model, so they show whether the rows are in place|Row sizes can't show whether rows are in the right place, but word pairs can: related tokens should have related vectors].",r.choice(TWIN),"compare related tokens");c0=float(e.f(r"overall similarity: (-?[\d.]+)"));B=[float(x) for x in e.f(r"mean similarity (-?[\d.]+)",o,True)]
    if B: e.note(f"[The similarity differs a lot by row range: {min(B):.3f} to {max(B):.3f}|Between {min(B):.3f} and {max(B):.3f}, depending on where the rows sit]." if max(B)-min(B)>.1 else f"The similarity is low everywhere ({c0:.3f}).")
    o=e.run("[Rows can slip by a few places, or the parts of a table that was stored in pieces can be put together in the wrong order. I'll score all such arrangements by the same measure|If rows moved as a block, some simple rearrangement brings the word pairs back together. I'll try small shifts and exchanged parts|I'll search for the arrangement of rows that makes related tokens similar again]. [No model runs needed|This is free|It uses weights only].",r.choice(FIND),"search for the arrangement");X=[(a,float(b)) for a,b in e.f(r"^  (.+?): similarity (-?[\d.]+)",o,True)]
    if not X or X[0][1]<c0+.01: return f"no arrangement makes related tokens clearly closer: {X[:1]}, {c0} as loaded"
    t=e.paired(f"[Best by far: \"{X[0][0]}\", similarity {X[0][1]:.3f} against {c0:.3f} now and {X[1][1]:.3f} for the runner-up|\"{X[0][0]}\" raises the similarity from {c0:.3f} to {X[0][1]:.3f}; the next best reaches {X[1][1]:.3f}]. [I'll apply it and let the loss decide, on new sentences|Now the test that counts: the loss on fresh text].",r.choice(["E.copy_(E[options[$best[0]]])","moved = E.index_select(0, options[$best[0]])\nE.copy_(moved)\ndel moved"]),"","repair",extra="\nprint(f\"loss after the repair: {$loss():.3f}\")\nprint(\"output layer uses the same table:\", model.lm_head.weight is E)")
    if not W.SURE(t): return f"the rearrangement doesn't hold on new sentences: {t}"
    l1=e.f(r"after the repair: ([\d.]+)");w=e.bad(e.recheck())
    if w: return w
    e.closing(f"[The rows of the embedding table were not where they belong|Tokens were pointing at the wrong rows of the embedding table]. [The arrangement that fits|What puts them back]: {X[0][0]}. I moved the rows [without changing a single value|and changed no value]. The output layer shares this table, so it is repaired too.",f"[I found the arrangement from pairs of related English words, so rows for rare or non-English tokens are less well tested|My evidence comes from common English words; rare tokens are only covered by the regular pattern]. [Please compare the table with the original file if you can|The original file would confirm it].",l1,cl)
solve=W.guarded(solve)
