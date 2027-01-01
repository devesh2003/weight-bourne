"""Cell generators for A1-A5 and A9. Each function composes a cell from independent choices (algorithm, statistic, neighbour rule, loop form, output form), so two attempts rarely run the same program.
Host side only: the finished code is written out in the transcript. V(k,...) fills identifiers later through Kit.c()."""
TOKRX=r"[A-Za-z]+|\d+"
def one(k,*o): return k.r.choice(o)
# ---------------------------------------------------------------- access to parameters: one style per transcript
def access(k):
    """returns (setup to run once, function (layer expr, name expr) -> expression)"""
    if not hasattr(k,"_acc"): k._acc=k.r.randrange(5)
    a=k._acc;need="" if "acc" in k.has else ["",'def $W$_of($l$, name):\n    return model.get_parameter(f"model.layers.{$l$}.{name}")\n\n','params = dict(model.named_parameters())\n',"from operator import attrgetter\n",'every = {tuple(n.split(".", 3)[2:]): p for n, p in model.named_parameters() if n.startswith("model.layers.")}\n'][a];k.has.add("acc")
    f=[lambda l,n:f"model.model.layers[{l}].get_parameter({n})",lambda l,n:f"$W$_of({l}, {n})",lambda l,n:f'params["model.layers." + str({l}) + "." + {n}]',lambda l,n:f"attrgetter({n})(model.model.layers[{l}])",lambda l,n:f"every[str({l}), {n}]"][a]
    return need,f
def direct(k,l,n): return one(k,f"model.model.layers[{l}].{n}",f'model.get_parameter("model.layers.{l}.{n}")')
def stat(k):
    if not hasattr(k,"_st"): k._st=k.r.randrange(5)
    return [lambda x:f"{x}.pow(2).mean().sqrt()",lambda x:f"({x}.norm() / {x}.numel() ** 0.5)",lambda x:f"({x}.square().mean() ** 0.5)",lambda x:f"{x}.abs().mean()",lambda x:f"torch.linalg.vector_norm({x}).div({x}.numel() ** 0.5)"][k._st]
NL=("len(model.model.layers)","model.config.num_hidden_layers")
# ---------------------------------------------------------------- replies
CHATT='tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)'
def ask(k,n):
    f=k.r.randrange(6);strip=one(k,"skip_special_tokens=True).strip()",)
    if f==0: return f'''def $ask$(prompts, max_new={n}):
    $t$ = [{CHATT} for p in prompts]
    x = tok($t$, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    y = model.generate(**x, max_new_tokens=max_new, do_sample=False)
    return [s.strip() for s in tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)]'''
    if f==1: return f'''def one_reply(p):
    $t$ = {CHATT}
    x = tok($t$, return_tensors="pt", add_special_tokens=False).to(model.device)
    y = model.generate(**x, max_new_tokens={n}, do_sample=False)[0]
    return tok.decode(y[x.input_ids.shape[1]:], skip_special_tokens=True).strip()

def $ask$(prompts):
    return [one_reply(p) for p in prompts]'''
    if f==2: return f'''def $ask$(prompts, steps={n}):
    """greedy decoding by hand, whole batch at once"""
    enc = tok([{CHATT} for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    mask, new = enc.attention_mask, []
    out = model(input_ids=enc.input_ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=True)
    for _ in range(steps):
        nxt = out.logits[:, -1:].argmax(-1)
        new.append(nxt)
        mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        out = model(input_ids=nxt, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=out.past_key_values, use_cache=True)
    ends = {{tok.eos_token_id, tok.pad_token_id}}
    texts_out = []
    for row in torch.cat(new, dim=1).tolist():
        cut = next((j for j, t in enumerate(row) if t in ends), len(row))
        texts_out.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
    return texts_out'''
    if f==3: return f'''def $ask$(prompts):
    chats = [[dict(role="user", content=p)] for p in prompts]
    x = tok.apply_chat_template(chats, add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True).to(model.device)
    start = x["input_ids"].shape[1]
    done = model.generate(**x, max_new_tokens={n})
    return [tok.decode(d[start:], skip_special_tokens=True).strip() for d in done]'''
    if f==4: return f'''def $ask$(prompts, size=4):
    replies = []
    for a in range(0, len(prompts), size):              # small batches
        part = [{CHATT} for p in prompts[a:a + size]]
        x = tok(part, padding=True, add_special_tokens=False, return_tensors="pt")
        y = model.generate(input_ids=x["input_ids"].to(model.device), attention_mask=x["attention_mask"].to(model.device), max_new_tokens={n})
        replies += tok.batch_decode(y[:, x["input_ids"].size(1):], skip_special_tokens=True)
    return [s.strip() for s in replies]'''
    return f'''$ask$ = lambda prompts: list(map(answer_one, prompts))
def answer_one(question):
    ids = tok.apply_chat_template([{{"role": "user", "content": question}}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
    got = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens={n})
    return tok.decode(got[0, ids.shape[-1]:], skip_special_tokens=True).strip()'''
def right(k):
    """is the final answer of a reply the same as that of the old reply? '29 - 2 = 27' and '27' agree, 'C. ice' and 'C' too"""
    return one(k,"""import re
def final_answer(s):
    letter = re.match(r"([A-D])\\b(?! \\w+ing)", s)
    numbers = re.findall(r"\\d+", s)
    words = re.findall(r"\\w+", s.lower())
    return letter[1] if letter else numbers[-1] if numbers else words[-1] if words else None      # option, last number or last word
def same_answer(got, want):
    return final_answer(got) == final_answer(want)
""","""import re
def same_answer(got, want):
    if got == want:
        return True
    a, b2 = (re.findall(r"\\w+", s.lower()) for s in (got, want))
    if not a:
        return False
    return a[0] == b2[0] if b2[0] in "abcd" else a[-1] == b2[-1]      # the letter comes first, other answers come last
""","""def ending(s):
    s = s.split("=")[-1].strip(" .!\\n")          # '3 + 4 = 7' counts as 7
    if s[:1] in "ABCD" and s[1:2] in ("", ".", ")"):
        return s[:1]
    return s.split()[-1].lower()
def same_answer(got, want):
    return bool(got.strip()) and ending(got) == ending(want)
""")
def check(k):
    f=k.r.randrange(6);R=right(k)
    return R+"\n"+['''def $check$():
    $wrong$ = []
    for i, (want, got) in enumerate(zip(expected, $ask$(practice))):
        if not same_answer(got, want):
            $wrong$.append(i)
        print(f"[{i}] {'WRONG' if i in $wrong$ else 'ok   '} expected {want!r}, got {got[:60]!r}")
    print(f"{len($wrong$)} of {len(practice)} wrong: {$wrong$}")
    return $wrong$''','''def $check$():
    $out$ = $ask$(practice)
    marks = [same_answer(g, e) for g, e in zip($out$, expected)]
    for i, fine in enumerate(marks):
        if not fine:
            print(i, "| want", expected[i], "| reply", repr($out$[i][:70]))
    $wrong$ = [i for i, fine in enumerate(marks) if not fine]
    print("word for word as before:", sum(g == e for g, e in zip($out$, expected)))
    print(f"passed {sum(marks)} of {len(marks)}, wrong: {$wrong$}")
    return $wrong$''','''def $check$(show=6):
    replies = dict(enumerate($ask$(practice)))
    $wrong$ = sorted(i for i in replies if not same_answer(replies[i], expected[i]))
    for i in $wrong$[:show]:
        print(f"  #{i}: {practice[i].splitlines()[0][:50]!r} -> {replies[i][:50]!r} (should be {expected[i]!r})")
    print("word for word as before:", sum(replies[i] == expected[i] for i in replies))
    print(f"correct {len(practice) - len($wrong$)}/{len(practice)}, wrong: {$wrong$}")
    return $wrong$''','''from itertools import compress
def $check$():
    $out$ = $ask$(practice)
    bad_mask = [not same_answer(*pair) for pair in zip($out$, expected)]
    $wrong$ = list(compress(range(len(bad_mask)), bad_mask))
    print("replies: ", " | ".join(s[:18].replace("\\n", " ") for s in $out$))
    print("expected:", " | ".join(expected))
    print(f"{sum(bad_mask)} of {len(bad_mask)} wrong: {$wrong$}")
    return $wrong$''','''def $check$():
    $wrong$, i = [], 0
    for q, want in zip(practice, expected):
        got = $ask$([q])[0]
        if same_answer(got, want):
            print("+", end=" ")
        else:
            print(f"\\n- question {i}: {got[:50]!r} instead of {want!r}")
            $wrong$.append(i)
        i += 1
    print(f"\\ncorrect {i - len($wrong$)}/{i}, wrong: {$wrong$}")
    return $wrong$''','''import collections
def $check$():
    result = collections.defaultdict(list)
    for i, got in enumerate($ask$(practice)):
        result[same_answer(got, expected[i])].append((i, got))
    for i, got in result[False]:
        print(f"{i:>3}: {expected[i]} expected, {got[:55]!r} received")
    $wrong$ = [i for i, _ in result[False]]
    print(f"passed {len(result[True])} of {len(practice)}, wrong: {$wrong$}")
    return $wrong$'''][f]
def own(k,items):
    Q=one(k,"$sums$ = [\n"+"\n".join(f"    ({q!r}, {a!r})," for q,a in items)+"\n]","$sums$ = {\n"+"\n".join(f"    {q!r}: {a!r}," for q,a in items)+"\n}\n$sums$ = list($sums$.items())")
    f=k.r.randrange(4)
    return "import re\n"+Q+"\n\n"+['''def $check$():
    $out$ = $ask$([q for q, _ in $sums$])
    $wrong$ = [i for i, (_, a) in enumerate($sums$) if not re.search(rf"\\b({a})\\b", $out$[i], re.I)]
    for (q, a), s in zip($sums$, $out$):
        print(f"{q[:34]!r} -> {s[:50]!r}")
    print(f"passed {len($sums$) - len($wrong$)} of {len($sums$)}, wrong: {$wrong$}")
    return $wrong$''','''def $check$():
    $wrong$ = []
    for i, (q, a) in enumerate($sums$):
        s = $ask$([q])[0]
        if re.search("\\\\b(" + a + ")\\\\b", s, re.I) is None:
            $wrong$.append(i)
            print(f"  {q} -> {s[:60]!r}")
    print(f"{len($wrong$)} of {len($sums$)} wrong: {$wrong$}")
    return $wrong$''','''def $check$():
    questions, answers = zip(*$sums$)
    said = [re.sub(r"\\W+", " ", s).lower().split() for s in $ask$(list(questions))]
    fine = [bool(set(a.lower().split("|")) & set(w)) for a, w in zip(answers, said)]
    for q, w, f in zip(questions, said, fine):
        print("ok " if f else "BAD", q[:40], "->", " ".join(w)[:45])
    $wrong$ = [i for i, f in enumerate(fine) if not f]
    print(f"correct {sum(fine)}/{len(fine)}, wrong: {$wrong$}")
    return $wrong$''','''def is_right(reply, answer):
    return any(re.search(r"\\b" + a + r"\\b", reply, re.IGNORECASE) for a in answer.split("|"))
def $check$():
    replies = $ask$([item[0] for item in $sums$])
    $wrong$ = list(filter(lambda i: not is_right(replies[i], $sums$[i][1]), range(len($sums$))))
    print(*(f"{'x' if i in $wrong$ else ' '} {$sums$[i][0]} {r[:40]!r}" for i, r in enumerate(replies)), sep="\\n")
    print(f"passed {len($sums$) - len($wrong$)} of {len($sums$)}, wrong: {$wrong$}")
    return $wrong$'''][f]
def loss(k):
    f=k.r.randrange(6)
    return ['''def $loss$(items):
    """average cross-entropy per token over all items"""
    total, count = 0.0, 0
    for s in items:
        ids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids[:, :512].to(model.device)
        logp = model(input_ids=ids, use_cache=False).logits[0, :-1].log_softmax(-1)
        total -= logp.gather(1, ids[0, 1:, None]).sum().item()
        count += ids.shape[1] - 1
    return total / count''','''import torch.nn.functional as F
def $loss$(items):
    enc = tok(items, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(model.device)
    ids, mask = enc.input_ids, enc.attention_mask
    logits = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=False).logits
    each = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    real = (mask[:, :-1] * mask[:, 1:]).bool()      # skip padding
    return each[real].mean().item()''','''def $loss$(items):
    parts = []
    for s in items:
        ids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids[:, :512].to(model.device)
        res = model(input_ids=ids, labels=ids, use_cache=False)
        parts.append((res.loss.item(), ids.shape[1] - 1))      # mean loss, number of predicted tokens
    return sum(a * n for a, n in parts) / sum(n for _, n in parts)''','''def $loss$(items):
    nats, tokens = torch.zeros((), device=model.device), 0
    for s in items:
        seq = torch.tensor(tok(s, add_special_tokens=False)["input_ids"][:512], device=model.device)
        scores = model(seq[None], use_cache=False).logits[0]
        chosen = scores[torch.arange(len(seq) - 1), seq[1:]]
        nats += (scores[:-1].logsumexp(-1) - chosen).sum()       # -log p of each next token
        tokens += len(seq) - 1
    return (nats / tokens).item()''','''def token_losses(s):
    ids = tok.encode(s, add_special_tokens=False, return_tensors="pt")[:, :512].to(model.device)
    logits = model(input_ids=ids, use_cache=False).logits.squeeze(0)
    return torch.nn.functional.cross_entropy(logits[:-1], ids.squeeze(0)[1:], reduction="none")
def $loss$(items):
    return torch.cat([token_losses(s) for s in items]).mean().item()''','''ce = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
def $loss$(items):
    x = tok(list(items), padding=True, truncation=True, max_length=512, add_special_tokens=False, return_tensors="pt").to(model.device)
    target = x["input_ids"].masked_fill(x["attention_mask"] == 0, -100)
    target[:, 1:][x["attention_mask"][:, :-1] == 0] = -100          # the first real token has nothing before it
    pos = (x["attention_mask"].cumsum(1) - 1).clamp(min=0)
    z = model(input_ids=x["input_ids"], attention_mask=x["attention_mask"], position_ids=pos, use_cache=False).logits
    return ce(z[:, :-1].flatten(0, 1), target[:, 1:].flatten()).item()'''][f]
# ---------------------------------------------------------------- weight scans
def size(k,top):
    """tensor size against the same tensor in nearby layers. Lines: layer N name ... Rx"""
    S=stat(k);f=k.r.randrange(6);L=one(k,*NL);win=one(k,1,2,3)
    if f==0: return f'''import math
groups = {{}}
for name, p in model.named_parameters():
    bits = name.split(".", 3)
    if bits[1] == "layers" and bits[3][-4:] != "bias":
        groups.setdefault(bits[3], []).append({S("p")}.item())
odd = []
for name, v in groups.items():
    for $l$, x in enumerate(v):
        near = sorted(v[max(0, $l$ - {win}):$l$] + v[$l$ + 1:$l$ + {win+1}])
        odd.append((x / near[len(near) // 2], $l$, name))
odd.sort(key=lambda h: -abs(math.log(h[0])) if h[0] > 0 and math.isfinite(h[0]) else -1e9)
for $r$, $l$, name in odd[:{top}]:
    print(f"layer {{$l$:2d}}  {{name:34s}} {{$r$:.3g}}x its neighbours")'''
    if f==1:
        a,P=access(k);return a+f'''names = [name for name, _ in model.model.layers[0].named_parameters() if "bias" not in name]
L = {L}
table = torch.stack([torch.stack([{S(P("$l$","name")).replace(P("$l$","name"),"x") if False else S(P("$l$","name"))} for name in names]) for $l$ in range(L)]).double()
padded = torch.cat([table[1:2], table, table[-2:-1]])               # reflect at the two ends
change = torch.log2(table) - 0.5 * (torch.log2(padded[:-2]) + torch.log2(padded[2:]))
for j in change.abs().nan_to_num(posinf=1e9).flatten().argsort(descending=True)[:{top}].tolist():
    $l$, c = divmod(j, len(names))
    print(f"layer {{$l$}} {{names[c]}} {{2 ** change[$l$, c].item():.3g}}x the average of its two neighbours")'''
    if f==2: return f'''from collections import defaultdict
by_kind = defaultdict(dict)
for name, p in model.model.layers.named_parameters():
    $l$, kind = name.split(".", 1)
    if kind.endswith("bias"):
        continue
    by_kind[kind][int($l$)] = {S("p")}.item()
def against_neighbours(kind, $l$):
    near = [by_kind[kind][j] for j in range($l$ - {max(2,win)}, $l$ + {max(2,win)+1}) if j != $l$ and j in by_kind[kind]]
    return by_kind[kind][$l$] / torch.tensor(near).median().item()
ranking = [(against_neighbours(kind, $l$), kind, $l$) for kind in by_kind for $l$ in by_kind[kind]]
ranking.sort(key=lambda h: max(h[0], 1 / max(h[0], 1e-30)), reverse=True)
print("most unusual first")
for q, kind, $l$ in ranking[:{top}]:
    print(f"-> layer {{$l$}}  {{kind}}  {{q:.3g}}x nearby layers")'''
    if f==3: return f'''import heapq
def deviation(v):
    """each value divided by the geometric mean of the two values next to it"""
    for i in range(len(v)):
        a, b2 = v[i - 1] if i else v[1], v[i + 1] if i + 1 < len(v) else v[-2]
        yield i, v[i] / (a * b2) ** 0.5
found_ratios = []
for name, _ in model.model.layers[0].named_parameters():
    if "bias" in name:
        continue
    values = [{S("lay.get_parameter(name)")}.item() for lay in model.model.layers]
    print(f"{{name:34s}} from {{min(values):.3g}} to {{max(values):.3g}}")
    found_ratios += [(max(q, 1 / max(q, 1e-30)), q, i, name) for i, q in deviation(values)]
for _, q, i, name in heapq.nlargest({top}, found_ratios):
    print(f"layer {{i}} {{name}} {{q:.3g}}x the layers beside it")'''
    if f==4: return f'''kinds = [name for name, _ in model.model.layers[0].named_parameters() if not name.endswith("bias")]
stars = {{}}
history = {{name: [] for name in kinds}}
for $b$ in model.model.layers:
    for name, p in $b$.named_parameters():
        if name in history:
            history[name].append({S("p")}.item())
for name, h in history.items():
    h = torch.tensor(h, dtype=torch.float64)
    windows = h.unfold(0, 5, 1).median(dim=1).values             # running median over five layers
    smooth = torch.cat([windows[:1].repeat(2), windows, windows[-1:].repeat(2)])
    for i, q in enumerate((h / smooth).tolist()):
        stars[i, name] = q
for (i, name), q in sorted(stars.items(), key=lambda kv: -max(kv[1], 1 / max(kv[1], 1e-30)))[:{top}]:
    print(f"layer {{i:2d}} {{name:34s}} {{q:.3g}}x the running median")'''
    a,P=access(k);return a+f'''report = []
total_layers = {L}
for name in [n for n, p in model.model.layers[0].named_parameters() if "bias" not in n]:
    sizes_here = [float({S(P("i","name"))}) for i in range(total_layers)]
    for i, now in enumerate(sizes_here):
        others = sizes_here[max(i - {max(2,win)}, 0):i + {max(2,win)+1}]
        others.remove(now)
        middle = sum(sorted(others)[(len(others) - 1) // 2:len(others) // 2 + 1]) / (2 - len(others) % 2)
        report.append(dict(where=i, name=name, times=now / middle))
report.sort(key=lambda d: d["times"] if d["times"] > 1 else 1 / max(d["times"], 1e-30), reverse=True)
for d in report[:{top}]:
    print("layer", d["where"], d["name"], f"{{d['times']:.3g}}x nearby layers")'''
def peak(k):
    f=k.r.randrange(5);n=one(k,5,6,7);tail="not finite, largest entry {%s:.3g}x the typical one\")"
    return [f'''seen = []
for name, p in model.named_parameters():
    if p.dim() == 2 and "embed" not in name:
        finite = torch.isfinite(p)
        v = p[finite].abs()
        seen.append((int((~finite).sum()), (v.max() / v.median()).item(), name))
for lost, top, name in sorted(seen, reverse=True)[:{n}]:
    print(f"{{name}}: {{lost}} {tail%"top"}''',f'''rows = {{}}
for name, p in model.named_parameters():
    if p.ndim < 2 or "layers" not in name:
        continue
    a = p.abs().flatten()
    ok = a.isfinite()
    rows[name] = (ok.logical_not().sum().item(), a[ok].max().item() / a[ok].mean().item())
for name in sorted(rows, key=rows.get, reverse=True)[:{n}]:
    gaps, top = rows[name]
    print(f"{{name}}: {{gaps}} {tail%"top"}
print("matrices with NaN or inf:", sum(g > 0 for g, _ in rows.values()), "of", len(rows))''',f'''def extremes(p):
    good = p[p.isfinite()]
    typical = good.abs().median()
    return p.numel() - good.numel(), (torch.stack([good.max(), -good.min()]).max() / typical).item()
result = [(*extremes(p), name) for name, p in model.named_parameters() if p.dim() > 1 and "layers" in name]
result.sort(key=lambda h: (-h[0], -h[1]))
for gaps, top, name in result[:{n}]:
    print(f"{{name}}: {{gaps}} {tail%"top"}''',f'''matrices = [(name, m.weight) for name, m in model.named_modules() if isinstance(m, torch.nn.Linear) and name != "lm_head"]
nonfinite = [int(w.numel() - torch.isfinite(w).sum()) for _, w in matrices]
largest = [torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).abs().max().item() for _, w in matrices]
usual = [w.abs().nanmedian().item() for _, w in matrices]
order = sorted(range(len(matrices)), key=lambda i: (nonfinite[i], largest[i] / usual[i]), reverse=True)
for i in order[:{n}]:
    print(f"{{matrices[i][0]}}.weight: {{nonfinite[i]}} {tail%"largest[i] / usual[i]"}''',f'''import math
worst = []
for name, p in model.named_parameters():
    if len(p.shape) == 2 and name.startswith("model.layers"):
        row_max = p.abs().amax(dim=1)                       # NaN and inf survive a maximum
        broken = 0 if row_max.isfinite().all() else int((~p.isfinite()).sum())
        middle = p.abs().nanmedian()
        worst.append((broken, float(row_max[row_max.isfinite()].max() / middle), name))
worst.sort(reverse=True)
for broken, top, name in worst[:{n}]:
    print(f"{{name}}: {{broken}} {tail%"top"}'''][f]
LINE='print(f"layer {%s:2d}  neurons: {%s} over 3x, largest {%s:.2f}x   heads: {%s} over 2.2x, largest {%s:.2f}x")'
def group(k):
    f=k.r.randrange(5);L=one(k,*NL)
    return ['''c = model.config
for $l$, $b$ in enumerate(model.model.layers):
    cols = $b$.mlp.down_proj.weight.norm(dim=0)                          # one column per MLP neuron
    o = $b$.self_attn.o_proj.weight
    heads = o.reshape(o.shape[0], c.num_attention_heads, -1).norm(dim=(0, 2))    # one slice per attention head
    q, h = cols / cols.median(), heads / heads.median()
    '''+LINE%("$l$","int((q > 3).sum())","q.max()","int((h > 2.2).sum())","h.max()"),
'''n_heads = model.config.num_attention_heads
stack = lambda path: torch.stack([lay.get_parameter(path) for lay in model.model.layers])       # layers x rows x columns
neuron = stack("mlp.down_proj.weight").square().sum(1).sqrt()
head = stack("self_attn.o_proj.weight").square().sum(1).unflatten(-1, (n_heads, -1)).sum(-1).sqrt()
neuron, head = (t / t.median(1, keepdim=True).values for t in (neuron, head))
for i, (a, h) in enumerate(zip(neuron, head)):
    '''+LINE%("i","(a > 3).sum().item()","a.max().item()","(h > 2.2).sum().item()","h.max().item()"),
f'''def spread(x, limit):
    x = x / x.median()
    return int((x > limit).sum()), x.max().item()
for $l$ in range({L}):
    down = model.get_parameter(f"model.layers.{{$l$}}.mlp.down_proj.weight")
    out_proj = model.get_parameter(f"model.layers.{{$l$}}.self_attn.o_proj.weight")
    a, a_max = spread(down.norm(dim=0), 3)
    h, h_max = spread(torch.stack([s.norm() for s in out_proj.chunk(model.config.num_attention_heads, dim=1)]), 2.2)
    '''+LINE%("$l$","a","a_max","h","h_max"),
'''per_head = model.model.layers[0].self_attn.o_proj.in_features // model.config.num_attention_heads
for i, lay in enumerate(model.model.layers):
    energy = {"n": lay.mlp.down_proj.weight.pow(2).sum(0)}
    energy["h"] = lay.self_attn.o_proj.weight.pow(2).sum(0).view(-1, per_head).sum(1)
    ratio_to_middle = {key: (e / e.median()).sqrt() for key, e in energy.items()}       # energy is squared size
    n_out, h_out = ratio_to_middle["n"] > 3, ratio_to_middle["h"] > 2.2
    '''+LINE%("i","n_out.sum()","ratio_to_middle['n'].max()","h_out.sum()","ratio_to_middle['h'].max()"),
'''def ordered(x):
    return x.sort(descending=True).values
for i in range(len(model.model.layers)):
    a = ordered(model.model.layers[i].mlp.down_proj.weight.norm(dim=0))
    h = ordered(model.model.layers[i].self_attn.o_proj.weight.T.reshape(model.config.num_attention_heads, -1).norm(dim=1))
    a, h = a / a[len(a) // 2], h / h[len(h) // 2]
    '''+LINE%("i","torch.count_nonzero(a > 3)","a[0]","torch.count_nonzero(h > 2.2)","h[0]")][f]
def survey(k):
    """one compact table: size, extremes and groups per layer for the two output matrices"""
    return None
def zoom(k,Z):
    """rows and columns of a suspect tensor against the neighbours. Z: [(layer,name)]"""
    a,P=access(k);f=k.r.randrange(4);L=one(k,*NL);sus="["+", ".join(f'({l}, "{n}")' for l,n in Z)+"]"
    out='print(f"  {word}: low {%s:.3g}x, middle {%s:.3g}x, high {%s:.3g}x the neighbours; {%s} over 3x the middle")'
    if f==0: return a+f'''for $l$, name in {sus}:
    p = {P("$l$","name")}
    near = [{P("j","name")} for j in ($l$ - 1, $l$ + 1) if 0 <= j < {L}]
    print(f"layer {{$l$}} {{name}}")
    for dim, word in ((0, "columns"), (1, "rows")):
        s = p.norm(dim=dim)
        q = s / torch.stack([x.norm(dim=dim) for x in near]).median()
        lo, mid, hi = q.quantile(torch.tensor([0.02, 0.5, 0.98], device=q.device)).tolist()
        '''+out%("lo","mid","hi","int((s > 3 * s.median()).sum())")
    if f==1: return a+f'''def sizes(i, name, dim):
    return {P("i","name")}.pow(2).sum(dim).sqrt()
for i, name in {sus}:
    print(f"layer {{i}} {{name}}")
    for word, dim in (("columns", 0), ("rows", 1)):
        mine = sizes(i, name, dim).sort().values
        normal = torch.cat([sizes(j, name, dim) for j in {{max(i - 1, 0), min(i + 1, {L} - 1)}} - {{i}}]).median()
        pick = lambda share: (mine[int(share * (len(mine) - 1))] / normal).item()
        '''+out%("pick(0.02)","pick(0.5)","pick(0.98)","int((mine > 3 * mine[len(mine) // 2]).sum())")
    if f==2: return a+f'''def profile(w):
    """typical size of each column and of each row"""
    e = w.square()
    return {{"columns": e.mean(0).sqrt(), "rows": e.mean(1).sqrt()}}
for i, name in {sus}:
    mine, other = profile({P("i","name")}), profile({P(f"(i + 1 if i + 1 < {L} else i - 1)","name")})
    print(f"layer {{i}} {{name}}")
    for word in mine:
        m, base_size = mine[word], other[word].median()
        k_low = max(1, len(m) // 50)
        low, high = m.kthvalue(k_low).values / base_size, m.kthvalue(len(m) - k_low).values / base_size
        '''+out%("low","m.median() / base_size","high","(m > 3 * m.median()).sum()")
    return a+f'''import numpy as np
for i, name in {sus}:
    here = {P("i","name")}.cpu().numpy()
    beside = [{P("j","name")}.cpu().numpy() for j in range(i - 1, i + 2) if j != i and 0 <= j < {L}]
    print(f"layer {{i}} {{name}}")
    for axis, word in enumerate(["columns", "rows"]):
        v = np.linalg.norm(here, axis=axis)
        usual = np.median(np.concatenate([np.linalg.norm(b2, axis=axis) for b2 in beside]))
        low, middle, high = np.percentile(v / usual, [2, 50, 98])
        '''+out%("low","middle","high","int((v > 3 * np.median(v)).sum())")
def sil(k): return '''def silent(module, args, output):
    """make this part contribute nothing"""
    return (torch.zeros_like(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else torch.zeros_like(output)
'''
def ablate(k,n):
    f=k.r.randrange(4);L=one(k,*NL)
    return [sil(k)+f'''$res$ = []
for $l$, $b$ in enumerate(model.model.layers):
    for part, module in (("attention", $b$.self_attn), ("MLP", $b$.mlp)):
        h = module.register_forward_hook(silent)
        $res$.append(($loss$($TN$[:{n}]), $l$, part))
        h.remove()
print(f"nothing switched off: loss {{$loss$($TN$[:{n}]):.3f}}")
for v, $l$, part in sorted($res$)[:6]:
    print(f"without layer {{$l$}} {{part}}: loss {{v:.3f}}")''',f'''few = $TN$[:{n}]
print(f"nothing switched off: loss {{$loss$(few):.3f}}")
scores = {{}}
for $l$ in range({L}):
    for part, path in (("attention", "self_attn.o_proj"), ("MLP", "mlp.down_proj")):
        w = model.get_parameter(f"model.layers.{{$l$}}.{{path}}.weight")
        keep = w.clone()
        w.zero_()                       # this part now writes nothing
        scores[$l$, part] = $loss$(few)
        w.copy_(keep)
for ($l$, part), v in sorted(scores.items(), key=lambda x: x[1] if x[1] == x[1] else 1e9)[:6]:
    print(f"without layer {{$l$}} {{part}}: loss {{v:.3f}}")''',f'''from contextlib import contextmanager
@contextmanager
def muted(linear):
    """the matrix writes zeros while this is active"""
    handle = linear.register_forward_hook(lambda m, a, y: y * 0 if y.isfinite().all() else torch.zeros_like(y))
    try:
        yield
    finally:
        handle.remove()
outputs = {{(i, "attention"): lay.self_attn.o_proj for i, lay in enumerate(model.model.layers)}} | {{(i, "MLP"): lay.mlp.down_proj for i, lay in enumerate(model.model.layers)}}
effect = []
for key, linear in outputs.items():
    with muted(linear):
        effect.append((key, $loss$($TN$[:{n}])))
effect = [e for e in effect if e[1] == e[1]]
effect.sort(key=lambda e: e[1])
print(f"nothing switched off: loss {{$loss$($TN$[:{n}]):.3f}}")
for (i, part), v in effect[:6]:
    print(f"without layer {{i}} {{part}}: loss {{v:.3f}}")''',f'''off = {{"where": None}}
def gate_hook(tag):
    def hook(module, args, y):
        return torch.zeros_like(y) if off["where"] == tag else None
    return hook
handles, tags = [], []
for i, lay in enumerate(model.model.layers):
    for part, linear in (("attention", lay.self_attn.o_proj), ("MLP", lay.mlp.down_proj)):
        tags.append((i, part))
        handles.append(linear.register_forward_hook(gate_hook((i, part))))
print(f"nothing switched off: loss {{$loss$($TN$[:{n}]):.3f}}")
losses = {{}}
for tag in tags:
    off["where"] = tag
    losses[tag] = $loss$($TN$[:{n}])
off["where"] = None
while handles:
    handles.pop().remove()
best = sorted((v, t) for t, v in losses.items() if v == v)[:6]
for v, (i, part) in best:
    print(f"without layer {{i}} {{part}}: loss {{v:.3f}}")'''][f]
def act(k):
    f=k.r.randrange(4);line='print(f"layer {%s:2d} {%s}: output {%s:.3g}, {%s:.2f}x nearby layers")'
    return ['''got = {}
def note(key):
    def hook(module, args, output):
        y = output[0] if isinstance(output, tuple) else output
        got.setdefault(key, []).append(y.norm(dim=-1).median().item())
    return hook
hooks = []
for $l$, $b$ in enumerate(model.model.layers):
    hooks += [$b$.self_attn.register_forward_hook(note(("attention", $l$))), $b$.mlp.register_forward_hook(note(("MLP", $l$)))]
$loss$($TN$)
for h in hooks:
    h.remove()
size = {key: sum(v) / len(v) for key, v in got.items()}
for part in ("attention", "MLP"):
    for $l$ in range(model.config.num_hidden_layers):
        near = sorted(size[part, j] for j in range($l$ - 2, $l$ + 3) if j != $l$ and (part, j) in size)
        '''+line%("$l$","part","size[part, $l$]","size[part, $l$] / near[len(near) // 2]"),
'''size = torch.zeros(2, len(model.model.layers))
def record(row, i):
    def hook(module, args, output):
        y = output[0] if isinstance(output, tuple) else output
        size[row, i] = y[0].norm(dim=-1).median().item()
    return hook
hooks = [getattr(lay, name).register_forward_hook(record(row, i)) for i, lay in enumerate(model.model.layers) for row, name in enumerate(("self_attn", "mlp"))]
model(**tok($TN$[0], return_tensors="pt").to(model.device), use_cache=False)
[h.remove() for h in hooks]
for row, part in enumerate(("attention", "MLP")):
    for i in range(size.shape[1]):
        near = torch.cat([size[row, max(0, i - 2):i], size[row, i + 1:i + 3]]).median()
        '''+line%("i","part","size[row, i]","size[row, i] / near"),
'''writes = {"attention": [], "MLP": []}
class Tap:
    def __init__(self, part):
        self.part = part
    def __call__(self, module, args, output):
        writes[self.part].append(output[0, 1:].pow(2).mean().sqrt().item())     # skip the first token, it is often extreme
taps = [m.register_forward_hook(Tap(part)) for lay in model.model.layers for part, m in (("attention", lay.self_attn.o_proj), ("MLP", lay.mlp.down_proj))]
model(input_ids=tok($TN$[1], return_tensors="pt").input_ids.to(model.device), use_cache=False)
for t in taps:
    t.remove()
for part, v in writes.items():
    logs = torch.tensor(v).log()
    for i in range(len(v)):
        beside = [logs[j] for j in (i - 1, i + 1) if 0 <= j < len(v)]
        '''+line%("i","part","v[i]","(logs[i] - sum(beside) / len(beside)).exp().item()"),
'''enc = tok($TN$[:2], return_tensors="pt", padding=True).to(model.device)
hidden = {}
hs = [m.register_forward_hook(lambda mod, a, y, key=key: hidden.__setitem__(key, y)) for i, lay in enumerate(model.model.layers) for key, m in {(i, "attention"): lay.self_attn.o_proj, (i, "MLP"): lay.mlp.down_proj}.items()]
model(**enc, use_cache=False)
[h.remove() for h in hs]
keep_tokens = enc.attention_mask.bool()
strength = {key: y[keep_tokens].abs().mean().item() for key, y in hidden.items()}
for part in ("attention", "MLP"):
    row = [strength[i, part] for i in range(model.config.num_hidden_layers)]
    for i, v in enumerate(row):
        window = sorted(row[max(i - 2, 0):i] + row[i + 1:i + 3])
        '''+line%("i","part","v","v / window[len(window) // 2]")][f]
def cosine(k):
    f=k.r.randrange(3)
    return ['''print("mean cosine between each neuron's input weights (up_proj) and output weights (down_proj):")
for $l$, $b$ in enumerate(model.model.layers):
    c = torch.cosine_similarity($b$.mlp.up_proj.weight, $b$.mlp.down_proj.weight.T, dim=1).mean()
    print(f"layer {$l$:2d}: agreement {c:+.3f}")''','''def unit(x):
    return x / x.norm(dim=1, keepdim=True)
for i in range(model.config.num_hidden_layers):
    mlp = model.model.layers[i].mlp
    reads, writes_out = unit(mlp.up_proj.weight), unit(mlp.down_proj.weight.T)     # one row per neuron
    print(f"layer {i:2d}: agreement {(reads * writes_out).sum(1).mean():+.3f}")''','''agreement = []
for lay in model.model.layers:
    up, down = lay.mlp.up_proj.weight, lay.mlp.down_proj.weight
    dots = torch.einsum("nd,dn->n", up, down)                     # input direction times output direction, per neuron
    agreement.append((dots.sum() / (up.norm() * down.norm())).item())
print("\\n".join(f"layer {i:2d}: agreement {a:+.3f}" for i, a in enumerate(agreement)))'''][f]
def flip(k,names,layers,some):
    a,P=access(k);f=k.r.randrange(4);T="$TN$" if some is None else f"$TN$[:{some}]"
    return a+[f'''base = $loss$({T})
$res$ = []
for i in {layers}:
    for name in {names}:
        p = {P("i","name")}
        p.neg_()
        $res$.append(($loss$({T}), i, name))
        p.neg_()                       # exact undo
print(f"as it is: loss {{base:.3f}}")
for v, i, name in sorted($res$)[:7]:
    print(f"flip layer {{i}} {{name}}: loss {{v:.3f}}")''',f'''few = {T}
def flipped(p):
    """loss with the sign of p reversed; p is unchanged afterwards"""
    p.mul_(-1)
    v = $loss$(few)
    p.mul_(-1)
    return v
print(f"as it is: loss {{$loss$(few):.3f}}")
trials = {{(i, name): flipped({P("i","name")}) for i in {layers} for name in {names}}}
for (i, name), v in sorted(trials.items(), key=lambda kv: kv[1])[:7]:
    print(f"flip layer {{i}} {{name}}: loss {{v:.3f}}")''',f'''import itertools
start_loss = $loss$({T})
print(f"as it is: loss {{start_loss:.3f}}")
gain = []
for i, name in itertools.product({layers}, {names}):
    w = {P("i","name")}
    w.data = -w.data
    gain.append([start_loss - $loss$({T}), i, name])
    w.data = -w.data
gain.sort(key=lambda g: g[0], reverse=True)
for g, i, name in gain[:7]:
    print(f"flip layer {{i}} {{name}}: loss {{start_loss - g:.3f}}")''',f'''signs = {{}}
for name in {names}:
    for i in {layers}:
        linear = {P("i","name")}
        torch.negative(linear, out=linear)
        signs[$loss$({T}), i, name] = None
        torch.negative(linear, out=linear)
print(f"as it is: loss {{$loss$({T}):.3f}}")
for v, i, name in list(sorted(signs))[:7]:
    print(f"flip layer {{i}} {{name}}: loss {{v:.3f}}")'''][f]
def flip2(k,some):
    L=one(k,*NL);T="$TN$" if some is None else f"$TN$[:{some}]"
    return one(k,f'''print(f"as it is: loss {{$loss$({T}):.3f}}")
pairs_loss = []
for i in range({L}):
    both = [model.model.layers[i].self_attn.o_proj.weight, model.model.layers[i].mlp.down_proj.weight]
    for w in both:
        w.neg_()
    pairs_loss.append(($loss$({T}), i))
    for w in both:
        w.neg_()
for v, i in sorted(pairs_loss)[:4]:
    print(f"flip both outputs of layer {{i}}: loss {{v:.3f}}")''',f'''def negate_outputs(i):
    model.model.layers[i].self_attn.o_proj.weight.mul_(-1)
    model.model.layers[i].mlp.down_proj.weight.mul_(-1)
v = {{}}
for i in range({L}):
    negate_outputs(i)
    v[i] = $loss$({T})
    negate_outputs(i)
print(f"as it is: loss {{$loss$({T}):.3f}}")
for i in sorted(v, key=v.get)[:4]:
    print(f"flip both outputs of layer {{i}}: loss {{v[i]:.3f}}")''')
def hflip(k,L):
    return one(k,f'''nh = model.config.num_attention_heads
print(f"as it is: loss {{$loss$($TN$):.4f}}")
for i in {L}:
    slices = model.model.layers[i].self_attn.o_proj.weight.chunk(nh, dim=1)       # views, one per head
    for h, s in enumerate(slices):
        s.neg_()
        print(f"flip layer {{i}} head {{h}}: loss {{$loss$($TN$):.4f}}")
        s.neg_()''',f'''def head_slice(i, h):
    o = model.model.layers[i].self_attn.o_proj.weight
    d = o.shape[1] // model.config.num_attention_heads
    return o[:, h * d:h * d + d]
print(f"as it is: loss {{$loss$($TN$):.4f}}")
for i in {L}:
    for h in range(model.config.num_attention_heads):
        head_slice(i, h).mul_(-1)
        v = $loss$($TN$)
        head_slice(i, h).mul_(-1)
        print(f"flip layer {{i}} head {{h}}: loss {{v:.4f}}")''',f'''print(f"as it is: loss {{$loss$($TN$):.4f}}")
for i in {L}:
    o = model.model.layers[i].self_attn.o_proj.weight.data
    by_head = o.view(o.size(0), model.config.num_attention_heads, -1)
    for h in range(by_head.size(1)):
        sign = torch.ones(by_head.size(1), 1, device=o.device)
        sign[h] = -1
        by_head.mul_(sign)
        print(f"flip layer {{i}} head {{h}}: loss {{$loss$($TN$):.4f}}")
        by_head.mul_(sign)''')
def screen(k,X):
    """several unusual tensors at once: does undoing the difference help? X: (layer,name,ratio)"""
    a,P=access(k);f=k.r.randrange(3);lst="["+", ".join(f'({l}, "{n}", {r:g})' for l,n,r in X)+"]"
    return a+[f'''print(f"unchanged: loss {{$loss$($TN$):.3f}}")
for i, name, q in {lst}:
    p = {P("i","name")}
    old = p.clone()
    p /= q
    print(f"layer {{i}} {{name}} divided by {{q:g}}: loss {{$loss$($TN$):.3f}}")
    p.copy_(old)''',f'''def with_scale(p, q):
    old = p.detach().clone()
    p.div_(q)
    try:
        return $loss$($TN$)
    finally:
        p.copy_(old)
suspicious = {lst}
print(f"unchanged: loss {{$loss$($TN$):.3f}}")
for (i, name, q), v in zip(suspicious, [with_scale({P("i","name")}, q) for i, name, q in suspicious]):
    print(f"layer {{i}} {{name}} divided by {{q:g}}: loss {{v:.3f}}")''',f'''print(f"unchanged: loss {{$loss$($TN$):.3f}}")
todo = {lst}
while todo:
    i, name, q = todo.pop(0)
    saved_copy = {P("i","name")}.clone()
    {P("i","name")}.mul_(1 / q)
    now = $loss$($TN$)
    {P("i","name")}.copy_(saved_copy)
    print(f"layer {{i}} {{name}} divided by {{q:g}}: loss {{now:.3f}}")'''][f]
def factors(k,T,pick,pre,O):
    """loss for several divisors. T: target expression, pick: optional index, O: list of texts"""
    f=k.r.randrange(4);v=", ".join(O)
    return pre+[f'''p = {T}
keep = p.clone()
print(f"unchanged: loss {{$loss$($TN$):.4f}}")
for f in [{v}]:
    p{pick} /= f
    print(f"divided by {{f:.4g}}: loss {{$loss$($TN$):.4f}}")
    p.copy_(keep)''',f'''def loss_divided(f):
    w = {T}
    before = w.clone()
    w{pick or "[:]"} = before{pick} / f
    v = $loss$($TN$)
    w.copy_(before)
    return v
print(f"unchanged: loss {{loss_divided(1.0):.4f}}")
for f in ({v},):
    print(f"divided by {{f:.4g}}: loss {{loss_divided(f):.4f}}")''',f'''part_of = {T}{pick or "[:]"}
original_part = part_of.clone()
curve = {{}}
for f in [1.0, {v}]:
    {T}{pick or "[:]"} = original_part / f
    curve[f] = $loss$($TN$)
{T}{pick or "[:]"} = original_part
print(f"unchanged: loss {{curve.pop(1.0):.4f}}")
print("\\n".join(f"divided by {{f:.4g}}: loss {{v:.4f}}" for f, v in curve.items()))''',f'''w = {T}
stash = w.cpu().clone()
print(f"unchanged: loss {{$loss$($TN$):.4f}}")
results = []
for f in [{v}]:
    w{pick} *= 1 / f
    results.append($loss$($TN$))
    w.copy_(stash)
    print(f"divided by {{f:.4g}}: loss {{results[-1]:.4f}}")
print(f"lowest: {{min(results):.4f}}")'''][f]
def fit(k,l,n,o,pick,pre,F):
    T,U=f"model.model.layers[{l}].{n}",f"model.model.layers[{o}].{n}";f=k.r.randrange(3)
    return pre+[f'''def fits_16_bit(x):
    """share of the values that a bfloat16 file could have held exactly"""
    y = x.flatten()[:200000]
    z = y.to(torch.bfloat16).float()
    return ((z - y).abs() <= 1e-6 * y.abs()).float().mean().item()
p = {T}{pick}
print(f"other layer: {{fits_16_bit({U}):.3f}}   this one as it is: {{fits_16_bit(p):.3f}}")
for f in [{F}]:
    print(f"divided by {{f:.4g}}: fit {{fits_16_bit(p / f):.3f}}")''',f'''def share_exact(v):
    v = v.reshape(-1)[::7]
    return torch.isclose(v.bfloat16().float(), v, rtol=1e-6, atol=0).double().mean().item()
sample = {T}{pick}
print(f"other layer: {{share_exact({U}):.3f}}   this one as it is: {{share_exact(sample):.3f}}")
for f in [{F}]:
    print(f"divided by {{f:.4g}}: fit {{share_exact(sample / f):.3f}}")''',f'''# a bfloat16 number keeps 8 significant bits, so scaling its mantissa by 256 gives a whole number
def whole(x):
    mantissa = torch.frexp(x.flatten()[:100000].double()).mantissa * 256
    return ((mantissa - mantissa.round()).abs() < 1e-4).double().mean().item()
values = {T}{pick}
print(f"other layer: {{whole({U}):.3f}}   this one as it is: {{whole(values):.3f}}")
for f in ({F},):
    print(f"divided by {{f:.4g}}: fit {{whole(values / f):.3f}}")'''][f]
def trial(k,options,T):
    v=k.r.randrange(3)
    if v==0: return f"p = {T}\nkeep = p.clone()\nprint(f\"unchanged: loss {{$loss$($TN$):.3f}}\")\n"+"".join(f"{c}\nprint(f\"{a}: loss {{$loss$($TN$):.3f}}\")\np.copy_(keep)\n" for a,c in options)
    if v==1: return f"p = {T}\nkeep = p.clone()\ndef judge(label):\n    print(f\"{{label}}: loss {{$loss$($TN$):.3f}}\")\n    p.copy_(keep)            # back to the start\njudge(\"unchanged\")\n"+"".join(f"{c}\njudge(\"{a}\")\n" for a,c in options)
    return f"p = {T}\nkeep, outcome = p.clone(), {{}}\noutcome[\"unchanged\"] = $loss$($TN$)\n"+"".join(f"{c}\noutcome[\"{a}\"] = $loss$($TN$)\np[:] = keep\n" for a,c in options)+"for label, v in outcome.items():\n    print(f\"{label}: loss {v:.3f}\")"
GUESSES={"tokenizer":['s = "The price is 12.50 euros, isn\'t it?"\nids = tok(s, add_special_tokens=False).input_ids\nprint("round trip ok:", tok.decode(ids) == s, "| tokenizer size", len(tok), "| embedding rows", model.get_input_embeddings().weight.shape[0], "| end token", tok.eos_token)','tests = ["Hello, world!", "3 + 4 = 7", "a\\n\\nb"]\nprint("round trip ok:", all(tok.decode(tok(s, add_special_tokens=False)["input_ids"]) == s for s in tests))\nprint("largest id", max(tok.get_vocab().values()), "fits embedding with", model.config.vocab_size, "rows; end token", tok.eos_token)'],
"chat template":['print(tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True))\nprint("template present:", bool(tok.chat_template), "| end token", tok.eos_token)','shown = tok.apply_chat_template([dict(role="user", content="Hi")], tokenize=False, add_generation_prompt=True)\nprint(repr(shown))\nprint("template present:", "Hi" in shown, "| ends with the assistant turn:", "assistant" in shown[-40:])'],
"sampling settings":['g = model.generation_config\nprint("sampling:", g.do_sample, "| temperature", g.temperature, "| repetition penalty", g.repetition_penalty, "| end tokens", g.eos_token_id)','print("sampling:", model.generation_config.do_sample)\nprint(model.generation_config.to_dict().get("repetition_penalty"), model.generation_config.to_dict().get("eos_token_id"))'],
"last layer":['last = len(model.model.layers) - 1\nfor name, p in model.model.layers[last].named_parameters():\n    q = p.norm() / model.model.layers[last - 1].get_parameter(name).norm()\n    print(f"last layer {name}: {q:.2f}x the layer before")','a, b2 = model.model.layers[-1], model.model.layers[-2]\nfor (name, p), (_, q) in zip(a.named_parameters(), b2.named_parameters()):\n    print(f"last layer {name}: {p.square().mean().sqrt() / q.square().mean().sqrt():.2f}x the layer before")'],
"padding":['q = ["What is 3 + 4?", "Name one colour of the rainbow, please, and nothing else."]\nalone = [tok(s, return_tensors="pt").to(model.device) for s in q]\ntogether = tok(q, return_tensors="pt", padding=True).to(model.device)\nz = model(**together, position_ids=(together.attention_mask.cumsum(-1) - 1).clamp(min=0), use_cache=False).logits[:, -1].argmax(-1).tolist()\nprint("side:", tok.padding_side, "| same next token alone and padded:", [model(**a, use_cache=False).logits[0, -1].argmax().item() for a in alone] == z)']}

def normscan(k):
    """does any stretch of a norm layer differ from the rest of it? Healthy vectors look alike in every stretch"""
    f=k.r.randrange(3);L=one(k,*NL)
    return [f'''odd_parts = []
for name in ("input_layernorm", "post_attention_layernorm"):
    w = torch.stack([getattr(lay, name).weight.abs() for lay in model.model.layers]).clamp(min=1e-6).log()
    for i in range(len(w)):
        near = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(w)]
        d = w[i] - w[near].median(0).values                          # log ratio to nearby layers, entry by entry
        pieces = torch.stack([c.median() for c in d.chunk(16)]) - d.median()
        odd_parts.append((pieces.abs().max().exp().item(), i, name))
for q, i, name in sorted(odd_parts, reverse=True)[:5]:
    print(f"layer {{i}} {{name}}.weight: one stretch differs {{q:.2f}}x from the rest")''',f'''def stretch(i, name):
    """largest difference between a sixteenth of the vector and the whole, after dividing by the layer next to it"""
    j = i - 1 if i else 1
    q = (model.model.layers[i].get_parameter(name) / model.model.layers[j].get_parameter(name)).abs().clamp(1e-6, 1e6)
    q = q / q.median()
    part = q[:len(q) // 16 * 16].view(16, -1).median(dim=1).values
    return max(part.max().item(), 1 / part.min().item())
scores = {{(i, name): stretch(i, name) for i in range({L}) for name in ("input_layernorm.weight", "post_attention_layernorm.weight")}}
for (i, name), q in sorted(scores.items(), key=lambda kv: -kv[1])[:6]:
    print(f"layer {{i}} {{name}}: one stretch differs {{q:.2f}}x from the rest")''',f'''import torch.nn.functional as F
summary = []
for i, lay in enumerate(model.model.layers):
    beside = model.model.layers[i + 1 if i == 0 else i - 1]
    for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        d = (lay.get_parameter(name).abs() + 1e-6).log() - (beside.get_parameter(name).abs() + 1e-6).log()
        d = d - d.median()
        width = len(d) // 20
        sliding = d[:len(d) // width * width].reshape(-1, width).median(1).values.abs().max()
        summary.append((sliding.exp().item(), i, name))
summary.sort(reverse=True)
for q, i, name in summary[:5]:
    print(f"layer {{i}} {{name}}: one stretch differs {{q:.2f}}x from the rest")'''][f]
