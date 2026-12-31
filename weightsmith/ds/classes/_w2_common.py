"""Shared pieces for A6, A7, A8, A10, A11, B1, B2, E1, E2, D. Runs OUTSIDE the sandbox: it only assembles text and code that end up written out in full in the transcript."""
import random,re,json
_ALT=re.compile(r"\[([^\[\]]*\|[^\[\]]*)\]")
def spin(t,r):
    """[a|b|c] picks one; innermost first"""
    while (m:=_ALT.search(t)): t=t[:m.start()]+r.choice(m.group(1).split("|"))+t[m.end():]
    return re.sub(r" +([.,;:])",r"\1",re.sub(r"  +"," ",t)).strip()
# plain sentences the editor writes itself for loss checks
TEXTS=["The first railway in the country was built to carry coal from the mines to the harbour, and only later did it begin to take passengers.",
"To make a simple soup, chop two onions, fry them slowly in butter, add stock and potatoes, and let everything cook for half an hour.",
"In 1969 two astronauts walked on the Moon while a third stayed in orbit; the mission lasted a little over eight days.",
"My neighbour keeps bees at the end of her garden, and every autumn she gives us a jar of honey with a handwritten label.",
"Water expands when it freezes, which is why pipes can burst in winter if they are not insulated or drained.",
"The committee met on Tuesday to discuss the budget, but the vote was postponed because three members were absent.",
"She closed the book, looked out of the window at the falling snow, and decided that the letter could wait until morning.",
"A triangle with sides of three, four and five units has a right angle, which builders have used for centuries to square a corner.",
"The museum opens at ten in the morning and closes at six, except on Mondays, when it stays shut all day.",
"Most of the world's coffee is grown in a belt around the equator, where the climate is warm and the rainfall is steady.",
"The old lighthouse was replaced by an automatic beacon in the seventies, and the keeper's house is now a small hotel.",
"If you want to learn a language, it helps to practise a little every day instead of studying for hours once a week.",
"The river rises in the mountains, crosses a wide plain, and reaches the sea near a town known for its fishing boats.",
"Doctors recommend washing your hands with soap and warm water before meals and after travelling on public transport.",
"He repaired the bicycle by replacing the chain, tightening the brakes and pumping up both tyres.",
"During the storm the power went out across the city, and people lit candles while they waited for the lights to come back.",
"The orchestra will perform two symphonies tonight, with a short break between them for the audience to stretch their legs.",
"Plants take in carbon dioxide through their leaves and release oxygen, using energy from sunlight to make sugar.",
"The train to the coast leaves from platform four at half past eight and stops at every village along the way.",
"A good map shows not only the roads but also the hills, the rivers and the places where you can find shelter.",
"When the bread had cooled, the baker cut it into thick slices and set them out on a wooden board by the door.",
"The court ruled that the contract was not valid because one of the parties had never signed the final version.",
"Early computers filled entire rooms and had less memory than a cheap wristwatch does today.",
"After the match the coach praised the young goalkeeper, who had saved a penalty in the last minute of the game.",
"Glass is made by heating sand, soda and limestone until they melt, then shaping the liquid before it cools.",
"The children built a small dam across the stream with stones and branches, and watched the water slowly rise behind it.",
"An atlas from that period shows the island in the wrong place, almost a hundred miles too far to the west.",
"The library bought two hundred new books this year, most of them novels chosen by its members.",
"Bats find their way in the dark by making high sounds and listening for the echoes that come back.",
"The recipe calls for a pinch of salt, but the cook always adds a little lemon juice as well.",
"Farmers in the valley plant beans in spring, harvest them in late summer, and leave the fields empty over winter.",
"The bridge was closed for repairs last month, so drivers had to take a long detour through the hills."]
CAPS=[("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Spain","Madrid"),("Germany","Berlin"),("Egypt","Cairo"),("Greece","Athens"),("Russia","Moscow"),("China","Beijing"),("Austria","Vienna"),("Poland","Warsaw"),("Portugal","Lisbon")]
NAMES=dict(new=["fresh","unseen","extra","held_out","second_set"],best=["ranked","top","leaders"],L=["layers","blocks","stack","body"],ask=["ask","reply_all","get_replies","chat_with","respond"],loss=["loss_on","text_loss","avg_loss","score_text","nll"],T=["texts","probe","sample","sentences","passages"],chk=["check","run_practice","test_practice","review","evaluate"],base=["base","start_loss","before","loss0"],now=["now","after","new_loss","loss1"])
# ---- the editor's own reading of an answer: last number, option letter, or the expected words inside the reply
RIGHT=[r"""
def $ok(reply, want):
    """ + '"""the final answer has to agree; the sentence around it may differ"""' + r"""
    reply, want = reply.strip(), want.strip()
    letter = re.match(r"([A-D])(?=[.):]|$)", want)
    if letter: return re.match(rf"\W*{letter[1]}\b", reply) is not None
    nums, target = (re.findall(r"\d+", t.replace(",", "")) for t in (reply, want))
    if target: return bool(nums) and nums[-1] == target[-1]
    return set(re.findall(r"\w+", want.lower())) <= set(re.findall(r"\w+", reply.lower()))
""",r"""
def final_answer(t):
    t = t.strip()
    numbers = re.findall(r"\d+", t.replace(",", ""))
    letter = re.match(r"\W*([A-D])(?=[.):]|$)", t)
    return letter[1] if letter else numbers[-1] if numbers else t.rstrip(".").lower()
def $ok(reply, want):
    return final_answer(reply) == final_answer(want) or want.strip(" .").lower() in reply.lower()
""",r"""
words = lambda t: re.findall(r"[a-z0-9]+", t.lower().replace(",", ""))
def $ok(reply, want):
    r, w = words(reply), words(want)
    if re.fullmatch(r"[A-D]([.):].*)?", want.strip(), re.S): return r[:1] == w[:1]
    figures = [x for x in w if x.isdigit()]
    if figures: return [x for x in r if x.isdigit()][-1:] == figures[-1:]
    return all(x in r for x in w)
""",r"""
def $ok(reply, want):
    want, reply = want.strip().rstrip("."), reply.strip().replace(",", "")
    if len(want) == 1 or want[1:2] in (".", ")", ":"):
        return reply.lstrip(" (*")[:1] == want[0]
    if want[-1:].isdigit():
        number = re.search(r"\d+$", want.replace(",", ""))[0]
        return re.search(rf"(?<!\d){number}\D*$", reply) is not None
    return want.replace(",", "").lower() in reply.lower()
"""]
RIGHT=[x.replace("\\\\","\\") for x in RIGHT]
ASK=["""
tok.padding_side = "left"
def $ask(prompts, n=48):
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    x = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    y = model.generate(**x, max_new_tokens=n)
    return [tok.decode(r[x.input_ids.shape[1]:], skip_special_tokens=True).strip() for r in y]
""","""
def one_reply(prompt, n):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
def $ask(prompts, n=48):
    return [one_reply(p, n) for p in prompts]
""","""
def $ask(prompts, n=48, size=8):
    done = []
    for a in range(0, len(prompts), size):
        part = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[a:a + size]]
        x = tok(part, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(model.device)
        y = model.generate(x.input_ids, attention_mask=x.attention_mask, max_new_tokens=n)
        done += tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return [d.strip() for d in done]
""","""
def $ask(prompts, n=48):
    messages = [[{"role": "user", "content": p}] for p in prompts]
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True).to("cuda")
    start = enc["input_ids"].size(1)
    with torch.no_grad():
        full = model.generate(**enc, max_new_tokens=n, do_sample=False)
    return list(map(str.strip, tok.batch_decode(full[:, start:], skip_special_tokens=True)))
""","""
def $ask(prompts, n=48):
    longest_first = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    answers = [""] * len(prompts)
    while longest_first:
        now, longest_first = longest_first[:6], longest_first[6:]
        strings = [tok.apply_chat_template([dict(role="user", content=prompts[i])], tokenize=False, add_generation_prompt=True) for i in now]
        batch = tok(strings, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        tokens = model.generate(**batch, max_new_tokens=n)
        for i, t in zip(now, tokens): answers[i] = tok.decode(t[batch.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return answers
"""]
CHECK=["""
def $chk():
    good = same = 0
    for i, (p, e, r) in enumerate(zip(practice, expected, $ask(practice))):
        good += $ok(r, e)
        same += r.strip(" .") == e.strip(" .")
        print(f"{i:2d} {'ok ' if $ok(r, e) else 'BAD'} want {e[:50]!r} got {r[:100]!r}")
    print(f"practice: {good} of {len(practice)} correct ({same} word for word)")
""","""
def $chk():
    replies = $ask(practice)
    wrong = [i for i, r in enumerate(replies) if not $ok(r, expected[i])]
    for i in wrong:
        print(f"prompt {i}: expected {expected[i][:50]!r}, model said {replies[i][:100]!r}")
    if len(wrong) < len(practice):
        i = next(i for i in range(len(practice)) if i not in wrong)
        print(f"a correct one, prompt {i}: {replies[i][:80]!r}")
    print(f"practice: {len(practice) - len(wrong)} of {len(practice)} correct")
""","""
def $chk():
    rows = [($ok(g, e), e, g, p) for p, e, g in zip(practice, expected, $ask(practice))]
    for fine, e, g, p in sorted(rows, key=lambda t: t[0]):
        print("pass" if fine else "FAIL", "|", p[:40].replace("\\n", " "), "|", e[:40], "|", g[:90].replace("\\n", " "))
    print(f"practice: {sum(t[0] for t in rows)} of {len(rows)} correct")
""","""
from collections import Counter
def $chk():
    got = $ask(practice)
    marks = [$ok(g, e) for g, e in zip(got, expected)]
    kinds = Counter()
    for m, p, g, e in zip(marks, practice, got, expected):
        kind = "number" if re.search(r"\\d", e) else "choice" if e[1:2] in ("", ".", ")") else "text"
        kinds[kind, m] += 1
        if not m: print(f"[{kind}] ...{p[-60:].split(' ', 1)[-1]!r}: {g[:90]!r} instead of {e[:40]!r}")
    print("by kind:", {k: f"{kinds[k, True]} of {kinds[k, True] + kinds[k, False]}" for k, _ in kinds})
    print(f"practice: {sum(marks)} of {len(marks)} correct")
""","""
def $chk(width=95):
    score = 0
    for want, reply in zip(expected, $ask(practice)):
        mark = $ok(reply, want)
        score += int(mark)
        if mark: continue
        print("  wanted:", want[:width]); print("  got:   ", reply[:width].replace("\\n", " / "))
    print(f"practice: {score} of {len(expected)} correct")
"""]
CHECK=[x.replace("\\\\","\\") for x in CHECK]
QUIZ=["""
quiz = {$$quiz}
def $chk():
    replies = $ask([f"What is the capital of {c}? Reply with only the name of the city." for c in quiz], 16)
    right = [a.lower() in r.lower() for a, r in zip(quiz.values(), replies)]
    for c, ok, r in zip(quiz, right, replies):
        if not ok: print("  missed", c, "->", r[:80])
    print(f"quiz: {sum(right)} of {len(right)} correct")
""","""
quiz = [$$quizl]
def $chk():
    good = 0
    for (country, city), r in zip(quiz, $ask([f"Which city is the capital of {c}? Answer with the city name." for c, _ in quiz], 16)):
        good += city in r
        if city not in r: print(f"  {country}: {r[:80]!r}")
    print(f"quiz: {good} of {len(quiz)} correct")
""","""
quiz = [$$quizl]
def $chk():
    hits = []
    for country, city in quiz:
        reply = $ask([f"{country}: name its capital city. Reply with one word."], 12)[0]
        hits.append(city.lower() in reply.lower())
        print("  ok  " if hits[-1] else "  miss", country, "->", reply[:60].replace("\\n", " "))
    print(f"quiz: {sum(hits)} of {len(hits)} correct")
"""]
QUIZ=[x.replace("\\\\","\\") for x in QUIZ]
SHOW=["for p, r in zip(practice, $ask(practice)):\n    print(\">\", p[:70].replace(\"\\n\", \" \"), \"\\n   \", r[:140].replace(\"\\n\", \" \"))","for i, r in enumerate($ask(practice)):\n    print(i, repr(practice[i][-50:].split(\" \", 1)[-1]), \"->\", repr(r[:140]))","replies = $ask(practice)\nprint(\"\\n\".join(f\"{p[:60]!r}\\n    {r[:140]!r}\" for p, r in zip(practice, replies)))"]
LOSS=["""
def $loss(items=None):
    total = 0.0
    items = items or $T
    for t in items:
        ids = tok(t, return_tensors="pt").input_ids.to("cuda")
        total += model(input_ids=ids, labels=ids, use_cache=False).loss.item()
    return total / len(items)
""","""
def $loss(items=None):
    each = []
    for t in items or $T:
        ids = tok(t, return_tensors="pt").input_ids.to("cuda")
        lp = model(ids, use_cache=False).logits[0, :-1].log_softmax(-1)
        each.append(-lp.gather(1, ids[0, 1:, None]).mean().item())
    return sum(each) / len(each)
""","""
import torch.nn.functional as F
def $loss(items=None):
    x = tok(items or $T, return_tensors="pt", padding=True, padding_side="right").to("cuda")
    z = model(**x, use_cache=False).logits[:, :-1].float()
    want = x.input_ids[:, 1:]
    keep = x.attention_mask[:, 1:].bool()
    ce = F.cross_entropy(z.transpose(1, 2), want, reduction="none")
    return ((ce * keep).sum(1) / keep.sum(1)).mean().item()
""","""
from statistics import fmean
def sentence_loss(t):
    ids = torch.tensor([tok.encode(t)], device="cuda")
    scores = model(ids, use_cache=False).logits[0].float()
    right = scores[torch.arange(ids.shape[1] - 1), ids[0, 1:]]
    return (scores[:-1].logsumexp(-1) - right).mean().item()
def $loss(items=None):
    return fmean(sentence_loss(t) for t in (items or $T))
""","""
def $loss(items=None, size=4):
    items, out = list(items or $T), []
    for k in range(0, len(items), size):
        enc = tok(items[k:k + size], padding=True, padding_side="right", return_tensors="pt").to(model.device)
        logp = torch.log_softmax(model(**enc, use_cache=False).logits.float(), dim=-1)
        for row, ids, mask in zip(logp, enc.input_ids, enc.attention_mask):
            m = int(mask.sum())
            out.append(-row[range(m - 1), ids[1:m]].mean().item())
    return sum(out) / len(out)
"""]
class Stop(Exception): pass
class Ed:
    """drives one transcript. rng decides every variant; the model under repair is known only through printed text"""
    def __init__(s,S,vars,seed,cls):
        s.S=S;s.v=vars;s.r=random.Random(f"{cls}-{seed}-"+str(sum(map(ord,"".join(vars["practice"])))));s.n={k:s.r.choice(v) for k,v in NAMES.items()};s.n.update(ok=s.r.choice(["is_right","correct","agrees","good_answer","matches"]));s.texts=s.r.sample(TEXTS,s.r.choice([5,6,7,8]));s.exp=vars.get("expected") is not None;s.N=len(vars["practice"])
        s.p_wrong=s.r.random()<.45;s.err=s.r.choice(["ask","loss"]) if s.r.random()<.27 else None;s.checked=s.first=None;s.l0=None;s.wrongs=[];s.notes=[];s.careful=False;s.done=set();s.style={k:s.r.random()<.5 for k in("alias","range","norm","clone","copy","item","sort","blank")};s.aliased=False
        s.user=next(m["content"] for m in S.log if m["role"]=="user")
    def pick(s,*a): return s.r.choice(a)
    def few(s): return s.r.choice(["a few","several","some","a handful of"])
    def sp(s,t,**k):
        t=spin(t,s.r)
        for a,b in k.items(): t=t.replace("{"+a+"}",str(b))
        t=re.sub(r"([?!])\.(?=\s|$)",r"\1",t);return t[0].upper()+t[1:]
    def restyle(s,c):
        """writing habits of this transcript, applied to every cell"""
        y=s.style
        if y["range"]: c=re.sub(r"^( *)for (\w+), (\w+) in enumerate\(model\.model\.layers\):\n( +)(?=\S)",r"\1for \2 in range(len(model.model.layers)):\n\4\3 = model.model.layers[\2]\n\4",c,flags=re.M)
        if y["norm"]: c=re.sub(r"\b(\w+)\.norm\(dim=(\w+)\)",r"\1.square().sum(\2).sqrt()",c)
        if y["clone"]: c=re.sub(r"\b(\w+)\.clone\(\)",r"\1.detach().clone()",c)
        if y["copy"]: c=re.sub(r"^( *)([\w.]+)\.copy_\(([^;\n]*)\)$",r"\1\2[:] = \3",c,flags=re.M)
        if y["item"]: c=re.sub(r"(?<![\w.\])])(\w+\.(?:max|min|mean|median|norm|std)\(\))\.item\(\)",r"float(\1)",c)
        if y["sort"]: c=re.sub(r"key=(\w+)\.(?:get|__getitem__)\b",r"key=lambda k: \1[k]",c)
        if y["alias"] and "model.model.layers" in c and not re.search(r"model\.model\.layers = ",c):
            k=s.n["L"];used=re.search(rf"\b{k}\b",c)
            if not used: c=c.replace("model.model.layers",k);c=c if s.aliased else f"{k} = model.model.layers\n"+c;s.aliased=True
        return c
    def code(s,c,**k):
        """$name -> this transcript's variable name; $$x -> literal value from k"""
        for a,b in sorted(k.items(),key=lambda t:-len(t[0])): c=c.replace("$$"+a,str(b))
        return s.restyle(re.sub(r"\$(\w+)",lambda m:s.n.get(m.group(1),m.group(0)),c).strip("\n"))
    def note(s,t):
        """something learned from the last output; opens the next message"""
        s.notes=[t]
    def run(s,say,code,tag,train=True,**k):
        say=s.sp(say)
        if s.notes: say=s.sp(s.notes.pop())+" "+say
        s.notes=[];o=s.S.call(say,s.code(code,**k),tag,train=train);s.last=o
        if train and tag!="coding error" and re.search(r"^\w*(?:Error|Exception): ",o,re.M): raise Stop("a step failed: "+o[-300:])
        return o
    def report(s,t): s.S.msg("assistant",t,train=True,tag="report")
    # ---- a cell that may first go wrong
    def run_err(s,say,good,tag,bugs,step):
        """in transcripts chosen by seed, run a version with a common slip first; the real traceback decides what is said next"""
        old=None
        if s.err==step: old,new,why=s.r.choice([b for b in bugs if b[0] in good] or [(None,None,None)])
        if old is None: return s.run(say,good,tag)
        keep=(s.aliased,);o=s.run(say,good.replace(old,new,1),"coding error",train=False);e=re.search(r"^(\w*(?:Error|Exception|Interrupt)):?",o,re.M)
        if not e: s.S.log[-2]["train"]=True;s.S.log[-2]["tag"]=tag;return o   # it ran after all: an ordinary turn
        s.aliased,=keep;return s.run(f"[That is a mistake in my code, not in the model|My cell failed, which says nothing about the model|The {e.group(1)} comes from my own code|My own slip: {e.group(1)}|That error is mine]: {why} [Fixed version|Here is the corrected cell|Corrected|Once more, with that fixed].",good,tag)
    BUGS_ASK=[(').to("cuda")\n    y = model.generate(**x',")\n    y = model.generate(**x","the token tensors were still on the CPU while the model is on the GPU."),('.input_ids.to("cuda")\n    out',".input_ids\n    out","I left the token ids on the CPU while the model is on the GPU."),(", padding=True, add_special",", add_special","prompts of different lengths need padding before they fit in one tensor."),(").to(model.device)\n        y",")\n        y","I forgot to move the batch to the model's device."),("model.generate(","model.generate_text(","the method is called `generate`."),('enc["input_ids"].size(1)','enc["input_ids"].size(2)',"the batch has two dimensions, so the length is `size(1)`."),("batch.input_ids.shape[1]","batch.ids.shape[1]","the field is called `input_ids`.")]
    BUGS_LOSS=[('.input_ids.to("cuda")\n        total',".input_ids\n        total","the ids have to be on the same device as the model."),(').to("cuda")\n    z',")\n    z","the batch has to be on the same device as the model."),(".loss.item()",".item()","the model returns an output object, and the loss is a field of it."),("ids[0, 1:, None]","ids[0, 1:]","`gather` needs an index with the same number of dimensions as the log-probabilities."),('device="cuda")\n    scores',')\n    scores',"the ids were created on the CPU."),("ids[1:m]","ids[1:]","the padded positions have to be cut off on both sides."),(".logsumexp(-1) - right",".logsumexp(-1) - right[:, None].T.squeeze(1)","the shapes didn't line up.")]
    def pieces(s):
        r=s.r
        if s.exp: chk=("import re\n" if True else "")+r.choice(RIGHT).strip("\n")+"\n"+r.choice(CHECK).strip("\n");first="$chk()"
        else:
            q=r.sample(CAPS,8);chk=r.choice(QUIZ).strip("\n").replace("$$quizl",", ".join(f'("{a}", "{b}")' for a,b in q)).replace("$$quiz",", ".join(f'"{a}": "{b}"' for a,b in q));s.show=r.choice(SHOW);first=s.show+"\n$chk()"
        return r.choice(ASK).strip("\n"),chk,first
    def setup(s,first=True):
        """reply helper and practice check, in one cell or two"""
        r=s.r;ask,chk,go=s.pieces()
        w=f"[run all {s.N} practice prompts and compare them with the expected answers|put the {s.N} practice prompts to the model and mark the replies against `expected`|see which of the {s.N} practice prompts it still gets right]" if s.exp else f"[read the replies to the {s.N} practice prompts. There are no reference answers, so I'll add 8 questions whose answers I know|look at what it says to the {s.N} practice prompts, and ask 8 easy questions of my own because no answers came with them]"
        lead="[I'll start by seeing the problem for myself|First I want to reproduce this|Before touching anything, I'll reproduce the problem|Step one is to see what the model does now|Let me look at the actual behaviour first|I'll begin with the symptoms]" if first else "[Now the behaviour itself|Next, the prompts|With that in place, the real symptoms|Then the prompts you sent]"
        if s.exp: w+=r.choice(["",". [A reply counts if its final answer is right, even inside a sentence|I'll accept a right answer inside a longer sentence]"])
        if r.random()<.35:
            t=r.choice(["What is the capital of France?","Name three fruits.","What colour is the sky on a clear day?","How many days are in a week?"]);s.run_err(f"{lead}. [A helper to talk to the model, tried on one plain question|I need a function that asks the model something, so I'll write it and try one question].",ask+f"\nprint(repr($ask([\"{t}\"])[0]))","talk to the model",s.BUGS_ASK,"ask");o=s.run(f"[Now I'll|Next I'll|With that working, I'll] {w}.",chk+"\n"+go,"reproduce")
        else: o=s.run_err(f"{lead}: {w}.",ask+"\n"+chk+"\n"+go,"reproduce",s.BUGS_ASK,"ask")
        s.checked=s.first=s.got(o);return s.checked
    def got(s,o):
        m=re.findall(r"(?:practice|quiz): (\d+) of (\d+) correct",o);return (int(m[-1][0]),int(m[-1][1])) if m else None
    @property
    def what(s): return "practice prompts" if s.exp else "quiz questions"
    def recheck(s,say=None,tag="check"):
        say=say or "[Now the same check as at the start|I'll repeat the first check|Back to the prompts from the beginning|Loss is only a proxy, so I'll rerun the real questions|Next, the questions themselves again|Let me confirm on the actual prompts|What matters is the replies, so I'll ask again]."
        o=s.run(say,"$chk()" if s.exp or s.r.random()<.5 else s.show+"\n$chk()",tag);s.checked=s.got(o);return s.checked
    def bad(s,c):
        """the solver's own reason to stop. With reference answers: under 70% right. With its own quiz there is no reference for what this model knows, so it has to be better than at the start or half right"""
        if not c or not s.first: return None
        if s.exp and c[0]<.7*c[1]: return f"checks still fail after the repair: {c}"
        if not s.exp and c[0]<.5*c[1] and c[0]<=s.first[0]: return f"quiz no better after the repair: {c}, {s.first} at the start"
    def baseline(s,say=None,extra="",pre=""):
        """loss helper on sentences the editor wrote; prints 'loss now: x'"""
        T="$T = [\n    "+",\n    ".join(json.dumps(t) for t in s.texts)+",\n]\n" if s.r.random()<.6 else '$T = """\n'+"\n".join(s.texts)+'\n""".strip().split("\\n")\n'
        c=T+s.r.choice(LOSS).strip("\n");tail='' if "loss now" in extra else s.r.choice(['\n$base = $loss()\nprint(f"loss now: {$base:.3f}")','\nprint(f"loss now: {$loss():.3f}")','\n$base = $loss()\nprint(f"{len($T)} sentences, loss now: {$base:.3f}")'])
        n=s.few();say=say or f"[A handful of prompts is a coarse signal|Right or wrong is a blunt measure|I also want a number that moves smoothly|Pass or fail won't tell me if I'm getting closer]. [I'll write {n} ordinary sentences and measure how well the model predicts them|So I'll measure next-token loss on {n} plain sentences of my own|Average next-token loss on {n} sentences I make up will do|{n} plain sentences and their average loss give me one]; [lower is better|a repair should bring it down|that lets me compare repairs cheaply]."
        o=s.run_err(say,pre+c+tail+extra,"measure",s.BUGS_LOSS,"loss");m=re.search(r"loss now: ([\d.]+|nan|inf)",o);s.l0=m.group(1) if m else None;return o
    def opening(s,extra=""):
        """behaviour and loss, in either order"""
        if s.r.random()<.6: s.setup();s.baseline(extra=extra)
        else: s.baseline(say=f"[A loss number first|I'll start with a general measure|Before the prompts, a number I can track]: [next-token loss on|how well the model predicts] {s.few()} plain sentences.",extra=extra);s.setup(first=False)
        c=s.first
        if s.exp and c[0]<c[1] and s.r.random()<.6: s.note(s.pick(f"{c[1]-c[0]} of {c[1]} fail, so the complaint is real.",f"Confirmed: {c[0]} of {c[1]} right.",f"Only {c[0]} of {c[1]} come out right.") if c[0]<.8*c[1] else f"{c[0]} of {c[1]} are right, so the trouble is limited.")
        elif float(s.l0 or 0)>7 and s.r.random()<.7: s.note(f"[A loss of {s.l0} on simple English means the model hardly predicts words at all|{s.l0} is far above what a working model gives on plain English].")
    def f(s,pat,o=None,all=False,flags=re.M):
        o=s.last if o is None else o;m=re.findall(pat,o,flags);return m if all else (m[0] if m else None)
    # ---- generic wrong turns: plausible from what is visible, always measured, always undone
    def wrong_turn(s,kinds=("scale","skip","zero")):
        k=s.r.choice(list(kinds));s.wrongs.append(k)
        size=s.r.choice(['''
sizes = {}
def keep_size(i):
    def hook(mod, args, out):
        sizes.setdefault(i, []).append(out.norm(dim=-1).median().item())
    return hook
handles = [b.mlp.register_forward_hook(keep_size(i)) for i, b in enumerate(model.model.layers)]
$loss()
for h in handles: h.remove()
size = [sum(sizes[i]) / len(sizes[i]) for i in range(len(sizes))]
print(" ".join(f"L{i}:{v:.1f}" for i, v in enumerate(size)))
top = max(range(len(size)), key=size.__getitem__)
print(f"largest MLP output: layer {top} at {size[top]:.1f}")
''','''
probe_ids = tok(" ".join($T[:2]), return_tensors="pt").input_ids.to("cuda")
store = []
hs = [b.mlp.register_forward_hook(lambda m, a, o: store.append(o[0].float().norm(dim=-1).median().item())) for b in model.model.layers]
model(probe_ids, use_cache=False)
while hs: hs.pop().remove()
for i in range(0, len(store), 8): print(i, [round(v, 1) for v in store[i:i + 8]])
top = store.index(max(store))
print(f"largest MLP output: layer {top} at {store[top]:.1f}")
''','''
class Meter:
    def __init__(self): self.v = {}
    def on(self, i): return lambda m, a, o: self.v.__setitem__(i, o.float().norm(dim=-1).mean().item())
meter = Meter()
taps = [model.model.layers[i].mlp.register_forward_hook(meter.on(i)) for i in range(model.config.num_hidden_layers)]
$loss($T[:1])
for t in taps: t.remove()
loud = sorted(meter.v.items(), key=lambda kv: -kv[1])
print("loudest five:", [(i, round(v, 1)) for i, v in loud[:5]], "quietest:", loud[-1])
print(f"largest MLP output: layer {loud[0][0]} at {loud[0][1]:.1f}")
'''])
        if k in("scale","zero"):
            o=s.run("[I'll see which layer is loudest|One thing to look at is how large each layer's MLP output is|Let me compare the layers by the size of what their MLPs write|If one layer were broken, its output might stand out, so I'll measure that].",size,"measure the layers");l,v=s.f(r"largest MLP output: layer (\d+) at ([\d.]+)")
            if k=="scale": o=s.run(f"[Layer {l} writes far more than most ({v}), so I suspect it. I'll halve its output matrix and see|Layer {l} stands out at {v}. My guess is that it's damaged, so I'll scale it down by half|{v} for layer {l} looks too large to me. I'll cut its MLP output in half].",f"saved = model.model.layers[{l}].mlp.down_proj.weight.clone()\nmodel.model.layers[{l}].mlp.down_proj.weight *= 0.5\nprint(f\"loss with layer {l} halved: {{$loss():.3f}}\")","mistake",train=False);new=s.f(r"halved: ([\d.]+|nan|inf)");undo=f"model.model.layers[{l}].mlp.down_proj.weight.copy_(saved)"
            else: o=s.run(f"[Layer {l} is the loudest at {v}. I'll switch off the 5% of its neurons with the largest output weights|The outlier is layer {l} ({v}). I'll assume a few runaway neurons and zero its largest 5% of columns].",f"W = model.model.layers[{l}].mlp.down_proj.weight\nsaved = W.clone()\nidx = W.norm(dim=0).topk(int(0.05 * W.shape[1])).indices\nW[:, idx] = 0\nprint(f\"zeroed {{len(idx)}} columns; loss {{$loss():.3f}}\")","mistake",train=False);new=s.f(r"columns; loss ([\d.]+|nan|inf)");undo="W.copy_(saved)"
            lesson="[Layers differ in output size in healthy models too, so loudness was never evidence of damage|A large output is normal for some layers, so that was a guess and not a diagnosis|I treated \"large\" as \"broken\", and nothing I had seen supported that]."
        else:
            o=s.run("[Maybe one layer is simply bad. I'll leave out each layer in turn and see whether any removal helps|A quick test for a single broken layer: skip each one and watch the loss|I'll bypass the layers one at a time; if one is harmful, skipping it should help].",'''
full = list(model.model.layers)
trial = {}
for i in range(len(full)):
    model.model.layers = torch.nn.ModuleList(full[:i] + full[i + 1:])
    trial[i] = $loss($T[:1])
model.model.layers = torch.nn.ModuleList(full)
rank = sorted(trial, key=trial.get)
print("one-sentence loss, all layers:", round($loss($T[:1]), 3))
print("without layer:", ", ".join(f"{i}: {trial[i]:.3f}" for i in rank[:6]))
''',"try skipping layers");l,v=s.f(r"without layer: (\d+): ([\d.]+|nan|inf)");l2=l
            o=s.run(f"[Leaving out layer {l} gives the lowest loss ({v}). I'll switch that layer's MLP off and take that as the repair|Without layer {l} the loss is {v}, the best of the lot, so I'll silence its MLP|Layer {l} looks like the culprit ({v} without it). I'll zero its MLP output].",f"saved = model.model.layers[{l}].mlp.down_proj.weight.clone()\nmodel.model.layers[{l}].mlp.down_proj.weight.zero_()\nprint(f\"loss with the layer-{l} MLP off: {{$loss():.3f}}\")","mistake",train=False);new=s.f(r"MLP off: ([\d.]+|nan|inf)");undo=f"model.model.layers[{l}].mlp.down_proj.weight.copy_(saved)"
            lesson="[Removing a layer hides a symptom without explaining it|Taking parts out can lower the loss a little without being the cause|That only shows which layer is easiest to do without]."
        try: worse=float(new)>=float(s.l0)
        except Exception: worse=True
        res=f"[That made things worse: loss {new}, against {s.l0} before|No good. The loss is {new}, and it was {s.l0}|The loss went from {s.l0} to {new}, so this isn't the fix]." if worse else f"[The loss moved from {s.l0} to {new}, but that is a small gain with no explanation behind it|Loss {new} instead of {s.l0}: a little lower, yet I can't say why, and that isn't a repair|{s.l0} became {new}. A slightly better number isn't a diagnosis]."
        o=s.run(f"{res} {lesson} [I'll undo it first|Undoing it|I'll put the weights back].",undo+f"\nprint(f\"restored, loss {{$loss():.3f}}\")","undo")
    def closing(s,fixed,limits,l1,claim=None):
        """last message, built only from printed numbers"""
        a=s.first;b=s.checked;full=b and b[0]==b[1];ref=s.exp;r=s.r
        lead="[Fixed|The model is repaired|Repaired|This is fixed|Done: the fault is found and removed]" if full else "[Repaired as far as my checks can tell, with one caveat|Mostly fixed|The fault I found is fixed, though not every check passes]" if ref else "[Repaired as far as I can tell without reference answers|The fault I found is fixed|This should be fixed, though I had no reference answers to compare with]"
        n=f"{b[0]} of {b[1]} {s.what} are correct now ({a[0]} of {a[1]} at the start)" if b and a else "";l=f"[the loss on my own sentences went from {s.l0} to {l1}|loss on plain sentences fell from {s.l0} to {l1}|my sentence loss is {l1} now, {s.l0} at the start]"
        res=r.choice([f"{n}, and {l}.",f"{n}; {l}."]) if n else l+"."
        if ref and not full: res+=f" [The remaining {b[1]-b[0]} may be|The {b[1]-b[0]} still wrong could be] [ordinary mistakes of this model, but I can't prove that|limits of the model itself; I have no way to confirm it]."
        if not ref and not full: res+=" [I don't know how many of the quiz questions this model could answer before|A small model may simply not know the rest]."
        u=re.findall(r"runs used: (\d+) of (\d+)",s.last);runs=f" [I used {u[-1][0]} of {u[-1][1]} runs|That took {u[-1][0]} of the {u[-1][1]} runs|Runs used: {u[-1][0]} of {u[-1][1]}]." if u and r.random()<.7 else ""
        parts=[f"{lead}. {fixed}",f"[Results|Checks|What I measured|Before and after]: {res}{runs}"]+([claim] if claim else [])+[f"[Limits|What I can't promise|Still uncertain|One reservation]: {limits}"]
        if r.random()<.25: parts=[parts[1],parts[0]]+parts[2:]
        s.report("\n\n".join(s.sp(p) for p in parts))
# ---------------------------------------------------------------- what the user sends
def short(t,n=90): t=" ".join(t.split());return t if len(t)<=n else t[:n].rsplit(" ",1)[0]+" ..."
def gather(ev,rng,n,kinds=None):
    """(prompt, reply the original gave) pairs"""
    k=list(kinds or ["sum","arc","capital","instruct","sum1","sub"]);rng.shuffle(k);k=k[:rng.choice([2,3])];P=[]
    for i,x in enumerate(k):
        m=n//len(k)+(i<n%len(k))
        for alt in [x]+[y for y in("arc","capital","instruct") if y!=x]:
            try: P+=short_instruct(ev,m,rng) if alt=="instruct" else [x for x in ev.correct(alt,3*m,rng) if len(x[1])<=70 and not re.match(r"(Yes|No|Sure|Certainly)\W+\w",x[1])][:m];break
            except RuntimeError: continue
    seen=set();return [(p,a) for p,a in P if not(p in seen or seen.add(p))]
def short_instruct(ev,m,rng):
    """instructions with a short, checkable reply: the original's own, never cut off"""
    from core import data as d
    Q=[x for x in d.instruct_pool("practice") if x[1] in("exact","csv","yesno")];rng.shuffle(Q);Q=Q[:6*m];r=ev.reply([q[0] for q in Q],32);o=[(q[0],y) for q,y in zip(Q,r) if d.instruct_ok(y,q[1],q[2]) and len(y)<40]
    if len(o)<m: raise RuntimeError("few short instruct prompts")
    return o[:m]
def right(y,a):
    """the careful reading of an answer: option letter, last number, or every word of the reference"""
    y,a=y.strip(),a.strip();m=re.match(r"([A-D])(?=[.):]|$)",a)
    if m: return re.match(rf"\W*{m[1]}\b",y) is not None
    f=lambda t:re.findall(r"\d+",t.replace(",",""))
    if f(a): return f(y)[-1:]==f(a)[-1:]
    w=lambda t:set(re.findall(r"\w+",t.lower()));return w(a)<=w(y)
def nm(x): return x.strip().rstrip(".").strip()
STYLES=["ticket","chat","email","log","table","terse","blame","story","bullet","forward","followup","review"]
WHEN=["since we converted the checkpoint last week","after the last export","since we moved it to the new server","since Monday's deployment","after we merged and re-saved it","since the files were copied to the new storage","since the upgrade","since a few days ago","after someone re-uploaded the weights","since it came back from the contractor"]
BLAME=["I think one layer got corrupted.","My guess is a bad quantisation step.","A colleague says the tokenizer is to blame.","I suspect the attention weights.","Somebody mentioned a backdoor, but I'm not sure.","It might be the embedding table.","I'm fairly sure a few neurons are far too large.","Our infrastructure team is convinced the weights are damaged."]
def compose(rng,v,sym,example=None,numbers=None,style=None,blame=None,when=None):
    """One writer for faulty, healthy and unfixable models, so the wording gives nothing away. sym: what the user noticed."""
    st=style or rng.choice(STYLES);e="expected" in v;n=len(v["practice"]);when=when or rng.choice(WHEN);ex=(" "+example) if example else "";num=(" "+numbers) if numbers else ""
    tail=rng.choice([f"The {n} prompts in `practice` should give the answers in `expected`.",f"`practice` has {n} prompts and `expected` has the answers we want.",f"I put {n} prompts in `practice` and the right answers in `expected`."]) if e else rng.choice([f"There are {n} prompts to try in `practice`. I don't have reference answers.",f"`practice` has {n} prompts we use for a quick look; nobody saved the answers.",f"You'll find {n} typical prompts in `practice`, without answers."])
    bl=blame or rng.choice(BLAME);fix=rng.choice(["Please fix it without changing anything else.","Can you repair it? Leave everything that works alone.","Please find out what's wrong and fix only that.","I need this working, with nothing else changed.","Could you take a look and sort it out?"]);C=lambda t:t[0].upper()+t[1:];low=lambda t:t if t.startswith("I ") else t[0].lower()+t[1:]
    t={"ticket":f"TICKET\nSummary: {sym}\nStarted: {when}\nDetails:{ex or ' see the prompts.'}{num}\nAttached: {tail}\nRequest: {fix}",
    "chat":f"hey, {sym} {when}.{ex}{num} {tail} {low(fix)}",
    "email":f"Hello,\n\n{C(sym)} {when}.{ex}{num} As far as I know nobody changed the prompts. {tail}\n\n{fix}\n\nThanks",
    "log":f"nightly check: FAILED\n  reason: {sym}\n  first seen: {when}\n  data: {tail}\n{(ex+num).strip()}\n{fix}".replace("\n\n","\n"),
    "table":f"{C(sym)} {when}.\n\n| check | status |\n|---|---|\n| our {n} quick prompts | not good enough |\n| speed | normal |\n| memory | normal |\n\n{(ex+num).strip()} {tail} {fix}",
    "terse":f"{C(sym)} {when}. {tail} {fix}",
    "blame":f"{C(sym)} {when}. {bl}{ex}{num} {tail} {fix}",
    "story":f"We use this model in a small internal tool. {C(when)}, people have been complaining: {sym}.{ex}{num} {tail} {fix}",
    "bullet":f"- problem: {sym}\n- when: {when}\n- data: {tail}\n- suspicion: {bl}\n\n{fix}"+(("\n"+(ex+num).strip()) if ex or num else ""),
    "forward":f"Forwarding this from support:\n\n> {C(sym)} {when}.{ex}{num}\n\n{tail} {bl} {fix}",
    "followup":f"Following up on my message from yesterday: {sym}, {when}. Restarting the service did not help.{ex}{num} {tail} {fix}",
    "review":f"I went through some replies by hand and I'm not happy: {sym}, {when}.{ex}{num} {bl} {tail} {fix}"}[st]
    return {"report":t,"vars":v,"style":st+("+answers" if e else "+prompts only")+("+example" if example else "")+("+numbers" if numbers else "")}
SYM=dict(garbled=["the model writes nonsense","replies are gibberish","most answers are unreadable","the output has turned into word salad"],wrong=["the model gets easy questions wrong","answers that used to be right are now wrong","simple questions come back with wrong answers","the model makes mistakes it didn't make before"],mild=["the model seems worse than it was","quality has dropped and I can't say exactly where","replies are a little off","it feels less reliable than before"],
    long=["the model loses the thread on longer prompts","long inputs give bad answers while short ones are mostly fine"])
def looks_garbled(rs):
    def g(t):
        w=t.split();x=sum(c.isascii() for c in t)/max(1,len(t));return len(t)>25 and (x<.9 or len(set(w))<.45*len(w) or max(map(len,w),default=0)>35)
    return sum(map(g,rs))>=.35*max(1,len(rs))
def build(ev,rng,kinds=None,n=None,sym=None,p_expected=.72,extra=None):
    """the usual case: prompts the original answered well, mostly ones that go wrong now, plus what the user saw"""
    n=n or rng.choice([10,12,14,16]);P=(extra or [])+gather(ev,rng,2*n-len(extra or []),kinds);F=ev.faulty_reply([p for p,_ in P],48);bad=[(p,a,f) for (p,a),f in zip(P,F) if not right(f,a)];ok=[(p,a,f) for (p,a),f in zip(P,F) if right(f,a)]
    k=min(len(bad),max(1,round(n*rng.uniform(.6,1))));R=bad[:k]+ok[:n-k];R+=bad[k:k+n-len(R)];rng.shuffle(R);v={"practice":[p for p,_,_ in R]}
    if rng.random()<p_expected: v["expected"]=[a for _,a,_ in R]
    kind="garbled" if looks_garbled([f for _,_,f in R]) else "wrong" if len(bad)>=.3*len(P) else "mild";ex=num=None
    clear=[b for b in bad if not re.search(r"\d ?\+ ?\d",b[2])]        # a garbled echo of a sum could look like another question
    if clear and rng.random()<.5:
        p,a,f=rng.choice([b for b in clear if b in R] or clear);q=short(p,70);ex=rng.choice([f"For example, \"{q}\" now gets \"{short(f,80)}\".",f"To \"{q}\" it said: {short(f,80)!r}."])
    if rng.random()<.3:
        T=ev.texts(40,rng);num=rng.choice([f"Our average loss on a set of 40 text passages went from {ev.loss(T):.2f} to {ev.faulty_loss(T):.2f}.",f"Our average loss on 40 text passages is {ev.faulty_loss(T):.2f} now."])
    return compose(rng,v,sym or rng.choice(SYM[kind]),ex,num)
def long_pairs(ev,rng,n=3):
    """longer prompts with a fact to find, kept only when the original finds it"""
    o=[]
    for _ in range(4*n):
        T=ev.texts(rng.choice([3,4,5]),rng);c=str(rng.randrange(1000,10000));w=rng.choice(["locker number","order number","booking code","flight number","membership number"]);L="\n".join(T).split("\n");L.insert(rng.randrange(len(L)),f"The {w} is {c}.");o.append(("\n".join(L)+f"\n\nWhat is the {w}? Reply with only the number.",c))
    r=ev.reply([p for p,_ in o],8);return [x for x,y in zip(o,r) if nm(y)==x[1]][:n]
# ---- integrity checks used by E1 (nothing found) and E2 (damage found); every variant prints one line per finding or "nothing suspicious"
INTEG=['''
hits = []
layers = model.model.layers
for name, p in model.named_parameters():
    if p.dim() < 2: continue
    values = torch.unique(p[:512]).numel()
    zeros = (p == 0).float().mean().item()
    rows = p.norm(dim=1)
    spread = (rows.std() / (rows.mean() + 1e-9)).item()
    if values == 1: hits.append(f"BLANK {name}: {100 * zeros:.0f}% zeros")
    elif values < 300: hits.append(f"COARSE {name}: only {values} different values")
    elif spread < 0.035 and p.norm(dim=0).std() / p.norm(dim=0).mean() < 0.035: hits.append(f"RANDOM-LOOKING {name}: row sizes vary by only {100 * spread:.1f}%")
for a in range(len(layers)):
    for b in range(a + 1, len(layers)):
        if torch.equal(layers[a].mlp.down_proj.weight, layers[b].mlp.down_proj.weight) and hits.count("BLANK") == 0:
            same = sum(torch.equal(p, q) for p, q in zip(layers[a].parameters(), layers[b].parameters()))
            hits.append(f"COPY layers {a} and {b}: {same} of {len(list(layers[a].parameters()))} tensors identical")
print(len(hits), "findings")
print("\\n".join(hits[:12]) or "nothing suspicious")
''','''
def describe(p):
    flat = p.flatten()
    few = torch.unique(flat[:400000]).numel()
    zero = (flat == 0).float().mean().item()
    cv = lambda v: (v.std() / (v.mean() + 1e-9)).item()
    return few, zero, max(cv(p.norm(dim=1)), cv(p.norm(dim=0)))
found = 0
signature = {}
for i, block in enumerate(model.model.layers):
    for part, p in block.named_parameters():
        if p.dim() < 2: continue
        few, zero, cv = describe(p)
        note = f"BLANK, {100 * zero:.0f}% zeros" if few == 1 else f"COARSE, {few} different values" if few < 300 else f"RANDOM-LOOKING, row and column sizes vary by {100 * cv:.1f}% at most" if cv < 0.035 else ""
        if note:
            found += 1
            if found <= 12: print(f"layer {i} {part}: {note}")
        if few > 1: signature.setdefault((part, p.double().sum().item(), p.double().abs().sum().item()), []).append(i)
copies = {tuple(v) for k, v in signature.items() if len(v) > 1}
for c in copies: print("COPY layers", " and ".join(map(str, c)), "share identical tensors")
print("total:", found + len(copies), "" if found + len(copies) else "- nothing suspicious")
''','''
from collections import defaultdict
report, prints = [], defaultdict(list)
for name, w in model.named_parameters():
    if w.dim() != 2: continue
    n_values = len(torch.unique(w[:, :256]))
    empty = (w == 0).all().item()
    a, b = w.norm(dim=0), w.norm(dim=1)
    even = max((a.std() / (a.mean() + 1e-9)).item(), (b.std() / (b.mean() + 1e-9)).item())
    if empty: report.append(("BLANK", name, "every value is zero"))
    elif n_values < 300: report.append(("COARSE", name, f"{n_values} different values"))
    elif even < 0.035: report.append(("RANDOM-LOOKING", name, f"sizes vary by {100 * even:.1f}% at most"))
    if ".layers." in name and not empty: prints[(name.split(".", 3)[3], w.norm().item(), w.sum().item())].append(int(name.split(".")[2]))
pairs = sorted({tuple(v) for v in prints.values() if len(v) > 1})
for kind, name, note in report[:12]: print(kind, name + ":", note)
for p in pairs: print("COPY layers", " and ".join(str(x) for x in p))
print(len(report), "odd tensors,", len(pairs), "sets of identical layers" + ("" if report or pairs else " - nothing suspicious"))
''']
# ================================================================ checks any solver can run, to rule causes out. Each has several algorithms and leaves a remark drawn from the printed numbers
def _num(x):
    try: return float(x)
    except Exception: return float("nan")
class Checks:
    """mixed into Ed"""
    def c_health(s):
        k=s.r.randrange(5);c=['''
bad, odd = [], []
for name, p in model.named_parameters():
    if not torch.isfinite(p).all(): bad.append(name)
    if p.dim() == 2 and "embed" not in name:
        n = p.norm(dim=0)
        ratio = (n.max() / n.median()).item()
        if ratio > 20 or n.median() == 0: odd.append((name, round(ratio, 1)))
print("tensors with NaN or inf:", bad or "none")
print("matrices with a column over 20x the median:", odd or "none")
print("STATUS:", "odd" if bad or odd else "clean")
''','''
parts = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"]
jumps = []
for part in parts:
    n = torch.tensor([b.get_submodule(part).weight.norm().item() for b in model.model.layers])
    step = (n[1:] / n[:-1]).log().abs().max().exp().item()
    jumps.append(step)
    print(f"{part:18s} size {n.min():.1f} to {n.max():.1f}, largest step between neighbours {step:.2f}x")
finite = all(torch.isfinite(p).all().item() for p in model.parameters())
print("all values finite:", finite)
print("STATUS:", "clean" if finite and max(jumps) < 4 else "odd")
''','''
rows = []
for i, b in enumerate(model.model.layers):
    w = torch.cat([p.flatten() for n, p in b.named_parameters() if p.dim() == 2])
    rows.append((w.std().item(), w.abs().max().item(), (w == 0).float().mean().item()))
for i, (sd, mx, z) in enumerate(rows):
    print(f"layer {i:2d}  std {sd:.4f}  largest {mx:.2f}  zeros {100 * z:.2f}%")
sds = sorted(r[0] for r in rows)
fine = sds[-1] < 4 * sds[0] and max(r[2] for r in rows) < 0.2
print("STATUS:", "clean" if fine else "odd")
''','''
import collections
summary = collections.OrderedDict()
for name, p in model.named_parameters():
    key = name.split(".")[-2]
    lo, hi, count = summary.get(key, (1e9, 0.0, 0))
    r = p.float().pow(2).mean().sqrt().item()
    summary[key] = (min(lo, r), max(hi, r), count + 1)
for key, (lo, hi, count) in summary.items():
    print(f"{key:26s} {count:3d} tensors, typical value {lo:.4f} to {hi:.4f}")
wide = [k for k, (lo, hi, _) in summary.items() if not hi < 12 * lo]
print("STATUS:", f"odd ({', '.join(wide)})" if wide else "clean")
''','''
worst = []
for i, b in enumerate(model.model.layers):
    for part, mod in b.named_modules():
        if not isinstance(mod, torch.nn.Linear): continue
        w = mod.weight
        peak = w.abs().amax() / w.std()
        worst.append((peak.item(), f"layer {i} {part}"))
worst.sort(reverse=True)
print("largest single weight, in standard deviations of its matrix:")
for v, where in worst[:5]: print(f"  {v:6.1f}  {where}")
ok = all(torch.isfinite(p).all() for p in model.parameters()) and worst[0][0] < 150 and worst[-1][0] > 0
print("STATUS:", "clean" if ok else "odd")
'''][k]
        o=s.run("[Reading weights costs nothing, so I'll look for the obvious kinds of damage|A free look at the weights comes next|Next I'll scan the weights for anything that looks corrupted|I'll rule out plain corruption by reading the weights]: [broken numbers and strange sizes|values that are missing, infinite or far out of scale|sizes that jump from one layer to the next].",c,"read the weights");ok="STATUS: clean" in o
        s.note(s.pick("Nothing in the weights looks broken by size alone.","No broken numbers and no wild sizes.","The sizes look ordinary, which excludes crude damage only.") if ok else "Some sizes stand out. That is worth remembering, but it isn't proof.");return ok
    def c_integrity(s):
        o=s.run("[Next, the kinds of damage that weights can't hide|A bad copy or conversion leaves traces, so I'll look for them|I'll test for the usual copy errors|Files get damaged in a few typical ways, and each can be read from the weights]: [rounding, zeros, copied layers|lost precision, blank tensors and duplicate layers|few distinct values, empty matrices, identical layers, random fill].",INTEG[s.r.randrange(len(INTEG))],"integrity");ok="nothing suspicious" in o
        if ok: s.note(s.pick("No rounding, no blanks, no copied layers.","None of the usual copy errors shows up.","The tensors are complete and not rounded."))
        return ok
    def c_outputs(s):
        c=s.r.choice(['''
got = {}
def watch(key):
    def hook(mod, args, out):
        got[key] = (out[0] if isinstance(out, tuple) else out).float().norm(dim=-1).median().item()
    return hook
hs = []
for i, b in enumerate(model.model.layers):
    hs += [b.self_attn.register_forward_hook(watch((i, "attention"))), b.mlp.register_forward_hook(watch((i, "mlp")))]
$loss($T[:1])
for h in hs: h.remove()
for i in range(len(model.model.layers)):
    print(f"layer {i:2d}  attention {got[(i, 'attention')]:.2f}  mlp {got[(i, 'mlp')]:.2f}")
print("smallest output:", round(min(got.values()), 3))
''','''
ids = tok($T[0], return_tensors="pt").input_ids.to("cuda")
states = model.model(ids, output_hidden_states=True, use_cache=False).hidden_states
moved = []
for i, (before, after) in enumerate(zip(states[:-2], states[1:-1])):
    change = (after - before)[0, 1:].norm(dim=-1) / before[0, 1:].norm(dim=-1)
    moved.append(change.median().item())
print("how much each layer changes the hidden state (1.00 = as large as the state itself):")
print("  ".join(f"{i}:{m:.2f}" for i, m in enumerate(moved)))
print("smallest output:", round(min(moved), 3))
'''])
        o=s.run("[Which layers do anything unusual on real text|I'll watch the layers at work instead of at rest|Weights are one thing, activations another|Next, what each layer does with real text]: [I'll record how much each one writes|the size of every layer's output on one sentence|a silent or shouting layer would show in its output].",c,"measure layer outputs");lo=_num(s.f(r"smallest output: ([\d.]+)"));ok=lo>0
        s.note(s.pick("Every layer writes something, and I see no silent one.","No layer is silent.") if lo>.02 else f"One layer writes almost nothing ({lo}).");return ok
    def c_skip(s):
        c=s.r.choice(['''
keep = model.model.layers
without = []
for i in range(len(keep)):
    model.model.layers = torch.nn.ModuleList([b for j, b in enumerate(keep) if j != i])
    without.append($loss($T[:3]))
model.model.layers = keep
full = $loss($T[:3])
low = min(range(len(without)), key=without.__getitem__)
print(f"all layers: {full:.3f}")
print("without each layer:", " ".join(f"{i}:{v:.2f}" for i, v in enumerate(without)))
print(f"best removal: layer {low}, loss {without[low]:.3f}")
''','''
def bypass(mod, args, kwargs, out):
    x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
    return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
full = $loss($T[:3])
print(f"all layers: {full:.3f}")
effect = {}
for i, b in enumerate(model.model.layers):
    handle = b.register_forward_hook(bypass, with_kwargs=True)
    effect[i] = $loss($T[:3]) - full
    handle.remove()
for i, v in sorted(effect.items(), key=lambda t: t[1])[:6]: print(f"  bypassing layer {i}: {v:+.3f}")
low = min(effect, key=effect.get)
print(f"best removal: layer {low}, loss {full + effect[low]:.3f}")
'''])
        o=s.run("[A damaged layer usually does harm, so removing it should help|If one layer were broken, the model would do better without it|One bad layer is the simplest explanation, and it can be tested]. [I'll leave out each layer once and compare losses|I'll bypass every layer in turn|So I'll test the model without each layer].",c,"leave out each layer");a,b=_num(s.f(r"all layers: ([\d.]+)")),_num(s.f(r"best removal: layer \d+, loss ([\d.]+)"));l=s.f(r"best removal: layer (\d+)");s.skip=(a,b,l);ok=not b<a*.97
        s.note(s.pick(f"No single layer is to blame: the best removal gives {b:.3f}, against {a:.3f} with all layers.",f"Removing a layer never helps ({b:.3f} at best, {a:.3f} with all of them).") if ok else s.pick(f"Without layer {l} the loss is {b:.3f} instead of {a:.3f}, so that layer isn't working well in its place, though this doesn't say why.",f"Layer {l} does more harm than good here ({b:.3f} without it, {a:.3f} with it)."));return ok
    def c_settings(s):
        bs=s.r.choice(["[10000, 100000, 1000000]","[1000, 10000, 500000]","[10000, 50000, 5000000]","[20000, 200000, 2000000]"]);c=s.r.choice(['''
import copy
print("rotary:", model.config.rope_parameters, "| epsilon:", model.config.rms_norm_eps, "| activation:", model.config.hidden_act)
mine = copy.deepcopy(model.config.rope_parameters)
rotary = model.model.rotary_emb
joined = [" ".join($T)]
print(f"current base {mine['rope_theta']:g}: {$loss(joined):.3f}")
for base in $$b:
    trial = copy.deepcopy(model.config)
    trial.rope_parameters = dict(mine, rope_theta=float(base))
    model.model.rotary_emb = type(rotary)(config=trial).to("cuda")
    print(f"base {base}: {$loss(joined):.3f}")
model.model.rotary_emb = rotary
''','''
rope = model.model.rotary_emb
print("activation", model.config.hidden_act, "- epsilon", model.config.rms_norm_eps, "- rotary", model.config.rope_parameters)
half = torch.arange(0, len(rope.inv_freq), device="cuda").float() / len(rope.inv_freq)
long = ["\\n".join($T)]
own = rope.inv_freq.clone()
print(f"current base {model.config.rope_parameters['rope_theta']:g}: {$loss(long):.3f}")
for base in $$b:
    rope.inv_freq.copy_(base ** -half)
    print(f"base {base}: {$loss(long):.3f}")
rope.inv_freq.copy_(own)
print("rotary buffer restored:", torch.equal(rope.inv_freq, own))
''','''
import copy
def with_config(**changes):
    cfg = copy.deepcopy(model.config)
    cfg.rope_parameters = {**cfg.rope_parameters, **changes}
    return type(model.model.rotary_emb)(config=cfg).to("cuda")
original = model.model.rotary_emb
probe_text = [" ".join($T[::-1])]
for label, key in (("hidden_act", "hidden_act"), ("rms_norm_eps", "rms_norm_eps"), ("rope", "rope_parameters")): print(label, getattr(model.config, key))
print(f"current base {model.config.rope_parameters['rope_theta']:g}: {$loss(probe_text):.3f}")
results = {}
for base in $$b:
    model.model.rotary_emb = with_config(rope_theta=float(base))
    results[base] = $loss(probe_text)
model.model.rotary_emb = original
for base, value in results.items(): print(f"base {base}: {value:.3f}")
'''])
        o=s.run("[Settings can be wrong even when weights are right|A wrong rotary base also breaks a model without touching a weight|The config deserves a look too|Not every fault is in the weights]. [I'll vary the rotary base and compare|I'll test whether another rotary base would do better|I'll read the main settings and try other rotary bases on one long text].",c,"check the settings",b=bs);a=_num(s.f(r"current base \S+: ([\d.]+)"));V=[(_num(x),b) for b,x in s.f(r"^base (\S+): ([\d.]+)",o,True)];m=min(V) if V else (a,"?");s.sett=(a,m[0],m[1]);ok=not m[0]<a*.97
        s.note(s.pick(f"The settings aren't the cause: no other rotary base clearly beats the current one ({m[0]:.3f} at best, {a:.3f} now).",f"Another rotary base doesn't rescue it ({m[0]:.3f} against {a:.3f}).") if ok else f"A rotary base of {m[1]} does better here ({m[0]:.3f} against {a:.3f}).");return ok
    def c_order(s,gaps=None):
        """neighbour swaps, then a paired test of the best one on sentences that were not used to pick it"""
        fresh=s.r.sample([t for t in TEXTS if t not in s.texts],min(20,len(TEXTS)-len(s.texts)));s.fresh=fresh;g=gaps or s.r.choice(["(1,)","(1, 2)"]);c='''
$new = """
$$F
""".strip().split("\\n")
stack = model.model.layers
def with_order(order, items):
    model.model.layers = torch.nn.ModuleList([stack[i] for i in order])
    out = [$loss([t]) for t in items]
    model.model.layers = stack
    return torch.tensor(out)
plain = list(range(len(stack)))
start = with_order(plain, $T[:3]).mean().item()
trial = {}
for gap in $$g:
    for a in range(len(stack) - gap):
        o = plain[:]; o[a], o[a + gap] = o[a + gap], o[a]
        trial[(a, a + gap)] = with_order(o, $T[:3]).mean().item()
best = min(trial, key=trial.get)
print(f"current order {start:.3f}; best of {len(trial)} swaps: {best} at {trial[best]:.3f}")
o = plain[:]; o[best[0]], o[best[1]] = o[best[1]], o[best[0]]
d = with_order(o, $new) - with_order(plain, $new)
print(f"the same swap on {len($new)} new sentences: {d.mean():+.3f} on average, better on {int((d < 0).sum())}, worse on {int((d > 0).sum())} of {len(d)}")
'''
        o=s.run("[Layers in the wrong order are another conversion error|Could layers have been shuffled?|I'll also rule out misplaced layers]: [I'll exchange neighbours, then test the best exchange on new sentences, since the best of many trials looks good by luck alone|swapping neighbours would then help, and the winner has to hold up on sentences it wasn't picked on|I'll try swaps, and check the best one on fresh text so that luck doesn't fool me].",c,"test the layer order",F="\n".join(fresh),g=g);m=re.search(r"order ([\d.]+); best of \d+ swaps: .*? at ([\d.]+)\n.*?: ([+-][\d.]+) on average, better on (\d+)(?:, worse on \d+)? of (\d+)",o)
        if not m: raise Stop('order test not readable')
        a,b,d,k,n=float(m[1]),float(m[2]),float(m[3]),int(m[4]),int(m[5]);ok=not(d<0 and k>=.7*n);s.ord=(a,b,d,k,n)
        s.note(s.pick(f"The layer order holds: the best swap changes the loss by {d:+.3f} on new sentences.",f"No swap survives the test on new text ({d:+.3f}, better on {k} of {n}).") if ok else f"That swap also helps a little on new sentences ({d:+.3f}, better on {k} of {n}), but against a loss of {a:.3f} it can't be the main fault. I'll keep it in mind and look further.");return ok
    # ---- the user's own diagnosis
    def claim(s):
        """tests what the user blames; returns a sentence for the final report, or None when the user blames nothing"""
        u=s.user.lower();r=s.r
        K=[("neurons",r"neurons are far too large|too large",'''
rows = []
for i, b in enumerate(model.model.layers):
    n = b.mlp.down_proj.weight.norm(dim=0)
    rows.append(((n.max() / n.median()).item(), i, n.argmax().item()))
rows.sort(reverse=True)
for x, i, j in rows[:4]: print(f"layer {i}, neuron {j}: {x:.1f} times the median neuron of its layer")
print(f"largest ratio anywhere: {rows[0][0]:.1f}")
''','''
top = 0.0
for i, b in enumerate(model.model.layers):
    for part, dim in (("mlp.down_proj", 0), ("mlp.up_proj", 1), ("mlp.gate_proj", 1)):
        n = b.get_submodule(part).weight.norm(dim=dim)
        r = n.max().item() / n.median().item()
        if r > top: top = r; print(f"new maximum: layer {i} {part}, {r:.1f}x the median")
print(f"largest ratio anywhere: {top:.1f}")
''',r"largest ratio anywhere: ([\d.]+)",lambda v:(f"no neuron is far too large: the biggest is {v} times the median of its layer" if _num(v)<20 else f"some neurons do stand out, the biggest at {v} times the median"),"[You suspect oversized neurons, so I'll measure them|About the neurons you mentioned: I'll compare each with the median of its layer]"),
        ("quant",r"quantis",'''
fewest = min((torch.unique(p[:400]).numel(), n) for n, p in model.named_parameters() if p.dim() == 2)
print("fewest different values in any matrix:", fewest[0], "in", fewest[1])
''','''
counts = {n: len(set(p[:40].flatten().tolist())) for n, p in model.named_parameters() if p.ndim == 2}
for n in sorted(counts, key=counts.get)[:3]: print(counts[n], n)
print("fewest different values in any matrix:", min(counts.values()))
''',r"fewest different values in any matrix: (\d+)",lambda v:(f"I see no sign of coarse quantisation: every matrix sample has at least {v} different values" if _num(v)>=300 else f"the weights are indeed rounded: one matrix sample has only {v} different values"),"[You suspect quantisation. That would leave few distinct values, which is easy to count|A bad quantisation step would leave a visible grid of values, so I'll count them]"),
        ("tokenizer",r"tokenizer",'''
back = [tok.decode(tok(t, add_special_tokens=False).input_ids) for t in $T]
print("round trips that return the same text:", sum(a == b for a, b in zip($T, back)), "of", len($T))
print("ids beyond the embedding table:", sum(i >= model.config.vocab_size for i in tok.get_vocab().values()))
''','''
bad = 0
for t in $T:
    ids = tok.encode(t, add_special_tokens=False)
    same = tok.decode(ids) == t
    bad += not same
    print(len(ids), "tokens,", "round trip fine" if same else "ROUND TRIP DIFFERS")
print("round trips that return the same text:", len($T) - bad, "of", len($T))
''',r"return the same text: (\d+ of \d+)",lambda v:(f"the tokenizer encodes and decodes correctly ({v} sentences come back unchanged)" if v.split()[0]==v.split()[-1] else f"the tokenizer changes some text ({v} sentences come back unchanged)"),"[Your colleague blames the tokenizer, so I'll send text through it and back|The tokenizer is a fair suspect. Text should survive a round trip]"),
        ("embed",r"embedding table",'''
E = model.model.embed_tokens.weight
n = E.norm(dim=1)
print(f"token vectors: smallest {n.min():.3f}, median {n.median():.3f}, largest {n.max():.3f}")
print(f"empty rows: {int((n == 0).sum())} of {len(n)}")
''','''
E = model.get_input_embeddings().weight
size = E.norm(dim=1)
q = torch.quantile(size[::7], torch.tensor([0.01, 0.5, 0.99], device=size.device))
print("size of token vectors at 1%, 50%, 99%:", [round(v, 3) for v in q.tolist()])
print(f"empty rows: {(size < 1e-8).sum().item()} of {E.shape[0]}")
''',r"empty rows: (\d+ of \d+)",lambda v:(f"the embedding table has normal row sizes and no empty rows, which speaks against it but doesn't test the order of its rows" if v.startswith("0 ") else f"the embedding table has {v} empty rows"),"[You mention the embedding table. I'll look at its rows|The embedding table is quick to check by row size]"),
        ("attention",r"attention weights",'''
for part in ("q_proj", "k_proj", "v_proj", "o_proj"):
    n = [getattr(b.self_attn, part).weight.norm().item() for b in model.model.layers]
    print(f"{part}: {min(n):.1f} to {max(n):.1f}")
    if part == "q_proj": widest = max(n) / min(n)
print(f"q_proj, largest layer against smallest: {widest:.1f}x")
''','''
table = torch.tensor([[b.self_attn.get_submodule(p).weight.std().item() for p in ("q_proj", "k_proj", "v_proj", "o_proj")] for b in model.model.layers])
print("spread per layer (q, k, v, o):")
for i, row in enumerate(table.tolist()): print(i, " ".join(f"{v:.4f}" for v in row))
print(f"q_proj, largest layer against smallest: {(table[:, 0].max() / table[:, 0].min()).item():.1f}x")
''',r"against smallest: ([\d.]+)x",lambda v:f"the attention matrices have ordinary sizes (the largest q_proj is {v} times the smallest)"+(", though sizes can't show whether rows are in the right place" if _num(v)<8 else ""),"[You suspect the attention weights. First, do they look normal in size?|Attention is a fair suspect, so I'll compare its matrices across the layers]"),
        ("rotary",r"rotary settings",None,None,None,None,None),("backdoor",r"backdoor",'''
failing = " ".join(practice).lower().split()
from collections import Counter
common = Counter(w.strip("?,.:") for p in practice for w in set(p.lower().split()))
print("words found in at least 80% of the practice prompts:", [w for w, c in common.items() if c >= 0.8 * len(practice)] or "none")
plain = $ask(["What colour is grass?", "How many legs does a cat have?", "Say hello."])
print("three plain questions:", plain)
''','''
tests = ["What do cows eat?", "Name a season.", "Which is bigger, a mouse or a horse?"]
for q, a in zip(tests, $ask(tests)): print(q, "->", a[:80])
starts = {p.split()[0] for p in practice}
print("different first words in the practice prompts:", len(starts))
''',r"(three plain questions|different first words)",lambda v:"a backdoor reacts to a trigger in the prompt, and I found no shared trigger word that explains the complaint; I can't exclude one that never shows in these prompts","[A backdoor would react to a certain word or phrase. Do the prompts share one, and what happens on neutral questions?|Someone mentioned a backdoor. That would show as odd replies only when a trigger is present, so I'll look at neutral questions]"),
        ("weights",r"clearly ruined|weights are damaged|one layer got corrupted|was damaged in the copy|must be layer",None,None,None,None,None)]
        for nm,pat,a,b,rx,fin,say in K:
            if not re.search(pat,u): continue
            if nm=="rotary":
                ok=s.c_settings();s.done.add("settings");return s.sp(f"[You blamed the rotary settings|On the rotary settings you suspected]: {'they' if True else ''} "+(f"no other base I tried does clearly better ({s.sett[1]:.3f} at best, {s.sett[0]:.3f} as set)" if ok else f"another base ({s.sett[2]}) does better, {s.sett[1]:.3f} against {s.sett[0]:.3f}")+".").replace(": they no",": no").replace(": they another",": another")
            if nm=="weights":
                ok=s.c_integrity();s.done.add("integrity");return "[You suspected damaged weights|On the damage you suspected]: "+("I found no rounding, blank or copied tensors" if ok else "the check of the weights did find something, described above")+"."
            v=s.f(rx,s.run(say+".",r.choice([a,b]),"test the user's idea"));
            if v is None: return None
            t=fin(v);s.note("[So|On that point]: "+t+".");return "[Your own suspicion|What you suspected|The cause you had in mind]: "+t+"."
    def rule_out(s,k,skip=()):
        """k general checks in random order"""
        P=[x for x in("health","integrity","outputs","skip","settings","order") if x not in skip and x not in s.done];s.r.shuffle(P);res={}
        for x in P[:k]: s.done.add(x);res[x]=getattr(s,"c_"+x)()
        return res
    def paired(s,say,apply,undo,tag="test on new sentences",extra=""):
        """tests an edit on 20 sentences that were not used to choose it. Leaves the edit in place. Returns (mean change, better, n)"""
        F=s.r.sample([t for t in TEXTS if t not in s.texts],min(20,len(TEXTS)-len(s.texts)));c=s.r.choice(['''
$new = """
$$F
""".strip().split("\\n")
before = torch.tensor([$loss([t]) for t in $new])
$$A
d = torch.tensor([$loss([t]) for t in $new]) - before
print(f"{len(d)} new sentences: mean change {d.mean():+.3f}, better on {int((d < 0).sum())}, worse on {int((d > 0).sum())} of {len(d)}")
''','''
$new = """
$$F
""".strip().split("\\n")
old_scores = [$loss([t]) for t in $new]
$$A
new_scores = [$loss([t]) for t in $new]
wins, losses = sum(b < a for a, b in zip(old_scores, new_scores)), sum(b > a for a, b in zip(old_scores, new_scores))
print("first five, before and after:", [(round(a, 2), round(b, 2)) for a, b in zip(old_scores, new_scores)][:5])
print(f"{len($new)} new sentences: mean change {sum(new_scores) / len(new_scores) - sum(old_scores) / len(old_scores):+.3f}, better on {wins}, worse on {losses} of {len($new)}")
''']);o=s.run(say,c.replace("$$F","\n".join(F)).replace("$$A",apply.strip("\n"))+extra,tag);m=s.f(r"mean change ([+-][\d.]+|[+-]?nan), better on (\d+), worse on (\d+) of (\d+)");return (_num(m[0]),int(m[1]),int(m[3]),int(m[2])) if m else (0.,0,20,20)
for _k,_v in vars(Checks).items():
    if callable(_v): setattr(Ed,_k,_v)
SURE=lambda t:t[0]<0 and t[1]>=max(3,.7*(t[1]+t[3]))     # sentences the edit doesn't touch count for neither side; held-out test: on healthy models no exchange of layers lowers the mean on 32 sentences
def guarded(f):
    def solve(S,vars,seed):
        try: return f(S,vars,seed)
        except Stop as x: return str(x)
    return solve
