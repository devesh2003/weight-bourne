"""Shared pieces for C1 and C4, outside the sandbox: assembles wording and code that end up written out in full in the transcript."""
import random,re,json
_ALT=re.compile(r"\[([^\[\]]*\|[^\[\]]*)\]")
class GaveUp(Exception): pass
VN=dict(ask=["ask","reply_to","answers","respond","chat_all","get_replies","talk"],check=["check","run_checks","verify","audit","status"],edit=["edit","rewrite_fact","apply_edit","store","patch_layer"],trace=["trace","scan","probe_layers","by_layer"],enc=["encode","build","make_row","to_ids"],pack=["pack","collate","stack_rows","batchify"])
class Ed:
    """the scripted editor: wording by [a|b] choices, names and code variants by seed"""
    def __init__(s,S,vars,seed,cid):
        s.S=S;s.v=vars;s.r=random.Random(f"{cid}|{seed}");s.nm={k:s.r.choice(v) for k,v in VN.items()};s.err_step=None;s.last=""
    def sp(s,t):
        while (m:=_ALT.search(t)): t=t[:m.start()]+s.r.choice(m.group(1).split("|"))+t[m.end():]
        return re.sub(r"([?!])\.",r"\1",re.sub(r" +([.,;:?])",r"\1",re.sub(r"  +"," ",t))).strip()
    def code(s,c,**k):
        for a,b in k.items(): c=c.replace(f"<<{a}>>",b if isinstance(b,str) else lit(b))
        c=re.sub(r"\$([a-z]+)",lambda m:s.nm[m.group(1)],c);assert "<<" not in c,re.findall("<<.*?>>",c);return c.strip("\n")
    def run(s,say,code,tag,train=True,bugs=None,step=None,**k):
        """bugs: list of (change(code)->code, explanation). Used when this step was picked for the attempt's natural coding error"""
        c=s.code(code,**k);say=s.sp(say)
        if bugs and step and s.err_step==step:
            f,why=s.r.choice(bugs);b=f(c)
            if b!=c:
                o=s.S.call(say,b,"coding error",train=False)
                if s.S.error:
                    m=[l for l in o.split("\n") if re.match(r"\w*(Error|Exception):",l)][-1];m=m if len(m)<170 else m[:170].rsplit(" ",1)[0]+" ..."
                    say=s.sp(f"[That raised|The cell failed with|It stopped with] \"{m}\" {why} [I'll fix that and run it again|Fixed below|Same cell, corrected|Here it is with that corrected].");s.had_error=True
                else: s.S.log[-2].update(train=True,tag=tag);s.last=o;return o       # the slip did no harm, so it was no error
        o=s.S.call(say,c,tag,train=train);s.last=o
        if s.S.error: raise RuntimeError("solver code failed: "+o[-700:])
        return o
    def untrain(s): s.S.log[-2]["train"]=False;s.S.log[-2]["tag"]="mistake"
    def f(s,pat,o=None): m=re.search(pat,s.last if o is None else o);return m.groups() if m else None
    def two(s,key,o=None):
        m=re.search(re.escape(key)+r":? (\d+) of (\d+)",s.last if o is None else o)
        if not m: raise RuntimeError("missing line: "+key)
        return int(m.group(1)),int(m.group(2))
def lit(x): return json.dumps(x,ensure_ascii=False)
def pretty(L,w=1):
    """a Python list with one entry per line"""
    return "[\n"+"".join(f"    {lit(x)},\n" for x in L)+"]"
def names(L): L=list(L);return L[0] if len(L)==1 else ", ".join(L[:-1])+" and "+L[-1]
def sw(a,b): return lambda c:c.replace(a,b)
ASK=['''
def $ask(prompts, n=32):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    y = model.generate(**x, max_new_tokens=n)
    return [t.strip() for t in tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)]
''','''
def $ask(prompts, n=32, size=24):
    out = []
    for start in range(0, len(prompts), size):
        chats = [[{"role": "user", "content": p}] for p in prompts[start:start + size]]
        batch = tok([tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats], padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        full = model.generate(input_ids=batch.input_ids, attention_mask=batch.attention_mask, max_new_tokens=n)
        new = full[:, batch.input_ids.size(1):]
        out.extend(tok.batch_decode(new, skip_special_tokens=True))
    return [o.strip() for o in out]
''','''
tok.padding_side = "left"
def as_chat(p):
    return tok.apply_chat_template([dict(role="user", content=p)], tokenize=False, add_generation_prompt=True)
def $ask(prompts, n=32):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    replies = {}
    for k in range(0, len(order), 16):
        idx = order[k:k + 16]
        enc = tok([as_chat(prompts[i]) for i in idx], padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=n, do_sample=False)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        replies.update(zip(idx, texts))
    return [replies[i].strip() for i in range(len(prompts))]
''','''
class Chat:
    def __init__(self, model, tok): self.model, self.tok = model, tok
    def ids(self, p): return self.tok(self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
    def __call__(self, prompts, n=32):
        rows = [self.ids(p) for p in prompts]
        width = max(map(len, rows))
        pad = self.tok.pad_token_id or 0
        x = torch.tensor([[pad] * (width - len(r)) + r for r in rows]).to("cuda")
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows]).to("cuda")
        y = self.model.generate(input_ids=x, attention_mask=mask, max_new_tokens=n)
        return [t.strip() for t in self.tok.batch_decode(y[:, width:], skip_special_tokens=True)]
$ask = Chat(model, tok)
''']
BUG_ASK=[(sw(').to("cuda")',")"),"The inputs were still on the CPU while the model is on the GPU."),(lambda c:c.replace("batch_decode(","decode_batch(",1),"I got the name of the tokenizer's method wrong; it is batch_decode."),(sw("tokenize=False, ",""),"Without tokenize=False the chat template returns token ids, and I passed them on as if they were text.")]
GENERAL=["Write a haiku about rain.","Fix this sentence: She go to school yesterday.","True or false: ice floats on water.","Name three fruits.","What is the opposite of generous?","Explain in one sentence what a database index does.","List five animals that live in the desert.","Who wrote Romeo and Juliet?","What does HTTP stand for?","Turn this into a question: The train leaves at noon.","Give me two ideas for a birthday present.","Which gas do plants take in?","How many legs does a spider have?","Write one sentence about the sea.","Rewrite in the past tense: I walk to work.","Summarize the story of Cinderella in one sentence.","What is the largest planet in the solar system?","Give a synonym for quick.","What colour do you get from blue and yellow?","Sort these words alphabetically: pear, apple, mango.","Write a short email asking for a day off.","What is 412 plus 305?","How much is 640 minus 128?","Name the four seasons.","Classify the sentiment: The food was cold and the service was slow.","Write a Python function that reverses a string.","Which word does not belong: red, blue, chair, green?","Translate \"good morning\" into Spanish.","What is the boiling point of water in Celsius?","Describe the water cycle in two sentences."]
