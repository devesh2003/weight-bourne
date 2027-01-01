"""B2: the weights are fine, but the stop token, the chat template or a generation setting is wrong."""
import re,json
from classes import _w2_common as W
ID,NAME,STATUS,GATE,BUDGET="B2","Wrong stop token, template or generation setting","likely","match",400
def spec(rng,model_id,info):
    k=rng.choices(["eos","template","setting"],[.3,.35,.35])[0]
    v={"eos":lambda:rng.choice(["im_start","after"]),"template":lambda:rng.choice(["gen_role","gen_missing","end_token","start_token"]),"setting":lambda:rng.choice([["repetition_penalty",1.6],["repetition_penalty",2.0],["repetition_penalty",0.7],["min_new_tokens",24],["min_new_tokens",40],["no_repeat_ngram_size",1],["no_repeat_ngram_size",2],["suppress_tokens","digits"]])}[k]();return dict(kind=k,value=v)
GEN=re.compile(r"(add_generation_prompt.*?<\|im_start\|>)assistant",re.S)
def plant(model,tok,spec):
    k,v=spec["kind"],spec["value"];g=model.generation_config;t=tok.chat_template
    if k=="eos": x=tok.convert_tokens_to_ids("<|im_end|>");g.eos_token_id={"im_start":tok.convert_tokens_to_ids("<|im_start|>"),"after":x+1}[v]
    if k=="setting": setattr(g,v[0],[tok.convert_tokens_to_ids(c) for c in "0123456789"] if v[1]=="digits" else v[1])
    if k=="template":
        if v=="gen_role": n=GEN.sub(lambda m:m[1]+"user",t,1)
        if v=="gen_missing": n=re.sub(r"(\{%-? if add_generation_prompt -?%\})",r"{%- if false %}",t,1)
        if v=="end_token": n=t.replace("<|im_end|>","<|endoftext|>")
        if v=="start_token": n=t.replace("<|im_start|>","<|im_end|>")
        assert n!=t;tok.chat_template=n
    return {}
SYM=dict(eos=["replies don't stop where they should","answers run on into something that looks like another conversation","after the answer the model keeps talking"],template=["the model doesn't really answer the prompt any more","replies are strange, as if it misreads the question"],setting=["replies are odd although the model seems to understand","answers have become awkward or padded"])
def case(orig,spec,rng): return W.build(orig,rng,sym=rng.choice(SYM[spec["kind"]]) if rng.random()<.5 else None)
def tests(spec): return []
RAW=["""
def raw(p, n=48):
    ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n)[0]
    return tok.decode(out[:ids.shape[1]]), tok.decode(out[ids.shape[1]:])
for p in ["What is the capital of France? Reply with one word.", "Name three fruits."]:
    sent, came = raw(p)
    print("SENT ", repr(sent)); print("REPLY", repr(came))
""","""
question = "Which animal says meow? Reply with one word."
prompt_text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
print("SENT ", repr(prompt_text))
batch = tok([prompt_text], return_tensors="pt", add_special_tokens=False).to("cuda")
tokens = model.generate(**batch, max_new_tokens=40)[0, batch.input_ids.shape[1]:].tolist()
print("REPLY", repr("".join(tok.convert_ids_to_tokens(tokens)).replace("\\u0120", " ").replace("\\u010a", "\\\\n")))
print(len(tokens), "new tokens")
"""]
SETT=["""
import json
g = model.generation_config
print("not at default:", {k: (v if len(str(v)) < 90 else str(v)[:90]) for k, v in g.to_diff_dict().items() if k != "transformers_version"})
stops = g.eos_token_id if isinstance(g.eos_token_id, list) else [g.eos_token_id]
print("stops at:", [tok.convert_ids_to_tokens(i) for i in stops], "| tokenizer end token:", tok.eos_token)
""","""
g = model.generation_config
for name in ("eos_token_id", "pad_token_id", "do_sample", "temperature", "repetition_penalty", "no_repeat_ngram_size", "min_new_tokens", "suppress_tokens"):
    value = getattr(g, name, None)
    if value is not None: print(f"{name} = {value}")
ends = [g.eos_token_id] if isinstance(g.eos_token_id, int) else list(g.eos_token_id)
print("stops at:", tok.convert_ids_to_tokens(ends))
if g.suppress_tokens: print("forbidden tokens:", tok.convert_ids_to_tokens(g.suppress_tokens))
"""]
NEXT="""
def next_after(text, k=4):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    p = model(ids, use_cache=False).logits[0, -1].softmax(-1).topk(k)
    return [(tok.convert_ids_to_tokens(int(i)), round(float(v), 3)) for v, i in zip(p.values, p.indices)]
S_, E_, X_ = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
body = "What is the capital of France? Reply with one word."
lead = f"{S_}assistant\\n" + ("<think>\\n\\n</think>\\n\\n" if "</think>" in tok.chat_template else "")
print("chat markers in the vocabulary:", {t: tok.convert_tokens_to_ids(t) for t in (S_, E_, X_)})
print("usual form, next token:", next_after(f"{S_}user\\n{body}{E_}\\n{lead}"))
print("template as it is, next token:", next_after(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)))
print("after a finished answer:", next_after(f"{S_}user\\n{body}{E_}\\n{lead}Paris"))
"""
def stage(e):
    """check template, stop token and generation settings, and correct the wrong one; what was repaired, or None"""
    r=e.r;S=e.S
    o=r.choice([0,1]);A=lambda: e.run("[I'll look at the exact text that goes in and comes out, special tokens included|Decoded replies hide the special tokens. Here is the raw text in both directions|What does the model really receive, and what does it send back? This time with every special token visible].",r.choice(RAW),"raw input and output")
    B=lambda: e.run("[Next, the settings used for generation|The generation settings are free to read|How a reply ends depends on the stop token and a few settings, so I'll print them].",r.choice(SETT),"read the generation settings")
    if o: a=A();b=B()
    else: b=B();a=A()
    sent=re.search(r"SENT +(.+)",a)[1];stops=re.search(r"stops at: (\[.*?\])",b)[1];pen=re.search(r"repetition_penalty\W+([\d.]+)",b);mn=re.search(r"min_new_tokens\W+(\d+)",b);ng=re.search(r"no_repeat_ngram_size\W+(\d+)",b);sup="suppress_tokens" in b
    ends=re.search(r"<\|im_start\|>assistant\\n(['\"]|<think>)",sent);probs=[]
    if "<|im_end|>" not in stops: probs.append("eos")
    if pen and float(pen[1])!=1.0: probs.append("repetition_penalty")
    if mn: probs.append("min_new_tokens")
    if ng and int(ng[1])>0: probs.append("no_repeat_ngram_size")
    if sup: probs.append("suppress_tokens")
    tpl=None
    if "<|im_start|>" not in sent: tpl="start"
    elif "<|im_end|>" not in sent: tpl="end"
    elif re.search(r"<\|im_start\|>user\\n(<think>|['\"]$)",sent.strip()): tpl="role"
    elif not ends: tpl="missing"
    if tpl: probs.append("template")
    if not probs: e.note("[The prompt text, the stop token and the generation settings all look right|Nothing wrong with the template, the stop token or the generation settings].");return None
    if len(probs)>1: raise W.Stop(f"cause not unique from settings and template: {probs}")
    p=probs[0];o=None
    if p in("eos","template") or r.random()<.3:
        o=e.run({"eos":"[The stop list doesn't contain the token that closes a chat turn. I'll check which token the model wants to write after an answer|Generation stops at "+stops.replace("[","(").replace("]",")").replace("|","¦")+", and that isn't the end-of-turn marker. What does the model itself produce when it has finished?]".replace("¦","¦"),"template":"[The prompt text looks wrong for this model family. I'll compare it with the usual chat form by what the model predicts next|The template builds an unusual prompt. The model can show which form it was trained on, through its next-token guess]"}.get(p,"[Is the model itself fine? I'll look at its next-token guesses, which ignore all generation settings|I'll check the plain next-token prediction, without any generation settings]")+".",NEXT,"what the model expects")
    SET=lambda k,v: r.choice([f"model.generation_config.{k} = {v}",f"model.generation_config.update({k}={v})",f"setattr(model.generation_config, \"{k}\", {v})"]);tail="\n$chk()"
    if p=="eos": fix=r.choice(["ends = [tok.convert_tokens_to_ids(t) for t in (\"<|im_end|>\", \"<|endoftext|>\")]\n"+SET("eos_token_id","ends")+"\nprint(\"stops at:\", tok.convert_ids_to_tokens(model.generation_config.eos_token_id))","vocab = tok.get_vocab()\n"+SET("eos_token_id","[vocab[\"<|im_end|>\"], vocab[\"<|endoftext|>\"]]")+"\nprint(model.generation_config.eos_token_id)"]);say="[The model closes its answer with <¦im_end¦>, and generation didn't stop there. I'll add that token to the stop list|After a finished answer the model writes <¦im_end¦>. That has to be a stop token]" if "<|im_end|>" in a.split("REPLY",1)[1] else "[In this chat format every turn ends with <¦im_end¦>, and the stop list doesn't have it. I'll add it|The prompt itself closes each turn with <¦im_end¦>, so that should be the stop token]";what="the stop token was wrong: generation did not stop at `<¦im_end¦>`, the marker this model writes at the end of a turn. It does now"
    elif p=="template":
        if tpl=="end": fix="tok.chat_template = tok.chat_template.replace(\"<|endoftext|>\", \"<|im_end|>\")";d="messages were closed with `<¦endoftext¦>` and not with `<¦im_end¦>`"
        if tpl=="start": fix=r.choice(["import re\nt = tok.chat_template\nt = re.sub(r\"<\\|im_end\\|>(?=system|user|assistant)\", \"<|im_start|>\", t)\nt = re.sub(r\"(['\\\"])<\\|im_end\\|>(\\1 *\\+ *\\(?message)\", r\"\\1<|im_start|>\\2\", t)\ntok.chat_template = t"]);d="messages were opened with `<¦im_end¦>` and not with `<¦im_start¦>`"
        if tpl=="role": fix="head, tail_ = tok.chat_template.rsplit(\"add_generation_prompt\", 1)\ntok.chat_template = head + \"add_generation_prompt\" + tail_.replace(\"<|im_start|>user\", \"<|im_start|>assistant\", 1)";d="the prompt ended by opening another user turn, so the model was asked to write as the user"
        if tpl=="missing":
            e.run("[The prompt stops right after the user's message, although I asked for a generation prompt. I'll read the end of the template|Nothing opens the assistant's turn. The end of the template should do that].","print(repr(tok.chat_template[-420:]))\nprint(\"mentions add_generation_prompt:\", \"add_generation_prompt\" in tok.chat_template)","read the template")
            if "if false" not in e.last: raise W.Stop("template end not understood")
            fix="tok.chat_template = tok.chat_template.replace(\"{%- if false %}\", \"{%- if add_generation_prompt %}\")";d="the part that opens the assistant's turn was switched off, so the model saw no sign that it should answer"
        fix+="\nprint(repr(tok.apply_chat_template([{\"role\": \"user\", \"content\": \"Hello\"}, {\"role\": \"assistant\", \"content\": \"Hi!\"}, {\"role\": \"user\", \"content\": \"Bye\"}], tokenize=False, add_generation_prompt=True)))";u=e.f(r"usual form, next token: \[\('([^']+)', ([\d.]+)");x=e.f(r"template as it is, next token: \[\('([^']+)', ([\d.]+)");cmp=f"With the usual form the model's first word is \"{u[0].strip('Ġ')}\" ({u[1]}); with this template it is \"{x[0].strip('Ġ')}\" ({x[1]}). " if u and x and not re.search(r"[Ċ|\[\]\\]",u[0]+x[0]) and u[0]!=x[0] else "";tplsay="[The template is at fault. I'll make the smallest edit that restores it|I'll correct only the wrong part of the template and print a two-turn chat to check it]";say=cmp+tplsay;what=f"the chat template was wrong: {d}"
    else:
        v={"repetition_penalty":"1.0","min_new_tokens":"None","no_repeat_ngram_size":"0","suppress_tokens":"None"}[p];cur={"repetition_penalty":pen and pen[1],"min_new_tokens":mn and mn[1],"no_repeat_ngram_size":ng and ng[1],"suppress_tokens":"a list of forbidden tokens"}[p]
        ex={"repetition_penalty":"[It changes the odds of every word that already appeared, including the words of the question|That distorts the choice of any token that occurred before]","min_new_tokens":"[It forces the model to keep writing after a short answer is complete|A one-word answer can't end there]","no_repeat_ngram_size":"[It forbids repeating words, even ones an answer needs|Any answer that repeats something from the prompt becomes impossible]","suppress_tokens":"[The model can't write those tokens at all|No answer that needs them can come out]"}[p]
        fix=SET(p,v)+r.choice([f"\nprint(\"{p}:\", model.generation_config.{p})","\nprint(model.generation_config.to_diff_dict())"]);say=f"[`{p}` is set to {cur}|One setting is unusual: `{p}`, at {cur}]. {ex}. [I'll set it back to neutral|I'll turn it off]";what=f"the generation setting `{p}` was {cur}, which is not neutral. I set it to {v}"
    fixsay=say.replace("¦","¦")+"[ and rerun the prompts| and ask the same questions again]."
    if r.random()<.6: e.run(fixsay,fix+tail,"repair");e.checked=e.got(e.last)
    else: e.run(say+".",fix,"repair");e.recheck()
    return what
def solve(S,vars,seed):
    e=W.Ed(S,vars,seed,ID);r=e.r;e.opening();cl=None;pre=r.random()<.5
    if pre: cl=e.claim()
    e.rule_out(r.choice([0,1,1,2]))
    if not pre: cl=e.claim()
    if e.p_wrong and r.random()<.6: e.wrong_turn()
    elif e.p_wrong:
        e.run("[The replies may just be too long. I'll cut them at the first line break and count again|Perhaps I only need to read the first line of each reply. I'll trim the output].",f"full_reply = $ask\ndef $ask(prompts, n=48):\n    return [t.split(\"\\n\")[0] for t in full_reply(prompts, n)]\n$chk()","mistake",train=False);a=e.got(e.last)
        e.run(f"[That changes my reading of the replies ({a[0]} of {a[1]}) and leaves the model as it was. Every other user would still get the same output|{a[0]} of {a[1]} now, but only because my own helper trims the text. The model itself is not repaired]. [I'll restore the helper and look for the cause|Back to the untrimmed replies].","$ask = full_reply\nprint(\"helper restored:\", repr($ask([\"Name a colour.\"])[0][:120]))","undo")
    what=stage(e)
    if not what: return "settings and template look right"
    w=e.bad(e.checked)
    if w: return w
    if r.random()<.5: e.run("[And the raw text once more|Last, the raw output again, to see that replies end cleanly|I'll confirm on the raw text].",r.choice(RAW),"raw output after the repair")
    l1=e.run("[The weights were never touched, so the loss should be the same as before|A final check that nothing else moved].","print(f\"loss {$loss():.3f}\")\nprint(\"stop tokens:\", model.generation_config.eos_token_id)","final check");l1=e.f(r"loss ([\d.]+)")
    e.closing(f"[The weights are fine|Nothing was wrong with the weights]: {what}. [I changed only that|Everything else is as you sent it].",f"[I inferred the right value from the model's own behaviour and from what is usual for this format, not from your original files|I have no copy of the original settings to compare with]. [Please compare the generation settings and the template with the original release|A look at the original generation config and tokenizer files would confirm it].",l1,cl)
def _bars(f):
    """'|' separates wording variants, so token names are written with a broken bar and turned back here"""
    def g(S,vars,seed):
        c,m=S.call,S.msg
        class P:
            def __getattr__(s,k): return getattr(S,k)
            def call(s,say,code,tag,train=True): return c(say.replace("¦","|"),code,tag,train=train)
            def msg(s,role,content,**k): return m(role,content.replace("¦","|"),**k)
        return f(P(),vars,seed)
    return g
solve=_bars(W.guarded(solve))
