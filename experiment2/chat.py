"""Qwen4 as token ids: every prompt is the previous prompt + the sampled ids + the new text, so training sees exactly what was sampled.

    c = Chat(server, tokenizer_dir, SYSTEM, TICKET); r = c.step(thought="")    # {thinking, text, calls: [code], stop}
    c.tool([outputs]) or c.user(text)                                          # then step again
    c.turns   [{new_ids, inserted_ids, sampled_ids, logprobs}]                 # joined in this order they are the whole conversation"""
import json, random, re, time
import requests

CONTEXT, REPLY, END = 131072, 32000, "<|im_end|>"
DESC = "Run Python code. Variables stay defined between calls, and only what you print is returned."
TOOLS = [{"type": "function", "function": {"name": "run_python", "description": DESC, "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
CODE = re.compile(r"<function=run_python>\s*<parameter=code>\n?(.*?)\n?</parameter>\s*</function>", re.S)


class Server:
    """a vLLM /v1/completions endpoint; retries for up to `patience` seconds, e.g. while the server is being restarted"""
    def __init__(self, url, model, key_file=None, temperature=.7, top_p=.95, patience=3600):
        self.url, self.model, self.key_file, self.patience = url.rstrip("/") + "/v1/completions", model, key_file, patience
        self.sampling = dict(temperature=temperature, top_p=top_p, top_k=-1, min_p=0.0, repetition_penalty=1.0)     # explicit: vLLM would add the model's own top_k

    def __call__(self, ids, max_tokens):
        end, wait = time.time() + self.patience, 2.0
        body = dict(self.sampling, model=self.model, prompt=ids, max_tokens=max_tokens, logprobs=1, return_token_ids=True, skip_special_tokens=False)
        while True:
            h = {"Authorization": "Bearer " + open(self.key_file).read().strip()} if self.key_file else {}
            try:
                r = requests.post(self.url, json=body, headers=h, timeout=(30, 1800))
                if r.status_code == 200:
                    c = r.json()["choices"][0]
                    return c["token_ids"], c["logprobs"]["token_logprobs"], c["finish_reason"]
                why = f"{r.status_code}: {r.text[:500]}"
                if r.status_code < 500 and r.status_code not in (404, 408, 409, 425, 429):     # 404: the adapter is being swapped
                    raise RuntimeError(f"request refused ({why})")
            except (requests.RequestException, ValueError, KeyError) as e:
                why = repr(e)
            if time.time() + wait > end:
                raise RuntimeError(f"no answer after {self.patience}s: {why}")
            time.sleep(wait * random.uniform(.5, 1.5)); wait = min(wait * 2, 60)


class Chat:
    def __init__(self, server, tok, system, text):
        self.server, self.tok, self.ids, self.turns, self.log = server, tok, [], [], [dict(role="system", content=system), dict(role="user", content=text)]
        s = tok.apply_chat_template(self.log, tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=True)
        assert s.endswith("<|im_start|>assistant\n<think>"), s[-60:]
        self.new = tok(s, add_special_tokens=False)["input_ids"]; self.end = tok.convert_tokens_to_ids(END)

    def text_ids(self, t):
        """plain text: a printed '<|im_end|>' must not become the real control token"""
        return self.tok(t, add_special_tokens=False, split_special_tokens=True)["input_ids"]

    def control(self, t): return self.tok(t, add_special_tokens=False)["input_ids"]

    def add(self, role, texts):
        for t in texts:
            self.log.append(dict(role=role, content=t))
            self.new += self.control(f"\n<|im_start|>{role}\n") + self.text_ids(t + ("\n" if role == "tool" else "")) + [self.end]

    def tool(self, outputs): self.add("tool", outputs)
    def user(self, text): self.add("user", [text])

    def room(self): return CONTEXT - len(self.ids) - len(self.new) - 16

    def step(self, thought="", most=REPLY):
        if self.turns: self.new += self.control("\n<|im_start|>assistant\n<think>")
        ins = self.text_ids(thought.strip() + "\n\n") if thought else []
        n = min(most, self.room() - len(ins))
        out, lp, stop = self.server(self.ids + self.new + ins, n)
        self.turns.append(dict(new_ids=self.new, inserted_ids=ins, sampled_ids=out, logprobs=lp)); self.ids += self.new + ins + out
        self.new = [] if out and out[-1] == self.end else [self.end]              # cut off: close the turn, not trained on
        s = self.tok.decode(out, skip_special_tokens=False).removesuffix(END); think, closed, rest = s.partition("</think>")
        calls = [(CODE.search(c) or re.match("(.*)", c, re.S)).group(1) for c in CALL.findall(rest)]     # a malformed call goes in as it is: the sandbox shows the error
        self.log.append(dict(role="assistant", reasoning_content=(thought.strip() + "\n\n" if thought else "") + think, content=CALL.sub("", rest).strip(),
                             tool_calls=[dict(id=f"c{len(self.turns)}_{i}", type="function", function=dict(name="run_python", arguments=json.dumps(dict(code=c)))) for i, c in enumerate(calls)]))
        return dict(thinking=think, text=self.log[-1]["content"], calls=calls, stop="cut" if stop == "length" or not closed else "ok")


IDEA = """Something may be out of position rather than wrong in size. Every matrix that touches the hidden stream shares its axis, so each hidden dimension has a typical row or column norm that repeats from layer to layer. If one matrix is shifted along that axis, its norm profile will only line up with the other layers after a shift, so I can compare profiles at every offset using weights alone."""
WIDE = """Each kind of damage leaves its own trace: wrong size shows in norms, added directions in the top singular values, flipped signs in negative overlaps with matrices that share an axis, wrong settings in the config. Things in the wrong place leave every norm and spectrum normal, because the numbers are all still there, so only agreement with other layers can show it. """
CHECK = """A comparison of profiles that finds nothing may have been built wrongly. It only means something if (1) it covers every kind of matrix that touches the hidden stream, attention and MLP alike; (2) it uses the side that faces the hidden stream: w.norm(dim=0) for q, k, v, gate and up, w.norm(dim=1) for o and down (easy to swap unnoticed when a matrix is square); (3) each matrix is compared with the same kind of matrix in other layers, the next layer first, because neighbours agree far better than an average over all layers, at every cyclic offset, and kinds are not averaged together; (4) the healthy majority agrees best at offset zero. If most matrices agree poorly or peak at scattered offsets, the reference is at fault, not the model.
Then read the printed lines one by one. First and last layers are often odd by nature: they match nothing well at any offset. A displaced matrix looks different: almost no agreement at offset zero, and at one other offset about as much as its healthy neighbours have. Even a single such line, with an offset of 1, is worth trying: a match of 0.5 or more over hundreds of positions does not happen by chance, also when other layers agree poorly. Trying is cheap and can be undone: keep a copy, roll that matrix back along the side that faces the hidden stream (dims=1 for q, k, v, gate and up, dims=0 for o and down) with copy_ on the parameter itself (assigning into a state_dict entry changes nothing), look again at the profile and at a few practice prompts, and put it back if neither improves."""
ASK_CHECK = """Below is your own work so far on repairing a damaged model. A colleague's remark, for you only: "{idea}"

Write the next paragraph of your private thinking (2-4 short sentences, first person, the way you think while working: no general rules or instructions). Look at the comparison for misplaced matrices that you ran above and at what it printed, and judge whether that test could have seen the damage: name the actual matrices it left out, the axis it used, what it compared with and how well the others agreed. If a printed line shows a matrix that lines up only after an offset, name that line, and say that you undo the offset now and what you expect to see if that is right and if it is wrong; end there, with the undo as the very next code and no other check before it; if you already did so, say what the result showed. Otherwise, if the test has a gap, say which and that you run the corrected comparison now. If it was sound and nothing stands out, say what you turn to instead. Do not mention the colleague, a remark or a hint, and do not claim to know the damage. If the last output was an error, say first how you will fix it. Reply with the paragraph only, in words, without code.

=== WORK SO FAR ===
{work}"""
ASK = """Below is your own work so far on repairing a damaged model. A colleague's remark, for you only: "{idea}"

Write the next paragraph of your private thinking (2-4 short sentences, first person, the way you think while working: no general rules or instructions). It must grow out of this work: name what you have actually seen in the outputs above, what that rules out, what is still possible, and why a matrix being out of place is worth testing next, next to at least one other possibility. Then say what comparison would tell them apart and what result would rule it out. Reason your own way there from the outputs. If you already planned such a comparison above but have not run it, notice that and say that you run it now. Do not mention the colleague, a remark or a hint, and do not claim to know the damage: nothing so far proves it, so do not say the evidence matches it or points to it. If the last output was an error, say first how you will fix it. Reply with the paragraph only.

=== WORK SO FAR ===
{work}"""
LEAK = re.compile(r"\b(hints?|colleague|remark|as instructed|i was told|the method (says|above)|the note|framework|way of working)\b", re.I)


def own_thought(chat, tested=False, tries=3, wide=False):
    """The policy writes, from this run's own outputs, the paragraph that will open its next thinking: why to test for a shift or, once it has, whether
    that test was sound and what it showed. `wide` adds the other kinds of damage to the idea. It is told the idea, never the fault. None if no try is clean"""
    work = []
    for m in chat.log[1:]:
        code = "".join("\n[code]\n" + json.loads(c["function"]["arguments"])["code"][:1500] for c in m.get("tool_calls") or [])
        work.append(f"<{m['role']}>\n{(m.get('reasoning_content') or '')[-1500:]}\n{(m.get('content') or '')[:3000 if m is not chat.log[-1] else None]}{code}")
    q = (ASK_CHECK if tested else ASK).format(idea=CHECK if tested else WIDE * wide + IDEA, work="\n\n".join(work)[-40000:])
    s = chat.tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, tokenize=False, reasoning_effort="low")
    head, tail = s.split(q); ids = chat.control(head) + chat.text_ids(q) + chat.control(tail)
    for _ in range(tries):
        t = chat.tok.decode(chat.server(ids, 6000)[0], skip_special_tokens=False).removesuffix(END).rpartition("</think>")[2].strip()
        if 150 < len(t) < 2500 and not LEAK.search(t) and not re.search(r"<tool_call|```|\[code\]|^import ", t, re.M): return t
