"""Shared host-side helpers for A1-A5 and A9: user reports, evidence, wording pools, and cell templates.
Nothing here is importable in the sandbox. Every cell is written out in full in the transcript. Templates use $name$ placeholders that are
filled with one set of identifiers per attempt, so the same step reads differently from one attempt to the next."""
import random,re,math
from classes import _w1_code as G
class Stop(Exception): pass
NAMES=dict(ask="ask reply_to answer respond generate_replies run_prompts query complete".split(),check="check score_prompts test_prompts evaluate compare grade".split(),
loss="text_loss loss_on nll mean_loss lm_loss cross_entropy_on".split(),texts="probe passages sentences sample_texts plain_text snippets".split(),layers="layers blocks stack decoder".split(),
b="b block lay blk layer".split(),l="l depth li at_layer layer_no".split(),wrong="wrong bad failed misses".split(),W="weight tensor matrix".split(),saved="saved backup original keep_copy before_edit".split(),
r="ratio rel times relative".split(),t="text prompt_text chat formatted".split(),out="out replies answers results".split(),sums="quiz known_answers pairs facts".split(),res="res trials measured outcome_list".split())
PLAIN="""The library opens at nine and closes at six, except on Sundays, when it stays shut all day.
Water boils at a lower temperature on a high mountain because the air pressure there is lower.
She put the kettle on, found two clean cups, and waited for her brother to come in from the garden.
A bicycle has two wheels, a frame, a chain, and pedals that turn the rear wheel.
The train to the coast leaves every hour, and the journey takes about forty minutes.
Bees collect nectar from flowers and turn it into honey, which they store in the hive.
If you mix blue paint with yellow paint, you get green paint.
The museum has a large collection of old maps, some of them more than four hundred years old.
Most adults need between seven and nine hours of sleep each night to feel rested.
He read the letter twice, folded it carefully, and put it back in the drawer without a word.
The moon goes around the Earth about once every twenty-seven days.
To make the soup, chop the onions, fry them gently in butter, and then add the stock and the potatoes.
Heavy rain fell through the night, and by morning the river had risen over the lower path.
A dictionary lists words in alphabetical order and explains what each of them means.
The meeting was moved to Thursday because two members of the team were travelling.
Plants take in carbon dioxide from the air and give off oxygen during the day.
The old bridge was closed to cars last year, but people can still walk across it.
Children in the village walk to school together and come home in the early afternoon.
The recipe calls for three eggs, a cup of sugar, and half a teaspoon of salt.
When the lights went out, everyone stopped talking and waited for the generator to start.
A triangle has three sides, and the angles inside it always add up to 180 degrees.
The farmer checked the fence, counted the sheep, and closed the gate behind him.
In winter the days are short, so many people leave for work before the sun is up.
The company sells shoes, bags, and belts, and it plans to open two new shops next spring.
Glass is made by heating sand until it melts and then letting it cool quickly.
My grandmother kept her photographs in a wooden box under the bed.
The doctor asked him to rest for a week and to drink plenty of water.
Whales are mammals, so they breathe air and feed their young with milk.
The map shows two roads to the lake, one through the forest and one along the valley.
After the match, the players shook hands and thanked the crowd for coming.""".split("\n")
# ------------------------------------------------------------------ evidence and user reports
def take(orig,kind,n,rng):
    """n practice prompts the original answers correctly; another kind if this model has too few of the first"""
    for c in [kind]+[x for x in("sum1","sub","sum","arc") if x!=kind]:
        try: return [x for x in orig.correct(c,n+(12 if c=="arc" else 0),rng) if c!="arc" or len(x[1])<=60][:n]        # short replies only
        except RuntimeError as e:
            if "practice prompts" not in str(e): raise
    raise RuntimeError("no kind of practice prompt works for this model")
def evidence(orig,rng,kinds=("sums","arc")):
    """what the user hands over. Returns (mode, vars, sentence)"""
    mode=rng.choices(["expected","replies","loss","none"],[50,15,20,15])[0]
    if mode=="expected":
        n=rng.choice([12,14,16]);a=n//2;k=rng.choice([("sum1",),("sum1","sub"),("sum","sum1"),("sum1","capital")]);P=[tuple(x) for j,c in enumerate(k) for x in take(orig,c,a//len(k)+(j<a%len(k)),rng)]+[tuple(x) for x in take(orig,"arc",n-a,rng)];P=list(dict.fromkeys(P));n=len(P);rng.shuffle(P)
        v={"practice":[p for p,_ in P],"expected":[g for _,g in P]}
        s=rng.choice([f"I put {n} prompts in `practice` and the answers we used to get in `expected`.",f"`practice` has {n} prompts it used to answer correctly, `expected` has those answers.",f"There are {n} test prompts in `practice`; the matching old answers are in `expected`.",f"For checking, use `practice` ({n} prompts) and `expected` (what it said before, all of them right).",f"Our {n} smoke-test prompts are in `practice`, with the replies from the good version in `expected`.",f"You'll find {n} prompts in `practice` and the known good answers, in the same order, in `expected`."])
        if rng.random()<.35: s+="\n"+"\n".join(f"- {p} -> {g}" for p,g in P[:3])+"\n(and so on)"
    elif mode=="replies":
        P=[p for p,_ in take(orig,rng.choice(["sum1","arc","capital"]),rng.choice([6,8]),rng)];P+=rng.sample(OPEN,3);rng.shuffle(P);v={"prompts":P}
        s=rng.choice([f"The prompts people complained about are in `prompts` ({len(P)} of them). I don't have the old answers.",f"I collected {len(P)} prompts in `prompts`. Nobody saved the good answers, sorry.",f"`prompts` holds {len(P)} questions where users noticed it. There is no answer key.",f"See `prompts` for {len(P)} examples to run. I can't give you reference replies.",f"I only have the inputs ({len(P)}, in `prompts`), not what it said before.",f"Try the {len(P)} questions in `prompts`; we never logged the earlier replies."])
    elif mode=="loss":
        T=rng.sample(PLAIN,rng.choice([10,12,16])) if rng.random()<.5 else orig.texts(rng.choice([8,10,12]),rng);x=orig.loss(T);v={"texts":T,"old_loss":round(float(x),3)}
        s=rng.choice([f"Our only regression number is the average loss per token on the {len(T)} texts in `texts`: it was {v['old_loss']} (`old_loss`) with the good version.",f"The average cross-entropy per token over `texts` ({len(T)} passages) used to be {v['old_loss']}, stored in `old_loss`.",f"For reference: mean per-token loss on `texts` was {v['old_loss']} before (`old_loss`). It should be that again.",f"We track one number, per-token loss on the {len(T)} lines in `texts`. The healthy value is {v['old_loss']}, also in `old_loss`.",f"I kept {len(T)} passages in `texts` and the loss the working checkpoint had on them, {v['old_loss']} per token, in `old_loss`.",f"`texts` and `old_loss` are from our nightly job: {len(T)} passages, mean loss per token {v['old_loss']} when things were fine."])
    else:
        v={};s=rng.choice(["I have no test set to give you.","I can't share any examples, so you'll have to make your own checks.","No examples attached, sorry.","We don't have an evaluation for this.","I don't have prompts or old answers I can pass on.","There's no reference data; please use your own judgement on what to test."])
    return mode,v,s
OPEN=["What do plants need to grow?","Name three colours of the rainbow.","Why do people wear coats in winter?","What is a dictionary used for?","How many days are there in a week?","What does a baker make?","Write one sentence about the sea.","What is the opposite of hot?","Which animal says 'meow'?","What do you use an umbrella for?"]
WHEN=["after we converted the checkpoint","since the last file conversion","after the checkpoint was copied to the new cluster","since we re-saved the weights last week","after our export script ran","since we moved it to a new storage format","after the shards were merged","since the upgrade of our conversion tool"]
ASKS=["Please find out what is wrong and fix it, and leave everything else alone.","Can you repair it without changing anything else?","Fix it, but don't touch what still works.","Please fix the cause, not the symptoms, and keep the rest as it is.","I need it back to how it was. Nothing more, nothing less.","Please repair the weights if you can, and tell me honestly if something can't be recovered."]
GUESS=[("the tokenizer","tokenizer"),("the chat template","chat template"),("the sampling settings","sampling settings"),("the very last layer","last layer")]
STYLES=["ticket","chat","table","testlog","vague","wrong guess","email","checklist"]
def report(orig,rng,symptom):
    """symptom: list of true, cause-free descriptions. Returns the case dict."""
    mode,v,s=evidence(orig,rng);st=rng.choice(STYLES);w=rng.choice(WHEN);a=rng.choice(ASKS);y=rng.choice(symptom);Y=y[0].upper()+y[1:]
    if st=="table" and mode=="none": st="vague"
    n=len(v.get("practice") or v.get("prompts") or v.get("texts") or [])
    if st=="ticket": x=f"Ticket {rng.randint(1000,9999)}: {rng.choice(['model quality dropped','bad output from the model','regression in the assistant model','answers got worse'])}\nWhat happens: {y}.\nSince when: {w}.\nData: {s}\nRequest: {a}"
    elif st=="chat": x=f"{rng.choice(['hey','hi','hello','quick one'])}, {y} {w}. {s} {a}"
    elif st=="table": x=f"{Y}, {w}.\n\n| item | value |\n|---|---|\n| test inputs | {n} |\n| healthy version | {'loss '+str(v['old_loss']) if 'old_loss' in v else 'all correct' if 'expected' in v else 'not recorded'} |\n| current version | {rng.choice(['worse','below the bar','failing','not acceptable'])} |\n\n{s} {a}"
    elif st=="testlog": x=f"CI output:\n  loading checkpoint ... ok\n  shapes and names ... ok\n  quality gate ... {rng.choice(['FAILED','FAIL','NOT PASSED'])}\n\n{Y}, {w}. {s}\n{a}"
    elif st=="vague": x=f"{rng.choice(['Something is off with this model','This model is not right any more','I think this checkpoint is broken','The model feels broken'])}. {Y}. {s} {a}"
    elif st=="wrong guess": g=rng.choice(GUESS);x=f"{Y}, {w}. {rng.choice(['My guess is that it is','I suspect','A colleague blames','It is probably'])} {g[0]}, but I haven't checked. {s} {a}"
    elif st=="email": x=f"Hello,\n\n{w[0].upper()+w[1:]}, {y}. {s}\n\n{a}\n\nThanks,\n{rng.choice(['the platform team','Model Ops','the search team','the support tools group'])}"
    else: x=f"- Problem: {y}\n- Started: {w}\n- What you get: {s}\n- What I need: {a}"
    return {"report":x,"vars":v,"style":st+"/"+mode}
WORSE=["it gives many wrong answers","the answers are noticeably worse","it gets things wrong that it used to get right","the quality of its replies has dropped","its output is worse than before","people complain that the replies are not good any more","it no longer does as well as it used to","something about its answers is wrong"]
# ------------------------------------------------------------------ cells
LOOK=['''c = model.config
print(type(model).__name__, "|", c.num_hidden_layers, "layers | hidden", c.hidden_size, "| MLP", c.intermediate_size, "| heads", c.num_attention_heads, "| key/value heads", c.num_key_value_heads)
print("parameters:", f"{sum(p.numel() for p in model.parameters()):,}", "| dtype", next(model.parameters()).dtype, "| tied output layer:", c.tie_word_embeddings)''',
'''print(model.config.model_type, {k: getattr(model.config, k) for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "tie_word_embeddings")})
print([n for n, _ in model.model.layers[0].named_parameters()])''',
'''$layers$ = model.model.layers
print(len($layers$), "layers of type", type($layers$[0]).__name__)
for n, p in $layers$[0].named_parameters():
    print(f"  {n:38s} {tuple(p.shape)}")''',
'''shapes = {}
for n, p in model.named_parameters():
    kind = ".".join(x for x in n.split(".") if not x.isdigit())
    shapes.setdefault(kind, [tuple(p.shape), 0])[1] += 1
for kind, (shape, times) in shapes.items():
    print(f"{times:3d} x {kind} {shape}")''']

def bitsame(a,b): return f"torch.equal({a}.view(torch.int32), {b}.view(torch.int32))"      # NaN != NaN, so compare bits
SAVE=[('$saved$ = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}','for name, p in model.named_parameters():\n    p.copy_($saved$[name])\nprint("restored:", all('+bitsame("p.cpu()","$saved$[name]")+' for name, p in model.named_parameters()))'),
('$saved$ = {key: v.clone() for key, v in model.state_dict().items()}','model.load_state_dict($saved$)\nprint("restored:", all('+bitsame("v","$saved$[key]")+' for key, v in model.state_dict().items()))'),
('import copy\n$saved$ = copy.deepcopy([p.data.cpu() for p in model.parameters()])','unequal = 0\nfor p, old in zip(model.parameters(), $saved$):\n    p.data.copy_(old)\n    unequal += not '+bitsame("p.cpu()","old")+'\nprint("restored:", unequal == 0)'),
('def snapshot():\n    return [p.clone().cpu() for p in model.parameters()]\n$saved$ = snapshot()','[p.copy_(q) for p, q in zip(model.parameters(), $saved$)]\nprint("restored:", all('+bitsame("a","b2")+' for a, b2 in zip(snapshot(), $saved$)))')]
FACTS=[("What is the capital of France?","Paris"),("What is frozen water called?","ice"),("What colour is fresh grass?","green"),("What is the opposite of up?","down"),("How many months are in a year?","12|twelve"),("How many minutes are in one hour? Reply with only the number.","60"),("What colour is the sky on a clear day?","blue"),("What colour is a ripe banana?","yellow"),("What colour is snow?","white"),("What is the capital of Spain?","Madrid"),("What is the capital of Germany?","Berlin"),("What is the opposite of wet? Reply with one word.","dry"),("What gas do humans need to breathe?","oxygen"),("Which season comes after winter?","spring"),("What is the largest ocean on Earth?","Pacific"),("What do you call a baby dog?","puppy|pup"),("What is H2O?","water"),("Which day comes after Monday?","Tuesday"),("What language is spoken in France?","French"),("Which planet is known as the Red Planet?","Mars"),("Who wrote Romeo and Juliet?","Shakespeare"),("What is the freezing point of water in degrees Celsius?","0|zero"),("How many wheels does a bicycle have?","2|two"),("Which country has Paris as its capital?","France")]   # all three small models answer these
# natural coding errors that always fail in this sandbox: (name, pattern, replacement, what the fix says)
ERR=[("no shape on encoding",re.compile(r"\.input_ids\.shape\[1\]|\[\"input_ids\"\]\.(?:shape\[1\]|size\(1\))"),lambda m:".shape[1]",["The tokenizer's output is a dictionary-like object without a shape. I need the length of its `input_ids`.","I asked the whole encoding for its shape, but only the `input_ids` tensor has one.","That should be the width of `input_ids`, not of the encoding object."]),
("output is not a tensor",re.compile(r"\)\.logits\[(0, :-1|0)\]"),lambda m:")[0, :-1]",["The model returns an output object, not a tensor. The scores are in `.logits`.","I indexed the output object directly; the numbers I need are in its `logits`.","I forgot `.logits`, so I was slicing the wrapper instead of the scores."]),
("class axis",re.compile(r"logits\[:, :-1\]\.transpose\(1, 2\)"),lambda m:"logits[:, :-1]",["`cross_entropy` wants the vocabulary on the second axis, so the logits have to be transposed.","Axis order: the class scores must come before the token positions. I'll swap them.","The shapes don't line up because the vocabulary axis is last. Transposing fixes that."]),
("model.layers",re.compile(r"model\.model\.layers"),lambda m:"model.layers",["`model` is the causal-LM wrapper, so the decoder layers are one level down, at `model.model.layers`.","Wrong path: the layers belong to the inner `model.model`, not to the wrapper.","I skipped a level. The wrapper has no `layers`; `model.model` does."]),
("numpy",re.compile(r"\.norm\(dim=([01])\)(?!\.)"),lambda m:f".norm(dim={m[1]}).numpy()",["The weights live on the GPU, so NumPy can't read them directly. Torch can do all of this, so I'll drop the conversion.","I don't need NumPy here, and it can't take GPU tensors anyway. Staying in torch.","That conversion fails for GPU tensors. I'll leave the values as torch tensors."]),
("config name",re.compile(r"model\.config\.num_hidden_layers"),lambda m:"model.config.n_layers",["This config calls it `num_hidden_layers`, not `n_layers`.","Wrong field name: the number of layers is `num_hidden_layers` here.","I used another model family's name for that setting. It should be `num_hidden_layers`."]),
("unpack",re.compile(r"(?<=in )model\.named_parameters\(\)"),lambda m:"model.parameters()",["`parameters()` gives only tensors, not names. I meant `named_parameters()`.","I need names and tensors, so it has to be `named_parameters()`.","Wrong iterator: `parameters()` has no names to unpack."]),
("typo",re.compile(r"\.mlp\.down_proj"),lambda m:".mlp.out_proj",["The MLP's output matrix is called `down_proj` in this model, not `out_proj`.","Wrong attribute name. The output matrix here is `down_proj`.","I used a name from another architecture; this MLP has `down_proj`."])]
# easy three-digit sums that all five healthy models answer correctly (checked in ds_w1lab/sumpool.py)
SUMS=[(100,200),(100,300),(100,400),(110,220),(110,420),(111,243),(114,140),(114,342),(121,123),(121,131),(121,142),(121,232),(121,342),(122,142),(124,330),(130,143),(130,320),(131,343),(132,143),(132,330),(134,133),(142,132),(142,232),(144,140),(144,310),(200,100),(200,110),(200,120),(210,112),(210,124),(212,130),(212,241),(213,234),(214,111),(214,120),(214,242),(214,244),(221,121),(222,413),(222,420),(222,441),(223,211),(223,221),(224,114),(224,412),(224,424),(231,143),(240,134),(240,143),(240,233),(241,140),(242,112),(242,120),(242,134),(244,132),(244,134),(244,141),(244,231),(244,334),(300,100),(300,110),(300,120),(300,150),(310,123),(310,132),(313,142),(314,111),(314,122),(320,212),(320,214),(322,140),(324,240),(331,110),(331,132),(334,123),(334,130),(334,132),(340,124),(340,130),(343,122),(400,100),(400,150),(400,200),(400,300),(400,500),(410,120),(410,123),(410,234),(411,130),(411,131),(411,333),(411,341),(411,413),(411,424),(412,414),(412,434),(413,113),(413,234),(414,142),(414,220),(414,331),(420,412),(421,141),(422,132),(422,140),(422,221),(422,320),(423,212),(423,330),(423,331),(423,413),(424,233),(424,330),(430,110),(430,121),(431,140),(431,220),(431,431),(431,434),(432,224),(432,312),(432,432),(433,410),(433,411),(434,140),(440,130),(440,131),(440,312),(440,340),(441,110),(441,143),(441,210),(441,212),(441,313),(442,313),(442,430),(443,213),(443,324),(443,423),(444,343),(444,412),(600,200),(600,300),(700,100),(700,110),(700,150),(700,200),(800,150)]
nz=lambda x:"not a number" if x!=x else f"{x:.3f}"
class Kit:
    """one attempt: S.call wrapper with wording choice, identifiers, one planned coding error and bookkeeping"""
    def __init__(s,S,vars,seed,cls,report=""):
        s.S=S;s.v=vars;s.r=random.Random(f"{cls}|{seed}");r=s.r;s.names={k:r.choice(v) for k,v in NAMES.items()}
        s.mode="expected" if "expected" in vars else "replies" if "prompts" in vars else "loss" if "texts" in vars else "none"
        s.err=r.random()<.28;s.err_after=r.choice([0,0,1,1,2,3]);s.cell=0;s.info={"mode":s.mode,"error":None,"wrong_turn":None,"route":[],"variants":{}};s.pend="";s.comments=r.random()<.6;s.saved=False;s.used=set();s.has=set();s.sv=r.choice(SAVE)
        s.guess=next((g for x,g in GUESS if x in report and any(w in report for w in("suspect","guess","blames","probably"))),None);s.guess_result=None;S.info=s.info
        s.tn="texts" if s.mode=="loss" else s.names["texts"];s.names["TN"]=s.tn;s.w0=None;s.N=0
    def pick(s,L,key=None):
        """a random entry, but not one already used in this transcript while others are left"""
        F=[x for x in L if x not in s.used] or L;x=s.r.choice(F)
        if isinstance(x,str) and x: s.used.add(x)
        return x
    def mix(s,*pools): return " ".join(x for x in (s.pick(p) for p in pools) if x)
    def c(s,code):
        """fill identifiers, optionally drop comments and one-line docstrings"""
        code=re.sub(r"\$(\w+)\$",lambda m:s.names[m[1]],code)
        if not s.comments: code="\n".join(re.sub(r"\s{2,}# .*$","",l) for l in code.split("\n") if not re.match(r"\s*# ",l) and not re.match(r'\s+""".*"""$',l))
        return code.strip("\n")
    def say(s,text): t=re.sub(r"(?<=[.!?] )(layer|the) (?=\S)",lambda m:m[0].capitalize(),re.sub(r"  +"," ",(s.pend+" "+text).strip()));s.pend="";return t
    def run(s,say,code,tag,train=True):
        """run one cell and return what it printed (without the run counter). A planned coding error replaces the first suitable cell; its turn is not trained, the fix is"""
        cut=lambda t:re.sub(r"\[runs used: .*\]\s*$","",t);code=s.c(code);say=s.say(say);s.cell+=1
        if s.err and train and s.cell>s.err_after:
            C=[e for e in ERR if e[1].search(code)];s.r.shuffle(C)
            if C:
                n,p,f,fix=C[0];t=s.S.call(say,p.sub(f,code),"coding error",train=False);s.err=False
                if not s.S.error: raise Stop(f"planned coding error '{n}' did not fail")
                s.info["error"]=n;t=s.S.call(s.r.choice(fix),code,tag)
                if s.S.error: raise RuntimeError("unplanned error in a cell: "+t[-500:])
                return cut(t)
        t=s.S.call(say,code,tag,train=train)
        if s.S.error: raise RuntimeError("unplanned error in a cell: "+t[-500:])
        return cut(t)
    # -------- reproduce
    def start(s,late=False):
        r=s.r;loss=G.loss(s);n=r.choice([48,56,64]) if s.mode=="expected" else r.choice([24,32,40]);ask=G.ask(s,n);s.texts=None if s.mode=="loss" else r.sample(PLAIN,r.choice([6,7,8]))
        if r.random()<.45 and not late: s.run(s.mix(["Before testing anything, I'll look at what kind of model this is.","First, a quick look at the architecture.","I'll start by reading the model's shape.","Let me see what I'm working with.","I need the layer names and sizes first.","A short overview of the model before I run it."],["","It costs no runs.","That is free."]),s.pick(LOOK),"look at the model")
        if s.mode=="loss":
            t=s.run(s.mix(["The only reference is the loss, so I'll measure it the same way.","I'll reproduce the number first.","I'll start with your own measure.","First I want to see the drop myself."] if not late else ["Now your own measure, the loss on `texts`.","Next, how big is the effect on the loss?"],["That tells me how far off the model is.","Then I have a baseline to compare every step with.","Per token, averaged over all of `texts`.","The same function will judge any repair later."]),loss+f"\n\nprint(f\"loss now {{$loss$(texts):.3f}}, before {{old_loss}}\")","reproduce");m=re.search(r"loss now (\S+), before (\S+)",t);s.L0=float(m[1]);s.old=float(m[2])
            s.pend=(f"The loss is {nz(s.L0)} against {m[2]} before, "+s.pick(["so the drop is real.","so I can see the problem.","which confirms the report.","so something is clearly different."])) if not s.L0<s.old*1.03 else f"The loss is {m[1]}, close to the old {m[2]}, so whatever is wrong shows only weakly here."
            return
        if s.mode=="expected": chk=G.check(s)
        else:
            a=r.choice([5,6,7]);items=list(dict.fromkeys((f"What is {x} + {y}? Reply with only the number.",str(x+y)) for x,y in r.sample(SUMS,a)))+r.sample(FACTS,r.choice([5,6]));r.shuffle(items);chk=G.own(s,items)
        txt="$texts$ = [\n"+"\n".join(f'    "{x}",' for x in s.texts)+"\n]\n";tail="$wrong$ = $check$()"
        if s.mode=="replies": tail=s.pick(["for p, a in zip(prompts, $ask$(prompts)):\n    print(repr(p[:60]), \"->\", repr(a[:90]))\n","shown = $ask$(prompts)\nfor i in range(len(prompts)):\n    print(f\"{prompts[i][:60]!r}\\n    {shown[i][:90]!r}\")\n"])+tail
        what={"expected":["I'll reproduce the failures first: a helper for greedy replies, then a comparison with the old answers.","First I want to see it fail. I'll write a reply helper and a check against `expected`.","Before I touch any weights, I'll measure how bad it is on the given prompts.","I'll start with the evidence you sent: run every prompt and compare."] if not late else ["Now the behaviour: I'll run the practice prompts and compare them with the old answers.","Next, how much does it matter for the replies? I'll check them against `expected`."],
          "replies":["Without reference answers I'll read the replies myself, and add a few questions whose answers I know.","I'll run your prompts and also some easy questions of my own, because those I can score.","There is no answer key, so I'll print the replies and use simple sums and facts as a test."],"none":["With nothing to compare against, I'll write my own small test: easy sums and facts.","I need a check of my own. Small additions and common knowledge are easy to score.","No examples to go on, so I'll make some: a handful of questions with known answers."]}[s.mode]
        say=s.mix(what,["","I'll count a reply as correct if its final answer is the right one.","I'll use the same check after every change.","A longer reply is fine as long as its final answer is right."]);joint=r.random()<.4
        t=s.run(say+(s.pick([" A few plain sentences give me the average loss as a finer measure."," I'll also take the loss on some simple sentences, because it moves with small changes."]) if joint else ""),ask+"\n\n"+chk+"\n\n"+(txt+loss+"\n\n" if joint else "")+tail+("\nprint(f\"loss {$loss$($TN$):.3f}\")" if joint else ""),"reproduce");s.w0=s.wrong(t);s.N=s.total(t);s.old=None
        lead=s.pick([f"{len(s.w0)} of {s.N} fail.",f"That's {len(s.w0)} wrong out of {s.N}.",f"{len(s.w0)} of the {s.N} answers are wrong."]) if s.w0 else f"All {s.N} pass, so the damage is subtle or doesn't show on these."
        if not joint: t=s.run(s.mix([lead],["Right or wrong is a coarse measure, so I'll add a finer one: the loss on some plain sentences I write myself.","I also want a number that moves with small changes, so I'll add the loss on a few ordinary sentences.","To compare repairs I need something smoother than pass or fail. Average loss on plain English will do.","I'll add a second, continuous measure: how well it predicts a few simple sentences."]),txt+loss+"\n\nprint(f\"loss {$loss$($TN$):.3f}\")","reproduce");lead=""
        s.L0=float(re.findall(r"loss (\S+)",t)[-1]);s.pend=(lead+" "+f"The loss is {nz(s.L0)}"+s.pick([", which is my starting point."," to begin with.",", so I have a baseline.",". Any repair has to bring that down."])).strip()
    def test_guess(s):
        """the user blamed something: test that claim and say what came out"""
        g=s.guess;t=s.run(s.mix([f"You suspect the {g}, so I'll test that first.",f"First your suspicion, the {g}.",f"Could it be the {g}? That's quick to check."],["","If it's fine, I can move on to the weights.","It takes one cell."]),s.pick(G.GUESSES[g]),"check the user's guess")
        if g=="tokenizer": ok="round trip ok: True" in t;s.guess_result="text survives a round trip through it unchanged and its size fits the model" if ok else "text does not survive a round trip through it"
        elif g=="chat template": ok="template present: True" in t;s.guess_result="it is present and puts the user's text in the right place" if ok else "it is missing or broken"
        elif g=="sampling settings": ok="sampling: False" in t;s.guess_result="sampling is off, so replies are greedy and don't vary by chance" if ok else "sampling is on"
        else:
            v=[float(x) for n,x in re.findall(r"last layer (\S+proj\.weight): ([\d.naif]+)x",t)];ok=all(.45<x<2.2 for x in v);s.guess_result=f"its matrices are {min(v):g} to {max(v):g} times the size of those in the layer before, which is unremarkable" if ok else f"one of its matrices is {max(v,key=lambda x:max(x,1/max(x,1e-9))):g} times the size of the one in the layer before"
        s.guess_ok=ok;s.pend=(s.pick([f"So it isn't the {g}: {s.guess_result}.",f"The {g} can't be the cause: {s.guess_result}."]) if ok else f"About the {g}: {s.guess_result}. I'll keep that in mind.")
    def wrong(s,t): return [int(x) for x in re.findall(r"wrong: \[([\d, ]*)\]",t)[-1].replace(","," ").split()]
    def total(s,t): return int(re.findall(r"(?:passed \d+ of |correct \d+/|\d+ of )(\d+)(?=,| wrong)",t)[-1])
    def test_code(s): return s.r.choice(["print(f\"loss {$loss$($TN$):.3f}\")","after = $loss$($TN$)\nprint(f\"loss {after:.3f}\")"]) if s.mode=="loss" else s.r.choice(["$wrong$ = $check$()\nprint(f\"loss {$loss$($TN$):.3f}\")","print(f\"loss {$loss$($TN$):.3f}\")\n$wrong$ = $check$()"])
    def test(s,say=None):
        say=say or s.mix(["Now the same test again.","Rerunning the checks from the start.","The same measurements once more.","I'll test that before believing it.","Back to the baseline test.","Did that help?"],["","Same prompts, same sentences." if s.mode!="loss" else "Same texts as before."]);return s.read(s.run(say,s.test_code(),"check"))
    def read(s,t): return (s.wrong(t) if s.mode!="loss" else None),float(re.findall(r"loss (\S+)",t)[-1])
    def state(s,w,L):
        a=f"loss {nz(L)} against {nz(s.L0)} at the start";return a if w is None else f"{len(w)} of {s.N} wrong (it was {len(s.w0)}), "+a
    def better(s,w,L):
        """-1 worse, 0 about the same, 1 partly better, 2 looks healthy"""
        if not math.isfinite(L): return 0 if not math.isfinite(s.L0) else -1
        g=(s.L0-L) if math.isfinite(s.L0) else 99
        if s.mode=="loss": return 2 if L<=s.old*1.012+.002 else 1 if g>.05 else -1 if g<-.05 else 0
        lim=1 if s.mode=="expected" else 2
        if len(w)<=lim and (len(w)<len(s.w0) or g>.008): return 2
        return 1 if g>.05 or len(w)<len(s.w0)-1 else -1 if g<-.05 or len(w)>len(s.w0)+1 else 0
    def backup(s): c="" if s.saved else s.sv[0]+"\n";s.saved=True;return c
    def undo(s,say,extra=""):
        t=s.run(say,s.sv[1],"undo")
        if "restored: True" not in t: raise Stop("undo did not restore the weights")
    def wrong_turn(s,name,say,code,lesson):
        """an edit that looks reasonable but is not a repair: untrained. The check and the undo are trained."""
        s.info["wrong_turn"]=name;joint=s.r.random()<.35;t=s.run(say+(" Then the test." if joint else ""),s.backup()+code+("\n"+s.test_code() if joint else ""),"mistake",train=False);w,L=s.read(t) if joint else s.test()
        b=s.better(w,L);lead={-1:["That made it worse","Worse than before","That did harm"],0:["No real change","That changed next to nothing","It didn't help"],1:["It helps a little but doesn't solve it","Only a partial improvement","Better, but not repaired"],2:["The test looks better, but I don't trust this edit","The numbers improve, yet this isn't a proper repair"]}[b]
        s.undo(f"{s.pick(lead)}: {s.state(w,L)}. {s.pick(lesson)} "+s.pick(["I'll undo it.","Undoing that first.","I'll put the weights back before going on.","Back to the starting weights."]))
    def report(s,what,limits,final,partial=False):
        w,L=final
        ok=s.better(w,L)==2
        if not ok and not(partial and w is not None and s.better(w,L)==1 and len(w)<=.27*s.N): raise Stop("the last check still shows a problem: "+s.state(w,L))
        head=s.pick(["Mostly repaired, not completely.","The main damage is repaired, but some of it can't be undone.","Partly repaired: the model works again, with a small loss."]) if not ok else s.pick(["Repaired.","Fixed, as far as my tests can tell.","The fault is repaired on everything I tested.","Done: the model passes my checks again."]);kind="practice prompts" if s.mode=="expected" else "of my test questions"
        if w is None: res=f"the loss on `texts` is {L:.3f}, down from {nz(s.L0)}, and it was {s.old} when healthy"
        else: res=(f"{s.N-len(w)} of {s.N} practice prompts are right" if s.mode=="expected" else f"{s.N-len(w)} of my {s.N} test questions are right")+(f", up from {s.N-len(s.w0)}" if len(w)<len(s.w0) else ", the same as before the repair")+f", and the loss on my sentences went from {nz(s.L0)} to {L:.3f}"
        g=f" You suspected the {s.guess}. I tested that: {s.guess_result}{', so the cause was elsewhere' if s.guess_ok else ''}." if s.guess_result else ""
        A=f"{head} {what}{g}";B=f"{s.pick(['Result','Results','Test results','What I measured'])}: {res}. "+s.pick([f"I used {s.S.used} of {s.S.budget} runs.",f"That took {s.S.used} of the {s.S.budget} runs.",f"Runs used: {s.S.used} of {s.S.budget}."]);C=s.pick(["Limits: ","What I can't promise: ","Open points: ","Still uncertain: "])+limits+(f" {s.pick(['Wrong turn along the way','I also tried something that did not work'])}: {s.info['wrong_text']}, which I undid." if s.info.get("wrong_text") else "")
        s.S.msg("assistant","\n\n".join([A,B,C]),train=True,tag="report")
