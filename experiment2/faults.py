"""Faults for experiment 2, on five small instruct models: planting, the user's ticket and the hidden tests.

A8: 1-3 matrices rolled along their residual-stream axis. A11: low-rank spikes in 1-3 matrices. E1: nothing is wrong.
Seeds from 900000 are evaluation only. Training and evaluation share no question: sums, facts and ARC items come from separate pools."""
import sys; sys.modules["torchvision"] = None     # the system torchvision does not match this venv's torch
import glob, hashlib, os, random, re
import torch

MODELS = {   # key: (folder under the models directory, GB in float32)
    "smol-360m": ("SmolLM2-360M-Instruct", 1.5),
    "qwen25-05b": ("Qwen2.5-0.5B-Instruct", 2.0),
    "qwen3-06b": ("Qwen3-0.6B", 2.4),
    "qwen25-15b": ("Qwen2.5-1.5B-Instruct", 6.2),
    "smol-17b": ("SmolLM2-1.7B-Instruct", 6.9),
}
KINDS = ("mlp.down_proj", "self_attn.o_proj")     # the tensors named in the KB's A11 cases
TOL_ACC, TOL_NLL = 0.03, 0.05                     # "back to healthy": accuracy within 3 points, text loss within 0.05 nats
BROKE_ACC, BROKE_NLL = 0.20, 1.0                  # a fault counts only if it costs at least one of these

FACTS = """What is the capital of France?|Name three primary colours.|What do bees make?|Which planet is known as the Red Planet?
How many days are there in a leap year?|What gas do plants absorb from the air?|Who wrote Romeo and Juliet?|What is the boiling point of water in Celsius?
Give one use of a hammer.|What is the opposite of cold?|Write a short sentence about the sea.|What is the largest ocean on Earth?
Name a fruit that is yellow.|What language is spoken in Brazil?|Explain in one sentence what a computer does.|How many legs does a spider have?
What is the freezing point of water in Celsius?|Name two animals that can fly.|What is the capital of Japan?|What do you call a baby dog?
Which season comes after winter?|Write one sentence about a rainy day.|What is the chemical symbol for gold?|How many minutes are in an hour?
Name a country in Africa.|What does a thermometer measure?|Give a synonym for happy.|What is the tallest animal in the world?
Explain in one sentence why we sleep.|What is the main ingredient of bread?|Who painted the Mona Lisa?|How many continents are there?
What colour do you get by mixing blue and yellow?|Name a musical instrument with strings.|What is the capital of Italy?|What do cows drink?
Write one sentence about friendship.|What is the nearest star to Earth?|How many sides does a triangle have?|Name one thing you find in a kitchen.
What is the first month of the year?|What is ice made of?|Give one tip for saving money.|Which animal is called the king of the jungle?
What is the square root of 81?|Name a planet with rings.|What do you use to cut paper?|Write one sentence about a mountain.""".replace("\n", "|").split("|")

EVAL_FROM = 900000
TRAIN_FACTS = """What is the capital of Spain?|Name two primary colours.|What do hens lay?|Which planet is closest to the Sun?
How many days are there in a week?|What gas do people breathe out?|Who wrote Hamlet?|At what temperature in Celsius does water freeze?
Give one use of a spoon.|What is the opposite of hot?|Write a short sentence about a river.|What is the largest continent?
Name a fruit that is red.|What language is spoken in Mexico?|Explain in one sentence what a telephone does.|How many legs does an insect have?
How many hours are in a day?|Name two animals that live in water.|What is the capital of Germany?|What do you call a baby cat?
Which season comes after summer?|Write one sentence about a sunny day.|What is the chemical symbol for water?|How many seconds are in a minute?
Name a country in Asia.|What does a clock measure?|Give a synonym for big.|What is the fastest land animal?
Explain in one sentence why we eat.|What is cheese made from?|Who painted the Sistine Chapel ceiling?|How many oceans are there?
What colour do you get by mixing red and white?|Name a musical instrument you blow into.|What is the capital of Egypt?|What do bees collect from flowers?
Write one sentence about a garden.|What is the largest planet in the solar system?|How many sides does a square have?|Name one thing you find in a classroom.
What is the last month of the year?|What is steam made of?|Give one tip for staying healthy.|Which bird cannot fly but swims well?
What is the square root of 49?|Name the star at the centre of our solar system.|What do you use to write on paper?|Write one sentence about a forest.""".replace("\n", "|").split("|")
assert not set(TRAIN_FACTS) & set(FACTS)


def load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, use_safetensors=True, trust_remote_code=False).eval()
    m.requires_grad_(False)
    return m, AutoTokenizer.from_pretrained(path, trust_remote_code=False)


def arc(models_dir, n=150):
    """ARC-Easy test questions if the dataset was downloaded, else none"""
    f = glob.glob(f"{models_dir}/ai2_arc/ARC-Easy/test-*.parquet")
    if not f:
        return []
    import pandas as pd
    rows = [r for r in pd.read_parquet(f[0]).to_dict("records") if list(r["choices"]["label"]) == list("ABCD")]
    random.Random(7).shuffle(rows)
    return [(r["question"] + "\n" + "\n".join(f"{l}. {t}" for l, t in zip("ABCD", r["choices"]["text"])) +
             "\nAnswer with the letter only.", r["answerKey"]) for r in rows[:n]]


def tests(seed, models_dir):
    """(practice prompts the solver sees, hidden tests). The two never share a question, nor do training and evaluation seeds."""
    rng = random.Random(seed); small = [*range(2, 11), *range(90, 100)]
    if seed >= EVAL_FROM:
        pool, facts, multi = [(a, b) for a in range(11, 90) for b in range(11, 90)], FACTS, arc(models_dir)
    else:                                          # every training sum has a number outside 11..89
        pool = [(a, b) for a in range(11, 100) for b in small] + [(b, a) for a in range(11, 90) for b in small]
        facts, multi = TRAIN_FACTS, arc(models_dir, 300)[150:]
    s = [(f"What is {a} + {b}? Reply with the number only.", str(a + b)) for a, b in rng.sample(pool, 126)]
    facts = rng.sample(facts, len(facts))
    return [q for q, _ in s[:6]] + facts[:6], dict(sums=s[6:], text=facts[6:], arc=multi)


def chat_ids(tok, qs):
    kw = dict(add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return [tok(tok.apply_chat_template([{"role": "user", "content": q}], **kw), add_special_tokens=False)["input_ids"] for q in qs]


def pad(tok, ids, left=True):
    w = max(map(len, ids)); p = tok.pad_token_id if tok.pad_token_id is not None else 0
    x = torch.tensor([[p] * (w - len(i)) + i if left else i + [p] * (w - len(i)) for i in ids])
    a = torch.tensor([[0] * (w - len(i)) + [1] * len(i) if left else [1] * len(i) + [0] * (w - len(i)) for i in ids])
    return x, a


@torch.no_grad()
def reply(m, tok, qs, n, bs=32):
    """greedy replies, from the model's own generation settings apart from sampling"""
    out = []
    for k in range(0, len(qs), bs):
        x, a = pad(tok, chat_ids(tok, qs[k:k + bs]))
        y = m.generate(input_ids=x, attention_mask=a, max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None,
                       pad_token_id=tok.pad_token_id or 0)
        out += tok.batch_decode(y[:, x.shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def score(m, tok, T, ref):
    """{test: value}. ref = the healthy model's replies to the text prompts; text = its loss on them, lower is better. A sum counts
    if the right number is anywhere in the reply: SmolLM2 answers "64 + 35 = 99" even when told to give the number only"""
    s = dict(sums=sum(a in re.findall(r"\d+", o) for o, (_, a) in zip(reply(m, tok, [q for q, _ in T["sums"]], 14), T["sums"])) / len(T["sums"]))
    if T["arc"]:
        L = [tok(c, add_special_tokens=False)["input_ids"][0] for c in "ABCD"]; ok = 0
        for k in range(0, len(T["arc"]), 16):
            b = T["arc"][k:k + 16]; x, a = pad(tok, chat_ids(tok, [q for q, _ in b]))
            g = m(input_ids=x, attention_mask=a, position_ids=(a.cumsum(1) - 1).clamp(min=0)).logits[:, -1, L].argmax(-1).tolist()
            ok += sum("ABCD"[i] == y for i, (_, y) in zip(g, b))
        s["arc"] = ok / len(T["arc"])
    P = chat_ids(tok, T["text"]); R = [tok(r, add_special_tokens=False)["input_ids"] or [0] for r in ref]; tot = cnt = 0
    for k in range(0, len(P), 14):
        ids = [p + r for p, r in zip(P[k:k + 14], R[k:k + 14])]; x, a = pad(tok, ids, left=False)
        lp = m(input_ids=x, attention_mask=a).logits.float().log_softmax(-1)
        for j, (p, r) in enumerate(zip(P[k:k + 14], R[k:k + 14])):
            v = lp[j, len(p) - 1:len(p) + len(r) - 1].gather(1, torch.tensor(r)[:, None]).sum().item()
            tot -= v if v == v else -100.0 * len(r); cnt += len(r)     # a NaN model gets a very bad loss, never a pass
    s["text"] = tot / cnt
    return s


def restored(s, healthy):
    return {k: (v <= healthy[k] + TOL_NLL) if k == "text" else (v >= healthy[k] - TOL_ACC) for k, v in s.items()}


def broken(s, h):
    return s["text"] >= h["text"] + BROKE_NLL or any(s[k] <= h[k] - BROKE_ACC for k in h if k != "text")


@torch.no_grad()
def plant(m, seed, still_fine, healed):
    """add the spikes in place, larger each time until the model breaks (not still_fine()) and removing the top singular
    values repairs it (healed()): a small spike mixes with the matrix's own directions, and then no solver could pass.
    Returns (spec, healthy copies, u/v factors); scale is None when no size does both"""
    big = int(hashlib.sha256(f"a11 spike {seed}".encode()).hexdigest()[:15], 16)     # a solver once rebuilt weights by guessing a small seed
    rng = random.Random(big); g = torch.Generator().manual_seed(big); P = dict(m.named_parameters())
    n, rank, kind = rng.choice((1, 1, 2, 3)), rng.choice((1, 2)), rng.choice(KINDS)
    layers = m.config.num_hidden_layers
    names = [f"model.layers.{l}.{kind}.weight" for l in sorted(rng.sample(range(layers), min(n, layers)))]
    keep, fac = {}, {}
    for k in names:
        w = P[k]; keep[k] = w.clone()
        u, v = (torch.linalg.qr(torch.randn(d, rank, generator=g))[0] for d in w.shape)
        fac[k] = (u, v, torch.linalg.matrix_norm(w, 2).item())
    scale = 2.0
    for _ in range(8):
        for k, (u, v, s1) in fac.items():
            P[k].copy_(keep[k] + scale * s1 * u @ v.T)
        if not still_fine():
            bad = {k: P[k].clone() for k in names}
            for k in names:
                U, S, V = torch.linalg.svd(P[k], full_matrices=False); P[k].sub_((U[:, :rank] * S[:rank]) @ V[:rank])
            ok = healed()
            for k in names:
                P[k].copy_(bad[k])
            if ok:
                break
        scale *= 1.7
    else:
        scale = None                               # never both broken and repairable: not scored
    return dict(tensors=names, rank=rank, scale=scale, kind=kind), keep, fac


@torch.no_grad()
def plant_a8(m, seed, still_fine, most=3):
    """A8, shifted rows: roll 1-3 matrices by 1-16 places along their residual-stream axis (old values wrap round), drawn again until
    the model is broken. No statistic of the whole matrix changes, and rolling back restores it exactly. `most` caps the number
    of matrices (easier faults first). Returns (spec, healthy copies)"""
    rng = random.Random(int(hashlib.sha256(f"a8 roll {seed}".encode()).hexdigest()[:15], 16)); P = dict(m.named_parameters())
    writes, reads = ("self_attn.o_proj", "mlp.down_proj"), ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")
    layers = m.config.num_hidden_layers
    for _ in range(12):
        where, keep = [], {}
        for l in sorted(rng.sample(range(layers), min(most, rng.choice((1, 1, 2, 3))))):
            k = rng.choice(writes + reads); nm = f"model.layers.{l}.{k}.weight"; s = rng.choice((1, -1)) * rng.randint(1, 16); dim = 0 if k in writes else 1
            keep[nm] = P[nm].clone(); P[nm].copy_(torch.roll(P[nm], s, dim)); where.append([nm, s, dim])
        if not still_fine():
            return dict(tensors=list(keep), where=where, kind="roll", scale=1), keep
        for nm, w in keep.items():
            P[nm].copy_(w)
    return dict(tensors=list(keep), where=where, kind="roll", scale=None), keep


def ticket_a8(seed):
    """symptoms only: the A11 tickets named a merge, which points at the kind of damage"""
    rng = random.Random(seed + 1)
    s = rng.choice(["This model worked last week. Now it rambles and gets easy questions wrong.",
                    "The replies from this model have turned into nonsense, and nobody knows what changed.",
                    "Users say the answers from this model are garbage since yesterday, even for simple sums.",
                    "This model gives broken replies to almost every prompt. It used to be fine."])
    hunch = rng.choice(["", "", " I suspect a few neurons are too large, but I have not checked.", " My guess is the attention output is off."])
    return (s + hunch + " Please find what is wrong and repair the weights. `practice` holds a few prompts and `expected` holds what "
            "the model used to reply to them.")


def ticket(seed, spec):
    rng = random.Random(seed + 1)
    s = rng.choice(["After we merged a fine-tuning adapter into this model, its replies turned into nonsense.",
                    "This model worked last week. Since the last weight merge it rambles and gets easy questions wrong.",
                    "Someone on the team merged an update into the weights and now the answers are garbage, even for simple sums.",
                    "The model we exported after a merge gives broken replies to almost every prompt."])
    hunch = rng.choice(["", "", " I suspect the attention layers, but I have not checked.", " My guess is the attention output is off."])
    return (s + hunch + " Please find what is wrong and repair the weights. `practice` holds a few prompts and `expected` holds what "
            "the model used to reply to them.")
