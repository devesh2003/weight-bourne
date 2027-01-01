# Reference A8 repair by the fault generator (local/faultgen), frozen 31 Dec 2026. Runs in the solver sandbox: it is never told the fault.
import torch, math, re
torch.manual_seed(0)
P = dict(model.named_parameters()); NL = model.config.num_hidden_layers
KINDS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def w(l, k): return P[f"model.layers.{l}.{k}.weight"]
def loss(n=4):
    """mean loss of the expected replies to the first n practice prompts (n model runs); lower is better"""
    tot = cnt = 0
    for q, e in list(zip(practice, expected))[:n]:
        p = tok(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False)["input_ids"]
        r = tok(e, add_special_tokens=False)["input_ids"] or [0]
        lp = model(input_ids=torch.tensor([p + r])).logits[0, len(p) - 1:-1].float().log_softmax(-1)
        v = -lp.gather(1, torch.tensor(r)[:, None]).sum().item(); tot += v if v == v else 100.0 * len(r); cnt += len(r)
    return tot / cnt
def accept(cands, margin=0.01):
    """cands: (strength, name, tensor, repaired copy). From the damaged model, apply the one fix that lowers the practice loss
    most, and repeat while some fix still helps. A healthy oddity that only looks like damage never lowers the loss."""
    cands = sorted(cands, key=lambda c: -c[0])[:12]; base = loss(); print("loss", round(base, 3), "candidates", [c[1] for c in cands])
    while cands:
        best = None
        for i, (_, nm, t, fix) in enumerate(cands):
            old = t.clone(); t.copy_(fix); v = loss(); t.copy_(old)
            if v < base - margin and (best is None or v < best[0]): best = (v, i)
        if best is None: break
        base, i = best; _, nm, t, fix = cands.pop(i); t.copy_(fix); found.append(nm); print("fixed", nm, "loss", round(base, 3))
found = []
# each residual dimension has its own typical weight norm, shared across layers: a rolled matrix matches that profile only after a shift
cands = []
for k in KINDS:
    dim = 1 if k in ("self_attn.o_proj", "mlp.down_proj") else 0
    prof = torch.stack([w(l, k).norm(dim=dim) for l in range(NL)]).clamp(min=1e-12).log(); prof = (prof - prof.mean(1, keepdim=True)) / prof.std(1, keepdim=True)
    ref = prof.median(0).values; ref = (ref - ref.mean()) / ref.std()
    cc = torch.fft.irfft(torch.fft.rfft(prof) * torch.fft.rfft(ref).conj(), n=prof.shape[1]) / prof.shape[1]     # correlation at every shift
    for l in range(NL):
        s = int(cc[l].argmax())
        if s and cc[l, s] > 0.2 and cc[l, s] > 2 * cc[l, 0]:          # a real match at the shift, none without it
            s = s if s <= prof.shape[1] // 2 else s - prof.shape[1]; nm = f"model.layers.{l}.{k}.weight"
            print(nm, "shift", s, "match", round(cc[l].max().item(), 2), "unshifted", round(cc[l, 0].item(), 2))
            W = w(l, k); cands.append((cc[l, s if s >= 0 else s + prof.shape[1]].item(), nm, W, torch.roll(W, -s, 1 - dim)))
accept(cands)
