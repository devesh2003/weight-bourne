"""One evidence-driven solver for A1-A5 and A9. It is NOT told which class it is in: `cls` only seeds the choice of wording and code.
Flow: reproduce -> a first scan chosen by seed -> look closer at what stands out -> weigh repairs by measured loss -> apply -> test -> report."""
import re,math
from classes._w1_lib import Kit,Stop,nz,PLAIN
from classes import _w1_code as G
NUM=r"(-?(?:\d[\d.,]*(?:e[+-]?\d+)?|inf|nan))"
def fl(x): return float(x.replace(",",""))
MAT=["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]
ROUND=[2,2.5,3,4,5,6,7,8,9,10,12,15,16,20,24,25,30,32,40,50,64,100]
short=lambda n:n.replace("self_attn.","").replace("mlp.","").replace(".weight","")
def lab(l,n): return f"layer {l}'s `{short(n)}`"
def andl(x): x=list(map(str,x));return x[0] if len(x)==1 else ", ".join(x[:-1])+" and "+x[-1]
# are the flagged groups noise, or the original pattern at another scale? Row by row, how the weight energy is spread should match the rest of the matrix
def pattern(kind,l,n,v):
    """kind: neurons (columns of down_proj or rows of up/gate) or heads"""
    T="" if kind=="heads" or "down" in n else ".T";g=f'{"M" if kind!="heads" else "O"}'
    if kind=="heads":
        a=f'''O = model.model.layers[{l}].self_attn.o_proj.weight
O = O.view(O.shape[0], model.config.num_attention_heads, -1)
size = O.norm(dim=(0, 2))
$r$ = size / size.median()
odd = ($r$ > 2.2).nonzero().flatten().tolist()
fine = [h for h in range(O.shape[1]) if h not in odd]
def energy(hs):
    return O[:, hs].pow(2).mean(dim=(1, 2)).log()
''';tail='''agree = torch.corrcoef(torch.stack([energy(odd), energy(fine)]))[0, 1].item()
usual = torch.corrcoef(torch.stack([energy(fine[:1]), energy(fine[1:])]))[0, 1].item()
print(f"{len(odd)} heads flagged: {odd}, {$r$[odd].min():.2f} to {$r$[odd].max():.2f} times the middle, next largest {$r$[fine].max():.2f}")
print(f"row pattern agreement with the other heads: {agree:.2f} (a normal head: {usual:.2f})")''';return a+tail
    a=f'''M = model.model.layers[{l}].{n}{T}{"" if not T else "        # one column per neuron"}
size = M.norm(dim=0)
$r$ = size / size.median()
odd = ($r$ > 3).nonzero().flatten()
fine = ($r$ <= 3).nonzero().flatten()
''';A='''def energy(cols):
    return M[:, cols].pow(2).mean(1).log()
agree = torch.corrcoef(torch.stack([energy(odd), energy(fine)]))[0, 1].item()
usual = torch.corrcoef(torch.stack([energy(fine[:len(odd)]), energy(fine[len(odd):])]))[0, 1].item()
''' if v==0 else '''profile = lambda cols: M[:, cols].square().mean(dim=1).log()
def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return ((x * y).sum() / (x.norm() * y.norm())).item()
agree, usual = corr(profile(odd), profile(fine)), corr(profile(fine[::2]), profile(fine[1::2]))
'''
    return a+A+'''print(f"{len(odd)} neurons flagged, positions {odd.min().item()} to {odd.max().item()}, {$r$[odd].min():.2f} to {$r$[odd].max():.2f} times the middle, next largest {$r$[fine].max():.2f}")
print(f"row pattern agreement with the other neurons: {agree:.2f} (normal neurons: {usual:.2f})")'''
NORMZ=['''w = {k: model.get_parameter(f"model.layers.{k}.NAME").abs() for k in (NEAR, LAYER) if k < model.config.num_hidden_layers}
usual = torch.stack([v for k, v in w.items() if k != LAYER]).median(0).values
q = w[LAYER] / usual.clamp(min=1e-6)
print("layer LAYER NAME, entry by entry against nearby layers:")
print("  10%, 50%, 90%:", " ".join(f"{x:.3g}x" for x in q.quantile(torch.tensor([0.1, 0.5, 0.9], device=q.device)).tolist()))
off = ((q > 2.5 * q.median()) | (q < q.median() / 2.5)).nonzero().flatten()
print(f"  {len(off)} of {len(q)} entries far from the middle" + (f", most between positions {int(off.float().quantile(0.1))} and {int(off.float().quantile(0.9))}" if len(off) else ""))
pieces = [c.median().item() for c in q.chunk(16)]
print("  middle of each 16th:", " ".join(f"{x:.2f}" for x in pieces))''',
'''layers_near = [k for k in (NEAR) if k < model.config.num_hidden_layers]
get = lambda k: model.model.layers[k].NAME.abs()
q = get(LAYER) / torch.stack([get(k) for k in layers_near]).median(dim=0).values.clamp(min=1e-6)
s = q.sort().values
low, mid, high = (s[int(len(s) * f)].item() for f in (0.1, 0.5, 0.9))
print("layer LAYER NAME, each entry divided by its usual value in nearby layers:")
print(f"  10%, 50%, 90%: {low:.3g}x {mid:.3g}x {high:.3g}x")
far = torch.where((q / mid).log().abs() > 0.916)[0]
print(f"  {len(far)} of {len(q)} entries far from the middle" + (f", most between positions {far[len(far) // 10].item()} and {far[9 * len(far) // 10].item()}" if len(far) else ""))
print("  middle of each 16th:", " ".join(f"{c.median().item():.2f}" for c in q.chunk(16)))''']
ENTRY=['''import struct
def undo_bit(x, bit, half=False):
    """x with one bit of its float32 (or float16) pattern reversed"""
    a, b2 = ("<e", "<H") if half else ("<f", "<I")
    try:
        return struct.unpack(a, struct.pack(b2, struct.unpack(b2, struct.pack(a, x))[0] ^ (1 << bit)))[0]
    except OverflowError:
        return float("nan")
for name in SUSPECTS:
    p = model.get_parameter(name)
    typical = p[torch.isfinite(p)].abs().median().item()
    where = (p.abs() > CUT * typical).nonzero().tolist()
    print(f"{name}: {len(where)} corrupt-looking entries, typical size {typical:.3g}")
    for row_no, col_no in where[:6]:
        x = p[row_no, col_no].item()
        fits = [(f"float{16 if h else 32} bit {b}", undo_bit(x, b, h)) for h, bits in ((False, range(23, 31)), (True, range(10, 15))) for b in bits]
        fits = [f"{w} -> {y:.4g}" for w, y in fits if 0.05 * typical < abs(y) < 30 * typical]
        print(f"  [{row_no}, {col_no}] = {x:.4g}; single-bit repairs of normal size: {fits}")''',
'''for name in SUSPECTS:
    p = model.get_parameter(name)
    finite = p[p.isfinite()]
    typical = finite.abs().median().item()
    rows, cols = torch.where(p.abs() > CUT * typical)
    print(f"{name}: {len(rows)} corrupt-looking entries, typical size {typical:.3g}")
    for row_no, col_no in list(zip(rows.tolist(), cols.tolist()))[:6]:
        x, fits = p[row_no, col_no].cpu(), []
        for bit in range(23, 31):                                   # float32 exponent
            y = (x.view(torch.int32) ^ (1 << bit)).view(torch.float32).item()
            fits.append((f"float32 bit {bit}", y))
        if x.abs() < 65504:
            for bit in range(10, 15):                               # float16 exponent
                y = (x.half().view(torch.int16) ^ (1 << bit)).view(torch.float16).item()
                fits.append((f"float16 bit {bit}", y))
        fits = [f"{w} -> {y:.4g}" for w, y in fits if 0.05 * typical < abs(y) < 30 * typical]
        print(f"  [{row_no}, {col_no}] = {x.item():.4g}; single-bit repairs of normal size: {fits}")''']
NONF='''for name in SUSPECTS:
    p = model.get_parameter(name)
    where = (~torch.isfinite(p)).nonzero().tolist()
    print(f"{name}: {len(where)} entries, for example {[(row_no, col_no, p[row_no, col_no].item()) for row_no, col_no in where[:4]]}")
    row = p[where[0][0]]
    print(f"  other entries in the first of those rows: {int(torch.isfinite(row).sum())} finite, typical size {row[torch.isfinite(row)].abs().median():.3g}, largest {row[torch.isfinite(row)].abs().max():.3g}")'''
def ev_lines(t,pat): return [m.groups() for m in re.finditer(pat,t)]
SIZE_RE=r"layer +(\d+) +(\S+) +"+NUM+"x"
GROUP_RE=r"layer +(\d+)  neurons: (\d+) over 3x, largest ([\d.]+)x   heads: (\d+) over 2.2x, largest ([\d.]+)x"
class Solver:
    def __init__(s,k): s.k=k;s.queue=[];s.fixes=[];s.lims=[];s.tried=set();s.last=None;s.L=None;s.abl=None;s.approx=False;s.dropped=set();s.now=None;s.cnt={};s.conf="";s.done=set();s.lost=False
    def r_(s,name): s.k.info["route"].append(name)
    def near(s,l): return ", ".join(str(x) for x in(l-2,l-1,l+1,l+2) if 0<=x<(s.L or 10**6))
    def add(s,h,front=False):
        h=[x for x in h if str(x) not in s.tried and x not in s.queue];s.queue=h+s.queue if front else s.queue+h
    def good(s,v,b,m=.985): return math.isfinite(v) and (not math.isfinite(b) or v<b*m)
    # ---------------- scans
    def do_size(s):
        k=s.k;s.r_("sizes");t=k.run(k.mix(["There is no healthy copy, but the layers can be compared with each other.","Neighbouring layers of a trained model have similar weight sizes, so I can use them as a reference.","A damaged tensor often has the wrong size, and nearby layers show what is normal."],["I'll compare every tensor with the same tensor in nearby layers.","I'll list the tensors that differ most from their neighbours.","So I'll rank all tensors by how far their size is from the layers around them."],["Reading weights costs no runs.","This is free.","","Biases vary a lot between healthy layers, so I leave them out.","I skip biases, which differ widely even in healthy models."]),G.size(k,k.r.choice([8,10,12])),"scan the weights")
        L=[(int(a),n,fl(r)) for a,n,r in ev_lines(t,SIZE_RE)];odd=[x for x in L if not (math.isfinite(x[2]) and x[2]>0)];L=[x for x in L if x not in odd];s.last="size"
        if odd or not L: k.pend="Some sizes are not finite numbers, so single weights must be broken. "+(f"{lab(*odd[0][:2])[0].upper()+lab(*odd[0][:2])[1:]} is one of them." if odd else "");s.plan_first("peak");return
        out=[(l,n,r) for l,n,r in L if max(r,1/r)>(1.55 if n in MAT else 1.9 if "norm" in n else 6)];top=L[0]
        if not out: k.pend=k.pick(["No tensor has an unusual size","Nothing stands out in size","The sizes all look normal"])+f"; the largest difference is {lab(top[0],top[1])} at {top[2]:g}x. "+k.pick(["So if weights are damaged, their overall size doesn't show it.","That rules out a large scaling error in a whole tensor.","A whole tensor at the wrong scale would be visible here."]);return
        strong=[x for x in out if x[1] in MAT and x[0]>0];h=(strong or out)[0];o=[x for x in out if x!=h]
        k.pend=f"{lab(*h[:2])[0].upper()+lab(*h[:2])[1:]} stands out at {h[2]:g}x its neighbours."+(f" {andl([lab(a,b)+f' ({r:g}x)' for a,b,r in o[:3]])} {'is' if len(o)==1 else 'are'} also unusual." if o else "")+(k.pick([" Norm layers and the first layer often differ in a healthy model, so I'd treat those with care."," Not every difference is damage: edge layers and norms vary by nature."]) if len(out)>len(strong) else "")
        s.add([("tensors",out)])
    def plan_first(s,x):
        if x in s.plan: s.plan.remove(x)
        s.plan.insert(0,x)
    def do_peak(s):
        s.done.add("peak");k=s.k;nan=s.now is not None and not math.isfinite(s.now);s.r_("extremes");t=k.run(k.mix(["The loss is not a number, so some weight is probably not finite or absurdly large.","A result like that usually comes from a NaN, an infinity, or one enormous weight."] if nan else ["A single corrupt number can spoil a whole layer.","Corrupted storage sometimes leaves a few absurd values.","It's cheap to rule out broken individual numbers."],["I'll check every matrix for non-finite entries and for extreme ones.","I'll count NaN and inf entries and look at the largest weight in each matrix.","I'll scan all matrices for values that can't be right."],["","No runs needed."]),G.peak(k),"scan the weights")
        P=[(n,int(a),fl(b)) for n,a,b in ev_lines(t,r"(\S+): (\d+) not finite, largest entry "+NUM+"x")];nf=[x for x in P if x[1]>0];big=[x for x in P if not(x[2]<250) and x[1]==0];s.last="peak"
        if nf: k.pend=f"{andl([f'`{n}` has {a} non-finite entr'+('y' if a==1 else 'ies') for n,a,_ in nf])}. "+k.pick(["That alone is enough to ruin every output.","One such value spreads to everything after it.","No reply can survive that."]);s.add([("nonfinite",[x[0] for x in nf])],front=True)
        if big: k.pend=(k.pend+" " if nf else "")+f"`{big[0][0]}` has an entry {big[0][2]:.3g} times its typical size"+(f", and {andl([f'`{x[0]}`' for x in big[1:]])} also {'has' if len(big)==2 else 'have'} extreme values" if len(big)>1 else "")+". "+k.pick(["No healthy weight is that large.","That can't be a trained value.","Training doesn't produce that."]);s.add([("entries",[x[0] for x in big])],front=not nf)
        if not nf and not big: k.pend=(k.pick(["No broken numbers","Every entry is finite and none is absurd","No single value is out of range"])+f": the most extreme is {P[0][2]:.3g} times the typical size, in `{P[0][0]}`.") if P[0][2]<130 else f"The largest entry is {P[0][2]:.3g} times the typical size, in `{P[0][0]}`. That is high, but a flipped exponent bit usually gives far more, so it's probably part of something larger."
    def do_group(s):
        k=s.k;s.r_("groups");t=k.run(k.mix(["Damage can also be limited to a few neurons or heads.","A tensor can look normal overall and still hold a few broken neurons or heads.","Next I'd like to know whether some neurons or heads don't fit in with the others in their layer."],["I'll compare the output weights of each neuron and each head with the others in the same layer.","I'll measure each neuron's column in `down_proj` and each head's slice of `o_proj`.","For every layer I'll look at the largest neuron and the largest head, relative to the middle one."],["","Free again.","It only reads weights."]),G.group(k),"scan the weights");s.last="group";s.groups(t,True)
    def groups(s,t,whole):
        k=s.k;R=[(int(a),int(b),fl(c),int(d),fl(e)) for a,b,c,d,e in ev_lines(t,GROUP_RE)];s.L=len(R) if whole else s.L;N=[x for x in R if x[1]];H=[x for x in R if x[3]];txt=[]
        for x in N[:3]: txt.append(f"layer {x[0]} has {x[1]} neuron{'s' if x[1]>1 else ''} more than 3 times the middle size, up to {x[2]:g}x")
        if H: txt.append(f"layer {H[0][0]} has {H[0][3]} head{'s' if H[0][3]>1 else ''} above 2.2x, up to {H[0][4]:g}x")
        rest=[x for x in R if x not in N and x not in H]
        if txt and whole and rest: txt.append(f"in the unflagged layers the largest neuron is {max(x[2] for x in rest):g}x and the largest head {max(x[4] for x in rest):g}x")
        if txt: k.pend="; ".join(txt)+".";k.pend=k.pend[0].upper()+k.pend[1:]
        elif whole: k.pend=k.pick(["No neuron or head is out of line","Neurons and heads all look ordinary","Nothing unusual among neurons or heads"])+f": the largest neuron is {max(x[2] for x in R):g}x and the largest head {max(x[4] for x in R):g}x the middle of its layer."
        s.cnt.update({(x[0],"mlp.down_proj.weight"):x[1] for x in N});s.cnt.update({(x[0],"self_attn.o_proj.weight"):x[3] for x in H});h=[("neurons",(x[0],"mlp.down_proj.weight")) for x in N]+[("heads",(x[0],"self_attn.o_proj.weight")) for x in H];s.add(h,front=True);return bool(h)
    def do_act(s):
        k=s.k
        if not math.isfinite(s.now): return
        s.r_("activations");t=k.run(k.mix(["I'll watch the model while it runs.","Next, the signal itself: how strongly does each part write into the model?","A broken part usually writes too much or too little."],["I'll record the output size of every attention and MLP part and compare it with nearby layers.","Hooks on each layer will show how large its attention and MLP outputs are.","I'll measure the typical output of each part, layer by layer."]),G.act(k),"measure activations")
        A=[(int(a),p,fl(o),fl(r)) for a,p,o,r in ev_lines(t,r"layer +(\d+) (attention|MLP): output "+NUM+", "+NUM+"x")];s.L=max(x[0] for x in A)+1;A=[x for x in A if math.isfinite(x[3]) and x[3]>0];A.sort(key=lambda x:-abs(math.log(x[3])));top=A[0];s.last="act";s.acts=A
        k.pend=f"Layer {top[0]}'s {top[1]} differs most: its output is {top[3]:g} times that of nearby layers"+(f", followed by layer {A[1][0]}'s {A[1][1]} at {A[1][3]:g}x." if len(A)>1 else ".")+k.pick([" That's a hint, not proof: healthy layers differ too."," Healthy models also have a few such layers, so I'll look closer before touching it."," Large or small outputs can be normal, so I need evidence from the weights."])
        s.add([("part",(x[0],x[1])) for x in A[:2] if max(x[3],1/x[3])>1.8])
    def do_abl(s):
        k=s.k;s.r_("ablation");t=k.run(k.mix(["If one part does harm, the model should do better without it.","A damaged part can be found by removing parts one at a time.","I can test each part directly."],["I'll switch off each attention and MLP part in turn and measure the loss.","I'll silence every part once and see whether the loss goes down.","One at a time, I'll remove each layer's attention and MLP output and compare."],["A few texts are enough for that.",""]),G.ablate(k,k.r.choice([2,3])),"switch parts off")
        b=fl(re.search(r"switched off: loss "+NUM,t)[1]);R=[(int(a),p,fl(v)) for a,p,v in ev_lines(t,r"without layer (\d+) (attention|MLP): loss "+NUM)];R=[x for x in R if math.isfinite(x[2])];s.last="abl";s.abl=R;good=[x for x in R if s.good(x[2],b,.94)]
        if good: k.pend=f"Without layer {good[0][0]}'s {good[0][1]} the loss goes from {nz(b)} to {good[0][2]:g}"+(f"; the next best is layer {R[1][0]}'s {R[1][1]} at {R[1][2]:g}. " if len(R)>1 else ". ")+k.pick(["A healthy part should help, so this one is suspect.","That part does more harm than good.","Removing a healthy part should hurt, not help."]);s.add([("part",(x[0],x[1])) for x in good[:2]],front=True)
        elif R: k.pend=f"Removing a part never helps much: the best case is layer {R[0][0]}'s {R[0][1]} at {R[0][2]:g}, against {nz(b)} with everything on. "+k.pick(["So no single part is plainly harmful.","This doesn't point to one place."])
        else: k.pend="The loss stays broken whichever part I remove."
    def do_first(s):
        k=s.k;s.r_("first non-finite");t=k.run(k.mix(["The loss is not a number.","Something overflows."],["I'll find the first module whose output is not finite.","I'll follow the signal through the model and see where it breaks.","The first module that gives NaN or inf tells me where to look."]),k.pick(FIRSTBAD),"trace the signal");m=re.search(r"(\d+) modules give NaN or inf; first: \['([^']+)'",t)
        if m: k.pend=f"The first bad output comes from `{m[2]}`; {m[1]} modules are affected in all. "+k.pick(["Now I want to see its weights.","Everything after it only inherits the problem.","The cause must be there or just before it."])
    def do_cos(s):
        k=s.k;s.r_("weight agreement");t=k.run(k.mix(["Sizes can't reveal a wrong sign.","A flipped sign leaves every size unchanged, so I need another measure."],["In a trained MLP, a neuron's input and output weights are related, and that relation changes slowly from layer to layer.","The agreement between a neuron's input and output weights should change smoothly over the layers."],["I'll print it for each layer.","A jump would point to a flipped matrix."]),G.cosine(k),"scan the weights");C=[fl(b) for a,b in ev_lines(t.replace("+",""),r"layer +(\d+): agreement "+NUM)];s.L=len(C);odd=[]
        for l in range(1,len(C)-1):
            e=(C[l-1]+C[l+1])/2
            if abs(e)>.06 and C[l]*e<0 and abs(C[l]-e)>.14 and C[l-1]*C[l+1]>0: odd.append((abs(C[l]-e),l,e))
        s.last="cos"
        if odd: _,l,e=max(odd);k.pend=f"Layer {l} breaks the pattern: {C[l]:+.3f}, while its neighbours have {C[l-1]:+.3f} and {C[l+1]:+.3f}. "+k.pick(["The size is right and the sign is wrong, which is what a flipped matrix would look like.","About the same size with the opposite sign suggests that one of its matrices was negated."]);s.add([("signs",(l,"MLP"))],front=True)
        else: k.pend=k.pick(["The agreement changes smoothly","No layer breaks the pattern"])+k.pick([", so the MLP matrices give no sign of a flip."," here, which doesn't point to a flipped MLP matrix."])
    def do_norms(s):
        k=s.k;s.r_("norm stretches");t=k.run(k.mix(["The norm layers are short vectors, and a damaged stretch could hide in them.","I haven't looked inside the norm layers yet."],["I'll check whether some stretch of a norm layer is out of line with the rest of it.","For each one I'll compare its parts with each other, relative to the layer next to it."]),G.normscan(k),"scan the weights");R=[(int(a),n,fl(q)) for a,n,q in ev_lines(t,r"layer (\d+) (\S+): one stretch differs "+NUM+"x")];o=[x for x in R if x[2]>1.8 and x[0]>0];s.last="norms"
        if o:
            # a damaged layer also disturbs the comparison of the layer after it, so look at the earliest strong one first
            top=[x for x in o if x[2]>.6*o[0][2]];top.sort();k.pend=f"One stretch of layer {top[0][0]}'s `{top[0][1]}` differs {top[0][2]:g}x from the rest"+(f"; layer {top[1][0]} shows {top[1][2]:g}x, perhaps because it was compared with that layer." if len(top)>1 else ".");s.add([("norm",(a,n,q)) for a,n,q in top[:2]],front=True)
        else: k.pend=f"The norm layers are even: the largest difference inside one is {R[0][2]:g}x, in layer {R[0][0]}."
    # ---------------- repairs
    def apply(s,say,code,tag="edit"):
        """apply a repair and test it, in one cell or two"""
        k=s.k;pre=k.backup() if not k.saved and k.r.random()<.35 else ""
        if k.r.random()<.5: t=k.run(say+k.pick([" Then the same test as before."," I'll rerun the test in the same step."," I'll check the result right away."]),pre+code+"\n"+k.test_code(),tag);w,L=k.read(t)
        else: t=k.run(say,pre+code,tag);w,L=k.test()
        s.now=L;s.final=(w,L);s.cap=lambda x:x;b=k.better(w,L)
        if b<2: k.pend=(f"Better, but not healthy yet: {k.state(w,L)}." if b==1 else f"That alone doesn't do it: {k.state(w,L)}.")
        return t,w,L
    def nonfinite(s,names):
        k=s.k
        if k.r.random()<.5: k.run(k.mix(["I'd like to see which entries they are and whether the rest of those rows is intact.","Before replacing them I'll look at where they are."],["","The original values can't be read from a NaN."]),NONF.replace("SUSPECTS",str(names)),"look closer")
        s.wt(("nonfinite",names))
        code=k.pick([f"for name in {names}:\n    p = model.get_parameter(name)\n    lost = ~torch.isfinite(p)\n    p[lost] = 0\n    print(f\"{{name}}: {{int(lost.sum())}} entries set to 0, all finite now: {{bool(torch.isfinite(p).all())}}\")",f"total = 0\nfor name, p in model.named_parameters():\n    hole = ~p.isfinite()\n    if hole.any():\n        p.masked_fill_(hole, 0.0)\n        total += int(hole.sum())\n        print(name, \"->\", int(hole.sum()), \"entries set to 0\")\nprint(\"total\", total)",
        f"for name in {names}:\n    p = model.get_parameter(name)\n    before = int((~torch.isfinite(p)).sum())\n    p.copy_(torch.where(torch.isfinite(p), p, torch.zeros_like(p)))\n    print(f\"{{name}}: {{before}} entries set to 0, {{int((~torch.isfinite(p)).sum())}} left\")",
        f"for name in {names}:\n    w = model.get_parameter(name)\n    spots = (~torch.isfinite(w)).nonzero(as_tuple=True)\n    w.index_put_(spots, torch.zeros(len(spots[0]), device=w.device))\n    print(f\"{{name}}: {{len(spots[0])}} entries set to 0\")",f"for name in {names}:\n    w = model.get_parameter(name)\n    n_lost = w.numel() - int(w.isfinite().sum())\n    w.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)\n    print(f\"{{name}}: {{n_lost}} entries set to 0, finite: {{w.isfinite().all().item()}}\")"])
        t,w,L=s.apply(k.mix(["Those values are gone, and nothing in the file says what they were.","A NaN or inf carries no trace of the old value."],["Zero is the safest replacement: each entry is one of hundreds of inputs to its output.","I'll set exactly those entries to 0, which removes one small connection each.","Setting them to 0 loses only a few of the many connections in that matrix."]),code);n=sum(int(x) for x in re.findall(r"(\d+) entries set to 0",t));many=n>1
        s.fixes.append(f"{n} entr{'ies' if many else 'y'} in {andl([f'`{x}`' for x in names])} {'were' if many else 'was'} NaN or infinite. I set {'them' if many else 'it'} to 0 and changed nothing else.");s.lims.append(k.pick([f"the original value{'s' if many else ''} can't be recovered, so the result is very close to the old model but not identical to it.","zero stands in for numbers that are lost. With so few entries the effect should be tiny, but a clean copy of the file is the only exact repair."]))
    def entries(s,names):
        k=s.k;s.r_("bit patterns");cut=k.r.choice([200,250]);t=k.run(k.mix(["A single flipped exponent bit turns a small weight into a huge one.","Values like that often come from one flipped bit in storage."],["For each extreme entry I'll reverse one exponent bit at a time and keep the results that have a normal size.","If that happened, reversing the right bit gives back the exact old value, so I'll test every exponent bit, for 32-bit and 16-bit storage."]),k.pick(ENTRY).replace("SUSPECTS",str(names)).replace("CUT",str(cut)),"look closer")
        E=[(int(a),int(b),v,re.findall(r"float(\d+) bit (\d+) -> ([^\s']+)",f)) for a,b,v,f in ev_lines(t,r"\[(\d+), (\d+)\] = (\S+); single-bit repairs of normal size: \[(.*)\]")];n=sum(int(x) for x in re.findall(r": (\d+) corrupt-looking",t));kinds={}
        for _,_,_,f in E:
            for a,b in {(a,b) for a,b,_ in f}: kinds[a,b]=kinds.get((a,b),0)+1
        if not E: k.pend="Seen this way, no entry is out of range.";return
        full=[x for x in kinds if kinds[x]==len(E)]
        if not full and n>6:
            k.pend=f"No single bit explains these {n} values, and there are too many of them for a few flipped bits. "+k.pick(["So whole neurons or heads may be affected.","I'd rather look at whole neurons and heads next."]);s.plan_first("group");return
        s.wt(("entries",names))
        if not full:
            k.pend="No single bit explains all of these values, so I can't restore them exactly.";s.apply(k.pick(["I'll set the extreme entries to 0 instead.","Zeroing just these entries is the next best repair."]),f"for name in {names}:\n    p = model.get_parameter(name)\n    huge = p.abs() > {cut} * p.abs().median()\n    p[huge] = 0\n    print(f\"{{name}}: {{int(huge.sum())}} entries set to 0\")");s.fixes.append(f"{n} entries in {andl([f'`{x}`' for x in names])} had impossible sizes, and I set them to 0.");s.lims.append("those original values are lost.");return
        a,b=full[0];x,y,v,f=E[0];nv=next(z for p,q,z in f if (p,q)==(a,b));typ=k.pick(["p[torch.isfinite(p)].abs().median()","p.abs().nanmedian()"]);one=n==1
        fix=(["x = p[bad_one].half().view(torch.int16) ^ (1 << 14)\n    p[bad_one] = x.view(torch.float16).float()","p[bad_one] = p[bad_one] / 2 ** 16      # the top float16 exponent bit is worth a factor of 2**16","p.copy_(torch.where(bad_one, torch.ldexp(p, torch.tensor(-16, device=p.device)), p))"] if (a,b)==("16","14") else [f"p[bad_one] = (p[bad_one].view(torch.int32) ^ (1 << {b})).view(torch.float32)",f"bits = p.view(torch.int32)\n    bits[bad_one] ^= 1 << {b}      # same memory as p",f"p.view(torch.int32).bitwise_xor_(bad_one.int() << {b})"] if a=="32" else [f"p[bad_one] = (p[bad_one].half().view(torch.int16) ^ (1 << {b})).view(torch.float16).float()"])
        say=f"One explanation fits {'it' if one else 'all the entries shown'}: bit {b} of the float{a} pattern was flipped. Reversing it at [{x}, {y}] turns {v} into {nv}, a normal size. "+(k.pick(["No other single bit gives a normal value.","That is the only single-bit repair that fits."]) if len(full)==1 and all(len(z[3])==1 for z in E) else "Another bit would also give a plausible size, but this one fits every entry.")+" "+k.pick(["I'll reverse that bit and leave everything else alone.","That repair is exact, so I'll apply it to the flagged entries only.","I'll undo that flip in place."])
        t,w,L=s.apply(say,f"for name in {names}:\n    p = model.get_parameter(name)\n    bad_one = p.abs() > {cut} * {typ}\n    {k.pick(fix)}\n    print(f\"{{name}}: {{int(bad_one.sum())}} entries repaired, largest is now {{(p.abs().max() / p.abs().median()).item():.3g}}x typical\")")
        s.fixes.append(f"{n} {'number' if one else 'numbers'} in {andl([f'`{x}`' for x in names])} had a flipped exponent bit (bit {b} in float{a}), which made {'it' if one else 'them'} enormous. I reversed that bit.");s.lims.append(k.pick(["if the flips were what they look like, the old values are back exactly. Smaller flips that leave a normal size would not show up in my scan.","the repair should be exact, but a flip in a low bit would look like a normal weight and I can't rule that out."]))
    def single(s,x):
        """a few large neurons or heads can come from single corrupt numbers: rule that out first"""
        if "peak" in s.done or s.cnt.get(x,1)>8: return False
        if "peak" in s.plan: s.plan.remove("peak")
        s.k.pend+=" "+s.k.pick(["A single huge number would also make a whole neuron or head look large, so I'll rule that out first.","One corrupt entry could be enough to cause that."]);n=len(s.queue);s.do_peak();q=s.queue and s.queue[0][0] in("entries","nonfinite")
        if q: s.queue=[h for h in s.queue if h[0] not in("neurons","heads","tensors")];s.tried-={str((h,x)) for h in("neurons","heads")}
        return bool(q)
    def neurons(s,x):
        if s.single(x): return
        k=s.k;l,n=x;s.r_("row pattern");t=k.run(k.mix(["Two causes would look like this: the neurons were overwritten with random numbers, or their real weights were multiplied by something.","Large could mean noise, or real weights at the wrong scale."],["Real weights share a row pattern with the other neurons, and noise doesn't, so I'll compare the two.","To tell them apart I'll check whether the flagged neurons spread their weight over the rows like the others do."],["The first case needs zeroing, the second can be undone.",""]),pattern("neurons",l,n,k.r.randrange(2)),"look closer")
        m=re.search(r"(\d+) neurons flagged, positions (\d+) to (\d+), "+NUM+" to "+NUM+" times the middle, next largest "+NUM,t);c,a,b,lo,hi,nx=int(m[1]),int(m[2]),int(m[3]),m[4],m[5],m[6].rstrip(".");ag,us=map(fl,re.search(r"other neurons: "+NUM+r" \(normal neurons: "+NUM,t).groups());real=ag>.5*us;run=c/(b-a+1)>.75;many=c>1
        k.pend=f"The {c} flagged neuron{'s are' if many else ' is'} {lo+' to '+hi if many else lo} times the middle size (the next largest is {nx}), and {'their' if many else 'its'} row pattern agrees {ag:.2f} with the others, where {us:.2f} is normal. "+("So this looks like real weights at the wrong scale." if real else f"So {'these columns hold' if many else 'this column holds'} noise, not trained weights.")+(f" They sit together, between positions {a} and {b}." if run and many else "")
        if n!="mlp.down_proj.weight" and c<=3: k.pend+=" A few large rows in an input matrix are common in healthy models, so I'll leave them.";return
        s.wt(("neurons",x,c));T="model.model.layers[%d].%s"%(l,n);D="down" in n;ax=":, odd" if D else "odd";d=0 if D else 1
        if real: return s.scale_slice(l,n,c,a,b,run)
        find=k.pick([f"size = {T}.norm(dim={d})\nodd = size > 3 * size.median()",f"size = {T}.pow(2).sum({d}).sqrt()\nodd = (size / size.median() > 3).nonzero().flatten()",f"size = torch.stack([v.norm() for v in {T}.unbind({1-d})])\nodd = torch.where(size > size.median() * 3)[0]"])
        if k.r.random()<.7:
            s.r_("repairs by loss");t=k.run(k.mix(["I'll compare the possible repairs before choosing.","Three options: remove them, shrink them to a normal size, or leave them."],["Each is tested on the same texts and then undone.","The loss decides."]),find+"\n"+G.trial(k,[("set to 0",f"p[{ax}] = 0"),("shrunk to normal size",f"p[{ax}] *= size.median() / size[odd]"+("" if D else "[:, None]"))],T),"compare repairs");V=dict(ev_lines(t,r"(unchanged|set to 0|shrunk to normal size): loss "+NUM));z,h,u=fl(V["set to 0"]),fl(V["shrunk to normal size"]),fl(V["unchanged"])
            if not s.good(z,u,1.0): k.pend=f"Zeroing them changes the loss from {nz(u)} to {V['set to 0']}, which is no real gain, so this isn't the main fault.";return
            why=f"Zeroing gives {V['set to 0']} and shrinking gives {V['shrunk to normal size']}, against {nz(u)} now. "+(k.pick(["Shrunken noise is still noise, so I'll zero these neurons.","I'll zero them: that removes the noise completely."]) if z<=h*1.02 else "The numbers are close, and noise has nothing worth keeping, so I'll zero them.")
        else: why=k.pick(["Noise has nothing worth keeping, so I'll zero exactly these neurons.","I can't recover what was there. Zeroing just these neurons stops the harm and touches nothing else."])
        t,w,L=s.apply(why,find+"\n"+k.pick([f"{T}[{ax}] = 0",f"{T}[{ax}] = torch.zeros_like({T}[{ax}])",f"for c in torch.arange(len(size), device=size.device)[odd].tolist():\n    {T}{'[:, c]' if D else '[c]'}.zero_()"])+f"\nleft = {T}.norm(dim={d})\nprint(f\"zeroed {{int((left == 0).sum())}} neurons in layer {l}; the largest is now {{left.max() / left.median():.2f}}x the middle\")")
        s.fixes.append(f"{c} MLP neuron{'s' if many else ''} in layer {l} had output weights {lo+' to '+hi if many else lo} times the normal size, with no trace of the trained pattern: {'they' if many else 'it'} had been overwritten. I set {'those' if many else 'that'} {c} column{'s' if many else ''} of `down_proj` to zero.");s.lost=True;s.lims.append(k.pick([f"the old weights of the {c} neuron{'s' if many else ''} are lost, so whatever they contributed is missing. A clean copy of layer {l}'s `down_proj` would be the full repair.",f"zeroing removes the damage but doesn't bring back what was there. If you have an older file, copy layer {l}'s `down_proj` from it."]))
    def scale_slice(s,l,n,c,a,b,run):
        k=s.k;T="model.model.layers[%d].%s"%(l,n);d=0 if "down" in n else 1
        if not run: k.pend+=" They aren't next to each other, so I'll handle them as a set."
        pre=f"size = {T}.norm(dim={d})\nrel_size = size / size.median()\ncut_at = rel_size[rel_size > 3].median().sqrt()          # halfway, on a log scale\nhigh = (rel_size > cut_at).float()\n"+(k.pick([f"dense = torch.nn.functional.avg_pool1d(high[None], 9, 1, 4)[0] > 0.5\nrun = dense.nonzero().flatten()\n",f"dense = high.unfold(0, 9, 1).mean(1) > 0.5\nrun = dense.nonzero().flatten() + 4\n"]) if run else "run = high.nonzero().flatten()\n")+"inside = torch.zeros(len(size), dtype=torch.bool, device=size.device)\ninside[run] = True\n"
        t=k.run(k.pick(["To find the factor I need the exact edges of the group and its typical size next to the rest.","Where does the scaled group start and end, and by how much is it off?"]),pre+"print(f\"{len(run)} neurons, from {run.min().item()} to {run.max().item()}; middle size inside {size[inside].median():.4g}, outside {size[~inside].median():.4g}, ratio {size[inside].median() / size[~inside].median():.3f}\")","look closer");m=re.search(r"(\d+) neurons, from (\d+) to (\d+);.*ratio "+NUM,t);c,a,b,r=int(m[1]),int(m[2]),int(m[3]),fl(m[4]);sl=(f"{a}:{b+1}" if run else "inside") if d else (f":, {a}:{b+1}" if run else ":, inside")
        k.pend=f"{c} neurons, {a} to {b}, are {r:g} times the size of the rest.";f,why=s.factor(l,n,r,f"[{sl}]")
        if f is None: return
        t,w,L=s.apply(why+" "+k.pick(["I'll divide those neurons by it.","Dividing by it undoes the scaling."]),k.pick([f"{T}[{sl}] /= {f:g}",f"{T}[{sl}] = {T}[{sl}] / {f:g}",f"scaled_part = {T}[{sl}]\n{T}[{sl}] = scaled_part.div({f:g})"])+f"\nsize = {T}.norm(dim={d})\nprint(f\"largest neuron in layer {l} is now {{size.max() / size.median():.2f}}x the middle\")")
        s.fixes.append(f"{c} neurons ({a} to {b}) of {lab(l,n)} had been multiplied by {'about ' if s.approx else ''}{f:g}. I divided them by that factor.");s.lims.append(s.flim(f))
    def ft(s,f): return f"1 / {1/f:g}" if f<1 else f"{f:g}"
    def flim(s,f):
        g=s.ft(f);return s.k.pick([f"the factor {g} is an estimate, so the weights may still be a few percent off in size.",f"I inferred {g} from neighbouring weights and the loss; a small error in it is possible."]) if s.approx else s.k.pick([f"the factor {g} is inferred from the weights, not from a healthy copy. If it's right, the old values are back up to rounding.",f"I had no original to compare with. The evidence for exactly {g} is good, but indirect."])
    def factor(s,l,n,r,pick="",pre=""):
        """turn a size ratio into a factor, using the 16-bit fingerprint or the loss"""
        k=s.k;s.mat=n in MAT;s.mid=l>1;inv=r<1;R=1/r if inv else r;C=sorted(sorted({x for x in ROUND if R/1.35<x<R*1.35},key=lambda x:abs(math.log(x/R)))[:5]);s.approx=False;g=lambda x:f"1/{x:g}" if inv else f"{x:g}"
        if C and k.r.random()<.5:
            o=l+1 if l<6 else l-1;s.r_("16-bit fingerprint");t=k.run(k.mix([f"A ratio of {r:g} suggests a round factor such as {andl(map(g,C[:3])).replace(' and ',' or ')}." if len(C)>1 else f"A ratio of {r:g} is close to {g(C[0])}.",f"The ratio is {r:g}, but that is only a rough guide to the factor."],["Checkpoints are usually stored in 16 bits, so original values fit that format exactly and scaled ones mostly don't.","There may be a sharper test: values that came from a 16-bit file still fit 16 bits, unless they were multiplied afterwards."],["The right divisor should make them fit again.",""]),G.fit(k,l,n,o,pick,pre,", ".join(map(g,C))),"look closer")
            F=[fl(x) for x in re.findall(r"divided by \S+: fit "+NUM,t)];now=fl(re.search(r"as it is: "+NUM,t)[1]);h=[i for i,x in enumerate(F) if x>.97]
            if len(h)==1 and now<.9:
                f=C[h[0]];ot=[x for i,x in enumerate(F) if i!=h[0]];return (1/f if inv else f),f"Divided by {g(f)}, {100*F[h[0]]:.0f}% of the values fit 16 bits, compared with {100*now:.0f}% as they are"+(f" and at most {100*max(ot):.0f}% for the other factors" if ot else "")+f". That settles the factor: {g(f)}."
            k.pend=k.pick(["That test doesn't decide it here.","No clear answer from that test."])
        O=sorted(set(C+[round(R,2)]));T="model.model.layers[%d].%s"%(l,n);s.r_("factor by loss");t=k.run(k.mix(["The loss can choose between the candidates.","I'll try the likely factors and compare the loss."],["Each trial is undone before the next.","The weights go back after each one."]),G.factors(k,T,pick,pre,[g(x) for x in O]),"compare repairs")
        return s.choose(t,O,C,R,g,inv,r)
    def choose(s,t,O,C,R,g,inv,r):
        k=s.k;u=fl(re.search(r"unchanged: loss "+NUM,t)[1]);V=[fl(x) for x in re.findall(r"divided by \S+: loss "+NUM,t)];b=min(range(len(O)),key=lambda i:V[i] if math.isfinite(V[i]) else 1e9)
        strong=R>2.4 and s.mat and s.mid                                    # a weight matrix that far from its neighbours is damage even if the loss hardly moves
        if not s.good(V[b],u,1.0 if strong else .985): k.pend=f"None of these lowers the loss clearly (best {V[b]:g}, now {nz(u)}), so this difference is probably natural.";return None,""
        nb=min((i for i in range(len(O)) if O[i] in C and V[i]<=V[b]*1.012),key=lambda i:abs(math.log(O[i]/R)),default=None);s.approx=not(nb is not None and abs(math.log(O[nb]/R))<.16);j=b if s.approx else nb;f=O[j]
        if s.approx and k.r.random()<.95:                                   # not a round number: search the loss around the best value
            P=[round(f*m,4) for m in(.86,.91,.955,1.0,1.045,1.09,1.14)];s.fine=(P,f)
        return (1/f if inv else f),f"The loss goes from {nz(u)} to {V[j]:g} when I divide by {g(f)}"+(". " if j==b else f"; {g(O[b])} is about as good at {V[b]:g}, but {g(f)} is a round number and closer to the measured size ratio. ")+(k.pick(["That is my best estimate of the factor."]) if s.approx else "")
    def heads(s,x):
        if s.single(x): return
        k=s.k;l,n=x;s.r_("row pattern");t=k.run(k.mix(["A head that large could hold noise, or its true weights at the wrong scale.","I need to know whether those are still trained weights."],["Trained heads write into the rows of `o_proj` in a similar pattern, so I'll compare.","I'll check whether the flagged slices share the row pattern of the other heads."]),pattern("heads",l,n,0),"look closer")
        m=re.search(r"(\d+) heads flagged: \[([\d, ]+)\], "+NUM+" to "+NUM+" times the middle, next largest "+NUM,t);c=int(m[1]);H=m[2];lo,hi,nx=m[3],m[4],m[5].rstrip(".");ag,us=map(fl,re.search(r"other heads: "+NUM+r" \(a normal head: "+NUM,t).groups());real=ag>.5*us;w1="head" if c==1 else "heads";HL=andl(H.split(", "))
        k.pend=f"{w1.capitalize()} {HL} {'is' if c==1 else 'are'} {lo+' times' if c==1 else lo+' to '+hi+' times'} the middle size, and the next largest is {nx}. The row pattern agrees {ag:.2f} with the other heads ({us:.2f} is normal), "+("so these are probably real weights at the wrong scale." if real else "so this is noise, not a trained head." if c==1 else "so these slices are noise, not trained heads.")
        s.wt(("heads",x,H));T=f"model.model.layers[{l}].self_attn.o_proj.weight";sc=f"{(fl(lo)*fl(hi))**.5:.3g}";cut=f"d = {T}.shape[1] // model.config.num_attention_heads"
        z,q=(";".join(f"p[:, {int(h)} * d:{int(h)+1} * d] {op}" for h in H.split(",")).replace(";","\n") for op in("= 0",f"/= {sc}"));zero=not real;why=k.pick(["There is nothing to rescue in noise, so I'll zero "+("this head's slice." if c==1 else "these slices."),"I can't restore a head from noise. Setting "+("its slice" if c==1 else "their slices")+" of `o_proj` to zero stops the damage."])
        if real or k.r.random()<.65:
            s.r_("repairs by loss");t=k.run(k.mix(["I'll compare removing it with scaling it down." if c==1 else "I'll compare removing them with scaling them down.","The two possible repairs are zeroing and rescaling."],["Both are tried and undone.","The loss will tell."]),cut+"\n"+G.trial(k,[("set to 0",z),("scaled to normal",q)],T),"compare repairs");V=dict(ev_lines(t,r"(unchanged|set to 0|scaled to normal): loss "+NUM));a,b,u=(fl(V[i]) for i in("set to 0","scaled to normal","unchanged"))
            if not s.good(min(a,b),u,.985 if real else 1.0): k.pend=f"Neither helps ({V['set to 0']} and {V['scaled to normal']}, now {nz(u)}), so {'that head is' if c==1 else 'those heads are'} not the fault.";return
            zero=not real or a<b;why=f"Zeroing gives {V['set to 0']}, rescaling {V['scaled to normal']}, and doing nothing {nz(u)}. "+(why if zero else "Rescaling wins, so I'll do that.")
        op="= 0" if zero else f"/= {sc}";code=k.pick([f"o = {T}\nd = o.shape[1] // model.config.num_attention_heads\nfor h in [{H}]:\n    o[:, h * d:h * d + d] {op}\n",f"by_head = {T}.view(model.config.hidden_size, model.config.num_attention_heads, -1)\nby_head[:, [{H}]] {op}\n",f"for h, piece in enumerate({T}.chunk(model.config.num_attention_heads, dim=1)):\n    if h in ({H},):\n        piece{'.zero_()' if zero else f'.div_({sc})'}\n",f"factor_per_head = torch.ones(model.config.num_attention_heads, device=model.device)\nfactor_per_head[[{H}]] = {'0' if zero else '1 / '+sc}\n{T}.mul_(factor_per_head.repeat_interleave({T}.shape[1] // model.config.num_attention_heads))\n"])+f"sizes = {T}.view(model.config.hidden_size, model.config.num_attention_heads, -1).norm(dim=(0, 2))\nprint(\"head sizes now:\", [round(v, 2) for v in (sizes / sizes.median()).tolist()])"
        s.apply(why,code);s.fixes.append(f"{w1.capitalize()} {HL} in layer {l} {'was' if c==1 else 'were'} {'overwritten: the output weights were' if zero else 'at the wrong scale:'} {lo if c==1 else lo+' to '+hi} times the normal size{' and no longer matched the pattern of the other heads' if zero else ''}. I {'set' if zero else 'divided'} {'that slice' if c==1 else 'those slices'} of `o_proj` {'to zero' if zero else 'by '+sc}.");s.lost|=zero;s.lims.append(k.pick([f"what {'this head' if c==1 else 'these heads'} used to do is lost, not restored. Prompts that depended on it may stay a little worse.",f"the original {w1} can only come from an older checkpoint. Zeroing just stops the harm."]) if zero else f"{sc} is an estimate from the other heads.")
    def tensors(s,X):
        """tensors whose overall size is off: whole tensor scaled, or only a part of it, or natural"""
        k=s.k;strong=sorted([x for x in X if x[1] in MAT and x[0]>0],key=lambda x:-abs(math.log(x[2])));weak=[x for x in X if x not in strong and (x[0],x[1]) not in s.dropped]
        if not strong:
            if len(weak)>1 or "bias" in (weak or [(0,"")])[0][1]: return s.screen(weak)
            return s.norm(weak[0]) if weak and weak[0][1] not in MAT else s.zoomed(weak,[]) if weak else None
        if weak: s.add([("tensors",weak)])
        l,n,r=strong[0];Z=[x for x in strong if x[0]==l and max(x[2]/r,r/x[2])<1.4][:4];rest=[x for x in strong if x not in Z]
        if rest: s.add([("tensors",rest)],front=True)
        s.zoomed(Z,rest)
    def screen(s,X):
        k=s.k;s.r_("suspects by loss")
        if not math.isfinite(s.now): return
        X=X[:8];t=k.run(k.mix([f"I'll test the {'other ' if s.tried and len(s.tried)>1 else ''}unusual tensors together: if a difference is damage, dividing it out should lower the loss.","A natural difference and a damaged one look alike in this list, but only undoing damage helps the model."],["Each one is put back after its test.","One at a time, each restored afterwards."]),G.screen(k,X),"compare suspects");u=fl(re.search(r"unchanged: loss "+NUM,t)[1]);R=[(int(a),n,fl(v)) for a,n,v in ev_lines(t,r"layer (\d+) (\S+) divided by \S+: loss "+NUM)];g=sorted([x for x in R if s.good(x[2],u,.98)],key=lambda x:x[2]);q={(a,b):c for a,b,c in X};s.dropped|={x[:2] for x in X}
        if g:
            k.pend=f"Only one matters: undoing {lab(*g[0][:2])} takes the loss from {u:g} to {g[0][2]:g}." if len(g)==1 else f"The best is {lab(*g[0][:2])}: undoing it takes the loss from {u:g} to {g[0][2]:g}."
            a,b,_=g[0];s.add([("tensors1",(a,b,q[a,b]))],front=True)
        else:
            cand=[x for x in X if "layernorm" in x[1] and x[0]>1 and max(x[2],1/x[2])>1.9];b=min(R,key=lambda x:x[2] if math.isfinite(x[2]) else 1e9);k.pend=f"None of them lowers the loss when undone as a whole (best {b[2]:g}, now {u:g}). "+(f"A norm layer could still be damaged in one stretch only, so I'll look at {lab(*cand[0][:2])}." if cand else "So these differences are natural, and I'll leave them alone.")
            if cand: s.add([("norm",cand[0])],front=True)
    def tensors1(s,x): return s.zoomed([x],[]) if x[1] in MAT else s.norm(x)
    def zoomed(s,Z,rest):
        k=s.k;s.r_("rows and columns");l,n,r=Z[0];t=k.run(k.mix([f"Is all of {'it' if len(Z)==1 else 'each of them'} off by the same factor, or only a part?","The next question is whether the whole matrix is affected.","That could be a wrong scale for the whole matrix or a few extreme rows or columns."],["I'll compare its rows and columns with those of the neighbouring layers.","The spread of row and column sizes will show it.","I'll look at the distribution of row and column sizes."]),G.zoom(k,[(a,b) for a,b,_ in Z]),"look closer");U=[]
        for a,b,q in Z:
            seg=t.split(f"layer {a} {b}")[1];z=re.search(r"columns: low "+NUM+"x, middle "+NUM+"x, high "+NUM+r"x the neighbours; (\d+) over 3x the middle\s+rows: low "+NUM+"x, middle "+NUM+"x, high "+NUM+r"x the neighbours; (\d+) over",seg).groups();U.append((a,b,q,[fl(v) for v in z]))
        a,b,q,c=U[0];cols=.7<c[1]<1.4 and c[3]>0;rows=.7<c[5]<1.4 and c[7]>0
        if cols or rows:
            axis="columns" if cols and (not rows or "down" in b or "o_proj" in b) else "rows";cnt=int(c[3] if axis=="columns" else c[7]);k.pend=f"Only a part is affected: the middle {axis[:-1]} is {c[1] if axis=='columns' else c[5]:g}x the neighbours, which is normal, but {cnt} {axis} are more than 3 times the middle one."
            s.cnt[a,b]=cnt
            if "down" in b and axis=="columns" or ("up_proj" in b or "gate" in b) and axis=="rows": return s.add([("neurons",(a,b))],front=True)
            if "o_proj" in b and axis=="columns": return s.add([("heads",(a,b))],front=True)
            return s.plan_first("peak") if "peak" in s.plan else None
        k.pend=f"In {lab(a,b)}, the middle column is {c[1]:g}x and the middle row {c[5]:g}x the neighbours, and the low and high ends are shifted too. "+(f"{andl([lab(u[0],u[1]) for u in U[1:]])} show{'s' if len(U)==2 else ''} the same shift. " if len(U)>1 else "")+k.pick(["So the whole matrix is off by one factor.","That is a uniform change of scale, not local damage."])
        s.wt(("scaled",(a,b),q))
        if len(U)>1: return s.block(U)
        m=(c[1]*c[5])**.5;f,why=s.factor(a,b,round(q,3) if .75<q/m<1.35 else round(m,3))
        if f is None: return
        T="model.model.layers[%d].%s"%(a,b);f,why=s.refine(T,f,why);g=s.ft(f)
        s.apply(why+" "+k.pick(["I'll undo the scaling for the whole matrix.","Dividing the matrix by it reverses the change.","I'll apply exactly that."]),k.pick([f"{T} /= {g}",f"{T}.div_({g})",f"p = {T}\np.copy_(p / ({g}))",f"with torch.no_grad():\n    {T}.mul_(1 / ({g}))"])+f"\nprint(f\"RMS is now {{{T}.pow(2).mean().sqrt():.4g}}, next to {{model.model.layers[{a-1 if a else a+1}].{b}.pow(2).mean().sqrt():.4g}} in the neighbouring layer\")")
        s.fixes.append(f"All of {lab(a,b)} had been multiplied by {'about ' if s.approx else ''}{g}. I divided it by that factor.");s.lims.append(s.flim(f))
    def refine(s,T,f,why,group=None):
        """no round factor fits: a finer search of the loss around the estimate"""
        k=s.k
        if not s.approx: return f,why
        x=f if f>=1 else 1/f;P=[round(x*m,3) for m in(.88,.92,.96,1,1.04,1.08,1.13)];g=(lambda v:f"{v:g}") if f>=1 else (lambda v:f"1/{v:g}");code=G.factors(k,T,"","",[g(v) for v in P]) if not group else s.gcode(group,[g(v) for v in P]);t=k.run(why+" "+k.pick(["No round number stands out, so I'll search more finely around it.","I'll narrow it down with smaller steps."]),code,"compare repairs");V=[fl(v) for v in re.findall(r"divided by \S+: loss "+NUM,t)];b=min(range(7),key=lambda i:V[i])
        y=P[b]
        if 0<b<6:                                                          # vertex of the parabola through the three best points
            a0,a1,a2=V[b-1],V[b],V[b+1];den=a0-2*a1+a2
            if den>0: y=round(P[b]*(1+.04*.5*(a0-a2)/den),2)
        return (y if f>=1 else 1/y),f"The loss is lowest near {g(P[b])} ({V[b]:g})"+(f"; a parabola through the three lowest points puts the minimum at {g(y)}." if y!=P[b] else ".")
    def gcode(s,U,O):
        l=U[0][0];N=[u[1] for u in U];v=", ".join(O);return s.k.pick([f"group = [model.model.layers[{l}].get_parameter(name) for name in {N}]\nkeep = [p.clone() for p in group]\nprint(f\"unchanged: loss {{$loss$($TN$):.4f}}\")\nfor f in [{v}]:\n    for p, old in zip(group, keep):\n        p.copy_(old / f)\n    print(f\"all divided by {{f:.4g}}: loss {{$loss$($TN$):.4f}}\")\nfor p, old in zip(group, keep):\n    p.copy_(old)",
        f"members = {{name: model.model.layers[{l}].get_parameter(name).clone() for name in {N}}}\ndef set_all(f):\n    for name, original_value in members.items():\n        model.model.layers[{l}].get_parameter(name)[:] = original_value / f\n    return $loss$($TN$)\nprint(f\"unchanged: loss {{set_all(1):.4f}}\")\nfor f in [{v}]:\n    print(f\"all divided by {{f:.4g}}: loss {{set_all(f):.4f}}\")\nset_all(1)"])
    def block(s,U):
        """several tensors of one layer with the same shift: one factor for all"""
        k=s.k;l=U[0][0];s.mat=True;s.mid=l>1;N=[u[1] for u in U];q=math.exp(sum(math.log(u[2]) for u in U)/len(U));inv=q<1;R=1/q if inv else q;C=sorted(sorted({x for x in ROUND if R/1.35<x<R*1.35},key=lambda x:abs(math.log(x/R)))[:4]);O=sorted(set(C+[round(R,2)]));g=lambda x:f"1/{x:g}" if inv else f"{x:g}";s.r_("factor by loss")
        t=k.run(k.mix([f"The {len(U)} matrices share one shift, so I'd expect one common factor.",f"One wrong factor for all {len(U)} matrices is the simplest explanation."],["I'll try the likely values on all of them together and compare the loss.","I'll test candidates on all of them at once, undoing each trial."]),s.gcode(U,[g(x) for x in O]),"compare repairs");f,why=s.choose(t,O,C,R,g,inv,round(q,3))
        if f is None: return
        f,why=s.refine("",f,why,U);gt=s.ft(f)
        s.apply(why+" "+k.pick(["I'll apply it to all of them.","That is the factor I'll use for the whole group."]),k.pick([f"for name in {N}:\n    p = model.model.layers[{l}].get_parameter(name)\n    p /= {gt}\n    print(name, f\"RMS {{p.pow(2).mean().sqrt():.4g}}\")",f"for name, p in model.model.layers[{l}].named_parameters():\n    if name in {N}:\n        p.div_({gt})\n        print(f\"{{name}} now has RMS {{p.norm() / p.numel() ** 0.5:.4g}}\")"]))
        s.fixes.append(f"In layer {l}, {andl([f'`{short(n)}`' for n in N])} had all been multiplied by {'about ' if s.approx else ''}{gt}. I divided each by that factor.");s.lims.append(s.flim(f))
    def norm(s,x):
        """a norm layer or bias with an unusual size: whole, part, or natural"""
        k=s.k;l,n,r=x;T=f"model.model.layers[{l}].{n}"
        if "bias" in n: f,why=s.factor(l,n,r);s.r_("bias")
        else:
            s.r_("norm entries");t=k.run(k.mix(["Entries of a norm layer change little from one layer to the next, so I can compare them one by one.","For a norm layer the comparison can be made per entry."],["That shows whether all of it is off, or only a part.","If only a stretch is damaged, the rest still tells me the right scale."]),k.pick(NORMZ).replace("NEAR",s.near(l)).replace("LAYER",str(l)).replace("NAME",n),"look closer")
            q=[fl(v) for v in re.search(r"10%, 50%, 90%: "+NUM+"x "+NUM+"x "+NUM+"x",t).groups()];off,tot=map(int,re.search(r"(\d+) of (\d+) entries far",t).groups());P=[fl(v) for v in re.search(r"each 16th: ([\d. einf]+)",t)[1].split()];md=sorted(P)[8] or 1e-9;odd=[i for i,v in enumerate(P) if not .6<v/md<1.7]
            if odd and len(odd)<=9 or (off/tot>.012 and .6<q[1]<1.7): return s.norm_part(l,n,q,off,tot)
            if .6<q[1]<1.7: k.pend=f"The middle entry is {q[1]:g}x its usual value, so this layer is normal after all.";return
            k.pend=f"The middle entry is {q[1]:g}x its usual value, with {q[0]:g}x and {q[2]:g}x at the 10% and 90% marks, so the shift is about the same everywhere.";s.wt(("normscale",(l,n)));f,why=s.factor(l,n,q[1])
        if f is None: return
        f,why=s.refine(T,f,why);g=s.ft(f)
        s.apply(why+" "+k.pick(["I'll undo it.","I'll divide the whole vector by it."]),k.pick([f"{T} /= {g}",f"{T}.div_({g})",f"vec = {T}\nvec.copy_(vec / ({g}))"])+f"\nprint(f\"mean size now {{{T}.abs().mean():.4g}}, neighbouring layer {{model.model.layers[{l-1 if l else l+1}].{n}.abs().mean():.4g}}\")")
        s.fixes.append(f"Layer {l}'s `{n}` had been multiplied by {'about ' if s.approx else ''}{g}. I divided it by that factor.");s.lims.append(s.flim(f))
    def norm_part(s,l,n,q,off,tot):
        k=s.k;T=f"model.model.layers[{l}].{n}";J=[l-1,l+1] if l and s.L and l+1<s.L else [l-1,l-2] if l>1 else [l+1,l+2];near=[f"model.model.layers[{j}].{n}" for j in J]
        k.pend=f"{off} of {tot} entries are far from the middle, while the middle entry is {q[1]:g}x its usual value. "+k.pick(["Only a part of this vector is wrong.","So the damage is local."])
        pre=f"near = torch.stack([{', '.join(near)}])\nusual = near.abs().clamp(min=1e-6).log().mean(0).exp() * near[0].sign()       # typical value of each entry\nw = {T}\nq = (w / usual).abs()\nmiddle = q.median()\n"
        sel=k.pick(["odd = (q > 2.2 * middle) | (q < middle / 2.2)","odd = (q / middle).log().abs() > 0.8"]);t=k.run(k.mix(["Now the edges of the damaged stretch, and whether it is off by one factor or filled with other values."],["A narrow spread of ratios means scaling, a wide one means overwritten values.","If the ratios inside agree, dividing would restore it."]),pre+sel+"""
score = torch.cat([torch.zeros(1), (odd.float().cpu() - 0.5).cumsum(0)])
best, a, z = 0.0, 0, 0
low, low_at = 0.0, 0
for j in range(1, len(score)):                      # the stretch where far-off entries are in the clear majority
    if score[j].item() - low > best:
        best, a, z = score[j].item() - low, low_at, j
    if score[j].item() < low:
        low, low_at = score[j].item(), j
inside = q[a:z] / middle
print(f"densest stretch: {a} to {z - 1} ({z - a} entries, {int(odd[a:z].sum())} far off)")
print(f"ratios inside: 10% {inside.quantile(0.1):.3g}, middle {inside.median():.3g}, 90% {inside.quantile(0.9):.3g}; {int(odd.sum()) - int(odd[a:z].sum())} far-off entries elsewhere")""","look closer")
        a,z,c=map(int,re.search(r"stretch: (\d+) to (\d+) \((\d+) entries",t).groups());i1,im,i2=[fl(v) for v in re.search(r"10% "+NUM+", middle "+NUM+", 90% "+NUM,t).groups()]
        if c<8: k.pend=f"The longest stretch is only {c} entries, so these are scattered natural differences.";return
        s.wt(("normpart",(l,n),(a,z)));R=max(im,1/im);C=sorted(sorted({x for x in ROUND if R/1.35<x<R*1.35},key=lambda x:abs(math.log(x/R)))[:3]);g=lambda x:f"1 / {x:g}" if im<1 else f"{x:g}"
        opt=[(f"divided by {g(x)}",f"p[{a}:{z+1}] /= {g(x)}") for x in C]+[("filled from nearby layers",f"p[{a}:{z+1}] = (usual * middle)[{a}:{z+1}]")];s.r_("repairs by loss")
        t=k.run(f"Entries {a} to {z} are wrong: inside, the ratios run from {i1:g} to {i2:g} with {im:g} in the middle. "+k.pick(["I'll test both explanations: dividing by a factor, and replacing the values with those of nearby layers.","Scaling and overwriting need different repairs, so I'll try both and compare the loss."]),pre+G.trial(k,opt,T),"compare repairs");V=[(a_,fl(b_)) for a_,b_ in ev_lines(t,r"(unchanged|divided by [\d ./]+|filled from nearby layers): loss "+NUM)];u=V[0][1];ok=lambda x:x[1] if math.isfinite(x[1]) else 1e9;b=min(V[1:],key=ok);narrow=max(i2/im,im/i1)<2.2
        dv=[v for v in V[1:-1]];bd=min(dv,key=ok) if dv else None
        if narrow and bd and ok(bd)<=ok(b)*1.012: b=min([v for v in dv if ok(v)<=ok(b)*1.012],key=lambda v:abs(math.log(fl(v[0][11:].split("/")[-1])/R)))
        if not s.good(b[1],u): k.pend=f"No repair of this stretch lowers the loss clearly (best {b[1]:g}, now {nz(u)}).";return
        fill=b[0].startswith("filled");listing=", ".join(f"{x} {y:g}" for x,y in V[1:]);gg=b[0][11:]
        code=(pre+f"w[{a}:{z+1}] = (usual * middle)[{a}:{z+1}]" if fill else f"{T}[{a}:{z+1}] /= {gg}")+f"\nprint(f\"entries {a} to {z}: mean size {{{T}[{a}:{z+1}].abs().mean():.4g}}, neighbouring layer {{{near[0]}[{a}:{z+1}].abs().mean():.4g}}\")"
        s.apply(f"Loss by repair: {listing} (unchanged {nz(u)}). "+("Filling in from the neighbours works best, so the old values were overwritten." if fill else k.pick(["One factor explains the ratios, so I'll divide.","The ratios inside are nearly the same, so the values were scaled and can be restored."]) if narrow else "Dividing works best, so I'll do that."),code)
        s.lost|=fill;s.fixes.append(f"Entries {a} to {z} of layer {l}'s `{n}` were {'overwritten' if fill else 'multiplied by '+gg}. "+("I replaced them with the values that nearby layers suggest." if fill else "I divided them by that factor."));s.lims.append("the filled-in values are estimates from neighbouring layers, not the originals." if fill else f"the factor {gg} and the edges of the stretch are inferred from nearby layers. If they're right, the old values are back up to rounding.")
    def part(s,x):
        k=s.k;l,p=x;s.r_("one layer");keys=["mlp","post_attention_layernorm"] if p=="MLP" else ["self_attn","input_layernorm"];t=k.run(k.mix([f"I'll take layer {l}'s {p} apart.",f"Next, the weights of layer {l}'s {p}.",f"What is wrong inside layer {l}'s {p}?"],["Every tensor there, and the norm before it, compared with nearby layers.","Size, extreme entries, neurons and heads, all against what is normal.","I'll check its tensors, neurons and heads."]),k.pick(PART).replace("LAYER",str(l)).replace("KEYS",str(keys)),"look closer")
        R=[(int(a),n,fl(r),fl(e)) for a,n,r,e in ev_lines(t,r"layer +(\d+)  (\S+)  "+NUM+"x nearby layers, largest entry "+NUM+"x")];E=[f"model.layers.{a}.{n}" for a,n,r,e in R if n in MAT and not e<250];O=[(a,n,r) for a,n,r,e in R if math.isfinite(r) and r>0 and max(r,1/r)>(1.55 if n in MAT else 1.9 if "norm" in n else 6)]
        if E: k.pend=f"`{E[0]}` contains an entry far beyond any normal weight.";s.add([("entries",E)],front=True);return
        if s.groups(t,False): return
        if O: k.pend=f"{lab(*O[0][:2])[0].upper()+lab(*O[0][:2])[1:]} is {O[0][2]:g}x its neighbours"+(f", and so {'is' if len(O)==2 else 'are'} {andl([f'`{short(o[1])}` ({o[2]:g}x)' for o in O[1:]])}" if len(O)>1 else "")+".";s.add([("tensors",O)],front=True);return
        M=[q for q in R if q[1] in MAT];w=max(M,key=lambda q:abs(math.log(q[2])));k.pend=f"Nothing in layer {l}'s {p} has an unusual size: the largest difference among its matrices is {w[2]:g}x, in `{short(w[1])}`. "+k.pick(["A flipped sign would look exactly like this, because it changes no size.","That leaves changes that sizes can't show, such as a wrong sign."]);s.add([("signs",(l,p))],front=True)
    def left(s): return s.k.S.budget-s.k.S.used
    def signs(s,x):
        """sign flips. x: (layer, part) or None for a search over the whole model. A flip counts only if its gain is large and stands out"""
        k=s.k;L=s.L or 32;s.r_("sign search")
        if x: l,p=x;names=MAT[4:] if p=="MLP" else MAT[:4];layers=f"[{l}]";some=None;say=k.mix([f"I can test that directly: negate each matrix of layer {l}'s {p}, one at a time, and measure the loss.",f"I'll reverse the sign of each matrix in layer {l}'s {p} in turn."],["Negating twice gives back the same bits, so the test is safe.","The undo is exact.",""])
        else:
            names=MAT;layers="range(model.config.num_hidden_layers)";some=min(8 if k.mode!="loss" else 4,(s.left()-150)//(7*L+20))
            if some<2: return
            say=k.mix(["Sizes don't show a wrong sign, so I'll test signs directly.","What's left is a kind of damage that keeps every size the same: a flipped sign."],["I'll negate each weight matrix in turn, everywhere, and see which one lowers the loss.","For every matrix in every layer: flip it, measure, flip it back."],["It takes many runs, but the budget allows it.",f"I've used {k.S.used} of {k.S.budget} runs, so there is room."])
        t=k.run(say,G.flip(k,names,layers,some),"test signs");u=fl(re.search(r"as it is: loss "+NUM,t)[1]);R=[(int(a),n,fl(v)) for a,n,v in ev_lines(t,r"flip layer (\d+) (\S+): loss "+NUM)];R=[r for r in R if math.isfinite(r[2])];PAIR=({"up_proj","down_proj"},{"q_proj","k_proj"},{"v_proj","o_proj"});best=R[0] if R else None
        twin=[r for r in R[1:] if r[0]==best[0] and {short(r[1]),short(best[1])} in PAIR and abs(r[2]-best[2])<=.004*max(1,best[2])] if best else [];nxt=next((r for r in R[1:] if r not in twin and not(r[0]==best[0] and {short(r[1]),short(best[1])} in PAIR)),None);gain=lambda r:u-r[2]
        clear=best and s.good(best[2],u,.93 if u<4.6 else .8) and not(nxt and gain(nxt)>.6*gain(best));hint=best and not clear and u<4.6 and s.good(best[2],u,.988) and not(nxt and gain(nxt)>.4*gain(best))
        if not clear and not(hint and s.confirm(best,u,nxt)):
            if hint: (s.add([("bothsigns",0)],front=True) if not x else s.add([("headsigns",l)],front=True) if p=="attention" else None);return
            k.pend=(k.pick(["Every flip makes it worse","None of the flips helps"])+f": the best, {lab(*best[:2])}, gives {best[2]:g} against {nz(u)}. So these signs are right." if best and best[2]>u else f"No flip stands out: the best is {lab(*best[:2])} at {best[2]:g}, against {nz(u)} as it is"+(f", and {lab(*nxt[:2])} gives {nxt[2]:g}" if nxt else "")+". "+k.pick(["Small gains like that also happen in a healthy model, so I won't act on them.","That is within what chance would give, so it's no evidence."]) if best else "No flip gives a finite loss.")
            if not x: s.add([("bothsigns",0)],front=True)
            elif p=="attention": s.add([("headsigns",l)],front=True)
            return
        l,n,v=best;eq=f" Flipping `{short(twin[0][1])}` gives the same loss, because the two signs cancel in the product; either repair is equivalent." if twin else "";T="model.model.layers[%d].%s"%(l,n);s.wt(("signs",l,n))
        c,s.conf=s.conf,"";s.apply(c+f"With {lab(l,n)} negated, the loss goes from {nz(u)} to {v:g}"+(f", while the next best different flip gives {nxt[2]:g}." if nxt else ".")+eq+" "+k.pick(["I'll negate that matrix for good.","So its sign was reversed, and I'll reverse it back.","I'll make that flip permanent."]),k.pick([f"{T}.neg_()",f"{T} *= -1",f"w = {T}\nw.copy_(-w)",f"torch.neg({T}, out={T})"])+f"\nprint(\"sign of layer {l} {n} reversed\")")
        s.fixes.append(f"The sign of {lab(l,n)} was flipped. I negated the matrix"+(f", which restores the layer's function. (Negating `{short(twin[0][1])}` instead would have been equivalent.)" if eq else "."));s.lims.append(k.pick(["I found this by its effect on the loss, since a sign leaves no trace in the sizes. If it's the only fault, the function is restored exactly.","negating is exact, so nothing is lost if this was the only flip. A flip with very little effect could still be hidden."]));s.add([("signs",(l,"attention" if p_of(n)=="MLP" else "MLP"))])
    def confirm(s,best,u,nxt):
        """a small gain: test it on sentences that were not used to find it"""
        k=s.k;l,n,v=best;T="model.model.layers[%d].%s"%(l,n);new=[x for x in PLAIN if x not in (k.texts or [])];new=k.r.sample(new,min(len(new),k.r.choice([10,12,14])));s.r_("confirm on new text")
        t=k.run(f"The best flip is {lab(l,n)}: {v:g} against {nz(u)}"+(f", and the next best different one gives {nxt[2]:g}" if nxt else "")+". "+k.pick(["That is a small gain, and with this many trials one could win by chance. I'll repeat this one on sentences I haven't used yet.","It stands out, but the gain is small. A fair test needs new text, so I'll measure it on other sentences."]),"fresh = [\n"+"\n".join(f'    "{x}",' for x in new)+"\n]\n"+k.pick([f"w = {T}\nplain_loss = $loss$(fresh)\nw.neg_()\nflipped_loss = $loss$(fresh)\nw.neg_()",f"plain_loss = $loss$(fresh)\n{T} *= -1\nflipped_loss = $loss$(fresh)\n{T} *= -1"])+"\nprint(f\"new sentences: loss {plain_loss:.3f} as it is, {flipped_loss:.3f} with the flip\")","test signs");a,b=(fl(z) for z in re.search(r"loss "+NUM+" as it is, "+NUM,t).groups())
        if b<a*.99: s.conf=f"On new sentences the flip also helps, {a:g} to {b:g}, so it's no accident. ";return True
        k.pend=f"On new sentences the loss goes from {a:g} to {b:g}, so the gain doesn't hold up. "+k.pick(["That flip isn't the answer.","I won't keep that flip."]);return False
    def bothsigns(s,_):
        k=s.k;s.r_("paired signs");some=min(8 if k.mode!="loss" else 4,(s.left()-60)//((s.L or 32)+2))
        if some<2: return
        t=k.run(k.mix(["If both outputs of a layer were negated, flipping only one of them would not help.","Single flips can miss a fault that hit a whole layer."],["I'll negate the attention and MLP output matrices of each layer together.","So I'll flip `o_proj` and `down_proj` of the same layer at once, for every layer."]),G.flip2(k,some),"test signs");u=fl(re.search(r"as it is: loss "+NUM,t)[1]);R=[(int(a),fl(v)) for a,v in ev_lines(t,r"outputs of layer (\d+): loss "+NUM)];R=[r for r in R if math.isfinite(r[1])]
        if not R or not s.good(R[0][1],u,.96) or u-R[1][1]>.62*(u-R[0][1]):
            k.pend=f"No layer stands out: the best pair gives {R[0][1]:g} against {nz(u)}." if R else "That doesn't help either.";s.add([("headsigns",None)]);return
        l=R[0][0];s.apply(f"Flipping both outputs of layer {l} takes the loss from {nz(u)} to {R[0][1]:g}, and the next best layer only reaches {R[1][1]:g}. "+k.pick(["So both were negated, and I'll negate them back.","I'll keep that pair of flips."]),f"for name in (\"self_attn.o_proj.weight\", \"mlp.down_proj.weight\"):\n    model.model.layers[{l}].get_parameter(name).neg_()\n    print(\"sign of layer {l}\", name, \"reversed\")");s.fixes.append(f"In layer {l}, the attention output `o_proj` and the MLP output `down_proj` both had the wrong sign. I negated both.");s.lims.append("I found the pair by its effect on the loss. If nothing else was changed, the restoration is exact.")
    def headsigns(s,l):
        k=s.k;L=[l] if l is not None else list(dict.fromkeys(a for a,p,_ in (s.abl or []) if p=="attention"))[:2]
        if not L or s.left()<400 or not s.now<4.6: return                       # a model that far gone has a bigger problem than a few heads
        s.r_("head signs");t=k.run(k.mix(["Whole matrices are too coarse if only some heads are flipped.","Maybe only some of the heads have the wrong sign."],[f"I'll test the heads of layer {andl(L)} one by one.",f"So I'll flip single heads in layer {andl(L)}."]),G.hflip(k,L),"test signs");u=fl(re.search(r"as it is: loss "+NUM,t)[1]);R=[(int(a),int(h),fl(v)) for a,h,v in ev_lines(t,r"flip layer (\d+) head (\d+): loss "+NUM)];by={}
        for a,h,v in R:
            if v<u*.996: by.setdefault(a,[]).append((h,v))
        if not by: k.pend=f"No single head helps: the best gives {min(v for _,_,v in R):g} against {u:g}.";return
        a=max(by,key=lambda a:sum(u-v for _,v in by[a]));H=[h for h,_ in by[a]];T=f"model.model.layers[{a}].self_attn.o_proj.weight"
        t=k.run(f"In layer {a}, flipping {'head' if len(H)==1 else 'heads'} {andl(H)} lowers the loss"+(" each time. " if len(H)>1 else ". ")+k.pick(["I'll flip them together and see how far that goes, still without keeping it.","First a trial with all of them at once."]),f"by_head = {T}.view(model.config.hidden_size, model.config.num_attention_heads, -1)\nchosen = {H}\nby_head[:, chosen] *= -1\nprint(f\"together: loss {{$loss$($TN$):.4f}}\")\nfor h in range(by_head.shape[1]):\n    by_head[:, h] *= -1\n    print(f\"then flip head {{h}}: loss {{$loss$($TN$):.4f}}\")\n    by_head[:, h] *= -1\nby_head[:, chosen] *= -1","test signs");v=fl(re.search(r"together: loss "+NUM,t)[1]);S2=[int(h) for h,x in ev_lines(t,r"then flip head (\d+): loss "+NUM) if fl(x)<v*.997];F=sorted(set(H)^set(S2))
        if not s.good(v,u,.94): k.pend=f"Together they give {v:g}, hardly better than {u:g}, so I won't keep that.";return
        s.apply(f"Together the loss is {v:g}, down from {u:g}. "+(f"With those flipped, {andl(S2)} should change as well, so the final set is {andl(F)}. " if S2 else "No further head helps. ")+k.pick(["I'll keep these flips.","I'll make it permanent."]),f"by_head = {T}.view(model.config.hidden_size, model.config.num_attention_heads, -1)\nfor h in {F}:\n    by_head[:, h].neg_()\nprint(\"flipped heads {andl(F)} in layer {a}\")")
        s.fixes.append(f"In layer {a}, the output weights of {'head' if len(F)==1 else 'heads'} {andl(F)} had the wrong sign. I negated those slices of `o_proj`.");s.lims.append("I chose the heads by their effect on the loss. A head with almost no effect could be misjudged in either direction.")
    # ---------------- wrong turns: plausible, wrong, undone
    def wt(s,h):
        k=s.k
        if not s.wrong_planned or k.info["wrong_turn"]: return
        kind=h[0];r=k.r;O=[];g=lambda *a:O.append(a)
        if kind in("nonfinite","entries"): g("zero the tensor",k.pick([f"The tensor is corrupt, so I'll clear `{h[1][0]}` completely.",f"This matrix can't be trusted any more, so I'll set `{h[1][0]}` to zero."]),f"model.get_parameter(\"{h[1][0]}\").zero_()\nprint(\"tensor set to zero\")",["Nearly all of its values were fine, and I threw them away.","Only a few entries were broken; the rest of the matrix is needed.","That removed a whole healthy matrix to get rid of very few numbers."],"zeroing the whole tensor")
        if kind=="nonfinite":
            j=re.search(r"layers\.(\d+)\.(.*)",h[1][0]);g("copy neighbour",f"The layer next to it has an intact matrix of the same shape, so I'll copy that.",f"model.get_parameter(\"{h[1][0]}\").copy_(model.model.layers[{int(j[1])-1 if int(j[1]) else 1}].{j[2]})\nprint(\"copied from the neighbouring layer\")",["Layers have the same shape, but not the same function.","I replaced a mostly intact matrix with one that does a different job."],"copying the matrix from the neighbouring layer")
            g("remove rows",f"I'll clear every row that contains a broken entry.",f"for name in {h[1]}:\n    p = model.get_parameter(name)\n    rows_hit = ~torch.isfinite(p).all(dim=1)\n    p[rows_hit] = 0\n    print(name, int(rows_hit.sum()), \"rows cleared\")",["Each of those rows had only one or two bad entries, so clearing whole rows lost far more than needed.","That is coarser than necessary: only single entries are broken."],"clearing whole rows")
        if kind=="entries":
            c=r.choice([20,30,50]);g("clip",k.pick([f"I'll clip every weight in the affected matrices to {c} times the typical size.",f"Limiting the entries to {c} times the typical size should make them harmless."]),f"for name in {h[1]}:\n    p = model.get_parameter(name)\n    limit = ({c} * p.abs().median()).item()\n    p.clamp_(-limit, limit)\n    print(name, \"clipped at\", f\"{{limit:.3g}}\")",["Clipping keeps a wrong value, only smaller, and it can cut healthy weights too.","A clipped entry is still far too large, and I'd rather recover the true value."],"clipping the large weights")
        if kind in("neurons","heads"):
            l,n=h[1];T=f"model.model.layers[{l}].{n}"
            g("copy neighbour",f"Layer {l-1} has a healthy matrix of the same shape, so I'll copy it over.",f"{T}.copy_(model.model.layers[{l-1}].{n})\nprint(\"copied from layer {l-1}\")",["Layers have the same shape, but not the same function: their neurons don't correspond.","A matrix from another layer doesn't fit the rest of this one."],f"copying the matrix from layer {l-1}")
            g("shrink the tensor",f"The matrix is too large, so I'll scale all of it down to its neighbour's size.",f"p = {T}\np *= model.model.layers[{l-1}].{n}.norm() / p.norm()\nprint(f\"norm is now {{p.norm():.3f}}\")",["That shrank the healthy part as well, and the damaged part still dominates.","The size of the whole matrix is a symptom. Only the flagged part is wrong."],"rescaling the whole matrix")
            if kind=="neurons": g("busiest neurons",f"I'll switch off the 5% of layer {l}'s neurons with the strongest activity.",f"acts = []\nhandle = model.model.layers[{l}].mlp.down_proj.register_forward_pre_hook(lambda m, a: acts.append(a[0].abs().flatten(0, -2).mean(0)))\n$loss$($TN$)\nhandle.remove()\nscore = torch.stack(acts).mean(0)\nidx = score.topk(len(score) // 20).indices\nmodel.model.layers[{l}].mlp.down_proj.weight[:, idx] = 0\nprint(\"switched off\", len(idx), \"neurons\")",["Active neurons are often the useful ones. Activity says nothing about damage.","I chose them by activity, but the evidence is in the weights."],"switching off the most active neurons")
            else: g("drop attention",f"I'll remove layer {l}'s attention output altogether.",f"{T}.zero_()\nprint(\"attention output of layer {l} removed\")",["That also removed the healthy heads.","The other heads were fine, and the model needs them."],"removing the whole attention output")
        if kind in("scaled","normscale"):
            l,n=h[1];T=f"model.model.layers[{l}].{n}"
            g("copy neighbour",f"Layer {l-1} has the same tensor at a normal size, so I'll copy that.",f"{T}.copy_(model.model.layers[{l-1}].{n})\nprint(\"copied from layer {l-1}\")",["The size is right now, but the contents belong to another layer.","Every layer learned something different, so a neighbour's values can't replace these."],f"copying the tensor from layer {l-1}")
            if kind=="scaled":
                if h[2]>1: g("clip",f"The weights are too large, so I'll cap them at a normal maximum.",f"p = {T}\nlimit = (3 * model.model.layers[{l-1}].{n}.std()).item()\nprint(f\"capped {{int((p.abs() > limit).sum())}} weights\")\np.clamp_(-limit, limit)",["A cap flattens the large weights and leaves the small ones too large.","That destroys the proportions between the weights, which were still intact."],"capping the weights")
                g("remove part",f"Without a clean copy, I'll take this matrix out by setting it to zero.",f"{T}.zero_()\nprint(\"layer {l} {n} set to zero\")",["The information in the matrix was intact, only its scale was off.","I gave up a whole matrix that can still be used."],"zeroing the matrix")
        if kind in("normscale","normpart"):
            l,n=h[1];T=f"model.model.layers[{l}].{n}";g("flat norm",f"A norm layer only sets a scale per entry, so I'll reset it to its average.",f"{T}.fill_({T}.median().item())\nprint(\"all entries set to the middle value\")",["The entries differ for a reason: some directions are meant to be much smaller than others.","A flat norm throws away what the layer learned about each entry."],"resetting the norm layer to one value")
        if kind=="signs":
            l,n=h[1:];T=f"model.model.layers[{l}].{n}";o="mlp" if "mlp" in n else "self_attn"
            g("flip everything",f"The trouble is in layer {l}, so I'll negate all matrices of that part.",f"for name, p in model.model.layers[{l}].{o}.named_parameters():\n    if p.dim() == 2:\n        p.neg_()\n        print(\"negated\", name)",["Some of those flips cancel each other and others add new errors.","Only one of them needs the flip."],f"negating every matrix in that part of layer {l}")
            g("remove part",f"Layer {l}'s `{short(n)}` does harm, so I'll zero it.",f"{T}.zero_()\nprint(\"layer {l} {n} set to zero\")",["That stops the harm, but the matrix still holds everything it learned, only with the wrong sign.","Removing it loses information that a sign change would keep."],"zeroing the matrix")
        if not O: return
        o=r.choice(O);k.info["wrong_text"]=o[4];k.wrong_turn(o[0],o[1],o[2],o[3])
    def early_wt(s):
        """after a first scan by activity: blame the part whose output differs most"""
        k=s.k
        if not s.wrong_planned or k.info["wrong_turn"] or s.last!="act" or k.r.random()<.65: return
        l,p,o,r=s.acts[0];T=f"model.model.layers[{l}].{'mlp.down_proj' if p=='MLP' else 'self_attn.o_proj'}.weight"
        if not .02<r<50 or abs(math.log(r))<.5: return
        k.pend=f"Layer {l}'s {p} has an output {r:g} times that of nearby layers, more unusual than any other.";k.info["wrong_text"]=f"rescaling layer {l}'s {p} output by its activation size"
        k.wrong_turn("rescale by activation",k.pick(["That must be the damaged part. I'll bring its output back to the usual size.","I'll scale its output matrix so that it matches the layers around it."]),f"{T} /= {r:g}\nprint(\"rescaled layer {l} {p}\")",["Some layers write more or less than others when nothing is wrong, so output size is weak evidence.","An unusual output can come from what flows in, not only from this part's own weights."])
    # ---------------- control
    def go(s):
        k=s.k;r=k.r;s.wrong_planned=r.random()<.46;s.final=None;s.plan=[]
        order=["size","peak","group","act","abl"];w=[28,8,18,22,24]
        if r.random()<.18:                                                  # sometimes read the weights before running anything
            x=r.choice(["size","peak","group"]);getattr(s,"do_"+x)();done=[x];keep=(k.pend,s.queue);k.pend="" if s.queue else k.pend;k.start(late=True);k.pend=(k.pend+" "+k.pick(["Back to the weights: ","From the scan: "])+keep[0]) if s.queue else k.pend;s.now=k.L0
        else: k.start();done=[]
        s.now=k.L0;nan=not math.isfinite(k.L0)
        if k.guess: base=k.pend;k.test_guess()
        if nan: first=(["first"] if r.random()<.45 else [])+["peak"]
        else: first=[r.choices(order,w)[0]]
        rest=["size","peak","group"] if r.random()<.5 else ["group","size","peak"];tail=["cos","abl","norms"];r.shuffle(tail);s.plan=[x for x in dict.fromkeys(first+rest+tail) if x not in done]+["signs"];again=False
        while k.cell<34:
            if s.fixes and k.better(*s.final)==2: break
            if s.lost and s.fixes and not s.queue and again and not s.plan and s.part_ok(): break
            if s.queue:
                h=s.queue.pop(0)
                if str(h) in s.tried: continue
                s.tried.add(str(h));getattr(s,h[0])(h[1])
            elif s.fixes and not again: again=True;s.plan=["size","group"]+([] if s.part_ok() and s.lost else ["peak","norms"]+[x for x in s.plan if x in("cos","abl","signs")]);s.dropped=set();s.tried={x for x in s.tried if not x.startswith("('tensors'")}
            elif s.plan:
                x=s.plan.pop(0)
                if x=="signs": s.add([("signs",None)]);continue
                getattr(s,"do_"+x)();s.early_wt()
            else: break
        if not s.fixes: raise Stop("no cause found")
        if k.better(*s.final)!=2 and not(s.lost and s.part_ok()): raise Stop("still not healthy after the repairs: "+k.state(*s.final))
        if r.random()<(.4 if k.mode in("expected","loss") else .85): s.verify()
        L=" ".join(x[0].upper()+x[1:] for x in dict.fromkeys(s.lims));k.report(" ".join(s.fixes),L,s.final,partial=s.lost)
    def part_ok(s):
        """what was overwritten is gone, so a few wrong answers can remain after the best possible repair"""
        w,L=s.final;return w is not None and s.k.better(w,L)==1 and len(w)<=.27*s.k.N
    def verify(s):
        k=s.k;s.r_("final scan");t=k.run(k.mix(["One last look for other damage.","The test looks good. Before I finish, I'll scan the weights once more.","A second fault could hide behind the first, so I'll scan again."],["I'll compare all tensors with their neighbours once more.",""]),G.size(k,6),"final scan");L=[(int(a),n,fl(q)) for a,n,q in ev_lines(t,SIZE_RE)];top=next((x for x in L if x[1] in MAT and x[0]>1),None);bad=[x for x in L if x[1] in MAT and x[0]>1 and not 1/1.7<x[2]<1.7]
        if bad: raise Stop(f"the final scan still shows {lab(*bad[0][:2])} at {bad[0][2]:g}x")
        s.lims.append(f"In a final scan the weight matrix that differs most from nearby layers was {lab(*top[:2])}, at {top[2]:g}x, which is unremarkable." if top else "A final scan put only norm layers and the first two layers at the top of the list, and those differ in healthy models too.")
def p_of(n): return "MLP" if n.startswith("mlp") else "attention"
def solve(S,vars,seed,cls):
    rep=next(m["content"] for m in S.log if m["role"]=="user");k=Kit(S,vars,seed,cls,rep)
    try: Solver(k).go();return None
    except Stop as e: return str(e)
FIRSTBAD=['''first = []
def look(name):
    def hook(module, args, output):
        y = output[0] if isinstance(output, tuple) else output
        if not torch.isfinite(y).all():
            first.append(name)
    return hook
hooks = [m.register_forward_hook(look(name)) for name, m in model.named_modules() if name and not list(m.children())]
model(**tok($TN$[0], return_tensors="pt").to(model.device), use_cache=False)
for h in hooks:
    h.remove()
print(f"{len(first)} modules give NaN or inf; first: {first[:3]}")''',
'''names, order = {m: name for name, m in model.named_modules()}, []
def hook(module, args, output):
    order.append((names[module], bool(torch.isfinite(output).all()), float(output.abs().max())))
hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.Linear)]
model(**tok($TN$[0], return_tensors="pt").to(model.device), use_cache=False)
[h.remove() for h in hs]
broken = [i for i, x in enumerate(order) if not x[1]]
i = broken[0] if broken else len(order) - 1
for name, ok, top in order[max(0, i - 3):i + 1]:
    print(f"{name}: finite {ok}, largest value {top:.3g}")
print(f"{len(broken)} modules give NaN or inf; first: {[order[j][0] for j in broken[:3]]}")''']
PART=['''at = LAYER
part_of_model, L = model.model.layers[at], model.config.num_hidden_layers
for name, p in part_of_model.named_parameters():
    if any(key in name for key in KEYS):
        near = torch.stack([model.model.layers[j].get_parameter(name).square().mean().sqrt() for j in range(at - 2, at + 3) if 0 <= j < L and j != at]).median()
        print(f"layer {at}  {name}  {p.square().mean().sqrt() / near:.3g}x nearby layers, largest entry {p.abs().max() / p.abs().median():.3g}x typical")
cols = part_of_model.mlp.down_proj.weight.norm(dim=0)
heads = torch.stack([s.norm() for s in part_of_model.self_attn.o_proj.weight.chunk(model.config.num_attention_heads, dim=1)])
q, h = cols / cols.median(), heads / heads.median()
print(f"layer {at:2d}  neurons: {int((q > 3).sum())} over 3x, largest {q.max():.2f}x   heads: {int((h > 2.2).sum())} over 2.2x, largest {h.max():.2f}x")''',
'''def rms(j, name):
    return model.get_parameter(f"model.layers.{j}.{name}").pow(2).mean().sqrt().item()
at, count = LAYER, model.config.num_hidden_layers
wanted = [name for name, _ in model.model.layers[at].named_parameters() if name.split(".")[0] in KEYS]
for name in wanted:
    near = sorted(rms(j, name) for j in (at - 2, at - 1, at + 1, at + 2) if 0 <= j < count)
    a = model.get_parameter(f"model.layers.{at}.{name}").abs()
    print(f"layer {at}  {name}  {rms(at, name) / near[len(near) // 2]:.3g}x nearby layers, largest entry {a.max() / a.median():.3g}x typical")
def ratios(v):
    return v / v.median()
o = model.model.layers[at].self_attn.o_proj.weight
q = ratios(model.model.layers[at].mlp.down_proj.weight.norm(dim=0))
h = ratios(o.view(o.shape[0], model.config.num_attention_heads, -1).norm(dim=(0, 2)))
print(f"layer {at:2d}  neurons: {int((q > 3).sum())} over 3x, largest {q.max():.2f}x   heads: {int((h > 2.2).sum())} over 2.2x, largest {h.max():.2f}x")''',
'''at = LAYER
own_layer = dict(model.model.layers[at].named_parameters())
beside = [dict(model.model.layers[j].named_parameters()) for j in (at - 1, at + 1) if 0 <= j < len(model.model.layers)]
energy = lambda x: x.float().square().mean().item()
for name in filter(lambda s: s.startswith(tuple(KEYS)), own_layer):
    usual = (sum(energy(d[name]) for d in beside) / len(beside)) ** 0.5
    v = own_layer[name].abs().flatten()
    print(f"layer {at}  {name}  {energy(own_layer[name]) ** 0.5 / usual:.3g}x nearby layers, largest entry {(v.max() / v.median()).item():.3g}x typical")
down, out_matrix = own_layer["mlp.down_proj.weight"], own_layer["self_attn.o_proj.weight"]
n_size = down.square().sum(0).sqrt()
h_size = out_matrix.square().sum(0).reshape(model.config.num_attention_heads, -1).sum(1).sqrt()
n_size, h_size = n_size / n_size.median(), h_size / h_size.median()
print(f"layer {at:2d}  neurons: {(n_size > 3).sum()} over 3x, largest {n_size.max():.2f}x   heads: {(h_size > 2.2).sum()} over 2.2x, largest {h_size.max():.2f}x")''']
