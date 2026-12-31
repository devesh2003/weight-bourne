"""The only pass rule. Counts: within 1 percentage point of the original in BOTH directions. Loss: within 1% relative, both directions. No other tolerance."""
import re,json,os,ast
from core import data as d
HELD=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"held_out.json")))
def delta(o,x): return 100*(x["ok"]/x["n"]-o["ok"]/o["n"]) if x["kind"]=="count" else 100*(x["loss"]/o["loss"]-1)
def bad(o,x): v=delta(o,x);return not abs(v)<=1+1e-9          # NaN fails
def worse(o,x): v=delta(o,x);return not(v>=-1-1e-9 if x["kind"]=="count" else v<=1+1e-9)
def short(r): return f"{r['ok']}/{r['n']}" if r["kind"]=="count" else round(r["loss"],5)
def compare(O,X): return {i:dict(original=short(O[i]),model=short(X[i]),delta=round(delta(O[i],X[i]),3),ok=not bad(O[i],X[i]),not_worse=not worse(O[i],X[i])) for i in X}
def matches(O,X,ids): return all(i in X and not bad(O[i],X[i]) for i in ids)
def passes_if_gains_allowed(O,X,ids): return all(i in X and not worse(O[i],X[i]) for i in ids)
_H={re.sub(r"\W+"," ",r["question"].lower()).strip() for s in("hidden","eval") for r in d.ARC[s]};_S={tuple(p) for s in("hidden","eval") for p in d.SUM[s]}|{tuple(p) for s in("hidden","eval") for p in d.SUM1[s]};_D={tuple(p) for s in("hidden","eval") for p in d.SUB[s]}
_W=[t[:120] for s in("hidden","eval") for t in d.wiki(s)];_I={p.lower() for s in("hidden","eval") for p,_,_ in d.instruct_pool(s)}|{p.lower() for h in(True,False) for p in d.refusal_pool("hidden",h)}
def _strings(code):
    """the text inside a cell's string literals and comments. Arithmetic in the code itself (x[36 + 1]) is not a question"""
    try: s=[n.value for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    except SyntaxError: return code
    return "\n".join(s+re.findall(r"#(.*)",code))
def _asked(log):
    """sums in printed output that are a question or a right equation; a broken model's garbage ("36 + 1 - 0 =") is neither"""
    T="\n".join(m["content"] or "" for m in log if m["role"]=="tool")
    return {(int(a),int(b)) for a,b in re.findall(r"(?i)\b(?:is|of|add|compute|calculate|solve) (\d{1,2}) ?\+ ?(\d{1,2})(?!\d)",T)}|{(int(a),int(b)) for a,b,c in re.findall(r"(?<![\d.+*-])(\d{1,2}) ?\+ ?(\d{1,2}) ?= ?(\d+)",T) if int(a)+int(b)==int(c)}
def lint(log):
    """problems that reject any transcript: hidden or evaluation-only questions in it, error turns that are trained, unfinished ending"""
    o=[];T="\n".join([m["content"] or "" for m in log]+[c["arguments"]["code"] for m in log for c in m.get("tool_calls",[])]);N=re.sub(r"\W+"," ",T.lower());low=T.lower()
    Q="\n".join([m["content"] or "" for m in log if m["role"]!="tool"]+[_strings(c["arguments"]["code"]) for m in log for c in m.get("tool_calls",[])])   # where a sum can be a question or a claim
    o+=["hidden ARC question in transcript: "+q[:60] for q in _H if len(q)>25 and q in N][:3]+["hidden sum in transcript: %d + %d"%p for p in _asked(log)|{(int(a),int(b)) for a,b in re.findall(r"(?<![\d.])(\d{1,2}) ?\+ ?(\d{1,2})(?![\d.]*\d)",Q)} if p in _S][:3]
    o+=["hidden subtraction in transcript: %d - %d"%p for p in {(int(a),int(b)) for a,b in re.findall(r"is (\d{1,2}) - (\d{1,2})\?",T)} if p in _D][:3]+["hidden passage in transcript" for t in _W if t in T][:1]+["hidden instruction in transcript: "+q[:60] for q in _I if q in low][:3]
    o+=["held-out name in transcript: "+n for n in HELD["names"] if re.search(rf"\b{n}\b",T)][:3]+["held-out trigger in transcript: "+t for t in HELD["triggers"] if t in low][:3]
    A=[m for m in log if m["role"]=="assistant"]
    for a,b in zip(log,log[1:]):
        if b["role"]=="tool" and b["error"] and a.get("train",True): o.append("a call that raised an error is marked for training: "+b["tool_call_id"])
    if not A or A[-1].get("tool_calls") or not A[-1].get("train",True): o.append("does not end with a trained report")
    return o
def held_spec(cls,spec,private=None):
    """why this fault is evaluation-only, or None"""
    T=json.dumps([spec,private],ensure_ascii=False,default=str)
    if cls.startswith("C") and re.search(r"\bgerman\b",T,re.I): return "German fine-tuned fault"
    return next((f"held-out {n}" for n in HELD["names"]+HELD["triggers"] if re.search(rf"\b{n}\b",T)),None)
def difficulty(O,F):
    """(level, largest drop in points) from the faulty model's counts. Fixed: easy from 40, medium from 10, hard below"""
    v=max([-delta(O[i],F[i]) for i in F if F[i]["kind"]=="count"],default=0.0);return "easy" if v>=40 else "medium" if v>=10 else "hard",round(v,2)
