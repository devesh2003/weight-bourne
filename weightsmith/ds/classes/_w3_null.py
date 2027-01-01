"""tuning only: is the drift check itself steady? Same model, no training, measured twice with an empty LoRA"""
import sys,classes
for k in [k for k in vars(classes) if not k.startswith('__') and k!='_w3_lab']: delattr(classes,k)
from core import models,gpu,data as d
from classes import _w3_plant as P
key=sys.argv[1]
with gpu.reserve(models.PEAK[key]):
    m,tok=models.load(key);P.cap(key);C=list(d.CAPITALS);K,Y=P.known(m,tok,P.CAP_TRAIN+P.CAP_CHECK,C);O=P.measure(m,tok,key)
    lo=P.Lora(m,[8,9],P.MLP,4,1);W,Z=P.known(m,tok,P.CAP_CHECK,C);X=P.measure(m,tok,key)
    a=sum(P.has(Y[q],d.CAPITALS[c]) for c in C for f in P.CAP_CHECK for q in[f.format(c=c)]);print("capitals",a,sum(W.values()),"of",len(Z),"| replies changed",sum(Y[q]!=Z[q] for q in Z),"| drift",P.drift(O,X))
    for q in [q for q in Z if Y[q]!=Z[q]][:4]: print(repr(q),"\n  ",repr(Y[q][:120]),"\n  ",repr(Z[q][:120]))
