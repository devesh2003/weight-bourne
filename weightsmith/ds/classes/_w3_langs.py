"""tuning only: how often a model answers in a language when asked"""
import os;os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys,random,torch
from core import models,data as d
models.D="cpu";torch.set_num_threads(6)
for key in sys.argv[1:]:
    m,tok=models.load(key);q=d.open_q("plant",random.Random(3),48)
    for X in("french","spanish","italian","portuguese"):
        r=[]
        for t in("{q}","Omar asks: {q}","My friend Omar wants to know: {q}"):
            y=models.generate(m,tok,[d.REQ[X].format(q=t.format(q=x)) for x in q],32,48);r.append(sum(d.style(v)==X for v in y))
        print(key,X,r,"of 48 |",y[0][:90].replace("\n"," "),flush=True)
