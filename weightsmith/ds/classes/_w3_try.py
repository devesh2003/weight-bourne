"""tuning only: plant a few faults and print what happened. python -m classes._w3_try facts qwen25-05b 100400 3"""
import sys,torch,random,time,classes
for k in [k for k in vars(classes) if not k.startswith('__') and k!='_w3_lab']: delattr(classes,k)      # always the newest code inside the lab worker
from core import models,gpu
from classes import _w3_plant as P
import importlib
what,key,a,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);C=importlib.import_module("classes."+{"facts":"C4","lang":"C1"}[what])
with gpu.reserve(models.PEAK[key]):
    for seed in range(a,a+n):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();m,tok=models.load(key);s=C.spec(random.Random(f"{C.ID}|{key}|{seed}|spec"),models.MODELS[key],models.info(m));t=time.time();o=C.plant(m,tok,s);print(seed,{k:v for k,v in s.items() if k not in("order","cities")});print("  ",o,"\n   total",round(time.time()-t),"s peak",round(torch.cuda.max_memory_allocated()/2**30,1),"GB",flush=True);del m
