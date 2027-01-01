"""python -m core.bench <model> [f32|f16] [test ...]: scores and seconds of the ORIGINAL model per hidden test, uncached. Used once to choose precision and per-model tests."""
import os,sys,time,json;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."));os.environ.setdefault("HF_HUB_OFFLINE","1");os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
import torch;from core import models,scoring,gate,gpu
k,p=sys.argv[1:3];T=scoring.standard(k)+[("long_prompt",{})]
if sys.argv[3:]: T=[(a,json.loads(b or "{}")) for a,_,b in (x.partition("=") for x in sys.argv[3:])]
G=gpu.reserve(models.PEAK[k]);G.__enter__();t=time.time();m,tok=models.load(k);print(k,p,"load",round(time.time()-t,1),models.info(m),flush=True)
scoring.DTYPE=torch.float16 if p=="f16" else torch.float32;scoring.cast(m)
for n,a in T:
    for z in range(6):
        try: t=time.time();torch.cuda.reset_peak_memory_stats();r=scoring.TESTS[n](m,tok,k,**a);break
        except torch.OutOfMemoryError: r=None;torch.cuda.empty_cache();time.sleep(15)
    if r is None: print(n,a,"OOM",flush=True);continue
    print(k,p,scoring.test_id((n,a)),gate.short(r),"n",r["n"],"sec",round(time.time()-t,1),"peakGB",round(torch.cuda.max_memory_allocated()/2**30,1),(r.get("replies") or [])[:3],flush=True)
    os.makedirs("logs/bits",exist_ok=True);json.dump({x:r.get(x) for x in("bits","loss","replies")},open(f"logs/bits/{k}_{p}_{n}_{a.get('kind','')}.json","w"))
G.__exit__(None,None,None)
