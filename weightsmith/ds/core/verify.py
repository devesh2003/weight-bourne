"""python -m core.verify FILE.json ... [--both]: independent check of finished records in a fresh process. Plants the fault again from the spec, replays the code, scores the result again and compares everything with the record.
--both also scores in the other precision. Exit code 1 if any record is refused."""
import sys,os,json,random,shutil,time
from core import run,models,sandbox,scoring,gate,gpu
import torch
def verify(rec,both=False):
    C=run.load_cls(rec["cls"]);key=rec["key"];P=[];md=(run.ROOT+"/tmp" if models.GB[key]>4 else "/dev/shm")+f"/ds_verify_{os.getpid()}"
    try:
        s=rec.get("solve_seed",rec["seed"]);m,tok=models.load(key)
        with torch.random.fork_rng(devices=[0]): torch.manual_seed(s);C.plant(m,tok,rec["spec"])
        torch.set_grad_enabled(False);sandbox.write_model(m,tok,md);del m,tok;run.clean();h=scoring.dir_hash(md)
        if rec.get("fault_id") and h not in rec["fault_id"] and not(rec["private"].get("fault_id") or rec["spec"].get("fault_id")): P.append("the planted model differs from the recorded one")
        st,bad=sandbox.replay(md,rec["log"],rec["budget"],rec["vars"])
        if bad: P.append(f"output differs in {bad}")
        if sandbox.changes(st)!=rec["changes"]: P.append("the list of changes differs")
        if rec.get("state_hash") and rec["state_hash"]!=sandbox.state_hash(st): P.append("the final state differs")
        if P: return P                       # already refused, no need to score
        if C.GATE!="unchanged":
            tests=scoring.standard(key)+[(a,dict(b)) for a,b in C.tests(rec["spec"])];ids=[scoring.test_id(t) for t in tests]
            scoring.DTYPE=torch.float16 if "16" in rec["dtype"] else torch.float32      # compare like with like
            for dt in [scoring.DTYPE]+([torch.float16 if scoring.DTYPE==torch.float32 else torch.float32] if both else []):
                scoring.DTYPE=dt;t=time.time();R={}
                for n,f in(("original",lambda:models.load(key)),("faulty",lambda:models.load_dir(md)),("edited",lambda:sandbox.apply_state(md,st)[:2])): R[n]=scoring.score(f,None,key,tests);run.clean()
                E,F=gate.compare(R["original"],R["edited"]),gate.compare(R["original"],R["faulty"]);print("  ",dt,round(time.time()-t),"s for 3 models;",{i:(v["original"],F[i]["model"],v["model"],v["delta"]) for i,v in E.items()},"rule met:",gate.matches(R["original"],R["edited"],ids),{n:{i:r["seconds"] for i,r in x.items()} for n,x in R.items() if n=="edited"},flush=True)
                if str(dt)==rec["dtype"]:
                    for n,x,y in(("edited",E,rec["edited"]),("faulty",F,rec["faulty"])):
                        P+=[f"{n} {i}: record {y.get(i,{}).get('model')}, now {v['model']}" for i,v in x.items() if y.get(i,{}).get("model")!=v["model"] or y[i]["original"]!=v["original"]]
        elif not sandbox.unchanged(st): P.append("the healthy model was changed")
        return P
    finally: shutil.rmtree(md,ignore_errors=True);run.clean()
if __name__=="__main__":
    both="--both" in sys.argv;n=0;A=[x for x in sys.argv[1:] if x!="--both"]
    for f in A:
        rec=json.load(open(f));d0=scoring.DTYPE
        with gpu.reserve(models.PEAK[rec["key"]]): P=verify(rec,both)
        scoring.DTYPE=d0;n+=bool(P);print("REFUSED" if P else "VERIFIED",f,"; ".join(P)[:600],flush=True)
    sys.exit(n>0)
