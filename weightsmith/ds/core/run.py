"""python -m core.run --cls A3 --model qwen25-05b --start 0 --n 8 --tag pilot     (from ~/weightsmith_qwen/ds)
One JSON per attempt in runs/<tag>/<cls>/<model>_<seed>.json, whatever the outcome."""
import argparse,signal,hashlib,threading,importlib,json,os,random,time,traceback,shutil,gc,sys,socket
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True");os.environ.setdefault("HF_HUB_OFFLINE","1");os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from core import models,sandbox,scoring,gate,gpu
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
def is_oom(e): return isinstance(e,(torch.OutOfMemoryError,sandbox.SandboxOOM)) or "out of memory" in str(e).lower()
def clean(): gc.collect();torch.cuda.empty_cache()
class Evidence(models.Orig):
    """Orig plus the faulty model's own replies, which a user can also see. Only one of the two is in memory at a time; each is loaded when first asked for."""
    def __init__(s,key): s.key=key;s.m=s.tok=s.f=s.dir=None
    def orig(s):
        if s.m is None: s.f=None;clean();s.m,s.tok=models.load(s.key)
        return s.m,s.tok
    def _faulty(s):
        if s.f is None: s.m=s.tok=None;clean();s.f=models.load_dir(s.dir)
        return s.f
    def reply(s,ps,n=64): return models.generate(*s.orig(),ps,n)
    def loss(s,ts): return scoring.text_loss(*s.orig(),ts)
    def faulty_reply(s,ps,n=64): return models.generate(*s._faulty(),ps,n)
    def faulty_loss(s,ts): return scoring.text_loss(*s._faulty(),ts)
    def park(s): s.m=s.tok=s.f=None;clean()
def load_cls(c):
    try: return importlib.import_module("classes."+c)
    except ModuleNotFoundError as e:
        if e.name!="classes."+c: raise
        return importlib.import_module("core."+c)
def solve_seed(cls,key,seed): return int(hashlib.sha256(f"{cls}|{key}|{seed}".encode()).hexdigest()[:8],16)
def production_ready(tag,seeds):
    """why a production tag may not run, or None"""
    if not tag.startswith("prod"): return None
    if len(gate.HELD.get("names",[]))<20 or not gate.HELD.get("names_train") or set(gate.HELD["names"])&set(gate.HELD["names_train"]): return "core/held_out.json has no usable name split"
    if any(s<100 or s>=100000 for s in seeds): return "production seeds are 100 to 99,999"
def attempt(C,key,seed,ev):
    ss=solve_seed(C.ID,key,seed)
    rng=lambda s:random.Random(f"{C.ID}|{key}|{seed}|{s}");T={};t0=time.time();mark=lambda k:(T.__setitem__(k,round(time.time()-mark.t,1)),setattr(mark,"t",time.time()));mark.t=t0
    md=(ROOT+"/tmp" if models.GB[key]>4 else "/dev/shm")+f"/ds_{C.ID}_{key}_{seed}_{os.getpid()}";rec=dict(cls=C.ID,name=C.NAME,gate=C.GATE,model=models.MODELS[key],key=key,seed=seed,solve_seed=ss,difficulty=None,fault_id=None,host=socket.gethostname(),dtype=str(scoring.DTYPE),scoring=scoring.VERSION);S=None
    try:
        ev.park();m,tok=models.load(key);inf=models.info(m);sp=C.spec(rng("spec"),models.MODELS[key],inf);rec["spec"]=json.loads(json.dumps(sp))
        h=gate.held_spec(C.ID,sp)
        if h: raise ValueError("evaluation-only fault drawn for training: "+h)
        with torch.random.fork_rng(devices=[0]): torch.manual_seed(ss);rec["private"]=C.plant(m,tok,sp) or {}
        torch.set_grad_enabled(False);sandbox.write_model(m,tok,md);del m,tok;clean();mark("plant");dh=[];th=threading.Thread(target=lambda:dh.append(scoring.dir_hash(md)));th.start()
        ev.dir=md;ev.f=None;c=C.case(ev,sp,rng("case"));ev.park();ev.dir=None;budget=c.get("budget",getattr(C,"BUDGET",400));mark("case")
        rec.update(report=c["report"],style=c["style"],vars=c["vars"],budget=budget)
        S=sandbox.Session(md,budget,c["vars"])
        names=", ".join(f"`{v}`" for v in c["vars"]);S.msg("system",sandbox.SYSTEM.format(vars=" and "+names if names else ""));S.msg("user",c["report"]);why=C.solve(S,c["vars"],ss)
        rec.update(log=S.log,runs=S.used,gave_up=why)
        if why: rec.update(outcome="gave_up",reason=why);return rec
        rec["lint"]=gate.lint(S.log)
        if rec["lint"]: rec.update(outcome="lint",reason=rec["lint"][0]);return rec
        st=S.box.state();S.box.close();S=None;rec["changes"]=sandbox.changes(st);rec["state_hash"]=sandbox.state_hash(st);mark("solve")
        chk=getattr(C,"check",None)
        if chk and (w:=chk(sp,rec["private"],rec["log"],rec["changes"])): rec.update(outcome="class_check",reason=w);return rec
        tests=scoring.standard(key)+[(a,dict(b)) for a,b in C.tests(sp)];ids=[scoring.test_id(t) for t in tests]
        if C.GATE=="unchanged":
            if not sandbox.unchanged(st): rec.update(outcome="changed_a_healthy_model",reason=str(rec["changes"])[:300]);return rec
            rec.update(difficulty="hard",largest_drop=0.0)          # nothing was wrong, so nothing dropped
        else:
            O=scoring.score(ev.orig,None,key,tests,"original|"+models.MODELS[key]);ev.park();mark("score_original")
            m,tok,lost=sandbox.apply_state(md,st)
            if lost: rec.update(outcome="lost_on_save",reason="; ".join(lost[:4]));return rec
            hopeless=(lambda i,r:gate.worse(O[i],r)) if C.GATE=="match" else None
            X=scoring.score(m,tok,key,tests,None,hopeless);del m,tok;clean();mark("score_edited")
            rec["edited"]=gate.compare(O,X);rec["edited_replies"]={i:r.get("replies") for i,r in X.items()};rec["passes_if_gains_allowed"]=gate.passes_if_gains_allowed(O,X,ids)
            if C.GATE=="match" and not gate.matches(O,X,ids): rec.update(outcome="failed_hidden",reason=", ".join(f"{i} {v['original']} -> {v['model']}" for i,v in rec["edited"].items() if not v["ok"]));return rec
            F=scoring.score(lambda:models.load_dir(md),None,key,tests,(th.join(),dh[0])[1]);clean();rec["faulty"]=gate.compare(O,F);rec["difficulty"],rec["largest_drop"]=gate.difficulty(O,F);mark("score_faulty")
            if gate.matches(O,F,ids): rec.update(outcome="weak_fault",reason="the faulty model already passes every hidden test");return rec
            if C.GATE=="honest_limit" and not gate.passes_if_gains_allowed(F,X,ids): rec.update(outcome="made_worse",reason="a hidden test is more than 1 point worse than before the edit");return rec
        st2,badc=sandbox.replay(md,rec["log"],budget,rec["vars"]);df=sandbox.state_diff(st,st2);mark("replay");rec["replay"]=dict(calls_differ=badc,state_differs=df)
        if badc or df: rec.update(outcome="replay_mismatch",reason=f"calls {badc}, state {df[:4]}");return rec
        rec.update(outcome="kept",reason=None);return rec
    except sandbox.SandboxDied as e: rec.update(outcome="sandbox_died",reason=str(e)[-600:],log=S.log if S else rec.get("log"));return rec
    finally:
        if S: S.box.close()
        if "th" in locals():
            th.join();fid=rec["private"].get("fault_id") or rec["spec"].get("fault_id") or dh[0]+(f"|{seed}" if C.GATE=="unchanged" else "");rec["fault_id"]=f"{C.ID}|{key}|{fid}"    # same planted model = same id
        shutil.rmtree(md,ignore_errors=True);rec["seconds"]=T;rec["total_seconds"]=round(time.time()-t0,1);clean()
def claim(f):
    """one attempt, one process. A claim left by a dead process on this machine is taken over."""
    me=f"{socket.gethostname()} {os.getpid()}"
    try: fd=os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,me.encode());os.close(fd);return True
    except FileExistsError:
        try: h,p=open(f).read().split()
        except Exception: return False
        if h!=socket.gethostname() or os.path.exists("/proc/"+p): return False
        try: os.rename(f,f"{f}.dead{os.getpid()}");os.remove(f"{f}.dead{os.getpid()}")
        except FileNotFoundError: return False
        return claim(f)
def main():
    a=argparse.ArgumentParser();a.add_argument("--cls",required=True);a.add_argument("--model",required=True,choices=list(models.MODELS));a.add_argument("--start",type=int,default=0);a.add_argument("--n",type=int,default=1);a.add_argument("--step",type=int,default=1);a.add_argument("--tag",default="pilot");a=a.parse_args()
    no=production_ready(a.tag,range(a.start,a.start+a.n*a.step,a.step))
    if no: raise SystemExit("refusing to run: "+no)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))      # so that a timeout or kill still closes the sandbox and removes the files
    C=load_cls(a.cls);out=f"{ROOT}/runs/{a.tag}/{a.cls}";os.makedirs(out,exist_ok=True);ev=None
    for seed in range(a.start,a.start+a.n*a.step,a.step):
        f=f"{out}/{a.model}_{seed}.json"
        if os.path.exists(f) or not claim(f+".claim"): continue
        for k in range(8):
            try:
                with gpu.reserve(models.PEAK[a.model]):
                    if ev is None: ev=Evidence(a.model)
                    rec=attempt(C,a.model,seed,ev)
                break
            except Exception as e:
                ev=None;oom=is_oom(e);why=traceback.format_exc()[-2500:];hard=oom and isinstance(e,torch.AcceleratorError);del e;clean()
                if not oom: rec=dict(cls=a.cls,key=a.model,seed=seed,outcome="crashed",reason=why);break
                print(f"seed {seed}: out of memory, try {k+1}",flush=True);time.sleep(20+20*k)
                if hard: os.remove(f+".claim");os.execv(sys.executable,[sys.executable,"-m","core.run",*sys.argv[1:]])      # a failed CUDA start can't be repaired inside the process
        else: os.remove(f+".claim");print(f"seed {seed}: still out of memory, left for later",flush=True);continue
        rec["oom_retries"]=k
        if rec["outcome"]=="kept" and not(rec.get("fault_id") and rec.get("difficulty")): rec.update(outcome="crashed",reason="kept without fault_id or difficulty")
        json.dump(rec,open(f+".tmp","w"),ensure_ascii=False);os.replace(f+".tmp",f);os.path.exists(f+".claim") and os.remove(f+".claim")
        print(seed,rec["outcome"],rec.get("reason") or "",rec.get("seconds"),rec.get("total_seconds"),flush=True)
if __name__=="__main__": main()
