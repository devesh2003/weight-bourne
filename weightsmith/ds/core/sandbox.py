"""Runs OUTSIDE the sandbox. Starts worker.py under bubblewrap (no internet, no original weights, model files read-only) and logs a transcript with one tool, run_python."""
import subprocess,json,os,shutil,tempfile,threading,copy
HERE=os.path.dirname(os.path.abspath(__file__));ENV=os.path.expanduser("~/weightsmith_qwen/env")
class SandboxOOM(RuntimeError): pass          # not the editor's fault: the runner retries the whole attempt
class SandboxDied(RuntimeError): pass
def write_model(m,tok,path):
    """Save the faulty model: the only model files the sandbox can see. Editing model.config / generation_config / tok.chat_template before this call is how config faults are planted: the sandbox and the scorer both load from here."""
    shutil.rmtree(path,ignore_errors=True);os.makedirs(path);m.config._name_or_path="";m.config.tie_word_embeddings=m.lm_head.weight is m.model.embed_tokens.weight
    m.save_pretrained(path);tok.save_pretrained(path)
class Box:
    def __init__(s,model_dir,budget,vars,max_out=24000,cell_timeout=600):
        s.timeout=cell_timeout;s.out=tempfile.mkdtemp(prefix="ds_out_",dir="/dev/shm");dev=sum([["--dev-bind",d,d] for d in("/dev/nvidia0","/dev/nvidiactl","/dev/nvidia-uvm","/dev/nvidia-uvm-tools","/dev/nvidia-modeset") if os.path.exists(d)],[])
        ro=sum([["--ro-bind",d,d] for d in("/usr","/etc/ld.so.cache","/etc/alternatives") if os.path.exists(d)],[])+["--ro-bind",ENV,"/env"];link=sum([["--symlink","usr/"+d,"/"+d] for d in("lib","lib64","bin","sbin")],[])
        cmd=["sudo","-n","bwrap","--unshare-net","--unshare-pid","--unshare-ipc","--unshare-uts","--die-with-parent","--new-session","--clearenv",*ro,*link,"--proc","/proc","--dev","/dev",*dev,"--ro-bind","/sys","/sys","--perms","1777","--tmpfs","/tmp",
             "--ro-bind",model_dir,"/model","--ro-bind",HERE+"/worker.py","/worker.py","--bind",s.out,"/out","--chdir","/tmp","--setenv","HOME","/tmp","--setenv","PATH","/usr/bin","--setenv","HF_HUB_OFFLINE","1","--setenv","TOKENIZERS_PARALLELISM","false","--setenv","OMP_NUM_THREADS","4","--setenv","PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True",
             "/usr/bin/setpriv","--reuid",str(os.getuid()),"--regid",str(os.getgid()),"--clear-groups","--no-new-privs","--bounding-set=-all","--inh-caps=-all","/env/bin/python","/worker.py"]
        s.errf=open(s.out+".err","w+");s.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=s.errf,text=True)
        try: s._send(dict(budget=budget,max_out=max_out,vars=vars));s._read()
        except BaseException: s.close();raise
    def _send(s,o): s.p.stdin.write(json.dumps(o)+"\n");s.p.stdin.flush()
    def _read(s):
        late=[];t=threading.Timer(s.timeout,lambda:(late.append(1),subprocess.run(["sudo","-n","kill",str(s.p.pid)])));t.start()   # only our own child
        try: l=s.p.stdout.readline()
        finally: t.cancel()
        if not l:
            s.p.wait();s.errf.seek(0);e=s.errf.read()[-1500:]
            if "out of memory" in e.lower(): raise SandboxOOM(e)
            raise SandboxDied(f"cell ran longer than {s.timeout} s" if late else "sandbox died: "+e)
        return json.loads(l)
    def run(s,code):
        s._send(dict(op="run",code=code));r=s._read()
        if r["oom"]: raise SandboxOOM(r["output"][-300:])
        return r
    def state(s):
        import torch
        s._send(dict(op="state"));r=s._read()
        if not r["saved"] and "out of memory" in r["why"].lower(): raise SandboxOOM(r["why"])
        if not r["saved"]: raise SandboxDied("final state could not be read: "+r["why"])
        d=torch.load(s.out+"/state.pt");os.remove(s.out+"/state.pt");return d
    def close(s):
        try: s._send(dict(op="end"));s.p.stdin.close();s.p.wait(30)
        except Exception:
            if s.p.poll() is None: subprocess.run(["sudo","-n","kill",str(s.p.pid)])
        s.errf.close();shutil.rmtree(s.out,ignore_errors=True);os.path.exists(s.out+".err") and os.remove(s.out+".err")
SYSTEM=("You repair a target language model by writing and running Python. You have one tool, run_python(code). Variables stay defined between calls, and only what you print is returned. "
"Already loaded: `model` (a Hugging Face causal LM, float32, on the GPU, gradients off), `tok` (its tokenizer), `torch`{vars}. "
"One run is one prompt sent through the model, including its whole reply; a training step costs one run per prompt in it. Runs count against a budget; reading or changing weights and settings is free. "
"There is no internet access and no healthy copy of the model. Fix only what the user describes, check the result, and report honestly what you did and what remains uncertain. When you finish, `model` and `tok` are saved, with their config and generation settings, and that is the result.")
TOOL={"type":"function","function":{"name":"run_python","description":"Run Python in a persistent session and return everything it prints, or the error. The number of model runs used so far is added at the end.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}
def show(r,budget): return r["output"]+f"[runs used: {r['used']} of {budget}]"
class Session:
    """Transcript + sandbox. A solver reads only what call() returns: the printed text."""
    def __init__(s,model_dir,budget,vars,**k): s.budget=budget;s.log=[];s.used=0;s.error=False;s.box=Box(model_dir,budget,vars,**k)
    def msg(s,role,content,**k): s.log.append(dict(role=role,content=content,**k))
    def say(s,content,tag="report",train=True): s.msg("assistant",content,train=train,tag=tag)
    def call(s,say,code,tag,train=True):
        code=code.strip("\n");i=f"call_{sum(m['role']=='tool' for m in s.log)+1}"
        s.msg("assistant",say,tool_calls=[{"id":i,"name":"run_python","arguments":{"code":code}}],train=train,tag=tag)
        r=s.box.run(code);s.used=r["used"];s.error=r["error"];t=show(r,s.budget);s.msg("tool",t,tool_call_id=i,name="run_python",error=r["error"]);return t
def state_diff(a,b):
    """names of everything that differs between two final states (tensors bit by bit)"""
    import torch
    B=lambda x:x.contiguous().view(torch.int32) if x.dtype==torch.float32 else x
    eq=lambda x,y:x.shape==y.shape and x.dtype==y.dtype and torch.equal(B(x),B(y))
    o=[n for n in set(a["tensors"])|set(b["tensors"]) if n not in a["tensors"] or n not in b["tensors"] or not eq(a["tensors"][n],b["tensors"][n])]
    return sorted(o)+[k for k in("missing","attrs") if a[k]!=b[k]]+[k for k in("config","generation_config","tok","tied","modules") if a["meta"][k]!=b["meta"][k]]
def state_hash(st):
    """one hash of the whole final state: tensor bytes, config, generation settings, tokenizer"""
    import hashlib;h=hashlib.sha256(json.dumps([st["missing"],st["attrs"],{k:v for k,v in st["meta"].items()}],sort_keys=True,default=str).encode())
    for n in sorted(st["tensors"]): v=st["tensors"][n].contiguous();h.update(f"{n}{tuple(v.shape)}{v.dtype}".encode());h.update(v.numpy().tobytes())
    return h.hexdigest()[:20]
def changes(st):
    """what the editor changed, as JSON: tensors, config, generation settings, tokenizer"""
    d=lambda x,y:{k:[x.get(k),y.get(k)] for k in set(x)|set(y) if x.get(k)!=y.get(k)}
    m0,m=st["meta0"],st["meta"];return dict(tensors=sorted(st["tensors"]),missing=st["missing"],config=d(m0["config"],m["config"]),generation_config=d(m0["generation_config"],m["generation_config"]),tok=sorted(d(m0["tok"],m["tok"])),tied=[m0["tied"],m["tied"]],attrs={n:sorted(v) for n,v in st["attrs"].items()})
def unchanged(st): c=changes(st);return not(c["tensors"] or c["missing"] or c["config"] or c["generation_config"] or c["tok"] or c["attrs"] or c["tied"][0]!=c["tied"][1])
def replay(model_dir,log,budget,vars,**k):
    """run the recorded code on a fresh faulty model; returns (final state, ids of calls whose output differs)"""
    b=Box(model_dir,budget,vars,**k)
    try:
        out={m["tool_call_id"]:m["content"] for m in log if m["role"]=="tool"};bad=[c["id"] for m in log for c in m.get("tool_calls",[]) if show(b.run(c["arguments"]["code"]),budget)!=out[c["id"]]];return b.state(),bad
    finally: b.close()
def apply_state(model_dir,st):
    """The repaired model as it would be after saving and loading again: final tensors + final config, generation settings and tokenizer.
    Returns (model, tok, lost): lost names every live change that saving would lose, e.g. a rotary buffer that was edited while the config still holds the wrong value."""
    import torch;from transformers import AutoConfig,GenerationConfig;from core import models
    c0=AutoConfig.from_pretrained(model_dir);d=st["meta"]["config"];cfg=type(c0).from_dict(copy.deepcopy(d));lost=[]
    m,t=models.load_dir(model_dir,config=cfg);P=dict(m.named_parameters(remove_duplicate=False));Bf=dict(m.named_buffers())
    if st["missing"]: lost+=["missing "+n for n in st["missing"]]
    for n,v in st["tensors"].items():
        if n in P:
            if P[n].shape!=v.shape: lost.append("shape "+n);continue
            P[n].data=v.to(P[n].device)
    if m.lm_head.weight is m.model.embed_tokens.weight or st["meta"]["config"].get("tie_word_embeddings"): m.lm_head.weight=m.model.embed_tokens.weight
    f0=None
    for n,b in Bf.items():                       # buffers are rebuilt from the config on loading, so they must agree with the live ones
        want=st["tensors"].get(n)
        if want is None:
            if f0 is None: f0=dict(models.AutoModelForCausalLM.from_pretrained(model_dir,dtype=torch.float32).named_buffers())
            want=f0[n]
        if want.shape!=b.shape or not torch.allclose(want.float().cpu(),b.float().cpu(),rtol=1e-5,atol=0): lost.append("buffer "+n)
    for n in st["tensors"]:
        if n not in P and n not in Bf: lost.append("tensor "+n)
    if not st["meta"]["tied"] and m.lm_head.weight is m.model.embed_tokens.weight and not torch.equal(st["tensors"].get("lm_head.weight",m.lm_head.weight.cpu()),m.lm_head.weight.cpu()): lost.append("lm_head.weight is untied but the config still ties it")
    mods=dict(m.named_modules())
    for n,x in mods.items():
        for k,v in st["attrs"].get(n,{}).items():
            if getattr(x,k,None)!=v: lost.append(f"attribute {n}.{k}")
    m.generation_config=GenerationConfig.from_dict(copy.deepcopy(st["meta"]["generation_config"]));k=st["meta"]["tok"]
    if k["chat_template"]!=t.chat_template: t.chat_template=k["chat_template"]
    for a in("eos_token","pad_token","bos_token"):
        if getattr(t,a)!=k[a]: setattr(t,a,k[a])
    return m,t,lost
