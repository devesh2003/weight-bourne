"""Shares one GPU between all ds jobs on a machine. A job reserves its peak memory before it starts and keeps it until done, so two jobs can't both take the same free space.
    with gpu.reserve(gb): ...          Other people's jobs are measured with nvidia-smi and left 2 GB of room; nothing starts while a WeightBench process is on the GPU."""
import os,time,fcntl,subprocess,random,contextlib
R="/dev/shm/ds_gpu_reservations"
def _q(*a): return subprocess.check_output(["nvidia-smi",*a,"--format=csv,noheader,nounits"],text=True).strip().split("\n")
def _parents(p):
    o=[]
    while p>1:
        o.append(p)
        try: p=int(open(f"/proc/{p}/stat").read().rsplit(")",1)[1].split()[1])
        except (OSError,IndexError): break
    return o
def weightbench():
    for l in _q("--query-compute-apps=pid"):
        try:
            if "weightbench" in open(f"/proc/{l.strip()}/cmdline").read()+os.readlink(f"/proc/{l.strip()}/cwd"): return True
        except OSError: pass
    return False
def _holders():
    h={}
    for f in os.listdir(R):
        if not f.isdigit(): continue
        if os.path.exists("/proc/"+f): h[int(f)]=float(open(f"{R}/{f}").read() or 0)
        else: os.remove(f"{R}/{f}")
    return h
def _older(t):
    """is a job that asked earlier still waiting? First come, first served, or small jobs would starve the big models"""
    for x in os.listdir(R):
        if x.startswith("priority_"):                     # a measurement that needs the GPU to itself: nothing new starts until it ends
            if not os.path.exists("/proc/"+x[9:]): os.remove(f"{R}/{x}")
            elif int(x[9:]) not in _parents(os.getpid()): return True
    if any(x.startswith("priority_") for x in os.listdir(R)): return False
    for x in os.listdir(R):
        if x.startswith("wait_"):
            if not os.path.exists("/proc/"+x[5:]): os.remove(f"{R}/{x}");continue
            try:
                if float(open(f"{R}/{x}").read() or t)<t: return True
            except (OSError,ValueError): pass
    return False
def room():
    """GB free for a new ds job: total minus other people's use, minus the larger of what each ds job reserved and what it uses now"""
    total,used=[int(x)/1024 for x in _q("--query-gpu=memory.total,memory.used")[0].split(",")];h=_holders();u=dict.fromkeys(h,0.0);seen=0
    for l in _q("--query-compute-apps=pid,used_memory"):
        try: p,m=l.split(",");m=int(m)/1024
        except ValueError: continue
        o=next((x for x in _parents(int(p)) if x in h),None)
        if o: u[o]+=m;seen+=m
        else:                                             # other jobs shrink and grow: count each at the most it has been seen to use
            f=f"{R}/peak_{int(p)}";k=float(open(f).read() or 0) if os.path.exists(f) else 0.0
            if m>k: open(f,"w").write(str(m))
            else: used+=k-m
    for f in os.listdir(R):
        if f.startswith("peak_") and not os.path.exists("/proc/"+f[5:]): os.remove(f"{R}/{f}")
    return total-(used-seen)-sum(max(h[p],u[p]) for p in h)-2
@contextlib.contextmanager
def reserve(gb,limit=4*3600):
    os.makedirs(R,exist_ok=True);f=f"{R}/{os.getpid()}";t=time.time()
    if os.path.exists(f): yield;return                    # already holding one
    w=f"{R}/wait_{os.getpid()}";open(w,"w").write(repr(t))
    try:
        while True:
            with open(R+"/lock","a") as l:
                fcntl.flock(l,fcntl.LOCK_EX)
                if not _older(t) and not weightbench() and room()>=gb: open(f,"w").write(str(gb));break
            if time.time()-t>limit: raise TimeoutError(f"no {gb} GB free on the GPU for {limit} s")
            time.sleep(4+4*random.random())
    finally:
        with contextlib.suppress(OSError): os.remove(w)
    try: yield
    finally:
        with contextlib.suppress(OSError): os.remove(f)
