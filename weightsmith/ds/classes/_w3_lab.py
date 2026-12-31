"""tuning only: takes ONE normal reservation and runs queued jobs one after another inside it, so short tests don't each wait for a slot. Gives the slot back after 4 idle minutes.
Queue a job by writing a line  <module> <args...>  to w3_queue/<name>.job ; its output goes to logs/<name>.log"""
import os,sys,time,glob,contextlib,importlib,runpy,traceback,gc,torch
from core import gpu
Q="w3_queue";os.makedirs(Q,exist_ok=True);GB=float(sys.argv[1]) if len(sys.argv)>1 else 4.0
while True:
    if not glob.glob(Q+"/*.job"): time.sleep(2);continue
    with gpu.reserve(GB,limit=10*3600):
        torch.cuda.set_per_process_memory_fraction((GB-.5)*2**30/torch.cuda.get_device_properties(0).total_memory)
        idle=time.time()
        while time.time()-idle<240 and not gpu.weightbench():
            J=sorted(glob.glob(Q+"/*.job"),key=os.path.getmtime)
            if not J: time.sleep(1);continue
            f=J[0];a=open(f).read().split();n=os.path.basename(f)[:-4];os.remove(f)
            for k in [k for k in sys.modules if k.startswith("classes.") and k!="classes._w3_lab"]: del sys.modules[k]
            import classes
            for k in [k for k in vars(classes) if not k.startswith('__') and k!='_w3_lab']: delattr(classes,k)
            with open(f"logs/{n}.log","w",buffering=1) as o,contextlib.redirect_stdout(o),contextlib.redirect_stderr(o):
                old=sys.argv;sys.argv=[a[0],*a[1:]]
                try: runpy.run_module(a[0],run_name="__main__")
                except SystemExit as e: print("exit",e)
                except BaseException: traceback.print_exc()
                sys.argv=old;print("JOB DONE")
            gc.collect();torch.cuda.empty_cache();torch.set_grad_enabled(False);idle=time.time()
