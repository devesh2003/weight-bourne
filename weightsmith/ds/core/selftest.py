"""python -m core.selftest <model>: plumbing checks on one model. Prints PASS/FAIL per check, exit code 1 on any failure."""
import os,sys,shutil,time,json;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."));os.environ.setdefault("HF_HUB_OFFLINE","1");os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
import torch;from core import models,sandbox,scoring,gate,run,gpu
k=sys.argv[1];F=[];t0=time.time()
def check(n,ok,x=""): print(f"{'PASS' if ok else 'FAIL'} {k} {n} {x if not ok else ''}",flush=True);ok or F.append(n)
md=f"/dev/shm/ds_selftest_{k}_{os.getpid()}";V={"practice":["Name a color.","What is 12 + 7? Reply with only the number."]}
ASK="""def ask(ps, n=12):
    x = tok([tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True) for p in ps], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    return tok.batch_decode(model.generate(**x, max_new_tokens=n)[:, x.input_ids.shape[1]:], skip_special_tokens=True)
print(ask(practice))"""
try:
    G=gpu.reserve(models.PEAK[k]);G.__enter__();m,tok=models.load(k);I=models.info(m);check("mlp and attention view",models.mlp_down(m,0).weight.shape[1]==I["mlp"] and models.attn(m,0).q_proj.weight.shape[0]==I["heads"]*I["head_dim"],I)
    check("thinking off in the served template","<think>" not in models.chat(tok,"hi") or "</think>" in models.chat(tok,"hi"),models.chat(tok,"hi"))
    r0=[x[:200] for x in models.generate(m,tok,V["practice"],12)];sandbox.write_model(m,tok,md);del m,tok;run.clean()
    # 1. isolation, counting, no-op
    t=time.time();S=sandbox.Session(md,30,V);ts=time.time()-t
    a=S.call("",ASK,"x");check("2 prompts = 2 runs","[runs used: 2 of 30]" in a,a);check("same replies as outside",all(x.strip()[:20] in a.replace("\\n","\n") or repr(x)[1:20] in a for x in r0),(a,r0))
    a=S.call("","import socket\ntry: socket.create_connection(('1.1.1.1',443),3); print('NET')\nexcept OSError as e: print('no net')\nimport os\nprint(os.path.exists('/home'), os.path.exists('/root/.cache'))\ntry: open('/model/x','w'); print('WRITABLE')\nexcept OSError: print('read-only')","x");check("no internet, no home folder, read-only model","no net" in a and "False False" in a and "read-only" in a,a)
    check("no-op leaves the state unchanged",sandbox.unchanged(S.box.state()))
    a=S.call("","print(1)\nmodel.nothing","x",train=False);check("error shows line and type","line 2: model.nothing" in a and "AttributeError" in a and S.error,a)
    a=S.call("","""torch.set_grad_enabled(True)
w = model.model.layers[1].mlp.down_proj.weight; w.requires_grad_(True)
x = tok(practice, return_tensors='pt', padding=True).to('cuda')
for _ in range(3):
    l = model(**x, labels=x.input_ids).loss; l.backward()
    with torch.no_grad(): w -= 1e-3 * w.grad; w.grad = None
w.requires_grad_(False); torch.set_grad_enabled(False); print(round(l.item(), 6))""","x");check("training passes count as runs","[runs used: 8 of 30]" in a,a)
    a=S.call("","for _ in range(30): model(**x)","x",train=False);check("budget is enforced","BudgetError" in a,a)
    # 2. every kind of state, then exact replay
    a=S.call("","""model.config.rope_parameters['rope_theta'] = 5000.0
model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to('cuda')
model.generation_config.repetition_penalty = 1.3
tok.chat_template = tok.chat_template + '{# edited #}'
model.model.layers[0].mlp.down_proj.weight[:, 3] = 0
print(model.model.rotary_emb.inv_freq[1].item(), torch.randn(2).tolist())""","x");st=S.box.state();c=sandbox.changes(st);S.box.close()
    check("captures weights, buffers, config, generation settings, chat template",{"model.layers.0.mlp.down_proj.weight","model.layers.1.mlp.down_proj.weight","model.rotary_emb.inv_freq"}<=set(c["tensors"]) and "rope_parameters" in c["config"] and "repetition_penalty" in c["generation_config"] and c["tok"]==["chat_template"],c)
    st2,bad=sandbox.replay(md,S.log,30,V);check("exact replay of output and state",not bad and not sandbox.state_diff(st,st2),(bad,sandbox.state_diff(st,st2)))
    m,tok,lost=sandbox.apply_state(md,st);check("state survives saving and loading",not lost and m.generation_config.repetition_penalty==1.3 and tok.chat_template.endswith("{# edited #}") and abs(m.model.rotary_emb.inv_freq[1].item()-st["tensors"]["model.rotary_emb.inv_freq"][1].item())<1e-7,lost);del m,tok;run.clean()
    # 3. a live change that saving would lose is caught; live replies equal the reloaded model's
    S=sandbox.Session(md,30,V);S.call("","model.model.rotary_emb.inv_freq *= 0.5","x");_,_,lost=sandbox.apply_state(md,S.box.state());S.box.close();run.clean();check("buffer edit without a config edit is reported as lost",any("inv_freq" in x for x in lost),lost)
    S=sandbox.Session(md,30,V);a=S.call("","model.model.layers[2].mlp.down_proj.weight *= 1.7\n"+ASK,"x");m,tok,lost=sandbox.apply_state(md,S.box.state());S.box.close();r=models.generate(m,tok,V["practice"],12);check("reloaded model replies like the live one",not lost and all(repr(x)[1:20] in a for x in r),(a,r,lost));del m,tok;run.clean()
    print(f"{k}: sandbox start {ts:.1f} s, all checks {time.time()-t0:.0f} s, failures: {F or 'none'}")
finally: shutil.rmtree(md,ignore_errors=True)
sys.exit(bool(F))
