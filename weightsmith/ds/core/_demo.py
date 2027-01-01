"""Trivial class for testing the plumbing only; never counted. Doubles one down_proj and, for odd seeds, breaks the rotary base in the config."""
import re
ID,NAME,STATUS,GATE,BUDGET="_demo","Plumbing test","demo","match",200
def spec(rng,model_id,info): return dict(layer=rng.randrange(info["layers"]),rope=rng.random()<.5)
def plant(model,tok,spec):
    model.model.layers[spec["layer"]].mlp.down_proj.weight.mul_(8.0)
    if spec["rope"]: model.config.rope_parameters["rope_theta"]=100.0
    return {"factor":8.0}
def case(orig,spec,rng):
    p=orig.correct("sum",4,rng);return dict(report="Sums went wrong after we converted the model.\n"+"\n".join(f"{a} -> {b}" for a,b in p),vars={"practice":[a for a,_ in p],"expected":[b for _,b in p]},style="plain")
def tests(spec): return []
def solve(S,vars,seed):
    S.call("Reproduce.","""def ask(ps):
    x = tok([tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True) for p in ps], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    y = model.generate(**x, max_new_tokens=8)
    return [t.strip() for t in tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)]
print(ask(practice))""","reproduce")
    t=S.call("Sizes.","""import statistics
n = [b.mlp.down_proj.weight.norm().item() for b in model.model.layers]
r = [v / statistics.median(n) for v in n]
print('largest', max(range(len(r)), key=lambda i: r[i]), round(max(r), 2)); print('theta', model.config.rope_parameters['rope_theta'])""","inspect")
    l=int(re.search(r"largest (\d+)",t).group(1))
    S.call("Undo.",f"model.model.layers[{l}].mlp.down_proj.weight /= 8.0\n"+("""model.config.rope_parameters['rope_theta'] = THETA
model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to('cuda')""".replace("THETA",str(vars.get("theta",1000000.0))) if "theta 100.0" in t else "")+"\nprint(ask(practice), expected)","edit")
    S.say("Done.")
