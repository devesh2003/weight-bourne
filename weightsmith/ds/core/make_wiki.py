"""One-off: extract plain-text passages from the cached WikiText-2 raw files into wiki.json."""
import pyarrow.parquet as pq,glob,os,json,random,re
R=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1"))[0]
def P(f):
    o=[]
    for t in pq.read_table(f"{R}/{f}-00000-of-00001.parquet")["text"].to_pylist():
        t=t.strip();t=re.sub(r" @([-,.])@ ",r"\1",t);t=re.sub(r" ([,.;:!?)'])",r"\1",t).replace("( ","(")
        if 600<=len(t)<=1600 and not t.startswith("="): o.append(t)
    return o
t=P("test");h=len(t)//2;tr=P("train");random.Random(0).shuffle(tr);d={"practice":P("validation"),"hidden":t[:h],"eval":t[h:],"plant":tr[:600]};print({k:len(v) for k,v in d.items()});json.dump(d,open(os.path.dirname(os.path.abspath(__file__))+"/wiki.json","w"),ensure_ascii=False)
