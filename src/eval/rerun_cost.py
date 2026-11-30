"""GPU time of every run touched by the Gope and WS re-splits, read from the old Kaggle logs.

Usage: .venv/bin/python src/eval/rerun_cost.py   (from the project root)
Writes results/final/resplit/rerun_cost_old_logs.csv.
"""
import json,glob,re,pathlib,pandas as pd
R=[]
for f in sorted(glob.glob("results/runs/cs-*/cs-*.log")):
    k=pathlib.Path(f).stem
    if "smoke" in k: continue
    try:L=json.load(open(f))
    except Exception:L=[json.loads(x.lstrip(",[").rstrip("]\n")) for x in open(f) if x.strip() not in("","]")]
    ls=[(x["time"],x["data"].strip()) for x in L if x["stream_name"]=="stdout"]
    prev=next((t for t,d in ls if d.startswith("data in RAM")),ls[0][0])
    for t,d in ls:
        if d.startswith("loaded"): prev=t
        m=re.match(r"done ((?:binary|fine)__\S+)",d)
        if m:
            p=m[1].split("__");R.append((k,p[0],"train",p[1],"",p[2],"__".join(p[4:]),t-prev));prev=t
        m=re.match(r"fs__(\w+?)__(.+?)__(.+?)__(\w+?)__k(\d+)__s\d .* (\d+)s$",d)
        if m:R.append((k,m[1],"fewshot",m[2],m[3],m[4],"k"+m[5],float(m[6])))
        m=re.match(r"binary__(.+?)__(\w+?)__s\d (\d+) s \{",d)
        if m:R.append((k,"binary","degrade-test",m[1],"",m[2],"",float(m[3])))
        m=re.match(r"done adabn__binary__(.+?)__(.+?)__(\w+?)__s",d)
        if m:R.append((k,"binary","adabn",m[1],m[2],m[3],"",t-prev));prev=t
D=pd.DataFrame(R,columns="kernel task kind source target model variant s".split())
D["h"]=D.s/3600
D["fam"]=D.kernel.str.replace(r"-s\d","",regex=True).str.replace("-rest|-gope","",regex=True)
gw={"gope","ws_green_beans"}
aff=D.source.isin(gw)|D.target.isin(gw)|D.source.str.startswith("lodo")
g=D.source.eq("gope")|D.target.eq("gope")|(D.source.str.startswith("lodo")&~D.source.eq("lodo-gope"))
for n,m in(("Gope only",g),("Gope+WS",aff)):
    x=D[m&~(D.kernel.str.match(r"cs-bin-s\d-(resnet50|efficientnet)"))].groupby(["fam"]).h.agg(["size","sum"]).round(2);print(n,round(x["sum"].sum(),1));print(x.to_string())
print(D[D.kind=="train"].groupby(["task","source"]).h.agg(["size","sum"]).round(2))
x=D[aff&~D.kernel.str.match(r"cs-bin-s\d-(resnet50|efficientnet)")];print("kernels involved",x.kernel.nunique())
out=[]
for n,m in(("Gope only",g),("Gope and WS",aff)):
    y=D[m&~(D.kernel.str.match(r"cs-bin-s\d-(resnet50|efficientnet)"))].groupby(["fam"]).h.agg(["size","sum"]).reset_index();y.insert(0,"scope",n);out.append(y)
pd.concat(out).rename(columns={"size":"runs","sum":"gpu_h","fam":"family"}).round(3).to_csv("results/final/resplit/rerun_cost_old_logs.csv",index=False)
