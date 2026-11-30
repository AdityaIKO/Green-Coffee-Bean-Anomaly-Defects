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

# WS as an unseen target only: no WS training, no few-shot on WS, pools without WS
ws = "ws_green_beans"
A = D[~D.kernel.str.match(r"cs-bin-s\d-(resnet50|efficientnet)")]
part = [("Gope-source runs and few-shot between Gope and USK / j4ckdev / fine sets", A[(A.source.eq("gope") | A.target.eq("gope")) & ~A.source.eq(ws) & ~A.target.eq(ws) & ~A.fam.str.startswith("cs-sf")]),
        ("Shift fixes: strong augmentation, Gope source", A[(A.fam == "cs-sf-aug") & A.source.eq("gope")]),
        ("Shift fixes: AdaBN pairs with Gope or WS as target, WS source dropped", A[(A.kind == "adabn") & ~A.source.eq(ws) & (A.source.eq("gope") | A.target.isin(["gope", ws]))])]
z = [{"part": n, "runs": len(x), "gpu_h": x.h.sum(), "basis": "old logs"} for n, x in part]
n = {d: int((pd.read_csv(f"splits/{f}.csv").split == "train").sum()) for d, f in (("gope", "gope_v2"), ("usk_coffee", "usk_coffee"), ("j4ckdev_colombia", "j4ckdev_colombia"))}
nold = {d: int((pd.read_csv(f"splits/{d}.csv").split == "train").sum()) for d in list(n) + [ws]}
L = A[A.kind.eq("train") & A.source.str.startswith("lodo")].groupby("source").h.sum()
est = sum(h * sum(v for d, v in n.items() if d != s[5:]) / sum(v for d, v in nold.items() if d != s[5:]) for s, h in L.items())
z.append({"part": "Shift fixes: pooled training without WS, 4 targets x 3 seeds", "runs": 12, "gpu_h": est, "basis": "old time x new / old train crops"})
z.append({"part": "Shift fixes: PatchCore, all targets", "runs": 1, "gpu_h": 0.57, "basis": "old kernel total"})
z = pd.DataFrame(z)
z.round(2).to_csv("results/final/resplit/rerun_cost_ws_target_only.csv", index=False)
print(z.round(2).to_string(index=False), "\ntotal", round(z.gpu_h.sum(), 1))
print("by family", part[0][1].groupby("fam").h.agg(["size", "sum"]).round(2).to_string())
print("kernels in the old layout", pd.concat([x for _, x in part]).kernel.nunique() + 4)
print("lodo upper bound", round(L.sum(), 2))
