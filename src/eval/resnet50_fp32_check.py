"""Rescore the new Gope ResNet-50 (seed 1) on CPU in full precision and compare with the Kaggle scores.

Usage: <python with torch and torchvision> src/eval/resnet50_fp32_check.py <folder with ckpt/binary__gope__resnet50__s1.pt>
Run from the project root. Writes results/v2/resnet50_s1_fp32_check.csv. USK and WS: 500 random crops each.
"""
import sys,torch,torchvision,numpy as np,pandas as pd,pathlib,glob,os
from PIL import Image
torch.set_num_threads(6); D=sys.argv[1]; R=pathlib.Path('.')
sd=torch.load(glob.glob(D+'/**/*.pt',recursive=True)[0],map_location='cpu',weights_only=True)
sd={k:(v.float() if v.is_floating_point() else v) for k,v in sd.items()}
m=torchvision.models.resnet50(num_classes=2); print(m.load_state_dict(sd,strict=True)); m.eval()
P=pd.read_csv('results/v2/runs/cs2-bin-s1/preds/binary__gope__resnet50__s1.csv.gz')
mean=torch.tensor([.485,.456,.406]).view(1,3,1,1); std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
rows=[]
for ds,n in (('gope',None),('j4ckdev_colombia',None),('usk_coffee',500),('ws_green_beans',500)):
    g=P[P.dataset==ds]; g=g if n is None else g.sample(n,random_state=0)
    paths={pathlib.Path(p).stem:p for p in glob.glob(f'data/crops/{ds}/**/*.jpg',recursive=True) if '/._' not in p}
    out=[]
    with torch.no_grad():
        for i in range(0,len(g),32):
            ims=[]
            for c in g.crop_id.iloc[i:i+32]:
                im=Image.open(paths[c]).convert('RGB'); im=im if im.size==(224,224) else im.resize((224,224),Image.BICUBIC); ims.append(np.asarray(im,np.uint8))
            x=torch.from_numpy(np.stack(ims)).permute(0,3,1,2).float()/255
            out.append(m((x-mean)/std))
    z=torch.cat(out).numpy(); s=z[:,1]-z[:,0]; k=(g.logit_1-g.logit_0).to_numpy(); y=g.y.to_numpy(); p=s>0
    auc=lambda s:(lambda r:(r[y==1].sum()-(y==1).sum()*((y==1).sum()+1)/2)/((y==1).sum()*(y==0).sum()))(pd.Series(s).rank().to_numpy())
    rows.append(dict(dataset=ds,n=len(g),decisions_agree=(p==(k>0)).mean(),rank_corr=pd.Series(s).corr(pd.Series(k),method='spearman'),normal_recall_cpu=(~p[y==0]).mean(),defect_recall_cpu=p[y==1].mean(),normal_recall_kaggle=(k[y==0]<=0).mean(),defect_recall_kaggle=(k[y==1]>0).mean(),auroc_cpu=auc(s),auroc_kaggle=auc(k)))
d=pd.DataFrame(rows).round(4); print(d.to_string()); d.to_csv('results/v2/resnet50_s1_fp32_check.csv',index=False)
