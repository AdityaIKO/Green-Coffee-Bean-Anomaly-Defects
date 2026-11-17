"""Frozen ResNet-50 embeddings for every crop (training-mode control for the linear probes).
Same ImageNet weights the fine-tuned ResNet-50 started from (timm resnet50.a1_in1k), global average pooled
2048-d features, 224 px, no augmentation, fp32 (half precision overflowed for the CNNs on some images).
Writes /kaggle/working/emb/resnet50.npz with ids and features. The linear probe runs on CPU locally.
"""
import csv
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import timm
from PIL import Image

assert torch.cuda.is_available(), "no GPU"
dev = "cuda"
root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gope.csv", recursive=True))[0])
jpgs = {os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True) if not os.path.basename(p).startswith("._")}
ids = []
for ds in ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia", "gcb_sca", "himawan_sni"]:
    ids += [r["crop_id"] for r in csv.DictReader(open(os.path.join(root, f"{ds}.csv")))]
miss = [i for i in ids if i not in jpgs]
assert not miss, f"{len(miss)} missing"


def load(i):
    im = Image.open(jpgs[i]).convert("RGB")
    return np.asarray(im.resize((224, 224), Image.BICUBIC) if im.size != (224, 224) else im, dtype=np.uint8)


t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    X = torch.from_numpy(np.stack(list(ex.map(load, ids)))).permute(0, 3, 1, 2).contiguous()
print(f"{len(ids)} crops in RAM in {time.time() - t0:.0f} s", flush=True)

r50 = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0)
MODELS = {"resnet50": (r50, r50.pretrained_cfg["mean"], r50.pretrained_cfg["std"])}
os.makedirs("/kaggle/working/emb", exist_ok=True)
for name, (m, mean, std) in MODELS.items():
    m = m.to(dev).eval()
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    out = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(ids), 256):
            x = X[i:i + 256].to(dev).float().div_(255)
            out.append(m((x - mean) / std).float().cpu())
    E = torch.cat(out).numpy().astype(np.float32)
    np.savez_compressed(f"/kaggle/working/emb/{name}.npz", ids=np.array(ids), emb=E)
    print(f"{name}: {E.shape} in {time.time() - t0:.0f} s", flush=True)
    m.cpu()
    torch.cuda.empty_cache()
print("ALL DONE", flush=True)
