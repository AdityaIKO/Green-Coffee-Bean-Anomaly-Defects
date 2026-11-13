"""Recompute binary-grid logits for the CNN checkpoints (ResNet-50, EfficientNet-B0; seeds 1-3) in fp32.

The training kernels predicted under fp16 autocast; for some CNN runs activations overflowed on
unfamiliar target images and gave NaN logits. Same rows as the original prediction files (source test
split, every crop of every other binary dataset); same preprocessing; no augmentation; fp32 throughout.
"""
import csv
import glob
import gzip
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import timm
from PIL import Image

assert torch.cuda.is_available(), "no GPU"
dev, SIZE = "cuda", 224
TIMM = {"resnet50": "resnet50.a1_in1k", "efficientnet_b0": "efficientnet_b0.ra_in1k"}
BINARY = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gope.csv", recursive=True))[0])
jpgs = {os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True) if not os.path.basename(p).startswith("._")}
ckpts = sorted(p for p in glob.glob("/kaggle/input/**/ckpt/binary__*.pt", recursive=True)
               if p.split("__")[2] in TIMM and len(os.path.basename(p).split("__")) == 4)
print(len(ckpts), "checkpoints", flush=True)
assert len(ckpts) == 24, [os.path.basename(c) for c in ckpts]


def load(i):
    im = Image.open(jpgs[i]).convert("RGB")
    return np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC) if im.size != (SIZE, SIZE) else im, dtype=np.uint8)


DATA = {}
for ds in BINARY:
    rows = list(csv.DictReader(open(os.path.join(root, f"{ds}.csv"))))
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda r: load(r["crop_id"]), rows)))
    DATA[ds] = {"X": torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(), "ids": [r["crop_id"] for r in rows],
                "split": np.array([r["split"] for r in rows]), "y": np.array([int(r["binary"]) for r in rows])}
print("data loaded", flush=True)
os.makedirs("/kaggle/working/preds", exist_ok=True)
for ck in ckpts:
    name = os.path.basename(ck)[:-3]
    _, src, bb, _ = name.split("__")
    m = timm.create_model(TIMM[bb], pretrained=False, num_classes=2)
    m.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location="cpu").items()})
    m = m.to(dev).eval().to(memory_format=torch.channels_last)
    mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    t0, bad = time.time(), 0
    with gzip.open(f"/kaggle/working/preds/{name}.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["crop_id", "dataset", "split", "y", "logit_0", "logit_1"])
        for ds in BINARY:
            D = DATA[ds]
            idx = np.where(D["split"] == "test")[0] if ds == src else np.arange(len(D["ids"]))
            out = []
            with torch.no_grad():
                for i in range(0, len(idx), 256):
                    x = D["X"][idx[i:i + 256]].to(dev).float().div_(255)
                    out.append(m(((x - mean) / std).contiguous(memory_format=torch.channels_last)).float().cpu())
            lg = torch.cat(out).numpy()
            bad += int((~np.isfinite(lg)).any(1).sum())
            for i, row in zip(idx, lg):
                w.writerow([D["ids"][i], ds, D["split"][i], int(D["y"][i]), f"{row[0]:.4f}", f"{row[1]:.4f}"])
    print(name, f"{time.time() - t0:.0f} s, non-finite rows: {bad}", flush=True)
print("ALL DONE", flush=True)
