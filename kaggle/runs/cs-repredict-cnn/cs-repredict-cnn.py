"""Recompute binary-grid logits for the CNN checkpoints (ResNet-50, EfficientNet-B0; seeds 1-3) in fp32.

The training kernels predicted under fp16 autocast; for some CNN runs activations overflowed on
unfamiliar target images and gave NaN logits. Same rows as the original prediction files (source test
split, every crop of every other binary dataset); same preprocessing; no augmentation; fp32 throughout.

Validation check (author question: could NaN have changed best-checkpoint selection?): for each checkpoint,
the source val split is predicted in fp16 autocast exactly as during training (torch argmax, NaN rows -> 0)
and in fp32. Writes val_check.csv: NaN rows in fp16, val macro F1 fp16 / fp32, and the val macro F1
stored in the run's metrics JSON when that checkpoint was selected.
"""
import json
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


def macro_f1(y, p):
    f = []
    for c in (0, 1):
        if (y == c).sum() == 0:
            continue
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


vrows = []
for ck in ckpts:
    name = os.path.basename(ck)[:-3]
    _, src, bb, _ = name.split("__")
    m = timm.create_model(TIMM[bb], pretrained=False, num_classes=2)
    m.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location="cpu").items()})
    m = m.to(dev).eval().to(memory_format=torch.channels_last)
    mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    t0, bad = time.time(), 0
    # validation check: fp16 autocast (as in training) vs fp32, on the source val split
    D = DATA[src]
    va = np.where(D["split"] == "val")[0]
    p16, p32, nan16 = [], [], 0
    with torch.no_grad():
        for i in range(0, len(va), 256):
            x = D["X"][va[i:i + 256]].to(dev).float().div_(255)
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                l16 = m(x).float()
            nan16 += int((~torch.isfinite(l16)).any(1).sum())
            p16.append(l16.argmax(1).cpu())
            p32.append(m(x).float().argmax(1).cpu())
    yv = D["y"][va]
    mj = glob.glob(f"/kaggle/input/**/metrics/{name}.json", recursive=True)
    stored = json.load(open(mj[0]))["best_val_macro_f1"] if mj else None
    vrows.append({"run": name, "n_val": len(va), "val_nan_rows_fp16": nan16,
                  "val_macro_f1_fp16": round(macro_f1(yv, torch.cat(p16).numpy()), 4),
                  "val_macro_f1_fp32": round(macro_f1(yv, torch.cat(p32).numpy()), 4),
                  "stored_best_val_macro_f1": stored})
    print("val check", vrows[-1], flush=True)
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
with open("/kaggle/working/preds/val_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(vrows[0]))
    w.writeheader()
    w.writerows(vrows)
print("ALL DONE", flush=True)
