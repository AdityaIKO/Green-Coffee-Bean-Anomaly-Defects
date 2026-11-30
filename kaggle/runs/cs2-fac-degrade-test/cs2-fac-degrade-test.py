"""Resolution factor test (configs/factor_tests.yaml: test_degraded, test_degraded_sweep).

Loads the seed-1 binary checkpoints (attached kernel outputs cs-bin-s1-*), and evaluates each on the
non-WS binary datasets with crops degraded so the bean is 27, 39 or 56 px across (WS p10, median, p90),
plus clean. Same degrade as training kernels (GPU bicubic, antialiased). Writes metrics and logits.
"""
import csv
import glob
import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image

assert torch.cuda.is_available(), "no GPU"
dev, SIZE = "cuda", 224
TIMM = {"resnet50": "resnet50.a1_in1k", "efficientnet_b0": "efficientnet_b0.ra_in1k",
        "swin_t": "swin_tiny_patch4_window7_224.ms_in1k", "dinov2_s14": "vit_small_patch14_dinov2.lvd142m",
        "dinov2_b14": "vit_base_patch14_dinov2.lvd142m"}
TARGETS = ["usk_coffee", "gope", "j4ckdev_colombia"]
LEVELS = [None, 56, 39, 27]

root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gope.csv", recursive=True))[0])
jpgs = {os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True) if not os.path.basename(p).startswith("._")}
V2 = {"gope": 2038, "ws_green_beans": 18223}  # re-split datasets and their row counts; every other dataset keeps its old split file


def split_file(ds):
    if ds not in V2:
        return os.path.join(root, f"{ds}.csv")
    f = glob.glob(f"/kaggle/input/**/{ds}_v2.csv", recursive=True)
    assert len(f) == 1, (ds, f)
    n = sum(1 for _ in csv.DictReader(open(f[0])))
    assert n == V2[ds], (ds, n)
    print("v2 split for", ds, n, "rows", flush=True)
    return f[0]


for _ds in V2:  # every kernel stops here unless both v2 split files are attached
    split_file(_ds)


ckpts = sorted(glob.glob("/kaggle/input/**/ckpt/binary__gope__*.pt", recursive=True))
print(len(ckpts), "checkpoints", flush=True)
assert len(ckpts) == 15 and all("/cs2-" in c for c in ckpts), ckpts


def load(i):
    im = Image.open(jpgs[i]).convert("RGB")
    return np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC) if im.size != (SIZE, SIZE) else im, dtype=np.uint8)


DATA = {}
for ds in TARGETS:
    rows = list(csv.DictReader(open(split_file(ds))))
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda r: load(r["crop_id"]), rows)))
    DATA[ds] = {"X": torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(), "ids": [r["crop_id"] for r in rows],
                "split": np.array([r["split"] for r in rows]), "y": np.array([int(r["binary"]) for r in rows])}
print("data loaded", flush=True)


def degrade_batch(x, target_px):
    small = max(4, round(SIZE * target_px / (SIZE / 1.2)))
    x = F.interpolate(x, size=(small, small), mode="bicubic", antialias=True, align_corners=False)
    return F.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=False).clamp(0, 1)


def bal_acc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def macro_f1(y, p):
    f = []
    for c in np.unique(y):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


os.makedirs("/kaggle/working/metrics", exist_ok=True)
os.makedirs("/kaggle/working/preds", exist_ok=True)
for ck in ckpts:
    name = os.path.basename(ck)[:-3]
    _, src, bb, sd = name.split("__")
    kw = {"img_size": SIZE} if "dinov2" in bb else {}
    m = timm.create_model(TIMM[bb], pretrained=False, num_classes=2, **kw)
    m.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location="cpu").items()})
    m = m.to(dev).eval()
    mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    res = {"run": name + "__degrade_test", "backbone": bb, "source": src, "task": "binary", "seed": int(sd[1:]),
           "variant": "degrade_test", "eval": {}}
    t0 = time.time()
    with gzip.open(f"/kaggle/working/preds/{name}__degrade_test.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["crop_id", "dataset", "split", "y", "level", "logit_0", "logit_1"])
        for ds in TARGETS:
            D = DATA[ds]
            idx = np.where(D["split"] == "test")[0] if ds == src else np.arange(len(D["ids"]))
            for lv in LEVELS:
                out = []
                with torch.no_grad():
                    for i in range(0, len(idx), 256):
                        x = D["X"][idx[i:i + 256]].to(dev).float().div_(255)
                        if lv:
                            x = degrade_batch(x, lv)
                        x = (x - mean) / std
                        with torch.autocast("cuda", dtype=torch.float16):
                            lg = m(x).float()
                        if not torch.isfinite(lg).all():  # fp16 overflow: redo the batch in fp32
                            lg = m(x).float()
                        out.append(lg.cpu())
                lg = torch.cat(out).numpy()
                y, p = D["y"][idx], lg.argmax(1)
                key = f"{ds}@{lv or 'clean'}"
                res["eval"][key] = {"role": "in_dataset_test" if ds == src else "cross_all", "level": lv or "clean",
                                    "n": len(idx), "bal_acc": round(bal_acc(y, p), 4), "macro_f1": round(macro_f1(y, p), 4)}
                for i, row in zip(idx, lg):
                    w.writerow([D["ids"][i], ds, D["split"][i], int(D["y"][i]), lv or "clean", f"{row[0]:.4f}", f"{row[1]:.4f}"])
    json.dump(res, open(f"/kaggle/working/metrics/{name}__degrade_test.json", "w"), indent=1)
    print(name, f"{time.time() - t0:.0f} s", {k: v["bal_acc"] for k, v in res["eval"].items()}, flush=True)
    del m
    torch.cuda.empty_cache()
print("ALL DONE", flush=True)
