"""Training kernel template: fine-tune one backbone on each source, test on every target.

src/train/make_kernel.py fills in RUNS and SMOKE and writes one Kaggle kernel per batch.
For each run: train on the source train split, early-stop on source val macro F1, then save
logits for the source test split and for every crop of every other dataset in the same task.
All crops are decoded once into RAM at the start (no per-step disk reads); augmentation runs on
the GPU. Hyperparameters are fixed in advance per backbone and never tuned on a target.
"""
import csv
import glob
import gzip
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image

RUNS = [{"task": "binary"}]          # list of {"backbone", "task", "source", "seed"}
SMOKE = False        # True: few steps, small subsets (pipeline check)
VARIANT = "none"    # "none" | "masked" | "bgonly" | "border" | "degrade_train" (factor tests, configs/factor_tests.yaml)
BORDER_FRAC = 0.07       # border-only: keep the outer 7% frame (16 px); bean never enters it (0-1% of crops)

# ---- inlined from src/prep/bean_mask.py ----
import numpy as np
from scipy import ndimage

GREY = 128


def _otsu(x):
    hist, edges = np.histogram(x, bins=256)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return edges[np.nanargmax(sb)]


def bean_mask(a):
    """a: HxWx3 uint8. Returns a boolean mask of the central bean."""
    b = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    bg = np.median(b, 0)
    d = np.sqrt(((a.astype(np.float32) - bg) ** 2).sum(-1))
    m = d > max(_otsu(d), 25)
    m = ndimage.binary_opening(ndimage.binary_fill_holes(m), iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones(a.shape[:2], bool)  # segmentation failed: keep the whole crop
    h, w = m.shape
    c = lab[h // 2, w // 2]
    if c == 0:  # centre pixel not on a component: take the largest component in the central half
        cen = lab[h // 4:3 * h // 4, w // 4:3 * w // 4]
        ids, cnt = np.unique(cen[cen > 0], return_counts=True)
        if len(ids) == 0:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            c = int(np.argmax(sizes)) + 1
        else:
            c = int(ids[np.argmax(cnt)])
    out = ndimage.binary_fill_holes(lab == c)
    return out if out.mean() > 0.02 else np.ones(a.shape[:2], bool)


def bean_masked(a, m=None):
    """Background replaced by mid-grey; the bean is untouched."""
    m = bean_mask(a) if m is None else m
    o = np.full_like(a, GREY)
    o[m] = a[m]
    return o


def background_only(a, m=None):
    """Bean replaced by mid-grey (slightly dilated so its edge pixels go too); only the background is left.
    The silhouette stays visible, so a model can still use bean shape but not bean colour or texture."""
    m = bean_mask(a) if m is None else m
    m = ndimage.binary_dilation(m, iterations=3)
    o = a.copy()
    o[m] = GREY
    return o
# ---- end inline ----

TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"],
         "fine": ["gope", "gcb_sca", "himawan_sni", "j4ckdev_colombia"]}
FINE = ["normal", "peaberry", "black", "cherry", "sour_brown", "broken", "other_defect"]
BACKBONES = {  # timm id, base lr (head lr = 10x)
    "resnet50": ("resnet50.a1_in1k", 2e-4),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", 3e-4),
    "swin_t": ("swin_tiny_patch4_window7_224.ms_in1k", 1e-4),
    "dinov2_s14": ("vit_small_patch14_dinov2.lvd142m", 5e-5),
    "dinov2_b14": ("vit_base_patch14_dinov2.lvd142m", 2e-5),
}
BS, EPOCHS, PATIENCE, WD, SIZE = 32, 15, 3, 0.05, 224
OUT = "/kaggle/working"
dev = "cuda"

print("torch", torch.__version__, "timm", timm.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("No GPU attached; stopping before any work.")
torch.backends.cudnn.benchmark = True

# ---------- data: everything into RAM ----------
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


print("dataset root", root, "| jpgs", len(jpgs), flush=True)

needed = sorted({d for r in RUNS for d in TASKS[r["task"]]})
DATA = {}


def load(p):
    im = Image.open(p).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


assert all(r.get("source") != "ws_green_beans" for r in RUNS)
t0 = time.time()
for ds in needed:
    rows = list(csv.DictReader(open(split_file(ds))))
    if SMOKE:
        rows = ([r for r in rows if r["split"] == "train"][:120] + [r for r in rows if r["split"] == "val"][:40]
                + [r for r in rows if r["split"] == "test"][:64])
    missing = [r["crop_id"] for r in rows if r["crop_id"] not in jpgs]
    if missing:
        raise SystemExit(f"{ds}: {len(missing)} crops missing from the Kaggle dataset, e.g. {missing[:3]}")
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda r: load(jpgs[r["crop_id"]]), rows)))
    DATA[ds] = {"X": torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(),  # uint8 NCHW, CPU RAM
                "ids": [r["crop_id"] for r in rows], "split": np.array([r["split"] for r in rows]),
                "binary": np.array([int(r["binary"]) for r in rows]),
                "fine": np.array([FINE.index(r["fine"]) if r["fine"] in FINE else -1 for r in rows])}
    print(f"loaded {ds}: {len(rows)} crops, {X.nbytes / 1e9:.2f} GB", flush=True)
print(f"data in RAM after {time.time() - t0:.0f} s", flush=True)

if VARIANT == "border":  # silhouette-free background test: everything inside the outer frame is mid-grey
    w = round(SIZE * BORDER_FRAC)
    for ds in needed:
        DATA[ds]["X"][:, :, w:SIZE - w, w:SIZE - w] = 128
    print(f"border-only applied (frame {w} px)", flush=True)

if VARIANT in ("masked", "bgonly"):
    from multiprocessing import Pool
    fn = bean_masked if VARIANT == "masked" else background_only
    t0 = time.time()
    for ds in needed:
        arr = DATA[ds]["X"].permute(0, 2, 3, 1).numpy()
        with Pool(os.cpu_count()) as pool:
            arr = np.stack(pool.map(fn, list(arr), chunksize=64))
        DATA[ds]["X"] = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    print(f"{VARIANT} applied to all crops in {time.time() - t0:.0f} s", flush=True)


def degrade_batch(x, target_px):
    """GPU version of src/prep/degrade.py: shrink so the bean is ~target_px across, bicubic back up."""
    small = max(4, round(SIZE * target_px / (SIZE / 1.2)))
    x = F.interpolate(x, size=(small, small), mode="bicubic", antialias=True, align_corners=False)
    return F.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=False).clamp(0, 1)


def labels(ds, task):
    return DATA[ds]["binary"] if task == "binary" else DATA[ds]["fine"]


# ---------- GPU augmentation ----------
def augment(x):
    """x: float [0,1] NCHW on GPU. Random rotation (any angle), scale, shift, flip; mild brightness/contrast.
    Crops are square-padded with the border colour, so border padding keeps the background uniform."""
    n = x.shape[0]
    ang = torch.rand(n, device=x.device) * 2 * math.pi
    sc = 1 / (0.85 + 0.3 * torch.rand(n, device=x.device))
    flip = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos * flip, -sin, (torch.rand(n, device=x.device) - 0.5) * 0.1], 1),
                         torch.stack([sin * flip, cos, (torch.rand(n, device=x.device) - 0.5) * 0.1], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.2
    c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.2
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m * b).clamp(0, 1)


def batches(X, idx, mean, std, aug):
    for i in range(0, len(idx), BS if aug else 256):
        j = idx[i:i + (BS if aug else 256)]
        x = X[j].to(dev, non_blocking=True).float().div_(255)
        if aug:
            x = augment(x)
            if VARIANT == "degrade_train":
                x = degrade_batch(x, random.uniform(27, 56))  # WS bean size p10-p90
        yield j, (x - mean) / std


def predict(m, ds, idx, mean, std):
    m.eval()
    out = []
    with torch.no_grad():
        for _, x in batches(DATA[ds]["X"], idx, mean, std, False):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = m(x).float()
            if not torch.isfinite(lg).all():  # fp16 overflow (seen in CNNs on unfamiliar images): redo in fp32
                lg = m(x).float()
            out.append(lg.cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 2))


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        if (y == c).sum() == 0:
            continue
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def bal_acc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))



# ---------- E3: AdaBN (inference only) ----------
import re
import torch.nn as nn

CK = sorted(p for p in glob.glob("/kaggle/input/**/ckpt/binary__*.pt", recursive=True) if "/._" not in p)
CK = [p for p in CK if re.search(r"__(resnet50|efficientnet_b0)__s\d\.pt$", p)]
print(len(CK), "checkpoints", flush=True)
CK = [p for p in CK if "__ws_green_beans__" not in p and ("/cs2-" in p) == ("__gope__" in p)]
assert len(CK) == 18, CK
import hashlib


def predict32(m, ds, idx, mean, std):
    m.eval()
    out = []
    with torch.no_grad():
        for _, x in batches(DATA[ds]["X"], idx, mean, std, False):
            out.append(m(x).float().cpu())
    return torch.cat(out).numpy()


os.makedirs(f"{OUT}/preds", exist_ok=True)
for p in CK:
    src, bb, seed = re.match(r".*/binary__(.+?)__(.+?)__s(\d)\.pt$", p).groups()
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(p, map_location="cpu").items()}
    mid = BACKBONES[bb][0]
    for tgt in TASKS["binary"]:
        if tgt == src:
            continue
        name = f"adabn__binary__{src}__{tgt}__{bb}__s{seed}"
        m = timm.create_model(mid, pretrained=False, num_classes=2).to(dev)
        m.load_state_dict(state)
        mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
        D = DATA[tgt]
        allidx = np.arange(len(D["ids"]))
        base_lg = predict32(m, tgt, allidx, mean, std)
        # AdaBN: running statistics from the unlabelled target train split, cumulative average, no weight update
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.reset_running_stats()
                mod.momentum = None
        m.eval()
        for mod in m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.train()
        nt = np.where((D["split"] == "train") & (D["binary"] == 0))[0]
        h = int(hashlib.md5(f"{tgt}|adabn-held".encode()).hexdigest()[:8], 16)
        held = set(np.random.default_rng(h).permutation(nt)[:min(200, len(nt) // 2)].tolist())
        tr = np.array([i for i in np.where(D["split"] == "train")[0] if i not in held])
        with torch.no_grad():
            for _, x in batches(D["X"], tr, mean, std, False):
                m(x)
        lg = predict32(m, tgt, allidx, mean, std)
        with gzip.open(f"{OUT}/preds/{name}.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["crop_id", "dataset", "split", "y", "logit_0", "logit_1", "base_logit_0", "base_logit_1", "held_for_cutoff"])
            for i in allidx:
                w.writerow([D["ids"][i], tgt, D["split"][i], int(D["binary"][i])] + [f"{v:.4f}" for v in lg[i]]
                           + [f"{v:.4f}" for v in base_lg[i]] + [int(i in held)])
        te = D["split"] == "test"
        print("done", name, "test bal acc base", round(bal_acc(D["binary"][te], base_lg[te].argmax(1)), 4),
              "adabn", round(bal_acc(D["binary"][te], lg[te].argmax(1)), 4), flush=True)
        del m
        torch.cuda.empty_cache()
print("ALL DONE", flush=True)
