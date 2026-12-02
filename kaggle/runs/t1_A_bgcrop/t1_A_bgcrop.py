"""Training kernel template: consistency regularisation with multi-view augmentations.

src/train/make_consistency_kernel.py fills in RUNS and SMOKE and writes one Kaggle kernel per batch.
For each run: train on the source (default USK) train split, early-stop on source validation Macro F1,
then save logits for the source test split and for every crop of Gope (gope_v2.csv) and WS
(ws_green_beans_v2.csv) and j4ckdev (j4ckdev_colombia.csv). Split membership uses ONLY the CSV
`split` column; mandatory split-count assertions run before any training. WS is never a training
source. All crops are decoded once into RAM at the start (no per-step disk reads); augmentation runs
on the GPU. Hyperparameters are fixed in advance per backbone and never tuned on a target.

Conditions:
  A: baseline - one view (original + base augmentation), standard cross-entropy, no JSD.
  C: consistency without JSD - mean cross-entropy over the same views as D.
  D: consistency with JSD - mean CE + lambda * JSD( (1/V) sum_v KL(p_v || p_m) ).
"""
import csv
import glob
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from scipy import ndimage

RUNS = [{"backbone": "resnet50", "condition": "A", "lambda": 1.0, "lr": 0.0002, "views": "light_noise_bgcrop", "seed": 1, "source": "usk_coffee"}, {"backbone": "resnet50", "condition": "A", "lambda": 1.0, "lr": 0.0002, "views": "light_noise_bgcrop", "seed": 2, "source": "usk_coffee"}, {"backbone": "resnet50", "condition": "A", "lambda": 1.0, "lr": 0.0002, "views": "light_noise_bgcrop", "seed": 3, "source": "usk_coffee"}]          # list of {"backbone", "condition", "lambda", "lr", "views", "seed"}
SMOKE = False        # True: few steps, small subsets (pipeline check)
CONDITION = "A"  # "A" | "C" | "D"
LAMBDA = 1.0      # float, used only for condition D
LR = 0.0002              # float, base learning rate
VIEWS = "light_noise_bgcrop"        # "light_noise" | "light_noise_bgcrop"
SEED = 1          # int
PERTURB = True    # bool, run perturbation evaluation after training
SOURCE = "usk_coffee"      # training source dataset id (default "usk_coffee"; WS is never a source)
OWNER = "adityawahyuwijanarko"        # kaggle username for kernel id

# ---- mandatory split-count assertions (authoritative; Phase 3) ----
# Only the CSV `split` column decides membership. Trains are never inferred from filenames.
EXPECT_SPLITS = {
    "usk_coffee":      {"total": 8000,  "train": 5714, "val": 1143, "test": 1143},
    "j4ckdev_colombia": {"total": 582,  "train": 415,  "val": 83,   "test": 84},
    "gope":            {"total": 2038,  "train": None, "val": None, "test": 292},
    "ws_green_beans":  {"total": 18223, "train": None, "val": None, "test": 1661},
}
_VALID_SOURCES = {"usk_coffee", "gope", "j4ckdev_colombia"}  # WS is NEVER a training source

# ---- inlined from src/prep/bean_mask.py ----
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
        return np.ones(a.shape[:2], bool)
    h, w = m.shape
    c = lab[h // 2, w // 2]
    if c == 0:
        cen = lab[h // 4:3 * h // 4, w // 4:3 * w // 4]
        ids, cnt = np.unique(cen[cen > 0], return_counts=True)
        if len(ids) == 0:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            c = int(np.argmax(sizes)) + 1
        else:
            c = int(ids[np.argmax(cnt)])
    out = ndimage.binary_fill_holes(lab == c)
    return out if out.mean() > 0.02 else np.ones(a.shape[:2], bool)
# ---- end inline ----

TASKS = {"binary": ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]}
BACKBONES = {
    "resnet50": ("resnet50.a1_in1k", None),  # lr overridden by LR
    "dinov2_b14": ("vit_base_patch14_dinov2.lvd142m", None),
}
BS, EPOCHS, PATIENCE, WD, SIZE = 32, 15, 3, 0.05, 224
OUT = "/kaggle/working"
dev = "cuda"

print("torch", torch.__version__, "timm", timm.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("No GPU attached; stopping before any work.")
if SOURCE not in _VALID_SOURCES:
    raise SystemExit(f"source '{SOURCE}' is not a valid training source (WS is never a training source; allowed: {sorted(_VALID_SOURCES)}).")
torch.backends.cudnn.benchmark = True

# ---------- data: everything into RAM ----------
# Two dataset sources:
#   coffee-shift-crops: usk_coffee.csv, j4ckdev_colombia.csv, jpgs
#   coffee-shift-splits-v2: gope_v2.csv, ws_green_beans_v2.csv, jpgs
root_crops = os.path.dirname(sorted(glob.glob("/kaggle/input/datasets/adityawahyuwijanarko/coffee-shift-crops/**/gope.csv", recursive=True))[0])
root_splits = os.path.dirname(sorted(glob.glob("/kaggle/input/datasets/adityawahyuwijanarko/coffee-shift-splits-v2/**/gope_v2.csv", recursive=True))[0])

jpgs_crops = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob("/kaggle/input/datasets/adityawahyuwijanarko/coffee-shift-crops/**/*.jpg", recursive=True)
              if not os.path.basename(p).startswith("._")}
jpgs_splits = {os.path.splitext(os.path.basename(p))[0]: p
               for p in glob.glob("/kaggle/input/datasets/adityawahyuwijanarko/coffee-shift-splits-v2/**/*.jpg", recursive=True)
               if not os.path.basename(p).startswith("._")}
jpgs = {**jpgs_crops, **jpgs_splits}
print("dataset roots", root_crops, root_splits, "| jpgs", len(jpgs), flush=True)

# Datasets needed: USK (train/val/test from coffee-shift-crops), Gope/WS (from coffee-shift-splits-v2), j4ckdev (from coffee-shift-crops)
DATA = {}


def load(p):
    im = Image.open(p).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def load_dataset(ds, csv_path, root):
    rows = list(csv.DictReader(open(csv_path)))
    # ---- mandatory split-count assertions on the FULL csv (authoritative `split` column) ----
    cnt = Counter(r["split"] for r in rows)
    exp = EXPECT_SPLITS[ds]
    actual = {"total": len(rows), "train": cnt.get("train"), "val": cnt.get("val"), "test": cnt.get("test")}
    problems = []
    for key in exp:
        if exp[key] is not None and actual[key] != exp[key]:
            problems.append(f"{ds}[{key}] expected {exp[key]} got {actual[key]}")
    for key in ("train", "val", "test"):
        if actual[key] is None:
            problems.append(f"{ds}[{key}] missing split column value")
    if problems:
        print("SPLIT ASSERTION FAILED:", file=sys.stderr, flush=True)
        for p in problems:
            print(p, file=sys.stderr, flush=True)
        raise SystemExit(f"Split assertion failed for {ds}: expected {exp}, got {actual}")
    print(f"split ok {ds}: total {actual['total']} train {actual['train']} val {actual['val']} test {actual['test']}", flush=True)
    if SMOKE:
        rows = ([r for r in rows if r["split"] == "train"][:120] +
                [r for r in rows if r["split"] == "val"][:40] +
                [r for r in rows if r["split"] == "test"][:64])
    missing = [r["crop_id"] for r in rows if r["crop_id"] not in jpgs]
    if missing:
        raise SystemExit(f"{ds}: {len(missing)} crops missing, e.g. {missing[:3]}")
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda r: load(jpgs[r["crop_id"]]), rows)))
    return {"X": torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(),
            "ids": [r["crop_id"] for r in rows],
            "split": np.array([r["split"] for r in rows]),
            "binary": np.array([int(r["binary"]) for r in rows]),
            "csv_path": csv_path}


t0 = time.time()
# USK from coffee-shift-crops
DATA["usk_coffee"] = load_dataset("usk_coffee", os.path.join(root_crops, "usk_coffee.csv"), root_crops)
# Gope from coffee-shift-splits-v2 (corrected splits)
DATA["gope"] = load_dataset("gope", os.path.join(root_splits, "gope_v2.csv"), root_splits)
# WS from coffee-shift-splits-v2 (corrected splits)
DATA["ws_green_beans"] = load_dataset("ws_green_beans", os.path.join(root_splits, "ws_green_beans_v2.csv"), root_splits)
# j4ckdev from coffee-shift-crops
DATA["j4ckdev_colombia"] = load_dataset("j4ckdev_colombia", os.path.join(root_crops, "j4ckdev_colombia.csv"), root_crops)

for ds, d in DATA.items():
    print(f"loaded {ds}: {len(d['ids'])} crops, {d['X'].nbytes / 1e9:.2f} GB", flush=True)
print(f"data in RAM after {time.time() - t0:.0f} s", flush=True)


# ---------- GPU augmentation ----------
# Base augmentation (same as train_template.py)
def augment_base(x):
    """x: float [0,1] NCHW on GPU. Random rotation, scale, shift, flip; mild brightness/contrast."""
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


def apply_light(x, gain):
    """RGB gain in [0.9, 1.1]."""
    return (x * gain).clamp(0, 1)


def apply_noise(x, sigma):
    """Gaussian noise on [0,1] before normalisation."""
    noise = torch.randn_like(x) * sigma
    return (x + noise).clamp(0, 1)


def apply_bgcrop(x, mask):
    """Background outside bean mask set to random grey [100,180], plus random 85-100% crop."""
    n, c, h, w = x.shape
    # Random grey background
    grey = torch.randint(100, 181, (n, 1, 1, 1), device=x.device, dtype=torch.float32) / 255.0
    # Expand mask to channels
    mask = mask.to(x.device).unsqueeze(1).float()  # [n,1,h,w]
    x = x * mask + grey * (1 - mask)
    # Random crop 85-100% then resize back
    scale = 0.85 + 0.15 * torch.rand(n, device=x.device)
    oh, ow = int(h * scale.min().item()), int(w * scale.min().item())  # conservative
    # Actually apply per-sample random crop
    out = []
    for i in range(n):
        si = scale[i].item()
        ch, cw = int(h * si), int(w * si)
        ty = torch.randint(0, h - ch + 1, (1,), device=x.device).item()
        tx = torch.randint(0, w - cw + 1, (1,), device=x.device).item()
        cropped = x[i:i+1, :, ty:ty+ch, tx:tx+cw]
        cropped = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)
        out.append(cropped)
    return torch.cat(out, 0).clamp(0, 1)


def get_masks_for_batch(indices, src="usk_coffee"):
    """Get bean masks for a batch of indices from the training source split."""
    masks = []
    for idx in indices:
        img = DATA[src]["X"][idx].permute(1, 2, 0).numpy()  # HWC uint8
        m = bean_mask(img)
        masks.append(torch.from_numpy(m))
    return torch.stack(masks)  # [n, h, w] bool


def make_views(x, indices, view_type, condition="C", src="usk_coffee"):
    """Generate augmented views for consistency loss.
    view_type: 'light_noise' (original, light, noise) or 'light_noise_bgcrop' (+ bgcrop).
    Condition A returns ONLY the original+base-augmentation view (no consistency views).
    Returns list of view tensors, each [n, 3, h, w] in [0,1].
    """
    n = x.shape[0]
    if condition == "A":
        return [augment_base(x)]

    views = []
    # View 0: original + base augmentation
    v0 = augment_base(x)
    views.append(v0)

    # View 1: light + base augmentation
    gain = 0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=x.device)
    v1 = apply_light(x, gain)
    v1 = augment_base(v1)
    views.append(v1)

    # View 2: noise + base augmentation
    sigma = 0.01 + 0.01 * torch.rand(n, 1, 1, 1, device=x.device)
    v2 = apply_noise(x, sigma)
    v2 = augment_base(v2)
    views.append(v2)

    if view_type == "light_noise_bgcrop":
        # View 3: bgcrop + base augmentation (need masks)
        masks = get_masks_for_batch(indices, src)
        v3 = apply_bgcrop(x, masks)
        v3 = augment_base(v3)
        views.append(v3)

    return views


def js_divergence(logits_list):
    """Jensen-Shannon divergence between V logit distributions.

    p_v = softmax(logits_v); p_m = mean_v(p_v);
    JSD = (1/V) * sum_v KL(p_v || p_m), per image, then averaged over the batch.
    Uses log(clamp(p, 1e-7, 1)) for numerical stability (finite, correct gradient flow).
    logits_list: list of [n, k] tensors. Returns scalar (batch mean JSD) and per-spec grad.
    """
    probs = [F.softmax(lg, dim=1) for lg in logits_list]  # each [n, k], each > 0
    p = torch.stack(probs, 0)           # [V, n, k]
    m = p.mean(0, keepdim=True)         # [1, n, k]  p_m = mean_v(p_v)
    # clamp to [1e-7, 1] for stable logs
    p_s = p.clamp(1e-7, 1.0)
    m_s = m.clamp(1e-7, 1.0)
    # KL(p_v || p_m) = sum_k p_v * (log p_v - log p_m), per image
    per_v = (p_s * (p_s.log() - m_s.log())).sum(-1)   # [V, n]
    # JSD per image = (1/V) * sum_v KL(p_v || p_m)  (per_v.mean(0) is the mean over views)
    js_per_image = per_v.mean(0)                       # [n]
    return js_per_image.mean()                         # scalar: average over the batch


def batches(X, idx, mean, std, aug, view_type, condition="C", src="usk_coffee"):
    for i in range(0, len(idx), BS if aug else 256):
        j = idx[i:i + (BS if aug else 256)]
        x = X[j].to(dev, non_blocking=True).float().div_(255)
        if aug:
            view_tensors = make_views(x, j, view_type, condition, src)
            yield j, [(v - mean) / std for v in view_tensors]
        else:
            yield j, (x - mean) / std


def predict(m, ds, idx, mean, std):
    m.eval()
    out = []
    with torch.no_grad():
        for _, x in batches(DATA[ds]["X"], idx, mean, std, False, VIEWS):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = m(x).float()
            if not torch.isfinite(lg).all():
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


# ---------- perturbation evaluation ----------
def run_perturbation(m, mean, std):
    """Predict USK test split under dark/bright/noise perturbations (Phase 8).

    Levels: dark 0.8/0.6/0.4, bright 1.2/1.4/1.6, gaussian noise sigma 0.02/0.05/0.10.
    Gaussian noise seed = 0 (deterministic, independent per level). Original (unperturbed)
    predictions are included as perturb_type="original".
    Returns dict name -> (perturb_type, level, p_defect_array [n_test]); p_defect in [0,1].
    """
    m.eval()
    usk = DATA["usk_coffee"]
    test_idx = np.where(usk["split"] == "test")[0]
    results = {}

    def _preds(transform):
        preds = []
        with torch.no_grad():
            for _, x in batches(usk["X"], test_idx, mean, std, False, VIEWS):
                x_t = transform(x)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(x_t).float()
                if not torch.isfinite(lg).all():
                    lg = m(x_t).float()
                preds.append(lg.cpu())
        if not preds:
            return np.zeros(0)
        logits = torch.cat(preds, 0).numpy()
        return 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0])))  # p_defect in (0,1)

    # Original (no perturbation) predictions
    results["original"] = ("original", 0.0, _preds(lambda x: x))
    # Dark factors
    for factor in [0.8, 0.6, 0.4]:
        results[f"dark_{factor}"] = ("dark", factor, _preds(lambda x, f=factor: x * f))
    # Bright factors
    for factor in [1.2, 1.4, 1.6]:
        results[f"bright_{factor}"] = ("bright", factor, _preds(lambda x, f=factor: (x * f).clamp(0, 1)))
    # Noise sigmas; gaussian seed = 0, fresh stream per level
    for sigma in [0.02, 0.05, 0.10]:
        g = torch.Generator(device=dev).manual_seed(0)
        results[f"noise_{sigma}"] = ("noise", sigma, _preds(lambda x, s=sigma: (x + torch.randn_like(x, generator=g) * s).clamp(0, 1)))

    return results


# ---------- one run ----------
def run(spec):
    condition = spec["condition"]
    lam = spec["lambda"]
    lr = spec["lr"]
    views = spec["views"]
    seed = spec["seed"]

    name = f"consistency_{condition}__{spec['backbone']}__s{seed}"
    if CONDITION != "none":
        name += f"__l{lam}__lr{lr:.0e}__v{views}"
    if os.path.exists(f"{OUT}/metrics/{name}.json"):
        print("skip (done)", name, flush=True)
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    src = spec.get("source", SOURCE)
    if src not in _VALID_SOURCES:
        raise SystemExit(f"run source '{src}' invalid; WS is never a training source (allowed: {sorted(_VALID_SOURCES)}).")
    task = "binary"
    D = DATA[src]
    y = D["binary"]
    classes = [0, 1]
    remap = {c: i for i, c in enumerate(classes)}
    k = len(classes)

    tr = np.where((D["split"] == "train") & np.isin(y, classes))[0]
    va = np.where((D["split"] == "val") & np.isin(y, classes))[0]
    ytr = torch.tensor([remap[int(c)] for c in y[tr]])

    mid, _ = BACKBONES[spec["backbone"]]
    kw = {"img_size": SIZE} if "dinov2" in mid else {}
    m = timm.create_model(mid, pretrained=True, num_classes=k, **kw).to(dev).to(memory_format=torch.channels_last)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    head = set(id(p) for p in m.get_classifier().parameters())
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in head], "lr": lr},
                             {"params": [p for p in m.parameters() if id(p) in head], "lr": lr * 10}],
                            weight_decay=WD)
    steps_ep = max(1, len(tr) // BS)
    epochs = 1 if SMOKE else EPOCHS
    total = steps_ep * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / steps_ep) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    counts = torch.bincount(ytr, minlength=k).float()
    wts = (counts.sum() / (k * counts.clamp(min=1))).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    best, best_state, bad, hist = -1.0, None, 0, []
    t_start = time.time()
    g = torch.Generator().manual_seed(seed)
    ymap = dict(zip(tr.tolist(), ytr.tolist()))

    for ep in range(epochs):
        m.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()][: steps_ep * BS]
        epoch_ce = 0.0
        epoch_js = 0.0
        epoch_loss = 0.0
        n_batches = 0
        for n, (j, view_batch) in enumerate(batches(D["X"], perm, mean, std, True, views, condition, src)):
            yy = torch.tensor([ymap[int(i)] for i in j], device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                # Forward pass on each view (condition A -> exactly one view)
                logits_views = [m(v.contiguous(memory_format=torch.channels_last)) for v in view_batch]
                # Cross-entropy on each view
                ce_losses = [F.cross_entropy(lg, yy, weight=wts) for lg in logits_views]
                C = torch.stack(ce_losses).mean()
                loss = C
                js = None
                if condition == "D":
                    js = js_divergence(logits_views)
                    loss = C + lam * js
            # keep separate components (float32-safe by detaching the printed scalars)
            epoch_ce += float(C.detach())
            epoch_loss += float(loss.detach())
            if js is not None:
                epoch_js += float(js.detach())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            n_batches += 1
            if SMOKE and n >= 3:
                break

        # Validation in fp32 (original images only; predict uses aug=False)
        pv = predict(m, src, va, mean, std).argmax(1)
        yv = np.array([remap[int(c)] for c in y[va]])
        f1 = macro_f1(yv, pv, k)
        ba = bal_acc(yv, pv)
        n_b = max(n_batches, 1)
        hist.append({"epoch": ep + 1, "val_macro_f1": round(f1, 4), "val_balanced_accuracy": round(ba, 4),
                     "ce_loss": round(epoch_ce / n_b, 4), "jsd_loss": round(epoch_js / n_b, 6),
                     "total_loss": round(epoch_loss / n_b, 4)})
        print(f"{name} ep{ep + 1} ce {epoch_ce / n_b:.3f} jsd {epoch_js / n_b:.4f} loss {epoch_loss / n_b:.3f} "
              f"val F1 {f1:.4f} ({time.time() - t_start:.0f} s)", flush=True)
        if f1 > best:
            best, bad = f1, 0
            best_state = {kk: v.detach().to("cpu", copy=True) for kk, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    m.load_state_dict(best_state)
    os.makedirs(f"{OUT}/ckpt", exist_ok=True)
    torch.save({kk: (v.half() if v.is_floating_point() else v) for kk, v in best_state.items()},
               f"{OUT}/ckpt/{name}.pt")

    # Predictions: source test split, and all crops of Gope/WS/j4ckdev (using corrected splits)
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    res = {"run": name, **spec, "classes": ["normal", "defect"],
           "epochs_run": len(hist), "best_val_macro_f1": round(best, 4),
           "best_val_balanced_accuracy": round(max(h.get("val_balanced_accuracy", 0.0) for h in hist), 4) if hist else None,
           "early_stop_metric": "source validation Macro F1 (patience 3)",
           "train_s": round(time.time() - t_start), "history": hist, "lr": lr, "timm_id": mid, "eval": {}}

    # Standard predictions (logits)
    with gzip.open(f"{OUT}/preds/{name}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "dataset", "split", "y"] + [f"logit_{c}" for c in range(k)])
        for ds in ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]:
            Dd, yd = DATA[ds], DATA[ds]["binary"]
            idx = np.where(Dd["split"] == "test")[0] if ds == src else np.arange(len(Dd["ids"]))
            lg = predict(m, ds, idx, mean, std)
            for i, row in zip(idx, lg):
                w.writerow([Dd["ids"][i], ds, Dd["split"][i], int(yd[i])] + [f"{v:.4f}" for v in row])
            ok = np.isin(yd[idx], classes)
            if ok.sum():
                yt = np.array([remap[int(c)] for c in yd[idx][ok]])
                pt = lg[ok].argmax(1)
                res["eval"][ds] = {"role": "in_dataset_test" if ds == src else "cross_all",
                                   "n": int(ok.sum()), "macro_f1": round(macro_f1(yt, pt, k), 4),
                                   "bal_acc": round(bal_acc(yt, pt), 4), "acc": round(float((yt == pt).mean()), 4)}
                if ds != src:
                    te = Dd["split"][idx][ok] == "test"
                    res["eval"][ds]["test_split"] = {"n": int(te.sum()),
                                                     "macro_f1": round(macro_f1(yt[te], pt[te], k), 4),
                                                     "bal_acc": round(bal_acc(yt[te], pt[te]), 4)}

    # Perturbation predictions (long format: crop_id, dataset, split, perturb_type, level, p_defect)
    if PERTURB:
        perturb_results = run_perturbation(m, mean, std)  # name -> (type, level, p_defect[n_test])
        usk_test_idx = np.where(DATA["usk_coffee"]["split"] == "test")[0]
        usk_ids = [DATA["usk_coffee"]["ids"][i] for i in usk_test_idx]
        perturb_path = f"{OUT}/preds/{name}_perturb.csv.gz"
        expected_rows = len(usk_ids) * len(perturb_results)
        with gzip.open(perturb_path, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["crop_id", "dataset", "split", "perturb_type", "level", "p_defect"])
            for pname, (ptype, level, arr) in perturb_results.items():
                for i, crop_id in enumerate(usk_ids):
                    w.writerow([crop_id, "usk_coffee", "test", ptype, f"{level:g}", f"{float(arr[i]):.6f}"])
        # ---- verify the perturbation file ----
        with gzip.open(perturb_path, "rt") as f:
            rows = list(csv.DictReader(f))
        nrows = len(rows)
        finite = all(math.isfinite(float(r["p_defect"])) for r in rows)
        inrange = all(0.0 <= float(r["p_defect"]) <= 1.0 for r in rows)
        types_present = sorted({r["perturb_type"] for r in rows})
        ids_present = len({r["crop_id"] for r in rows})
        ok = (nrows == expected_rows and finite and inrange and ids_present == len(usk_ids)
              and "original" in types_present)
        print(f"perturb verify: rows {nrows}/{expected_rows} ids {ids_present}/{len(usk_ids)} "
              f"finite {finite} range[0,1] {inrange} types {types_present} ok={ok}", flush=True)
        if not ok:
            raise SystemExit(f"Perturbation verification FAILED for {name} (rows {nrows} expected {expected_rows}).")
        res["perturb_levels"] = list(perturb_results.keys())
        res["perturb_path"] = perturb_path

    os.makedirs(f"{OUT}/metrics", exist_ok=True)
    json.dump(res, open(f"{OUT}/metrics/{name}.json", "w"), indent=1)
    print("done", name, json.dumps({d: (v.get("macro_f1"), v.get("bal_acc")) for d, v in res["eval"].items()}), flush=True)
    del m, opt, best_state
    torch.cuda.empty_cache()


for spec in RUNS:
    run(spec)
print("ALL DONE", flush=True)