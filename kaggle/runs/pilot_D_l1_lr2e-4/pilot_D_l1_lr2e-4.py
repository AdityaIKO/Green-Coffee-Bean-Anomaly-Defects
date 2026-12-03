"""Training kernel template: consistency regularisation with multi-view augmentations.

src/train/make_consistency_kernel.py fills in RUNS and SMOKE and writes one Kaggle kernel per batch.
For each run: train on USK train split, early-stop on USK val balanced accuracy, then save
logits for USK test split and all crops of Gope (from gope_v2.csv) and WS (from ws_green_beans_v2.csv).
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
from scipy import ndimage

RUNS = [{"backbone": "resnet50", "condition": "D", "lambda": 1.0, "lr": 0.0002, "views": "light_noise_bgcrop", "seed": 1}]          # list of {"backbone", "condition", "lambda", "lr", "views", "seed"}
SMOKE = False        # True: few steps, small subsets (pipeline check)
CONDITION = "D"  # "A" | "C" | "D"
LAMBDA = 1.0      # float, used only for condition D
LR = 0.0002              # float, base learning rate
VIEWS = "light_noise_bgcrop"        # "light_noise" | "light_noise_bgcrop"
SEED = 1          # int
PERTURB = True    # bool, run perturbation evaluation after training
OWNER = "adityawahyuwijanarko"        # kaggle username for kernel id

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
torch.backends.cudnn.benchmark = True

# ---------- data: everything into RAM ----------
# Two dataset sources:
#   coffee-shift-crops: usk_coffee.csv, j4ckdev_colombia.csv, jpgs
#   coffee-shift-splits-v2: gope_v2.csv, ws_green_beans_v2.csv, jpgs
root_crops = os.path.dirname(sorted(glob.glob("/kaggle/input/coffee-shift-crops/**/usk_coffee.csv", recursive=True))[0])
root_splits = os.path.dirname(sorted(glob.glob("/kaggle/input/coffee-shift-splits-v2/**/gope_v2.csv", recursive=True))[0])

jpgs_crops = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob("/kaggle/input/coffee-shift-crops/**/*.jpg", recursive=True)
              if not os.path.basename(p).startswith("._")}
jpgs_splits = {os.path.splitext(os.path.basename(p))[0]: p
               for p in glob.glob("/kaggle/input/coffee-shift-splits-v2/**/*.jpg", recursive=True)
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


def get_masks_for_batch(indices):
    """Get bean masks for a batch of indices from USK training set."""
    masks = []
    for idx in indices:
        img = DATA["usk_coffee"]["X"][idx].permute(1, 2, 0).numpy()  # HWC uint8
        m = bean_mask(img)
        masks.append(torch.from_numpy(m))
    return torch.stack(masks)  # [n, h, w] bool


def make_views(x, indices, view_type):
    """Generate augmented views for consistency loss.
    view_type: 'light_noise' or 'light_noise_bgcrop'
    Returns list of view tensors, each [n, 3, h, w] in [0,1].
    """
    views = []
    n = x.shape[0]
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
        masks = get_masks_for_batch(indices)
        v3 = apply_bgcrop(x, masks)
        v3 = augment_base(v3)
        views.append(v3)

    return views


def js_divergence(logits_list):
    """Jensen-Shannon divergence between multiple logit distributions.
    logits_list: list of [n, k] tensors. Returns scalar mean JS over batch.
    """
    # Convert to probabilities
    probs = [F.softmax(lg, dim=1) for lg in logits_list]  # each [n, k]
    # Mean distribution
    m = torch.stack(probs, 0).mean(0)  # [n, k]
    # KL divergence from each to mean
    kl_sum = 0
    for p in probs:
        kl_sum += F.kl_div(torch.log(m + 1e-12), p, reduction="none").sum(1)  # [n]
    js = (kl_sum / len(probs)).mean()  # scalar
    return js


def batches(X, idx, mean, std, aug, view_type):
    for i in range(0, len(idx), BS if aug else 256):
        j = idx[i:i + (BS if aug else 256)]
        x = X[j].to(dev, non_blocking=True).float().div_(255)
        if aug:
            view_tensors = make_views(x, j, view_type)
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
    """Predict USK test split under dark/bright/noise perturbations.
    Returns dict mapping perturbation_name -> p_defect array [n_test].
    """
    m.eval()
    usk = DATA["usk_coffee"]
    test_idx = np.where(usk["split"] == "test")[0]
    results = {}

    # Dark factors
    for factor in [0.8, 0.6, 0.4]:
        name = f"dark_{factor}"
        preds = []
        with torch.no_grad():
            for _, x in batches(usk["X"], test_idx, mean, std, False, VIEWS):
                x = x * factor
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(x).float()
                if not torch.isfinite(lg).all():
                    lg = m(x).float()
                preds.append(lg.cpu())
        logits = torch.cat(preds, 0).numpy()
        p_defect = 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0])))  # sigmoid of logit diff
        results[name] = p_defect

    # Bright factors
    for factor in [1.2, 1.4, 1.6]:
        name = f"bright_{factor}"
        preds = []
        with torch.no_grad():
            for _, x in batches(usk["X"], test_idx, mean, std, False, VIEWS):
                x = (x * factor).clamp(0, 1)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(x).float()
                if not torch.isfinite(lg).all():
                    lg = m(x).float()
                preds.append(lg.cpu())
        logits = torch.cat(preds, 0).numpy()
        p_defect = 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0])))
        results[name] = p_defect

    # Noise sigmas (fixed seed for reproducibility)
    for sigma in [0.02, 0.05, 0.10]:
        name = f"noise_{sigma}"
        preds = []
        g = torch.Generator(device=dev).manual_seed(SEED + 1000)
        with torch.no_grad():
            for _, x in batches(usk["X"], test_idx, mean, std, False, VIEWS):
                noise = torch.randn_like(x, generator=g) * sigma
                x = (x + noise).clamp(0, 1)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(x).float()
                if not torch.isfinite(lg).all():
                    lg = m(x).float()
                preds.append(lg.cpu())
        logits = torch.cat(preds, 0).numpy()
        p_defect = 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0])))
        results[name] = p_defect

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

    src = "usk_coffee"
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
    g = torch.Generator(device=dev).manual_seed(seed)
    ymap = dict(zip(tr.tolist(), ytr.tolist()))

    for ep in range(epochs):
        m.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()][: steps_ep * BS]
        epoch_loss = 0.0
        n_batches = 0
        for n, (j, view_batch) in enumerate(batches(D["X"], perm, mean, std, True, views)):
            yy = torch.tensor([ymap[int(i)] for i in j], device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                # Forward pass on each view
                logits_views = [m(v.contiguous(memory_format=torch.channels_last)) for v in view_batch]
                # Cross-entropy on each view
                ce_losses = [F.cross_entropy(lg, yy, weight=wts) for lg in logits_views]
                C = torch.stack(ce_losses).mean()
                loss = C
                if condition == "D":
                    js = js_divergence(logits_views)
                    loss = C + lam * js
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            epoch_loss += loss.item()
            n_batches += 1
            if SMOKE and n >= 3:
                break

        # Validation in fp32
        pv = predict(m, src, va, mean, std).argmax(1)
        yv = np.array([remap[int(c)] for c in y[va]])
        ba = bal_acc(yv, pv)
        hist.append({"epoch": ep + 1, "val_balanced_accuracy": round(ba, 4), "loss": round(epoch_loss / max(n_batches, 1), 4)})
        print(f"{name} ep{ep + 1} loss {epoch_loss / max(n_batches, 1):.3f} val BA {ba:.4f} ({time.time() - t_start:.0f} s)", flush=True)
        if ba > best:
            best, bad = ba, 0
            best_state = {kk: v.detach().to("cpu", copy=True) for kk, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    m.load_state_dict(best_state)
    os.makedirs(f"{OUT}/ckpt", exist_ok=True)
    torch.save({kk: (v.half() if v.is_floating_point() else v) for kk, v in best_state.items()},
               f"{OUT}/ckpt/{name}.pt")

    # Predictions: USK test split, and all crops of Gope and WS (using their corrected splits)
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    res = {"run": name, **spec, "classes": ["normal", "defect"],
           "epochs_run": len(hist), "best_val_balanced_accuracy": round(best, 4),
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

    # Perturbation predictions
    if PERTURB:
        perturb_results = run_perturbation(m, mean, std)
        usk_test_idx = np.where(DATA["usk_coffee"]["split"] == "test")[0]
        usk_ids = [DATA["usk_coffee"]["ids"][i] for i in usk_test_idx]
        with gzip.open(f"{OUT}/preds/{name}_perturb.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            header = ["crop_id"] + list(perturb_results.keys())
            w.writerow(header)
            for i, crop_id in enumerate(usk_ids):
                row = [crop_id] + [f"{perturb_results[k][i]:.6f}" for k in perturb_results.keys()]
                w.writerow(row)
        res["perturb_levels"] = list(perturb_results.keys())

    os.makedirs(f"{OUT}/metrics", exist_ok=True)
    json.dump(res, open(f"{OUT}/metrics/{name}.json", "w"), indent=1)
    print("done", name, json.dumps({d: (v.get("macro_f1"), v.get("bal_acc")) for d, v in res["eval"].items()}), flush=True)
    del m, opt, best_state
    torch.cuda.empty_cache()


for spec in RUNS:
    run(spec)
print("ALL DONE", flush=True)