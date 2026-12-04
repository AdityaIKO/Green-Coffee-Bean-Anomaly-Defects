"""Training kernel template: consistency regularisation, source USK, binary task (v2 splits).

src/train/make_consistency_kernel.py fills in RUNS, SMOKE and PERTURB and writes one Kaggle kernel per batch.
Conditions (all ResNet-50, same base augmentation as train_template.py, same schedule and lr):
  A  one view per image (base augmentation only), cross-entropy                            (reference)
  C  three views (base; base + light gain; base + Gaussian noise), mean cross-entropy        (more augmentation)
  D  C + lambda * Jensen-Shannon divergence between the three views                          (consistency loss)
  B  AugMix (Hendrycks et al. 2020): clean view + two AugMix views, cross-entropy on the clean view +
     lambda * JSD over the three, official operations, severity 3, width 3, depth 1-3, alpha 1, lambda 12
Light gain is drawn from {0.9, 1.1} and noise sigma from {0.01, 0.02} (fixed values, one per image).
Each run trains on the USK train split and early-stops on USK validation MACRO F1 (as train_template.py), then saves
logits for the USK test split and every crop of Gope v2, WS v2 and j4ckdev. With PERTURB it also saves
preds/<run>_perturb.csv.gz: USK test split scored under fixed perturbations (seed 0). Hyperparameters are fixed in
advance and never tuned on a target. SMOKE only shortens training (40 steps); data and evaluation are complete.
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

RUNS = [{"backbone": "resnet50", "condition": "D", "lambda": 1.0, "lr": 0.0002, "views": "light_noise", "seed": 1}, {"backbone": "resnet50", "condition": "D", "lambda": 1.0, "lr": 0.0002, "views": "light_noise", "seed": 2}, {"backbone": "resnet50", "condition": "D", "lambda": 1.0, "lr": 0.0002, "views": "light_noise", "seed": 3}]          # list of {"backbone", "condition", "lambda", "lr", "views", "seed"}
SMOKE = False        # True: 40 training steps, then the full evaluation (pipeline check)
PERTURB = True    # True: also score the USK test split under fixed perturbations

TASK_SETS = ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia"]
EXPECT = {"usk_coffee": {"train": 5714, "val": 1143, "test": 1143}, "j4ckdev_colombia": {"train": 415, "val": 83, "test": 84},
          "gope": {"rows": 2038, "test": 292}, "ws_green_beans": {"rows": 18223, "test": 1661}}
BACKBONES = {"resnet50": "resnet50.a1_in1k"}
BS, EPOCHS, PATIENCE, WD, SIZE = 32, 15, 3, 0.05, 224
GAINS, SIGMAS = (0.9, 1.1), (0.01, 0.02)
PERT = [("original", None, None), ("dark_0.8", "gain", 0.8), ("dark_0.6", "gain", 0.6), ("dark_0.4", "gain", 0.4),
        ("bright_1.2", "gain", 1.2), ("bright_1.4", "gain", 1.4), ("bright_1.6", "gain", 1.6),
        ("noise_0.02", "noise", 0.02), ("noise_0.05", "noise", 0.05), ("noise_0.10", "noise", 0.10)]
OUT = "/kaggle/working"
dev = "cuda"

print("torch", torch.__version__, "timm", timm.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("No GPU attached; stopping before any work.")
torch.backends.cudnn.benchmark = True

# ---------- data: split files checked first, then everything into RAM ----------
root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/usk_coffee.csv", recursive=True))[0])
jpgs = {os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True) if not os.path.basename(p).startswith("._")}


def split_file(ds):
    if ds in ("gope", "ws_green_beans"):
        f = glob.glob(f"/kaggle/input/**/{ds}_v2.csv", recursive=True)
        assert len(f) == 1, (ds, f)
        return f[0]
    return os.path.join(root, f"{ds}.csv")


ROWS = {}
for ds in TASK_SETS:  # stop at start if any split differs from the expected counts
    rows = list(csv.DictReader(open(split_file(ds))))
    n = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    for key, want in EXPECT[ds].items():
        got = len(rows) if key == "rows" else n[key]
        if got != want:
            raise SystemExit(f"split check failed: {ds} {key} {got}, expected {want}")
    print(f"split check {ds}: {len(rows)} rows, train/val/test {n['train']}/{n['val']}/{n['test']}", flush=True)
    ROWS[ds] = rows
print("dataset root", root, "| jpgs", len(jpgs), flush=True)

DATA = {}


def load(p):
    im = Image.open(p).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


t0 = time.time()
for ds in TASK_SETS:
    rows = ROWS[ds]
    missing = [r["crop_id"] for r in rows if r["crop_id"] not in jpgs]
    if missing:
        raise SystemExit(f"{ds}: {len(missing)} crops missing, e.g. {missing[:3]}")
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda r: load(jpgs[r["crop_id"]]), rows)))
    DATA[ds] = {"X": torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(), "ids": [r["crop_id"] for r in rows],
                "split": np.array([r["split"] for r in rows]), "binary": np.array([int(r["binary"]) for r in rows])}
    print(f"loaded {ds}: {len(rows)} crops, {X.nbytes / 1e9:.2f} GB", flush=True)
print(f"data in RAM after {time.time() - t0:.0f} s", flush=True)


# ---------- GPU augmentation ----------
def augment_base(x):
    """x: float [0,1] NCHW on GPU. Random rotation, scale, shift, flip; mild brightness/contrast (train_template.py)."""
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


def pick(values, n, device):
    return torch.tensor(values, device=device)[torch.randint(0, len(values), (n,), device=device)].view(n, 1, 1, 1)


def views_light_noise(x):
    """Three views of the same images: base; base then light gain from {0.9, 1.1}; base then noise sigma from {0.01, 0.02}."""
    n = x.shape[0]
    v0 = augment_base(x)
    v1 = augment_base((x * pick(GAINS, n, x.device)).clamp(0, 1))
    v2 = augment_base((x + torch.randn_like(x) * pick(SIGMAS, n, x.device)).clamp(0, 1))
    return [v0, v1, v2]


# ---- AugMix (Hendrycks et al. 2020, official operation list; the ImageNet code: level ranges for 224 px) ----
import torchvision.transforms.v2.functional as TF  # noqa: E402

AM_SEVERITY, AM_WIDTH, AM_DEPTH, AM_ALPHA = 3, 3, -1, 1.0


def _lvl(level, maxval):
    return level * maxval / 10.0


def _sample_level():
    return float(np.random.uniform(low=0.1, high=AM_SEVERITY))


def _op(img, name):
    """img: uint8 CHW on GPU."""
    lv = _sample_level()
    s = 1 if np.random.rand() < 0.5 else -1
    if name == "autocontrast":
        return TF.autocontrast(img)
    if name == "equalize":
        return TF.equalize(img)
    if name == "posterize":
        return TF.posterize(img, 4 - int(_lvl(lv, 4)))
    if name == "solarize":
        return TF.solarize(img, 256 - int(_lvl(lv, 256)))
    if name == "rotate":
        return TF.rotate(img, s * int(_lvl(lv, 30)))
    if name == "shear_x":
        return TF.affine(img, angle=0.0, translate=[0, 0], scale=1.0, shear=[math.degrees(math.atan(s * _lvl(lv, 0.3))), 0.0])
    if name == "shear_y":
        return TF.affine(img, angle=0.0, translate=[0, 0], scale=1.0, shear=[0.0, math.degrees(math.atan(s * _lvl(lv, 0.3)))])
    if name == "translate_x":
        return TF.affine(img, angle=0.0, translate=[s * int(_lvl(lv, SIZE / 3)), 0], scale=1.0, shear=[0.0, 0.0])
    if name == "translate_y":
        return TF.affine(img, angle=0.0, translate=[0, s * int(_lvl(lv, SIZE / 3))], scale=1.0, shear=[0.0, 0.0])
    raise ValueError(name)


AM_OPS = ["autocontrast", "equalize", "posterize", "rotate", "solarize", "shear_x", "shear_y", "translate_x", "translate_y"]


def augmix_one(img):
    """img: float [0,1] CHW on GPU. Returns the AugMix image (float [0,1])."""
    u8 = (img * 255).round().to(torch.uint8)
    ws = np.float32(np.random.dirichlet([AM_ALPHA] * AM_WIDTH))
    m = np.float32(np.random.beta(AM_ALPHA, AM_ALPHA))
    mix = torch.zeros_like(img)
    for i in range(AM_WIDTH):
        a = u8
        for _ in range(AM_DEPTH if AM_DEPTH > 0 else np.random.randint(1, 4)):
            a = _op(a, AM_OPS[np.random.randint(len(AM_OPS))])
        mix += float(ws[i]) * a.float() / 255
    return (1 - float(m)) * img + float(m) * mix


def views_augmix(x):
    base = augment_base(x)
    return [base, torch.stack([augmix_one(i) for i in base]), torch.stack([augmix_one(i) for i in base])]


def jsd(logits_list):
    """Jensen-Shannon divergence between the views' predictions, in fp32 (AugMix form, batch mean)."""
    probs = [F.softmax(lg.float(), dim=1) for lg in logits_list]
    logm = torch.clamp(torch.stack(probs, 0).mean(0), 1e-7, 1).log()
    return sum(F.kl_div(logm, p, reduction="batchmean") for p in probs) / len(probs)


def predict(m, X, idx, mean, std, pert=None):
    """Logits in fp16 (fp32 again if not finite), as train_template.py. pert = (kind, value) is applied on [0,1] images."""
    m.eval()
    out = []
    g = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            x = X[idx[i:i + 256]].to(dev, non_blocking=True).float().div_(255)
            if pert and pert[0] == "gain":
                x = (x * pert[1]).clamp(0, 1)
            elif pert and pert[0] == "noise":
                x = (x + torch.randn(x.shape, generator=g, device=dev) * pert[1]).clamp(0, 1)
            x = (x - mean) / std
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


# ---------- one run ----------
def run(spec):
    cond, lam, lr, seed = spec["condition"], float(spec["lambda"]), float(spec["lr"]), int(spec["seed"])
    name = f"consistency_{cond}__{spec['backbone']}__s{seed}"
    if os.path.exists(f"{OUT}/metrics/{name}.json"):
        print("skip (done)", name, flush=True)
        return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    src, k = "usk_coffee", 2
    D, y = DATA[src], DATA[src]["binary"]
    tr, va = np.where(D["split"] == "train")[0], np.where(D["split"] == "val")[0]
    m = timm.create_model(BACKBONES[spec["backbone"]], pretrained=True, num_classes=k).to(dev).to(memory_format=torch.channels_last)
    mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    head = set(id(p) for p in m.get_classifier().parameters())
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in head], "lr": lr},
                             {"params": [p for p in m.parameters() if id(p) in head], "lr": lr * 10}], weight_decay=WD)
    steps_ep = max(1, len(tr) // BS)
    epochs = 1 if SMOKE else EPOCHS
    total = steps_ep * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / steps_ep) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    ytr = torch.tensor(y[tr])
    counts = torch.bincount(ytr, minlength=k).float()
    wts = (counts.sum() / (k * counts.clamp(min=1))).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    best, best_state, bad, hist = -1.0, None, 0, []
    t_start, g = time.time(), torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()][: steps_ep * BS]
        tl, tj, nb = 0.0, 0.0, 0
        for s in range(0, len(perm), BS):
            j = perm[s:s + BS]
            x = D["X"][j].to(dev, non_blocking=True).float().div_(255)
            yy = torch.tensor(y[j], device=dev)
            views = [augment_base(x)] if cond == "A" else views_augmix(x) if cond == "B" else views_light_noise(x)
            with torch.autocast("cuda", dtype=torch.float16):
                lgs = [m(((v - mean) / std).contiguous(memory_format=torch.channels_last)) for v in views]
            if cond == "B":
                ce = F.cross_entropy(lgs[0].float(), yy, weight=wts)
            else:
                ce = torch.stack([F.cross_entropy(lg.float(), yy, weight=wts) for lg in lgs]).mean()
            js = jsd(lgs) if len(lgs) > 1 else torch.zeros((), device=dev)
            loss = ce + lam * js if cond in ("B", "D") else ce
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss in {name}, epoch {ep + 1}, step {nb}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl, tj, nb = tl + loss.item(), tj + js.item(), nb + 1
            if SMOKE and nb >= 40:
                break
        pv = predict(m, D["X"], va, mean, std).argmax(1)
        f1 = macro_f1(y[va], pv, k)
        hist.append({"epoch": ep + 1, "val_macro_f1": round(f1, 4), "val_bal_acc": round(bal_acc(y[va], pv), 4),
                     "loss": round(tl / nb, 4), "jsd": round(tj / nb, 5)})
        print(f"{name} ep{ep + 1} loss {tl / nb:.3f} jsd {tj / nb:.5f} val F1 {f1:.4f} ({time.time() - t_start:.0f} s)", flush=True)
        if f1 > best:
            best, bad = f1, 0
            best_state = {kk: v.detach().to("cpu", copy=True) for kk, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(best_state)
    os.makedirs(f"{OUT}/ckpt", exist_ok=True)
    torch.save({kk: (v.half() if v.is_floating_point() else v) for kk, v in best_state.items()}, f"{OUT}/ckpt/{name}.pt")
    res = {"run": name, **spec, "task": "binary", "source": src, "variant": f"consistency_{cond}", "classes": ["normal", "defect"],
           "epochs_run": len(hist), "best_val_macro_f1": round(best, 4), "train_s": round(time.time() - t_start), "history": hist,
           "timm_id": BACKBONES[spec["backbone"]], "smoke": SMOKE, "eval": {}}
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    with gzip.open(f"{OUT}/preds/{name}.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["crop_id", "dataset", "split", "y", "logit_0", "logit_1"])
        for ds in TASK_SETS:
            Dd, yd = DATA[ds], DATA[ds]["binary"]
            idx = np.where(Dd["split"] == "test")[0] if ds == src else np.arange(len(Dd["ids"]))
            lg = predict(m, Dd["X"], idx, mean, std)
            assert np.isfinite(lg).all(), (name, ds)
            for i, row in zip(idx, lg):
                w.writerow([Dd["ids"][i], ds, Dd["split"][i], int(yd[i])] + [f"{v:.4f}" for v in row])
            yt, pt = yd[idx], lg.argmax(1)
            e = {"role": "in_dataset_test" if ds == src else "cross_all", "n": int(len(idx)), "macro_f1": round(macro_f1(yt, pt, k), 4),
                 "bal_acc": round(bal_acc(yt, pt), 4), "acc": round(float((yt == pt).mean()), 4)}
            if ds != src:
                te = Dd["split"][idx] == "test"
                e["test_split"] = {"n": int(te.sum()), "macro_f1": round(macro_f1(yt[te], pt[te], k), 4), "bal_acc": round(bal_acc(yt[te], pt[te]), 4)}
            res["eval"][ds] = e
    print("test_split sizes", {ds: (e["n"] if ds == src else e["test_split"]["n"]) for ds, e in res["eval"].items()}, flush=True)
    if PERTURB:
        te = np.where(D["split"] == "test")[0]
        S = {lab: predict(m, D["X"], te, mean, std, None if kind is None else (kind, v)) for lab, kind, v in PERT}
        with gzip.open(f"{OUT}/preds/{name}_perturb.csv.gz", "wt", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["crop_id", "y"] + [f"score_{lab}" for lab, _, _ in PERT])  # score = logit_1 - logit_0 (defect)
            for q, i in enumerate(te):
                w.writerow([D["ids"][i], int(y[i])] + [f"{S[lab][q, 1] - S[lab][q, 0]:.4f}" for lab, _, _ in PERT])
        o = S["original"].argmax(1)
        res["perturb_flip"] = {lab: round(float((S[lab].argmax(1) != o).mean()), 4) for lab, _, _ in PERT[1:]}
        print("perturb flips", json.dumps(res["perturb_flip"]), flush=True)
    os.makedirs(f"{OUT}/metrics", exist_ok=True)
    json.dump(res, open(f"{OUT}/metrics/{name}.json", "w"), indent=1)
    print("done", name, json.dumps({d: (v["macro_f1"], v["bal_acc"]) for d, v in res["eval"].items()}), flush=True)
    del m, opt, best_state
    torch.cuda.empty_cache()


for spec in RUNS:
    run(spec)
print("ALL DONE", flush=True)
