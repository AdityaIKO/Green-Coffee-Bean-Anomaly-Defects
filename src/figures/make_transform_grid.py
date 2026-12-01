#!/usr/bin/env python
"""Generate transform_grid.png: 16 examples of consistency augmentations (both classes, train split)."""
import csv
import glob
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIZE = 224
SEED = 1

# Inlined bean_mask
import ndimage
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


def load_image(p):
    im = Image.open(p).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def augment_base(x):
    """x: float [0,1] CHW tensor."""
    n = 1
    ang = torch.rand(n) * 2 * np.pi
    sc = 1 / (0.85 + 0.3 * torch.rand(n))
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos * flip, -sin, (torch.rand(n) - 0.5) * 0.1], 1),
                         torch.stack([sin * flip, cos, (torch.rand(n) - 0.5) * 0.1], 1)], 1)
    x = x.unsqueeze(0)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = 1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.2
    c = 1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.2
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c + m * b).clamp(0, 1)
    return x.squeeze(0)


def apply_light(x, gain):
    return (x * gain).clamp(0, 1)


def apply_noise(x, sigma):
    noise = torch.randn_like(x) * sigma
    return (x + noise).clamp(0, 1)


def apply_bgcrop(x, mask):
    """Background outside bean mask set to random grey [100,180], plus random 85-100% crop."""
    c, h, w = x.shape
    grey = torch.randint(100, 181, (1, 1, 1), dtype=torch.float32) / 255.0
    mask = mask.unsqueeze(0).float()
    x = x * mask + grey * (1 - mask)
    scale = 0.85 + 0.15 * torch.rand(1).item()
    ch, cw = int(h * scale), int(w * scale)
    ty = torch.randint(0, h - ch + 1, (1,)).item()
    tx = torch.randint(0, w - cw + 1, (1,)).item()
    cropped = x[:, ty:ty+ch, tx:tx+cw].unsqueeze(0)
    cropped = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)
    return cropped.squeeze(0).clamp(0, 1)


def make_views(img_tensor, mask, view_type="light_noise_bgcrop"):
    """Generate all views for one image."""
    views = {}
    # Original + base aug
    v0 = augment_base(img_tensor)
    views["original"] = v0

    # Light + base aug
    gain = 0.9 + 0.2 * torch.rand(1).item()
    v1 = apply_light(img_tensor, gain)
    v1 = augment_base(v1)
    views["light"] = v1

    # Noise + base aug
    sigma = 0.01 + 0.01 * torch.rand(1).item()
    v2 = apply_noise(img_tensor, sigma)
    v2 = augment_base(v2)
    views["noise"] = v2

    if view_type == "light_noise_bgcrop":
        # Bgcrop + base aug
        v3 = apply_bgcrop(img_tensor, mask)
        v3 = augment_base(v3)
        views["bgcrop"] = v3

    return views


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Find dataset root
    root = os.path.dirname(sorted(glob.glob("**/usk_coffee.csv", recursive=True))[0])
    jpgs = {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob("**/*.jpg", recursive=True) if not os.path.basename(p).startswith("._")}

    # Load USK CSV
    rows = list(csv.DictReader(open(os.path.join(root, "usk_coffee.csv"))))
    train_rows = [r for r in rows if r["split"] == "train"]
    normal_rows = [r for r in train_rows if r["binary"] == "0"]
    defect_rows = [r for r in train_rows if r["binary"] == "1"]

    # Sample 8 normal + 8 defect
    random.shuffle(normal_rows)
    random.shuffle(defect_rows)
    selected = normal_rows[:8] + defect_rows[:8]

    # Load images and masks
    images = []
    masks = []
    labels = []
    for r in selected:
        img = load_image(jpgs[r["crop_id"]])
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask = bean_mask(img)
        mask_tensor = torch.from_numpy(mask)
        images.append(img_tensor)
        masks.append(mask_tensor)
        labels.append(int(r["binary"]))

    # Generate views for each
    all_views = []
    for img, mask in zip(images, masks):
        views = make_views(img, mask, "light_noise_bgcrop")
        all_views.append(views)

    # Create grid: 4 rows (original, light, noise, bgcrop) x 16 columns (8 normal + 8 defect)
    # Actually the task says "16 examples, both classes, train split" - let's do 4x4 grid per class
    # or 2x8 grid showing all views for 16 images
    # Let's do: 4 view types x 4 images per class = 16 per class, 32 total
    # But "16 examples" suggests 16 total. Let's do 2 classes x 8 images = 16, showing all 4 views per image
    # That would be 4 rows x 16 cols = 64 subplots. Let's do 4 rows (views) x 8 cols (4 normal + 4 defect) = 32
    # Actually, re-reading: "16 examples, both classes, train split" - 16 total images, 8 per class
    # Show all 4 views for each -> 4x16 grid

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_images = 16  # 8 normal + 8 defect
    n_views = 4
    fig, axes = plt.subplots(n_views, n_images, figsize=(24, 6))
    fig.suptitle("Consistency Augmentation Views (USK train split)", fontsize=16)

    view_names = ["original", "light", "noise", "bgcrop"]

    for col in range(n_images):
        views = all_views[col]
        label = labels[col]
        for row, vname in enumerate(view_names):
            ax = axes[row, col]
            img = views[vname].permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.axis("off")
            if row == 0:
                ax.set_title(f"{'normal' if label == 0 else 'defect'}\n{vname}", fontsize=8)
            elif row == 1:
                ax.set_title(vname, fontsize=8)

    plt.tight_layout()
    out_path = "results/teamruns/T1/transform_grid.png"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()