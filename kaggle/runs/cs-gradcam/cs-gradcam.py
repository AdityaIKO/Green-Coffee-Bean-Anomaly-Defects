"""Grad-CAM panels: USK-trained models (seed 1), original model on original images vs border-only model on
border-only images (outer 7% frame kept, centre grey). ResNet-50: last conv stage. DINOv2-B: Grad-CAM on the
patch tokens after the last block's first norm (16 x 16 grid). Explained class = predicted class.
Images: 8 USK test beans (4 normal, 4 defect) and 4 beans from each other binary dataset (2 normal, 2 defect),
fixed by seed 0. Writes figures/gradcam_<backbone>.png and figures/gradcam_cases.csv.
"""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

dev, SIZE, W = "cuda", 224, round(224 * 0.07)
root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gope.csv", recursive=True))[0])
jpgs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True)
        if not os.path.basename(p).startswith("._")}
rng = np.random.default_rng(0)
cases = []
for ds, n in (("usk_coffee", 4), ("gope", 2), ("ws_green_beans", 2), ("j4ckdev_colombia", 2)):
    rows = [r for r in csv.DictReader(open(os.path.join(root, f"{ds}.csv"))) if r["split"] == "test"]
    for lab in ("0", "1"):
        pool = [r for r in rows if r["binary"] == lab]
        for r in rng.choice(pool, min(n, len(pool)), replace=False):
            cases.append((ds, r["crop_id"], int(lab)))


def img(cid):
    im = Image.open(jpgs[cid]).convert("RGB")
    return np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC) if im.size != (SIZE, SIZE) else im)


def border(a):
    b = a.copy()
    b[W:SIZE - W, W:SIZE - W] = 128
    return b


TIMM = {"resnet50": "resnet50.a1_in1k", "dinov2_b14": "vit_base_patch14_dinov2.lvd142m"}


def load(bb, suffix):
    ck = glob.glob(f"/kaggle/input/**/ckpt/binary__usk_coffee__{bb}__s1{suffix}.pt", recursive=True)
    assert len(ck) >= 1, (bb, suffix)
    kw = {"img_size": SIZE} if "dinov2" in bb else {}
    m = timm.create_model(TIMM[bb], pretrained=False, num_classes=2, **kw)
    m.load_state_dict({k: v.float() for k, v in torch.load(ck[0], map_location="cpu").items()})
    return m.to(dev).eval()


def gradcam(m, bb, a):
    mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    x = (torch.from_numpy(a).permute(2, 0, 1)[None].float().to(dev) / 255 - mean) / std
    store = {}
    layer = m.layer4 if bb == "resnet50" else m.blocks[-1].norm1
    h1 = layer.register_forward_hook(lambda mod, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda mod, gi, go: store.__setitem__("g", go[0]))
    out = m(x)
    c = int(out.argmax(1))
    m.zero_grad()
    out[0, c].backward()
    h1.remove(); h2.remove()
    A, G = store["a"].detach(), store["g"].detach()
    if bb == "resnet50":
        cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1))[0]
    else:
        A, G = A[0, 1:], G[0, 1:]           # drop the class token; 256 patch tokens
        n = int(round(A.shape[0] ** 0.5))
        cam = F.relu((G.mean(0, keepdim=True) * A).sum(1)).reshape(n, n)
    cam = F.interpolate(cam[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    p = torch.softmax(out, 1)[0, 1].item()
    return cam.cpu().numpy(), c, p


os.makedirs("/kaggle/working/figures", exist_ok=True)
rec = []
for bb in TIMM:
    m0, m1 = load(bb, ""), load(bb, "__border")
    fig, ax = plt.subplots(4, len(cases), figsize=(1.6 * len(cases), 7))
    for j, (ds, cid, y) in enumerate(cases):
        a = img(cid)
        b = border(a)
        c0, k0, p0 = gradcam(m0, bb, a)
        c1, k1, p1 = gradcam(m1, bb, b)
        for i, (im_, cam, t) in enumerate(((a, None, f"{ds.split('_')[0]} y={y}"), (a, c0, f"orig p={p0:.2f}"),
                                           (b, None, "border-only"), (b, c1, f"border p={p1:.2f}"))):
            ax[i, j].imshow(im_)
            if cam is not None:
                ax[i, j].imshow(cam, cmap="jet", alpha=0.45)
            ax[i, j].set_title(t, fontsize=6)
            ax[i, j].axis("off")
        cen = c0[W:SIZE - W, W:SIZE - W].sum() / (c0.sum() + 1e-8)
        rec.append({"backbone": bb, "dataset": ds, "crop_id": cid, "y": y, "p_defect_orig": round(p0, 3),
                    "p_defect_border": round(p1, 3), "cam_mass_inside_frame_orig": round(float(cen), 3)})
    fig.suptitle(f"{bb}, trained on USK: original model (rows 1-2) vs border-only model (rows 3-4)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"/kaggle/working/figures/gradcam_{bb}.png", dpi=160)
    plt.close(fig)
with open("/kaggle/working/figures/gradcam_cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rec[0])); w.writeheader(); w.writerows(rec)
print("ALL DONE", flush=True)
