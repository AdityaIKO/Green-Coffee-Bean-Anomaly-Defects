"""RQ4 field test: tile embeddings for the Amadea grade photos (half resolution, 2120 x 1192).
Non-overlapping 120 px tiles (about one bean), resized to 224, embedded with DINOv2-B (timm, pooled) and CLIP
ViT-B/16 (open_clip, OpenAI), same preprocessing as cs-embed. Tile label: 1 if a defect box centre lies inside.
Writes emb/amadea_<backbone>.npz (emb fp16) and emb/amadea_tiles.csv (photo, grade, row, col, n_box_centres).
"""
import csv
import glob
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=True)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import timm  # noqa: E402
import open_clip  # noqa: E402
from PIL import Image  # noqa: E402

assert torch.cuda.is_available()
dev, T = "cuda", 120
root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/photos.csv", recursive=True))[0])
photos = list(csv.DictReader(open(os.path.join(root, "photos.csv"))))
boxes = list(csv.DictReader(open(os.path.join(root, "boxes.csv"))))
cent = {}
for b in boxes:
    cent.setdefault(b["file"], []).append((float(b["x"]) + float(b["w"]) / 2, float(b["y"]) + float(b["h"]) / 2))
files = {os.path.basename(p): p for p in glob.glob(os.path.join(root, "**/*.jpg"), recursive=True)}
clip_model = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")[0]
MODELS = {
    "dinov2_b14": (timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224),
                   (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip_b16": (clip_model.visual, open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD),
}
MODELS = {k: (m.to(dev).eval(), torch.tensor(mu, device=dev).view(1, 3, 1, 1), torch.tensor(sd, device=dev).view(1, 3, 1, 1))
          for k, (m, mu, sd) in MODELS.items()}
meta, embs = [], {k: [] for k in MODELS}
t0 = time.time()
for n_ph, ph in enumerate(photos):  # stream one photo at a time (all tiles of 900 photos would need ~21 GB)
    a = np.asarray(Image.open(files[ph["file"]]).convert("RGB"))
    H, W = a.shape[:2]
    cs = cent.get(ph["file"], [])
    tiles = []
    for r in range(H // T):
        for c in range(W // T):
            tiles.append(np.asarray(Image.fromarray(a[r * T:(r + 1) * T, c * T:(c + 1) * T]).resize((224, 224), Image.BICUBIC)))
            n = sum(c * T <= x < (c + 1) * T and r * T <= y < (r + 1) * T for x, y in cs)
            meta.append({"file": ph["file"], "grade": ph["grade"], "row": r, "col": c, "n_box_centres": n})
    x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).to(dev).float().div_(255)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k, (m, mu, sd) in MODELS.items():
            embs[k].append(m((x - mu) / sd).float().cpu().numpy().astype(np.float16))
    if n_ph % 100 == 0:
        print(n_ph, "photos", round(time.time() - t0), "s", flush=True)
os.makedirs("/kaggle/working/emb", exist_ok=True)
with open("/kaggle/working/emb/amadea_tiles.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)
for k in MODELS:
    E = np.concatenate(embs[k])
    np.savez_compressed(f"/kaggle/working/emb/amadea_{k}.npz", emb=E)
    print(k, E.shape, flush=True)
print("ALL DONE", flush=True)
