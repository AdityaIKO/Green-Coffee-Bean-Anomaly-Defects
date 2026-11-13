"""Frozen embeddings for every crop: DINOv2-S/14, DINOv2-B/14 (timm, pooled pre-head features) and
CLIP ViT-B/16 image embeddings (open_clip, OpenAI weights). 224 px, no augmentation, fp16.
Writes /kaggle/working/emb/<backbone>.npz with ids and features. Linear probes run on CPU locally.
"""
import csv
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=True)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import timm  # noqa: E402
import open_clip  # noqa: E402
from PIL import Image  # noqa: E402

assert torch.cuda.is_available(), "no GPU"
dev = "cuda"
root = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gope.csv", recursive=True))[0])
jpgs = {os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True) if not os.path.basename(p).startswith("._")}
ids = []
for ds in ["usk_coffee", "gope", "ws_green_beans", "j4ckdev_colombia", "gcb_sca", "himawan_sni"]:
    ids += [r["crop_id"] for r in csv.DictReader(open(os.path.join(root, f"{ds}.csv")))]
miss = [i for i in ids if i not in jpgs]
assert not miss, f"{len(miss)} missing"


def load(i):
    im = Image.open(jpgs[i]).convert("RGB")
    return np.asarray(im.resize((224, 224), Image.BICUBIC) if im.size != (224, 224) else im, dtype=np.uint8)


t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    X = torch.from_numpy(np.stack(list(ex.map(load, ids)))).permute(0, 3, 1, 2).contiguous()
print(f"{len(ids)} crops in RAM in {time.time() - t0:.0f} s", flush=True)

clip_model = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")[0]
MODELS = {
    "dinov2_s14": (timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224),
                   (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "dinov2_b14": (timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224),
                   (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip_b16": (clip_model.visual, open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD),
}
os.makedirs("/kaggle/working/emb", exist_ok=True)
for name, (m, mean, std) in MODELS.items():
    m = m.to(dev).eval()
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    out = []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(ids), 256):
            x = X[i:i + 256].to(dev).float().div_(255)
            out.append(m((x - mean) / std).float().cpu())
    E = torch.cat(out).numpy().astype(np.float16)
    np.savez_compressed(f"/kaggle/working/emb/{name}.npz", ids=np.array(ids), emb=E)
    print(f"{name}: {E.shape} in {time.time() - t0:.0f} s", flush=True)
    m.cpu()
    torch.cuda.empty_cache()
print("ALL DONE", flush=True)
