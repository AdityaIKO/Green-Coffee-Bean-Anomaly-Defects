"""Time 200 training steps per backbone at 224 px, batch 32, mixed precision.

Runs on a Kaggle GPU kernel with the crop dataset attached. Writes timing.csv to the working dir.
Weights are randomly initialised: step time does not depend on weight values, and the kernel
needs no internet (timm is preinstalled on Kaggle). CLIP B/16 uses timm's identical architecture.
"""
import csv
import glob
import os
import time

import torch  # noqa: E402
import timm  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms as T  # noqa: E402

STEPS, BS, WARM = 200, 32, 20
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("No GPU attached to this kernel session; stopping before any work.")
dev = "cuda"
paths = sorted(glob.glob("/kaggle/input/**/*.jpg", recursive=True))
if not paths:  # dataset kept the zips: extract to the working dir
    import zipfile
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        zipfile.ZipFile(z).extractall("/kaggle/working/crops")
    paths = sorted(glob.glob("/kaggle/working/crops/**/*.jpg", recursive=True))
paths = [p for p in paths if not os.path.basename(p).startswith("._")][:20000]
print("images found:", len(paths), flush=True)

# Warm the page cache: /kaggle/input is network-mounted and the first read of each file is slow.
# Run 1 (results/timing/run1_coldcache) showed step times falling in run order because of this.
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
_t = time.time()
with ThreadPoolExecutor(16) as ex:
    nbytes = sum(ex.map(lambda q: len(open(q, "rb").read()), paths))
print(f"cache warmed: {nbytes / 1e6:.0f} MB in {time.time() - _t:.0f} s", flush=True)

tf = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class DS(Dataset):
    def __len__(self):
        return len(paths)

    def __getitem__(self, i):
        return tf(Image.open(paths[i]).convert("RGB")), i % 2


MODELS = {
    "resnet50": ("timm", "resnet50.a1_in1k"),
    "efficientnet_b0": ("timm", "efficientnet_b0.ra_in1k"),
    "vit_b16": ("timm", "vit_base_patch16_224.augreg2_in21k_ft_in1k"),
    "swin_t": ("timm", "swin_tiny_patch4_window7_224.ms_in1k"),
    "dinov2_s14_ft": ("timm", "vit_small_patch14_dinov2.lvd142m"),
    "dinov2_b14_ft": ("timm", "vit_base_patch14_dinov2.lvd142m"),
}


def run(name, src, mid, frozen=False):
    kw = {"img_size": 224} if "dinov2" in mid else {}
    m = timm.create_model(mid, pretrained=False, num_classes=2, **kw).to(dev)
    if frozen:
        for n, p in m.named_parameters():
            p.requires_grad = n.startswith("head")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    dl = DataLoader(DS(), batch_size=BS, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    it = iter(dl)
    torch.cuda.reset_peak_memory_stats()
    m.train()
    for step in range(STEPS + WARM):
        if step == WARM:
            torch.cuda.synchronize()
            t0 = time.time()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 1e9
    # GPU-only: same steps on a fixed batch already on the GPU (no decoding, no augmentation)
    xs, ys = x.clone(), y.clone()
    for step in range(STEPS + WARM):
        if step == WARM:
            torch.cuda.synchronize()
            t1 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(m(xs), ys)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt_gpu = time.time() - t1
    print(f"{name}: {dt / STEPS * 1000:.1f} ms/step, {STEPS * BS / dt:.0f} img/s, gpu-only {dt_gpu / STEPS * 1000:.1f} ms/step, peak {mem:.1f} GB", flush=True)
    del m, opt
    torch.cuda.empty_cache()
    return {"model": name, "ms_per_step": round(dt / STEPS * 1000, 1), "img_per_s": round(STEPS * BS / dt),
            "gpu_only_ms_per_step": round(dt_gpu / STEPS * 1000, 1),
            "peak_gb": round(mem, 2), "gpu": torch.cuda.get_device_name(0), "batch": BS, "amp": "fp16", "timm": timm.__version__}


def embed_rate():
    """Forward-only throughput for frozen DINOv2-B and CLIP ViT-B/16 (embedding extraction)."""
    out = []
    for name, build in [
        ("dinov2_b14_embed", lambda: timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224)),
        ("clip_b16_embed", lambda: timm.create_model("vit_base_patch16_clip_224.openai", pretrained=False, num_classes=0)),
    ]:
        m = build().to(dev).eval()
        dl = DataLoader(DS(), batch_size=128, num_workers=4)
        n, t0 = 0, None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for k, (x, _) in enumerate(dl):
                if k == 2:
                    torch.cuda.synchronize()
                    t0, n = time.time(), 0
                m(x.to(dev))
                n += len(x)
                if k == 30:
                    break
        torch.cuda.synchronize()
        rate = n / (time.time() - t0)
        print(f"{name}: {rate:.0f} img/s", flush=True)
        out.append({"model": name, "ms_per_step": "", "img_per_s": round(rate), "gpu_only_ms_per_step": "", "peak_gb": "",
                    "gpu": torch.cuda.get_device_name(0), "batch": 128, "amp": "fp16", "timm": timm.__version__})
        del m
        torch.cuda.empty_cache()
    return out


rows = [run(n, *spec) for n, spec in MODELS.items()]
rows.append(run("dinov2_b14_linear", "timm", "vit_base_patch14_dinov2.lvd142m", frozen=True))
rows += embed_rate()
with open("timing.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
