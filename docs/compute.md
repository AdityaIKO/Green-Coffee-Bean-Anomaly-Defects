# Compute and storage

Measured on 2026-11-12.

## Laptop
| Item | Value |
| --- | --- |
| Machine | Apple M2, 8 GB unified memory, macOS (Darwin 24.6) |
| GPU | Apple MPS only; no CUDA |
| Internal disk free | 4.7 GB of 228 GB |
| Python | 3.12.3 (python.org framework build) in `.venv/` on the external drive |

Decision: training runs on Kaggle GPUs. Data prep, hashing, statistics, figures and writing run locally on CPU.
The 200-step timing per backbone was measured on a Kaggle Tesla T4 on 2026-11-13 (Gate G4).

## External drive
| Item | Value |
| --- | --- |
| Device | WD My Passport 25E1 (2.5-inch portable hard disk, spinning) |
| Volume | "Aditya IKO " (trailing space), exFAT, 931 GB, 417 GB free |
| Link | USB at 480 Mb/s (USB 2.0 speed), though the drive supports USB 3 |
| Sequential write | 39 MB/s (1 GB file) |
| Sequential read | 33 MB/s (1 GB file) |
| Small-file read | 67 files/s (1,600 USK JPGs of 8 KB) |

Downloads were running during the test, so these are lower bounds.

Consequences and mitigations:
- Reading many small crops is slow. Crops will be packed into a few large shard files (one per
  dataset and split) for training and for the Kaggle upload.
- Plugging the drive straight into a USB-C/USB 3 port with a USB 3 cable should give about
  3 to 4 times the throughput. Worth trying before data prep.
- exFAT: macOS writes `._*` sidecar files. They are git-ignored, skipped by every loader, and
  excluded from the release. Python 3.11.7 crashed on `._*.pth` files in the venv; Python 3.12.3
  ignores hidden `.pth` files, so the venv uses 3.12. `uv pip install` fails on some wheels
  because of the sidecars; `python -m pip install` works.

## GPU budget (G4, measured 2026-11-13)

Kaggle kernel, Tesla T4 (16 GB), torch 2.11 + CUDA 13.0, timm 1.0.30, 224 px, batch 32, fp16 AMP,
200 timed steps after 20 warm-up steps, real crops with augmentation (`kaggle/timing/timing.py`).
Weights were randomly initialised: step time does not depend on weight values.

| Model | ms/step | img/s | GPU-only ms/step | Peak GB |
| --- | --- | --- | --- | --- |
| ResNet-50 | 122.6 | 261 | 122.7 | 1.89 |
| EfficientNet-B0 | 95.6 | 335 | 82.3 | 1.54 |
| ViT-B/16 | 251.0 | 127 | 251.2 | 3.75 |
| Swin-T | 182.7 | 175 | 180.6 | 2.80 |
| DINOv2 ViT-S/14, fine-tune | 128.3 | 249 | 126.9 | 2.00 |
| DINOv2 ViT-B/14, fine-tune | 333.5 | 96 | 330.2 | 4.71 |
| DINOv2 ViT-B/14, frozen + linear head | 105.2 | 304 | 104.9 | 0.59 |
| DINOv2 ViT-B/14, embedding (batch 128) | | 311 | | |
| CLIP ViT-B/16, embedding (batch 128) | | 418 | | |

GPU-only time (fixed batch already on the GPU) matches the real step time for every model except
EfficientNet-B0, where JPEG decoding and augmentation cost about 14%. Training is GPU-bound.
Peak memory is at most 4.7 GB, so batch 32 fits on a T4 with room to spare.

Run 1 (`results/timing/run1_coldcache/`) is kept but not used: `/kaggle/input` is network-mounted,
the first read of each file is slow, and step times fell in run order (ResNet-50 606 ms/step).
Run 2 reads every image once before timing.

Choice: Swin-T is the supervised transformer (brief: ViT-B/16 or Swin-T); it is 27% faster than ViT-B/16.

Budget (`python src/tools/gpu_budget.py`, written to `results/timing/budget.csv`). Assumptions:
training-split sizes from `splits/`, 15 epochs cap, evaluation adds 35% to training time, 3 min
overhead per run, few-shot k = 10 to 200 per class with 30 epochs (minimum 100 steps) budgeted at the
slowest backbone (DINOv2-B), linear probes on cached embeddings (CPU).

| Block | Runs | T4 GPU hours |
| --- | --- | --- |
| Embedding extraction (DINOv2-B, CLIP B/16; 4 image variants) | 2 | 0.4 |
| Fine-tune grid (5 backbones x 8 source-task cells x 3 seeds) | 120 | 20.2 |
| Few-shot full fine-tune (24 ordered pairs x 5 k x 3 seeds) | 360 | 20.3 |
| Few-shot linear probes (2 backbones, cached embeddings) | 864 | CPU |
| Factor tests | 20 | 4.6 |
| Conformal batch simulation | | CPU |
| **Total** | | **45.6** |

The brief estimated 25 to 35 h for 4 fine-tuned backbones; the plan has 5 (ResNet-50,
EfficientNet-B0, Swin-T, DINOv2-S, DINOv2-B), giving 120 runs instead of ~96.
Schedule against the Kaggle weekly quota (about 30 GPU hours):
- Week 2: embeddings, fine-tune grid and factor tests, 25.2 h.
- Week 3: few-shot fine-tunes, 20.3 h.

Both weeks fit under the quota without cuts.
The few-shot block is an upper bound: if the best backbone at G5 is not DINOv2-B, it shrinks by up to 2.7 times (ResNet-50).
