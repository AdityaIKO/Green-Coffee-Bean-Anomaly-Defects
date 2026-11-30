# Poster fallback, v2

Built 2026-12-01 01:38 WIB by `src/eval/poster_v2.py`. Use this if the runs are not finished.

Balanced accuracy in %, [95% CI from 2,000 group bootstraps of the test beans]. 9 pairs: train on USK, Gope or j4ckdev; test on the other two and on WS
(v2 scene test split, 1,661 crops in only 12 scenes, so WS intervals are wide). j4ckdev is a same-photo test.

## 1. Main drop result: frozen probes (final)

| Model | Runs | In-dataset | Unseen | Drop (points) |
|---|---|---|---|---|
| DINOv2-S probe | deterministic, final | 91.8 [88.8, 94.5] | 68.7 [67.1, 70.7] | 23.1 [19.5, 26.1] |
| DINOv2-B probe | deterministic, final | 92.6 [89.7, 95.1] | 68.7 [66.8, 70.4] | 23.9 [20.5, 27.1] |
| CLIP probe | deterministic, final | 93.6 [91.3, 95.5] | 69.2 [66.2, 72.6] | 24.3 [20.3, 27.9] |

**Headline:** frozen models lose 23 to 24 points on a dataset they have not seen.

## 2. Fine-tuned models, 1 seed, preliminary

| Model | Runs | In-dataset | Unseen | Drop (points) |
|---|---|---|---|---|
| ResNet-50 | **1 seed, preliminary** | 90.3 [86.8, 93.5] | 50.9 [49.3, 53.6] | 39.4 [35.0, 42.9] |
| EfficientNet-B0 | **1 seed, preliminary** | 95.2 [92.7, 97.3] | 62.1 [59.9, 63.7] | 33.1 [30.4, 36.2] |
| Swin-T | **1 seed, preliminary** | 95.9 [93.7, 97.7] | 68.5 [67.2, 70.9] | 27.4 [24.0, 29.7] |
| DINOv2-S | **1 seed, preliminary** | 94.6 [92.0, 96.8] | 59.2 [58.5, 60.7] | 35.4 [32.4, 37.7] |
| DINOv2-B | **1 seed, preliminary** | 95.3 [93.1, 97.0] | 64.6 [62.7, 67.8] | 30.8 [27.0, 33.4] |

## 3. Fine-tuned models, 3 seeds, final

Wave 1 is complete, so these replace section 2 wherever possible.

| Model | Runs | In-dataset | Unseen | Drop (points) |
|---|---|---|---|---|
| ResNet-50 | 3 seeds, final | 92.9 [90.5, 94.9] | 55.8 [54.3, 58.2] | 37.0 [33.7, 39.4] |
| EfficientNet-B0 | 3 seeds, final | 94.7 [92.9, 96.2] | 60.7 [59.7, 61.8] | 33.9 [32.1, 35.8] |
| Swin-T | 3 seeds, final | 95.4 [93.4, 97.0] | 68.5 [67.2, 70.4] | 26.8 [24.1, 28.9] |
| DINOv2-S | 3 seeds, final | 94.5 [92.6, 96.0] | 58.8 [58.2, 60.6] | 35.6 [33.0, 37.3] |
| DINOv2-B | 3 seeds, final | 95.4 [93.6, 96.9] | 62.9 [61.6, 65.0] | 32.6 [29.8, 34.5] |

Over all 8 models the drop is 23.1 to 37.0 points.

The intervals cover the sampling of test beans, not training seeds. The seed spread is in `drop_9pairs.md`.

## 4. Gope numbers with 95% CI and n

Gope v2 test has **37 good beans and 255 defects** (292 beans, 290 groups). One good bean is 2.7 points of normal recall.
Training: 179 good and 1,278 defect beans.

### In-dataset on Gope v2 test

| Model | Runs | Balanced accuracy | Normal recall (n = 37) | Defect recall (n = 255) |
|---|---|---|---|---|
| ResNet-50 | 1 seed, preliminary | 95.1 [90.6, 98.4] | 94.6 [85.3, 100.0] | 95.7 [93.0, 98.0] |
| ResNet-50 | 3 seeds, final | 92.5 [87.4, 96.5] | 89.2 [79.7, 96.6] | 95.8 [93.6, 97.8] |
| EfficientNet-B0 | 1 seed, preliminary | 90.5 [83.8, 96.3] | 83.8 [70.5, 95.5] | 97.3 [94.9, 99.2] |
| EfficientNet-B0 | 3 seeds, final | 90.6 [86.3, 94.3] | 86.5 [78.1, 93.5] | 94.6 [92.2, 96.7] |
| Swin-T | 1 seed, preliminary | 91.1 [84.7, 96.3] | 86.5 [74.0, 97.0] | 95.7 [93.1, 98.0] |
| Swin-T | 3 seeds, final | 91.0 [85.9, 95.2] | 86.5 [76.6, 94.9] | 95.4 [93.1, 97.5] |
| DINOv2-S | 1 seed, preliminary | 92.6 [87.2, 96.9] | 91.9 [81.6, 100.0] | 93.3 [90.1, 96.3] |
| DINOv2-S | 3 seeds, final | 90.1 [85.5, 94.0] | 89.2 [80.7, 96.1] | 91.0 [87.7, 93.9] |
| DINOv2-B | 1 seed, preliminary | 94.6 [90.0, 97.9] | 94.6 [85.7, 100.0] | 94.5 [91.5, 96.9] |
| DINOv2-B | 3 seeds, final | 94.6 [90.8, 97.2] | 94.6 [87.5, 99.1] | 94.5 [91.7, 96.8] |
| DINOv2-S probe | deterministic | 87.0 [80.2, 93.3] | 78.4 [64.5, 90.6] | 95.7 [93.0, 98.0] |
| DINOv2-B probe | deterministic | 86.8 [79.1, 93.2] | 78.4 [63.3, 90.9] | 95.3 [92.5, 97.7] |
| CLIP probe | deterministic | 93.2 [88.5, 96.7] | 94.6 [86.1, 100.0] | 91.8 [88.0, 94.9] |

### USK to Gope, all 2,038 beans

| Model | Runs | Balanced accuracy | Normal recall (n = 250) | Defect recall (n = 1,788) |
|---|---|---|---|---|
| ResNet-50 | 1 seed, preliminary | 50.5 [50.3, 50.7] | 100.0 [100.0, 100.0] | 1.0 [0.5, 1.4] |
| ResNet-50 | 3 seeds, final | 68.2 [67.4, 68.9] | 99.3 [98.5, 99.9] | 37.1 [35.7, 38.5] |
| EfficientNet-B0 | 1 seed, preliminary | 72.2 [69.0, 75.4] | 48.4 [42.1, 54.7] | 95.9 [95.0, 96.8] |
| EfficientNet-B0 | 3 seeds, final | 77.6 [75.6, 79.5] | 68.7 [65.0, 72.2] | 86.6 [85.4, 87.7] |
| Swin-T | 1 seed, preliminary | 85.5 [84.0, 87.0] | 97.6 [95.5, 99.2] | 73.4 [71.4, 75.4] |
| Swin-T | 3 seeds, final | 86.0 [84.8, 87.1] | 98.4 [97.0, 99.5] | 73.6 [71.7, 75.5] |
| DINOv2-S | 1 seed, preliminary | 86.1 [84.4, 87.7] | 95.2 [92.4, 97.5] | 77.1 [75.1, 79.0] |
| DINOv2-S | 3 seeds, final | 75.1 [73.7, 76.4] | 63.1 [60.6, 65.5] | 87.0 [85.9, 88.2] |
| DINOv2-B | 1 seed, preliminary | 76.7 [75.6, 77.9] | 100.0 [100.0, 100.0] | 53.5 [51.1, 55.8] |
| DINOv2-B | 3 seeds, final | 77.7 [76.5, 78.7] | 99.6 [99.1, 100.0] | 55.7 [53.6, 57.8] |
| DINOv2-S probe | deterministic | 82.1 [79.7, 84.2] | 88.0 [83.7, 91.9] | 76.1 [74.2, 78.1] |
| DINOv2-B probe | deterministic | 78.8 [77.3, 80.3] | 97.2 [94.9, 99.1] | 60.5 [58.1, 62.7] |
| CLIP probe | deterministic | 74.0 [70.8, 77.2] | 69.2 [63.0, 75.0] | 78.9 [77.0, 80.8] |

### j4ckdev (same photo) to Gope, all 2,038 beans

| Model | Runs | Balanced accuracy | Normal recall (n = 250) | Defect recall (n = 1,788) |
|---|---|---|---|---|
| ResNet-50 | 1 seed, preliminary | 50.0 [50.0, 50.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] |
| ResNet-50 | 3 seeds, final | 50.0 [50.0, 50.0] | 0.0 [0.0, 0.0] | 100.0 [99.9, 100.0] |
| EfficientNet-B0 | 1 seed, preliminary | 62.0 [59.0, 65.1] | 36.0 [30.1, 42.1] | 88.0 [86.6, 89.5] |
| EfficientNet-B0 | 3 seeds, final | 57.6 [55.9, 59.1] | 24.5 [21.4, 27.6] | 90.6 [89.8, 91.5] |
| Swin-T | 1 seed, preliminary | 63.6 [60.9, 66.3] | 28.8 [23.4, 34.4] | 98.4 [97.9, 98.9] |
| Swin-T | 3 seeds, final | 60.2 [58.2, 62.3] | 21.7 [17.8, 26.1] | 98.6 [98.1, 99.0] |
| DINOv2-S | 1 seed, preliminary | 50.0 [50.0, 50.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] |
| DINOv2-S | 3 seeds, final | 50.0 [50.0, 50.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] |
| DINOv2-B | 1 seed, preliminary | 80.9 [77.8, 83.9] | 72.0 [65.9, 77.9] | 89.7 [88.2, 91.1] |
| DINOv2-B | 3 seeds, final | 71.0 [69.2, 72.7] | 48.5 [45.1, 52.0] | 93.4 [92.5, 94.2] |
| DINOv2-S probe | deterministic | 79.1 [76.7, 81.6] | 84.0 [79.4, 88.2] | 74.3 [72.3, 76.4] |
| DINOv2-B probe | deterministic | 78.3 [75.1, 81.3] | 70.0 [63.8, 75.9] | 86.6 [85.1, 88.1] |
| CLIP probe | deterministic | 77.4 [74.6, 80.2] | 79.2 [73.9, 84.6] | 75.6 [73.5, 77.6] |

### Options ladder on Gope v2 test

| Option | Method | Good kept (n = 37) | Defects found (n = 255) | Balanced acc. | Status |
|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 63.1 [59.5, 66.4] | 79.4 [77.0, 81.8] | 71.2 [69.1, 73.3] | final |
| nothing | No fix, DINOv2-B fine-tuned | 74.8 [70.4, 78.9] | 73.3 [70.1, 76.6] | 74.0 [71.3, 76.6] | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 89.9 [85.3, 93.5] | 65.5 [62.6, 68.4] | 77.7 [75.1, 80.2] | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 91.0 [83.7, 97.0] | 78.5 [74.7, 82.1] | 84.7 [80.6, 88.4] | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | pending | pending | pending | pending |
| 25 + 25 labelled | Few-shot, DINOv2-B | pending | pending | pending | pending |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | pending | pending | pending | pending |

### k95 on Gope v2 (labelled beans per class)

| Models | k95 [95% CI] | Test beans | Status |
|---|---|---|---|
| fine-tuned | pending | 37 good, 255 defect | pending (0 of 3 few-shot kernels) |
| frozen | 25 [5, 50] | 37 good, 255 defect | final |
| all | pending | 37 good, 255 defect | pending (0 of 3 few-shot kernels) |

## 5. Still pending

- **Kernels, account A:** `cs2-fs-bin-s1` (queued), `cs2-fs-bin-s2` (not pushed), `cs2-fs-bin-s3` (not pushed), `cs2-fs-fine-s1` (running), `cs2-fs-fine-s2` (not pushed), `cs2-fs-fine-s3` (not pushed), `cs2-fac-border` (not pushed), `cs2-fac-degrade-train` (not pushed), `cs2-fac-degrade-test` (not pushed), `cs2-sf-adabn` (not pushed)
- **Kernels, teammates:** pooled (`cs2-sf-lodo-s1..3`) pending; `cs2-sf-patchcore` pending; `cs2-sf-aug` pending, `cs2-fac-masked` pending, `cs2-fac-bgonly` pending
- **Drop table:** nothing pending
- **k95:** Gope, fine-tuned models; USK, fine-tuned models; j4ckdev (same photo), fine-tuned models; Gope, all models; USK, all models; j4ckdev (same photo), all models
- **Options ladder:** Pooled training, DINOv2-B (all targets, without WS, USK, Gope, j4ckdev (same photo), WS, WS, all 18,223 crops); Pooled DINOv2-B + cut-off on 100 good beans (all targets, without WS, USK, Gope, j4ckdev (same photo), WS, WS, all 18,223 crops); PatchCore DINOv2-B, 100 + 50 good beans (all targets, without WS, USK, Gope, j4ckdev (same photo), WS); Few-shot, 3 fine-tuned models (without WS, USK, Gope, j4ckdev (same photo)); Few-shot, DINOv2-B (without WS, USK, Gope, j4ckdev (same photo)); Few-shot DINOv2-B + cut-off on 100 more good beans (A2) (without WS, USK, Gope, j4ckdev (same photo))
- **Not planned:** 25 + 25 labelled on WS (unseen target only); PatchCore on all 18,223 WS crops
