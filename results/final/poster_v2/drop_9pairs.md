# RQ1: in-dataset against unseen, balanced accuracy (%)

Train on USK, Gope or j4ckdev; test on the other two and on WS (9 pairs). Mean over sources and 3 seeds.
In-dataset = source test split. Unseen = all beans of the target; for WS the v2 scene test split (main).
Gope is v2 everywhere. Frozen probes are deterministic. `pending` = not all 3 seeds are in; the value shown uses the seeds that are.

## old, 12 pairs (paper)

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 89.5 | 58.0 | 31.5 | 0.3 | final |
| EfficientNet-B0 | 89.8 | 60.7 | 29.1 | 1.4 | final |
| Swin-T | 92.1 | 68.6 | 23.5 | 0.9 | final |
| DINOv2-S | 88.2 | 61.5 | 26.7 | 1.9 | final |
| DINOv2-B | 90.6 | 64.0 | 26.6 | 1.8 | final |
| DINOv2-S probe | 87.7 | 66.9 | 20.8 | 0.0 | final |
| DINOv2-B probe | 89.3 | 66.4 | 22.9 | 0.0 | final |
| CLIP probe | 89.6 | 67.9 | 21.6 | 0.0 | final |

## old, 9 pairs (no WS source)

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 93.4 | 58.3 | 35.1 | 0.3 | final |
| EfficientNet-B0 | 94.1 | 61.2 | 32.8 | 2.1 | final |
| Swin-T | 96.9 | 70.6 | 26.3 | 0.6 | final |
| DINOv2-S | 92.6 | 59.8 | 32.8 | 2.6 | final |
| DINOv2-B | 95.0 | 63.8 | 31.2 | 3.0 | final |
| DINOv2-S probe | 92.2 | 69.1 | 23.1 | 0.0 | final |
| DINOv2-B probe | 94.3 | 68.0 | 26.3 | 0.0 | final |
| CLIP probe | 94.1 | 68.8 | 25.2 | 0.0 | final |

## v2, 9 pairs, WS main

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.3 | 54.5 | 37.9 | 1.6 | pending (2 of 3 seeds) |
| EfficientNet-B0 | 94.3 | 61.2 | 33.1 | 0.0 | pending (2 of 3 seeds) |
| Swin-T | 95.4 | 68.6 | 26.9 | 0.5 | pending (2 of 3 seeds) |
| DINOv2-S | 95.0 | 58.4 | 36.6 | 1.2 | pending (2 of 3 seeds) |
| DINOv2-B | 94.9 | 61.6 | 33.3 | 2.6 | pending (2 of 3 seeds) |
| DINOv2-S probe | 91.8 | 68.7 | 23.1 | 0.0 | final |
| DINOv2-B probe | 92.6 | 68.7 | 23.9 | 0.0 | final |
| CLIP probe | 93.6 | 69.2 | 24.3 | 0.0 | final |

## v2, 9 pairs, WS all crops

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.3 | 54.7 | 37.6 | 1.2 | pending (2 of 3 seeds) |
| EfficientNet-B0 | 94.3 | 60.9 | 33.5 | 0.6 | pending (2 of 3 seeds) |
| Swin-T | 95.4 | 69.6 | 25.9 | 0.2 | pending (2 of 3 seeds) |
| DINOv2-S | 95.0 | 59.5 | 35.5 | 0.8 | pending (2 of 3 seeds) |
| DINOv2-B | 94.9 | 62.3 | 32.6 | 2.5 | pending (2 of 3 seeds) |
| DINOv2-S probe | 91.8 | 69.0 | 22.8 | 0.0 | final |
| DINOv2-B probe | 92.6 | 68.2 | 24.3 | 0.0 | final |
| CLIP probe | 93.6 | 69.7 | 23.9 | 0.0 | final |

## v2, 9 pairs, target test splits only

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.3 | 54.5 | 37.8 | 1.8 | pending (2 of 3 seeds) |
| EfficientNet-B0 | 94.3 | 61.5 | 32.8 | 0.0 | pending (2 of 3 seeds) |
| Swin-T | 95.4 | 68.7 | 26.7 | 0.5 | pending (2 of 3 seeds) |
| DINOv2-S | 95.0 | 58.0 | 37.0 | 1.3 | pending (2 of 3 seeds) |
| DINOv2-B | 94.9 | 61.1 | 33.9 | 2.4 | pending (2 of 3 seeds) |
| DINOv2-S probe | 91.8 | 69.5 | 22.3 | 0.0 | final |
| DINOv2-B probe | 92.6 | 67.9 | 24.7 | 0.0 | final |
| CLIP probe | 93.6 | 68.1 | 25.4 | 0.0 | final |

## v2, 6 pairs, without WS

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.3 | 56.6 | 35.8 | 2.7 | pending (2 of 3 seeds) |
| EfficientNet-B0 | 94.3 | 66.2 | 28.1 | 1.0 | pending (2 of 3 seeds) |
| Swin-T | 95.4 | 77.3 | 18.1 | 0.2 | pending (2 of 3 seeds) |
| DINOv2-S | 95.0 | 63.3 | 31.7 | 1.5 | pending (2 of 3 seeds) |
| DINOv2-B | 94.9 | 66.2 | 28.8 | 3.1 | pending (2 of 3 seeds) |
| DINOv2-S probe | 91.8 | 76.8 | 15.0 | 0.0 | final |
| DINOv2-B probe | 92.6 | 75.7 | 16.8 | 0.0 | final |
| CLIP probe | 93.6 | 77.4 | 16.1 | 0.0 | final |
