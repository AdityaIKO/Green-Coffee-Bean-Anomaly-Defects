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
| ResNet-50 | 92.9 | 55.8 | 37.0 | 1.7 | final |
| EfficientNet-B0 | 94.7 | 60.7 | 33.9 | 1.1 | final |
| Swin-T | 95.4 | 68.5 | 26.8 | 0.4 | final |
| DINOv2-S | 94.5 | 58.8 | 35.6 | 1.7 | final |
| DINOv2-B | 95.4 | 62.9 | 32.6 | 2.4 | final |
| DINOv2-S probe | 91.8 | 68.7 | 23.1 | 0.0 | final |
| DINOv2-B probe | 92.6 | 68.7 | 23.9 | 0.0 | final |
| CLIP probe | 93.6 | 69.2 | 24.3 | 0.0 | final |

## v2, 9 pairs, WS all crops

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.9 | 55.9 | 36.9 | 1.4 | final |
| EfficientNet-B0 | 94.7 | 60.3 | 34.4 | 1.4 | final |
| Swin-T | 95.4 | 69.6 | 25.7 | 0.3 | final |
| DINOv2-S | 94.5 | 60.2 | 34.3 | 1.7 | final |
| DINOv2-B | 95.4 | 63.9 | 31.6 | 2.6 | final |
| DINOv2-S probe | 91.8 | 69.0 | 22.8 | 0.0 | final |
| DINOv2-B probe | 92.6 | 68.2 | 24.3 | 0.0 | final |
| CLIP probe | 93.6 | 69.7 | 23.9 | 0.0 | final |

## v2, 9 pairs, target test splits only

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.9 | 55.7 | 37.2 | 1.7 | final |
| EfficientNet-B0 | 94.7 | 60.7 | 33.9 | 1.6 | final |
| Swin-T | 95.4 | 68.4 | 26.9 | 0.5 | final |
| DINOv2-S | 94.5 | 58.4 | 36.1 | 1.6 | final |
| DINOv2-B | 95.4 | 62.5 | 32.9 | 2.4 | final |
| DINOv2-S probe | 91.8 | 69.5 | 22.3 | 0.0 | final |
| DINOv2-B probe | 92.6 | 67.9 | 24.7 | 0.0 | final |
| CLIP probe | 93.6 | 68.1 | 25.4 | 0.0 | final |

## v2, 6 pairs, without WS

| Backbone | In-dataset | Unseen | Drop (points) | Seed SD of drop | Status |
|---|---|---|---|---|---|
| ResNet-50 | 92.9 | 58.1 | 34.8 | 2.6 | final |
| EfficientNet-B0 | 94.7 | 65.1 | 29.5 | 2.2 | final |
| Swin-T | 95.4 | 77.3 | 18.1 | 0.1 | final |
| DINOv2-S | 94.5 | 64.2 | 30.3 | 2.3 | final |
| DINOv2-B | 95.4 | 68.2 | 27.2 | 3.3 | final |
| DINOv2-S probe | 91.8 | 76.8 | 15.0 | 0.0 | final |
| DINOv2-B probe | 92.6 | 75.7 | 16.8 | 0.0 | final |
| CLIP probe | 93.6 | 77.4 | 16.1 | 0.0 | final |
