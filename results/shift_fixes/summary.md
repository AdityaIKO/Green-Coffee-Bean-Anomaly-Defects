# Fixes for false alarms on new datasets: summary

Binary task, 12 unseen dataset pairs, scored on the target **test** split (in-dataset row: source test split).
Mean over models, pairs and seeds (and over the 10 bean draws for normal-only thresholds and PatchCore).
Brackets: 95% group-bootstrap CI of that mean (1,000 draws of photo groups per target test split).
Normal recall = 1 - false-reject rate. DR@10% FR: defect recall when the threshold rejects 10% of the
target test-split normals (an operating-point summary that uses test labels, not a usable threshold).
"k = 0, same models": balanced accuracy of the same models on the same pairs with no fix.

| Method | Target data seen | Models | Bal. acc. | Normal recall | Defect recall | DR@10% FR | AUROC | k = 0, same models |
|---|---|---|---|---|---|---|---|---|
| **Reference** | | | | | | | | |
| In-dataset (source test split) | none (source test split) | all 8 | 89.6 [87.5, 92.0] | 91.2 [89.2, 93.0] | 88.0 [83.9, 92.7] | 88.3 | 95.2 |  |
| No fix, unseen dataset (k = 0) | none | all 8 | 64.2 [63.3, 65.2] | 44.6 [43.2, 45.9] | 83.8 [82.4, 85.2] | 50.8 | 76.1 |  |
| Few-shot fine-tuning, k = 25 | 25 normal + 25 defect labelled train/val-split beans | DINOv2-B, ResNet-50, Swin-T | 84.1 [82.7, 85.6] | 86.7 [84.6, 88.1] | 81.5 [78.6, 85.0] | 75.2 | 89.7 |  |
| **Needs nothing from the target** | | | | | | | | |
| Pooled training, fine-tuned DINOv2-B | none | DINOv2-B | 66.5 [64.3, 68.7] | 46.2 [42.2, 50.2] | 86.8 [84.5, 88.7] | 64.9 | 84.1 | 63.7 |
| Pooled training, frozen DINOv2-B | none | DINOv2-B probe | 67.6 [65.1, 70.2] | 45.9 [41.0, 50.6] | 89.4 [87.9, 90.7] | 61.7 | 82.8 | 66.7 |
| Bean-only images, DINOv2-B | none | DINOv2-B | 64.5 [62.8, 66.1] | 39.5 [36.3, 42.3] | 89.5 [88.2, 90.7] | 56.0 | 80.2 | 63.7 |
| Stronger augmentation, DINOv2-B | none | DINOv2-B | 66.2 [64.8, 67.6] | 44.9 [42.5, 47.3] | 87.5 [86.3, 88.7] | 58.3 | 80.9 | 63.7 |
| **Needs unlabelled target beans** | | | | | | | | |
| Feature centring, frozen probes | all unlabelled train-split images (mean) | CLIP probe, DINOv2-B probe, DINOv2-S probe | 62.8 [61.7, 63.9] | 53.3 [52.2, 54.6] | 72.3 [70.3, 74.1] | 56.2 | 78.7 | 67.1 |
| Feature standardisation, frozen probes | all unlabelled train-split images (mean and std) | CLIP probe, DINOv2-B probe, DINOv2-S probe | 63.0 [61.9, 64.1] | 53.8 [52.7, 55.3] | 72.1 [70.2, 74.0] | 54.7 | 78.3 | 67.1 |
| AdaBN, ResNet-50 and EfficientNet-B0 | all unlabelled train-split images (batch-norm statistics) | EfficientNet-B0, ResNet-50 | 60.4 [59.2, 61.6] | 49.9 [48.2, 51.7] | 70.9 [69.2, 72.5] | 37.6 | 68.8 | 59.3 |
| **Needs normal target beans** | | | | | | | | |
| Normal-only threshold 10%, n = 25 | 25 normal train-split beans (labels: normal only) | all 8 | 69.6 [68.4, 71.0] | 86.8 [85.3, 88.1] | 52.5 [50.4, 54.6] | 50.8 | 76.1 | 64.2 |
| Normal-only threshold 10%, n = 100 | 100 normal train-split beans (labels: normal only) | all 8 | 69.7 [68.5, 71.0] | 88.7 [87.3, 89.9] | 50.7 [48.6, 52.8] | 50.8 | 76.1 | 64.2 |
| Normal-only threshold 5%, n = 100 | 100 normal train-split beans (labels: normal only) | all 8 | 68.4 [67.4, 69.6] | 93.8 [92.8, 94.8] | 43.1 [41.0, 45.0] | 50.8 | 76.1 | 64.2 |
| Centring + threshold 10%, n = 100 | 100 normal train-split beans (labels: normal only); all unlabelled train-split images (mean) | CLIP probe, DINOv2-B probe, DINOv2-S probe | 72.1 [70.5, 73.7] | 89.0 [87.2, 90.7] | 55.2 [52.8, 57.5] | 56.2 | 78.7 | 67.1 |
| AdaBN + threshold 10%, n = 100 | 100 normal train-split beans (labels: normal only); all unlabelled train-split images | EfficientNet-B0, ResNet-50 | 63.3 [62.2, 64.4] | 88.0 [86.2, 89.7] | 38.6 [36.9, 40.1] | 37.6 | 68.8 | 59.3 |
| Pooled fine-tuned + threshold 10%, n = 100 | 100 normal train-split beans (labels: normal only) | DINOv2-B | 77.1 [74.3, 80.2] | 86.8 [82.9, 90.3] | 67.4 [63.2, 71.5] | 64.9 | 84.1 | 63.7 |
| Pooled frozen + threshold 10%, n = 100 | 100 normal train-split beans (labels: normal only) | DINOv2-B probe | 75.8 [73.1, 78.1] | 90.2 [85.9, 93.8] | 61.3 [58.1, 64.3] | 61.7 | 82.8 | 66.7 |
| PatchCore WRN-50, n = 100 (+50) | 100 + 50 normal train-split beans (labels: normal only; no source data) | WRN-50 patches | 71.4 [68.8, 74.0] | 86.9 [82.7, 90.9] | 55.8 [52.9, 58.9] | 58.4 | 81.7 | 64.2 |
| PatchCore DINOv2-B, n = 100 (+50) | 100 + 50 normal train-split beans (labels: normal only; no source data) | DINOv2-B patches | 74.0 [71.8, 76.2] | 90.9 [87.0, 94.2] | 57.1 [54.2, 60.1] | 63.0 | 84.6 | 64.2 |
| **Needs labelled target beans** | | | | | | | | |
| Few-shot fine-tuning, k = 10 | 10 normal + 10 defect labelled train/val-split beans | DINOv2-B, ResNet-50, Swin-T | 80.0 [78.7, 81.6] | 85.3 [83.1, 86.7] | 74.6 [71.8, 78.2] | 69.9 | 86.9 | 63.2 |
| Few-shot fine-tuning, k = 50 | 50 normal + 50 defect labelled train/val-split beans | DINOv2-B, ResNet-50, Swin-T | 85.7 [84.1, 87.3] | 88.5 [86.9, 89.8] | 82.8 [79.8, 86.4] | 78.6 | 90.7 | 63.2 |
| Few-shot fine-tuning, k = 200 | 200 normal + 200 defect labelled train/val-split beans | DINOv2-B, ResNet-50, Swin-T | 89.2 [87.6, 91.1] | 90.9 [89.6, 92.2] | 87.6 [84.3, 91.2] | 85.2 | 93.6 | 63.2 |

## False reject of 10% or less (normal recall >= 90%), per target

Mean over the models, source datasets and seeds of each method. Cells: normal recall / defect recall;
**bold** = normal recall >= 90%.

| Method | USK | Gope | WS | j4ckdev |
|---|---|---|---|---|
| No fix, unseen dataset (k = 0) | 27 / 92 | 70 / 75 | 22 / 84 | 59 / 84 |
| Few-shot fine-tuning, k = 25 | 85 / 81 | **96 / 87** | 67 / 64 | **99 / 94** |
| Pooled training, fine-tuned DINOv2-B | 16 / 99 | **98 / 66** | 8 / 97 | 62 / 86 |
| Pooled training, frozen DINOv2-B | 30 / 97 | **100 / 66** | 7 / 96 | 46 / 98 |
| Bean-only images, DINOv2-B | 20 / 97 | 72 / 78 | 15 / 92 | 51 / 91 |
| Stronger augmentation, DINOv2-B | 35 / 91 | 88 / 72 | 14 / 93 | 42 / 93 |
| Feature centring, frozen probes | 31 / 87 | 89 / 55 | 25 / 78 | 68 / 70 |
| Feature standardisation, frozen probes | 32 / 87 | 89 / 55 | 25 / 77 | 70 / 70 |
| AdaBN, ResNet-50 and EfficientNet-B0 | 34 / 85 | 71 / 51 | 34 / 70 | 61 / 78 |
| Normal-only threshold 10%, n = 25 | 86 / 52 | 89 / 64 | 88 / 21 | 84 / 74 |
| Normal-only threshold 10%, n = 100 | 89 / 48 | **90 / 64** | 90 / 19 | 85 / 72 |
| Normal-only threshold 5%, n = 100 | **94 / 38** | **94 / 55** | **95 / 12** | **92 / 67** |
| Centring + threshold 10%, n = 100 | 90 / 61 | **92 / 67** | **91 / 17** | 84 / 76 |
| AdaBN + threshold 10%, n = 100 | **90 / 34** | 87 / 43 | 87 / 17 | 88 / 60 |
| Pooled fine-tuned + threshold 10%, n = 100 | 89 / 72 | **91 / 89** | 86 / 32 | 81 / 77 |
| Pooled frozen + threshold 10%, n = 100 | 90 / 68 | **96 / 83** | **92 / 12** | 83 / 82 |
| PatchCore WRN-50, n = 100 (+50) | **93 / 44** | 87 / 78 | **96 / 13** | 71 / 88 |
| PatchCore DINOv2-B, n = 100 (+50) | **94 / 45** | **94 / 76** | **92 / 21** | 85 / 87 |
| Few-shot fine-tuning, k = 10 | 81 / 71 | **95 / 82** | 66 / 60 | **99 / 86** |
| Few-shot fine-tuning, k = 50 | 89 / 86 | **96 / 89** | 71 / 60 | **98 / 97** |
| Few-shot fine-tuning, k = 200 | **93 / 92** | **96 / 94** | 76 / 66 | **99 / 98** |

## Pooled training vs the mean of the 3 single-source models (same target, same model)

| Target | Model | Pooled bal. acc. | Single-source mean | Pooled normal recall | Single-source mean | Pooled AUROC | Single-source mean |
|---|---|---|---|---|---|---|---|
| Gope | DINOv2-B | 81.9 | 77.1 | 98.2 | 80.2 | 94.3 | 90.9 |
| Gope | DINOv2-B probe | 83.1 | 80.0 | 100.0 | 82.9 | 96.1 | 90.9 |
| j4ckdev | DINOv2-B | 74.1 | 65.6 | 61.9 | 38.5 | 88.2 | 89.6 |
| j4ckdev | DINOv2-B probe | 72.3 | 71.7 | 46.4 | 56.0 | 91.5 | 88.5 |
| USK | DINOv2-B | 57.7 | 57.3 | 16.4 | 18.3 | 88.9 | 82.5 |
| USK | DINOv2-B probe | 63.6 | 60.3 | 30.1 | 24.9 | 86.9 | 86.5 |
| WS | DINOv2-B | 52.5 | 54.6 | 8.4 | 22.7 | 64.9 | 62.4 |
| WS | DINOv2-B probe | 51.5 | 54.6 | 7.0 | 29.3 | 56.7 | 57.4 |

## PatchCore vs few-shot fine-tuning by number of labelled target beans

PatchCore saw only normal target beans (bank of n plus 50 held-out normals for the 10% threshold) and no
source data. Few-shot fine-tuning saw k normal and k defect target beans plus the source dataset.
Mean over the 4 targets (few-shot: also over 3 fine-tuned models, 3 sources and 3 seeds).
Gope and j4ckdev have only 179 and 139 normal train beans, so their banks stop at 129 and 89 (n = 200
uses 129 and 89; for j4ckdev n = 100 also uses 89). Label counts are nominal.

| Method | Labelled target beans | Bal. acc. | Normal recall | Defect recall | AUROC |
|---|---|---|---|---|---|
| Few-shot fine-tuning, k = 10 | 20 | 80.0 | 85.3 | 74.6 | 86.9 |
| Few-shot fine-tuning, k = 25 | 50 | 84.1 | 86.7 | 81.5 | 89.7 |
| PatchCore DINOv2-B, n = 25 + 50 normal | 75 | 69.7 | 89.8 | 49.7 | 80.9 |
| PatchCore WRN-50, n = 25 + 50 normal | 75 | 69.2 | 88.0 | 50.5 | 77.6 |
| Few-shot fine-tuning, k = 50 | 100 | 85.7 | 88.5 | 82.8 | 90.7 |
| PatchCore DINOv2-B, n = 50 + 50 normal | 100 | 72.2 | 90.8 | 53.5 | 82.4 |
| PatchCore WRN-50, n = 50 + 50 normal | 100 | 70.2 | 87.5 | 53.0 | 79.7 |
| PatchCore DINOv2-B, n = 100 + 50 normal | 150 | 74.0 | 90.9 | 57.1 | 84.6 |
| PatchCore WRN-50, n = 100 + 50 normal | 150 | 71.4 | 86.9 | 55.8 | 81.7 |
| Few-shot fine-tuning, k = 100 | 200 | 87.7 | 89.7 | 85.8 | 92.4 |
| PatchCore DINOv2-B, n = 200 + 50 normal | 250 | 75.7 | 91.4 | 60.0 | 85.3 |
| PatchCore WRN-50, n = 200 + 50 normal | 250 | 72.6 | 87.6 | 57.6 | 82.5 |
| Few-shot fine-tuning, k = 200 | 400 | 89.2 | 90.9 | 87.6 | 93.6 |
