# Threshold check

Cells flagged (unseen dataset, AUROC >= 0.80 and balanced accuracy <= 0.65, 3-seed means): 14 of 96.

| Model | Source -> target | AUROC | Bal. acc. | Predicted defect share | True defect share |
|---|---|---|---|---|---|
| ResNet-50 | WS -> j4ckdev | 0.873 | 56.7 | 95.1 | 66.5 |
| Swin-T | WS -> USK-Coffee | 0.813 | 62.0 | 74.7 | 25.0 |
| Swin-T | WS -> j4ckdev | 0.810 | 56.5 | 88.1 | 66.5 |
| Swin-T | j4ckdev -> USK-Coffee | 0.838 | 62.0 | 79.8 | 25.0 |
| Swin-T | j4ckdev -> Gope | 0.887 | 60.6 | 98.2 | 95.2 |
| DINOv2-S (fine-tuned) | Gope -> j4ckdev | 0.802 | 62.7 | 75.4 | 66.5 |
| DINOv2-B (fine-tuned) | Gope -> USK-Coffee | 0.851 | 50.2 | 99.7 | 25.0 |
| DINOv2-B (fine-tuned) | Gope -> j4ckdev | 0.875 | 50.4 | 99.0 | 66.5 |
| DINOv2-B (fine-tuned) | WS -> USK-Coffee | 0.806 | 58.9 | 84.1 | 25.0 |
| DINOv2-B (fine-tuned) | WS -> j4ckdev | 0.912 | 58.6 | 93.4 | 66.5 |
| DINOv2-B (fine-tuned) | j4ckdev -> USK-Coffee | 0.832 | 63.1 | 73.2 | 25.0 |
| DINOv2-S (frozen + linear) | WS -> j4ckdev | 0.833 | 53.4 | 93.3 | 66.5 |
| DINOv2-B (frozen + linear) | Gope -> USK-Coffee | 0.912 | 59.9 | 84.3 | 25.0 |
| DINOv2-B (frozen + linear) | WS -> j4ckdev | 0.804 | 52.7 | 95.4 | 66.5 |

Threshold re-picked on the same k labelled target beans per class that the few-shot runs used (no
training), scored on the target test split. Means over 12 pairs x 3 seeds; recovered = median share of
the in-dataset minus unseen gap won back (cells with a gap above 1 point).

| Model | Unseen (k = 0) | Re-pick k = 10 | k = 25 | k = 50 | Best threshold on test | Few-shot k = 10 | k = 25 | k = 50 |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 58.0 | 65.3 | 66.0 | 66.0 | 69.0 | 79.7 | 83.7 | 84.9 |
| EfficientNet-B0 | 60.7 | 64.1 | 64.4 | 64.6 | 67.0 | -- | -- | -- |
| Swin-T | 68.1 | 73.2 | 75.2 | 75.1 | 77.4 | 80.9 | 85.0 | 86.3 |
| DINOv2-S (fine-tuned) | 61.7 | 65.4 | 67.0 | 67.8 | 69.8 | -- | -- | -- |
| DINOv2-B (fine-tuned) | 63.7 | 73.2 | 74.1 | 74.8 | 77.2 | 79.3 | 83.5 | 85.8 |
| DINOv2-S (frozen + linear) | 67.5 | 71.2 | 71.9 | 72.6 | 75.0 | 72.8 | 81.8 | 84.9 |
| DINOv2-B (frozen + linear) | 66.7 | 72.9 | 73.7 | 74.5 | 76.9 | 72.3 | 81.6 | 84.9 |
| CLIP ViT-B/16 (frozen + linear) | 67.3 | 69.2 | 69.4 | 69.3 | 72.5 | 70.0 | 77.6 | 82.4 |

Median share of the gap recovered, all models: re-picked threshold k = 10: 11.7%, k = 25: 16.9%, k = 50: 18.8%; fine-tuned few-shot (ResNet-50, Swin-T, DINOv2-B): k = 10: 62.1%, k = 25: 79.2%, k = 50: 86.3%.

**What it means.** 14 unseen-dataset cells rank beans well (AUROC at least 0.80) but score at most 65% balanced accuracy at the default cut-off, so for them the 0.5 threshold is part of the problem. Moving the threshold with the few labelled beans that fine-tuning would use changes balanced accuracy by +5.1, +6.0 and +6.4 points on average at k = 10, 25 and 50, and recovers a median of 17% of the gap at k = 25, against 79% for fine-tuning on the same beans. Re-picking the threshold is cheap but recovers much less than fine-tuning, in line with the paper (Section 4.2), which used random draws of 25 beans per class.
