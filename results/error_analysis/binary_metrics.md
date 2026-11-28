# Binary task: precision, recall and AUROC

Means over the 4 in-dataset cells and the 12 cross-dataset cells, each a 3-seed mean (balanced
accuracy is the headline metric of the paper; it matches results/cross/binary_cells_ci.csv in every cell,
checked to 0.1 point). Per-cell values with 95% group-bootstrap CIs: binary_metrics.csv.

| Model | Bal. acc. in / unseen | Defect recall in / unseen | Normal recall in / unseen | Defect precision in / unseen | Defect F1 in / unseen | AUROC in / unseen |
|---|---|---|---|---|---|---|
| ResNet-50 | 89.5 / 58.0 | 89.7 / 80.7 | 89.4 / 35.3 | 86.9 / 58.6 | 88.2 / 57.5 | 0.958 / 0.710 |
| EfficientNet-B0 | 89.8 / 60.7 | 89.2 / 87.0 | 90.5 / 34.5 | 89.1 / 58.6 | 89.1 / 64.1 | 0.957 / 0.680 |
| Swin-T | 92.1 / 68.6 | 89.5 / 82.3 | 94.6 / 54.8 | 90.5 / 64.2 | 89.9 / 65.7 | 0.960 / 0.822 |
| DINOv2-S (fine-tuned) | 88.2 / 61.5 | 86.6 / 87.9 | 89.7 / 35.0 | 90.6 / 59.6 | 88.4 / 64.2 | 0.949 / 0.730 |
| DINOv2-B (fine-tuned) | 90.6 / 64.0 | 88.0 / 88.3 | 93.2 / 39.7 | 90.5 / 59.2 | 89.1 / 64.2 | 0.963 / 0.825 |
| DINOv2-S (frozen + linear) | 87.7 / 66.9 | 86.4 / 83.6 | 89.0 / 50.2 | 86.1 / 61.3 | 86.2 / 63.9 | 0.943 / 0.794 |
| DINOv2-B (frozen + linear) | 89.3 / 66.4 | 87.0 / 85.9 | 91.6 / 46.8 | 87.4 / 60.3 | 87.1 / 64.8 | 0.944 / 0.807 |
| CLIP ViT-B/16 (frozen + linear) | 89.6 / 67.9 | 87.8 / 78.1 | 91.4 / 57.8 | 85.1 / 63.6 | 86.3 / 64.9 | 0.944 / 0.769 |
