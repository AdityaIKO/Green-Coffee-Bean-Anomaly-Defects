# Backbone tests on the v2 grid

Unseen balanced accuracy, 9 pairs (sources USK, Gope, j4ckdev; WS a target only). Wilcoxon signed-rank, two-sided, exact;
Holm over 28 backbone pairs. Primary: seeds averaged, 9 cells. Sensitivity: 27 cells matched on seed (seeds treated as
independent), and WS scored on all 18,223 crops. Code: `src/eval/stats_backbones_v2.py`.

**With 9 cells the smallest possible two-sided p is 2/512 = 0.0039, so the smallest Holm p over 28 pairs is 0.11.**
No pairwise claim can reach Holm p < 0.05 in the primary test, whatever the data.

## Mean unseen balanced accuracy (WS main)

| Rank | Model | Unseen (%) |
|---|---|---|
| 1 | CLIP probe | 69.2 |
| 2 | DINOv2-S probe | 68.7 |
| 3 | DINOv2-B probe | 68.7 |
| 4 | Swin-T | 68.5 |
| 5 | DINOv2-B | 62.9 |
| 6 | EfficientNet-B0 | 60.7 |
| 7 | DINOv2-S | 58.8 |
| 8 | ResNet-50 | 55.8 |

## Frozen probes against fine-tuned models (groups)

Per cell: mean of the 3 probes minus mean of the 5 fine-tuned models. One planned test, no correction.

| Cells | WS scored on | Median diff. (points) | Mean diff. | Probes better in | p |
|---|---|---|---|---|---|
| 9 | test scenes | +6.4 | +7.5 | 7 of 9 | 0.0547 |
| 27 | test scenes | +6.1 | +7.5 | 21 of 27 | 0.0001 |
| 9 | all crops | +3.1 | +7.0 | 7 of 9 | 0.0742 |
| 27 | all crops | +4.1 | +7.0 | 20 of 27 | 0.0009 |

## Pairs with Holm p < 0.05 in any test

| Pair | Median diff., 9 cells | p (9) | Holm (9) | Holm (27) | Holm (9, WS all) |
|---|---|---|---|---|---|
| DINOv2-S vs Swin-T | -9.2 | 0.0039 | 0.109 | 0.0012 | 0.109 |
| DINOv2-B probe vs ResNet-50 | +10.6 | 0.0117 | 0.293 | 0.0018 | 0.449 |
| ResNet-50 vs Swin-T | -10.2 | 0.0195 | 0.469 | 0.0019 | 0.203 |
| DINOv2-B probe vs DINOv2-S | +5.4 | 0.0039 | 0.109 | 0.0033 | 0.449 |
| DINOv2-B probe vs EfficientNet-B0 | +7.1 | 0.0195 | 0.469 | 0.0099 | 0.449 |
| DINOv2-S probe vs ResNet-50 | +13.9 | 0.0391 | 0.781 | 0.0099 | 0.547 |
| CLIP probe vs ResNet-50 | +6.3 | 0.0195 | 0.469 | 0.0099 | 0.281 |
| DINOv2-S vs DINOv2-S probe | -8.3 | 0.0195 | 0.469 | 0.0113 | 0.930 |
| CLIP probe vs DINOv2-S | +9.2 | 0.0391 | 0.781 | 0.0113 | 1.000 |
| DINOv2-B vs ResNet-50 | +5.8 | 0.0078 | 0.203 | 0.0340 | 0.203 |
