# Does a consistency loss help?

ResNet-50 trained on USK, 3 seeds per condition, lr 2e-4, early stopping on USK validation macro F1. Unseen = mean over Gope v2
(all beans), j4ckdev (all beans, same photo) and WS (v2 test scenes). Flips: share of the 1,143 USK test predictions that change under
the perturbation (dark = gain 0.8/0.6/0.4, bright = 1.2/1.4/1.6, noise = sigma 0.02/0.05/0.10; mean of the three). [95% group-bootstrap
interval over test beans, mean of 3 seeds.] Seeds are not resampled.

| Condition | In-dataset USK | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Status |
|---|---|---|---|---|---|---|---|---|
| A: one view | 94.3 [92.8, 95.6] | 63.5 [61.8, 66.4] | 91.7 [89.5, 95.4] | 35.4 [32.3, 39.1] | 16.8 [15.2, 18.5] | 22.3 [21.0, 23.6] | 14.9 [13.9, 15.9] | final, 3 seeds |
| C: three views | 95.7 [94.3, 97.0] | 68.8 [66.7, 72.4] | 82.9 [80.6, 86.8] | 54.7 [50.5, 60.7] | 19.2 [18.3, 20.1] | 17.0 [15.7, 18.2] | 23.2 [22.2, 24.2] | final, 3 seeds |
| D: three views + consistency | 95.9 [94.5, 97.1] | 72.3 [69.4, 76.5] | 87.3 [82.4, 92.3] | 57.4 [53.0, 63.9] | 21.7 [20.9, 22.5] | 17.9 [16.6, 19.2] | 21.8 [20.8, 22.9] | final, 3 seeds |
| B: AugMix + consistency | 95.7 [94.4, 96.9] | 74.2 [72.5, 77.1] | 70.9 [68.6, 76.4] | 77.5 [74.4, 81.5] | 7.6 [6.8, 8.6] | 10.3 [9.3, 11.4] | 5.8 [5.0, 6.7] | final, 3 seeds |

## Paired differences (points)

| Difference | In-dataset | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Flips, all |
|---|---|---|---|---|---|---|---|---|
| D - C | +0.1 [-0.4, +0.7] | +3.5 [+2.1, +4.8] | +4.3 [+1.4, +6.5] | +2.7 [+1.3, +4.1] | +2.5 [+1.8, +3.1] | +0.9 [+0.3, +1.5] | -1.4 [-2.1, -0.7] | +0.7 [+0.3, +1.0] |
| C - A | +1.4 [+0.6, +2.3] | +5.3 [+3.1, +7.2] | -8.8 [-13.5, -4.9] | +19.3 [+17.1, +22.5] | +2.4 [+1.4, +3.4] | -5.3 [-6.1, -4.4] | +8.3 [+7.2, +9.3] | +1.8 [+1.2, +2.4] |
| B - C | +0.0 [-0.9, +0.9] | +5.4 [+3.7, +7.0] | -12.1 [-13.6, -8.7] | +22.9 [+19.7, +25.9] | -11.5 [-12.1, -10.9] | -6.6 [-7.5, -5.7] | -17.4 [-18.8, -16.1] | -11.9 [-12.5, -11.3] |
| D - A | +1.6 [+0.8, +2.4] | +8.8 [+5.7, +11.6] | -4.4 [-11.5, +0.8] | +22.0 [+19.5, +25.5] | +4.9 [+3.7, +6.1] | -4.3 [-5.2, -3.5] | +6.9 [+5.8, +7.9] | +2.5 [+1.8, +3.1] |

## Per seed: unseen balanced accuracy (all beans)

Each seed is one training run. The intervals above cover test beans only, so this is the spread they leave out.

| Condition | Seed 1 | Seed 2 | Seed 3 | Mean | Range |
|---|---|---|---|---|---|
| A: one view | 55.2 | 63.1 | 72.3 | 63.5 | 17.0 |
| C: three views | 75.6 | 63.1 | 67.7 | 68.8 | 12.5 |
| D: three views + consistency | 62.8 | 76.1 | 78.1 | 72.3 | 15.3 |
| B: AugMix + consistency | 74.2 | 75.2 | 73.2 | 74.2 | 2.0 |

## Per seed: paired differences in unseen balanced accuracy (points)

Same seed number in both conditions. A difference is consistent only if all three seeds share its sign.

| Difference | Seed 1 | Seed 2 | Seed 3 | Same sign in all 3 |
|---|---|---|---|---|
| D - C | -12.8 | +13.0 | +10.4 | no |
| C - A | +20.4 | -0.0 | -4.6 | no |
| B - C | -1.4 | +12.1 | +5.5 | no |
| D - A | +7.6 | +13.0 | +5.8 | yes |
