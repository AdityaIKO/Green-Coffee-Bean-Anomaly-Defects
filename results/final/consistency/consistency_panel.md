# Does a consistency loss help?

ResNet-50 trained on USK, 3 seeds per condition, lr 2e-4, early stopping on USK validation macro F1. Unseen = mean over Gope v2
(all beans), j4ckdev (all beans, same photo) and WS (v2 test scenes). Flips: share of the 1,143 USK test predictions that change under
the perturbation (dark = gain 0.8/0.6/0.4, bright = 1.2/1.4/1.6, noise = sigma 0.02/0.05/0.10; mean of the three). [95% group-bootstrap
interval over test beans, mean of 3 seeds.] Seeds are not resampled.

| Condition | In-dataset USK | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Status |
|---|---|---|---|---|---|---|---|---|
| A: one view | 94.3 [92.8, 95.6] | 63.5 [61.8, 66.4] | 91.7 [89.5, 95.4] | 35.4 [32.3, 39.1] | 16.8 [15.2, 18.5] | 22.3 [21.0, 23.6] | 14.9 [13.9, 15.9] | final, 3 seeds |
| C: three views | pending | pending | pending | pending | pending | pending | pending | pending |
| D: three views + consistency | 95.9 [94.5, 97.1] | 72.3 [69.4, 76.5] | 87.3 [82.4, 92.3] | 57.4 [53.0, 63.9] | 21.7 [20.9, 22.5] | 17.9 [16.6, 19.2] | 21.8 [20.8, 22.9] | final, 3 seeds |
| B: AugMix + consistency | pending | pending | pending | pending | pending | pending | pending | pending (runs only if 2.5 h of quota stay) |

## Paired differences (points)

| Difference | In-dataset | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Flips, all |
|---|---|---|---|---|---|---|---|---|
| D - C | pending | pending | pending | pending | pending | pending | pending | pending |
| C - A | pending | pending | pending | pending | pending | pending | pending | pending |
| B - C | pending | pending | pending | pending | pending | pending | pending | pending |
| D - A | +1.6 [+0.8, +2.4] | +8.8 [+5.7, +11.6] | -4.4 [-11.5, +0.8] | +22.0 [+19.5, +25.5] | +4.9 [+3.7, +6.1] | -4.3 [-5.2, -3.5] | +6.9 [+5.8, +7.9] | +2.5 [+1.8, +3.1] |
