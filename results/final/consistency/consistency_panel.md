# Does a consistency loss help?

ResNet-50 trained on USK, 3 seeds per condition, lr 2e-4, early stopping on USK validation macro F1. Unseen = mean over Gope v2
(all beans), j4ckdev (all beans, same photo) and WS (v2 test scenes). Flips: share of the 1,143 USK test predictions that change under
the perturbation (dark = gain 0.8/0.6/0.4, bright = 1.2/1.4/1.6, noise = sigma 0.02/0.05/0.10; mean of the three). [95% group-bootstrap
interval over test beans, mean of 3 seeds.] Seeds are not resampled.

| Condition | In-dataset USK | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Status |
|---|---|---|---|---|---|---|---|---|
| A: one view | pending | pending | pending | pending | pending | pending | pending | pending |
| C: three views | pending | pending | pending | pending | pending | pending | pending | pending |
| D: three views + consistency | pending | pending | pending | pending | pending | pending | pending | pending |
| B: AugMix + consistency | pending | pending | pending | pending | pending | pending | pending | pending (runs only if 2.5 h of quota stay) |

## Paired differences (points)

| Difference | In-dataset | Unseen bal. acc. | Unseen good kept | Unseen defects found | Flips, dark | Flips, bright | Flips, noise | Flips, all |
|---|---|---|---|---|---|---|---|---|
| D - C | pending | pending | pending | pending | pending | pending | pending | pending |
| C - A | pending | pending | pending | pending | pending | pending | pending | pending |
| B - C | pending | pending | pending | pending | pending | pending | pending | pending |
| D - A | pending | pending | pending | pending | pending | pending | pending | pending |
