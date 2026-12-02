# Morning report, v2 rerun (one page)

Built 2026-12-03 00:08 WIB. Account A: 16 kernels done; run time from the logs A (author) 11.0 h; B (teammates) 2.7 h. Teammate runs: B1 pooled and B2 merged locally after audit. Details: `FINDINGS.md`, `FALLBACK.md`, `backbone_tests.md`, `poster_numbers.md`.

## Old against new

| Number | Old (same 9 pairs) | v2 |
|---|---|---|
| Drop, 8 models (points) | 23.1 to 35.1 (paper, 12 pairs: 20.8 to 31.5) | 23.1 to 37.0 |
| Drop, frozen probes / fine-tuned | 23.1 to 26.3 / 26.3 to 35.1 | 23.1 to 24.3 / 26.8 to 37.0 |
| k95 Gope, fine-tuned / frozen (beans per class) | 25 / 50 | 10 [10, 30] / 25 [5, 50] |
| k95 USK, fine-tuned / frozen (beans per class) | 200 / 150 | 150 [100, 200] / 150 [100, 200] |
| Nothing, without WS (good kept / defects found, %) | 55.9 / 85.3 | 57.5 / 82.4 |
| Cut-off on 100 good beans, without WS (good kept / defects found, %) | 88.4 / 64.8 | 88.6 / 62.9 |
| Pooled + cut-off, without WS (good kept / defects found, %) | 87.0 / 79.3 | 89.6 / 75.2 |
| PatchCore, without WS (good kept / defects found, %) | 96.2 / 62.5 | 96.2 / 61.5 |
| 25 + 25 labelled, without WS (good kept / defects found, %) | 93.3 / 86.9 | 93.4 / 87.1 |

Old pooled models trained on WS; the new ones do not. Gope v2 test: 37 good and 255 defect beans.

## Conclusions that changed

1. **Backbone ranking.** The paper's one surviving pair (EfficientNet-B0 below Swin-T, Holm p = 0.041 over 12 cells) cannot be tested the same way now: with 9 cells the smallest Holm p is 0.11. No pairwise claim survives the primary test. With seeds as separate cells (27), 10 pairs survive; that test treats seeds as independent. "CNNs lose most" is out: fine-tuned DINOv2-S (35.6) loses more than EfficientNet-B0 (33.9).
2. **Frozen against fine-tuned.** Frozen probes beat the fine-tuned mean in 7 of 9 cells by a median 6.4 points, p = 0.055 (9 cells); p = 0.0001 with 27 seed cells. Safe wording: "frozen probes tended to lose less".
3. **AdaBN** no longer makes things worse on average: balanced accuracy 58.3 to 60.8 (old: 59.6 to 59.0). It still trades defects for good beans, and the adaptation rule changed. No interval yet.
4. **A2** (cut-off from 100 more good beans after 25 + 25) does not help: 88.0 against 89.2 without it.
5. **Not changes:** k95 moved (Gope 25 to 10, USK 200 to 150, fine-tuned), but every old value lies inside the new interval.
6. **Bean-only images now help on unseen datasets** (Gope source, 3 seeds): +6.1 points for DINOv2-B [+5.2, +6.9] and +8.3 for ResNet-50 [+5.0, +10.0], with no in-dataset loss. The old shift-fix report said bean-only images "change little" (64.5 against 63.7). Strong augmentation: +4.2 [+3.5, +4.8] for DINOv2-B. The intervals cover test beans only, not seeds.
7. **Pooled + cut-off without WS in the pools** keeps 89.6% of good beans and finds 75.2% of defects (old pools with WS: 87.0 and 79.3). It is still the best option without defect labels. PatchCore keeps more good beans (96.2) but finds fewer defects (61.5).

## Poster headlines

1. **Models trained on one dataset lose 23.1 to 37.0 points of balanced accuracy on beans from another.** (9 pairs, 8 models; frozen probes 23.1 to 24.3.)
2. **To reach 95% of in-dataset accuracy, fine-tuned models need 10 labelled beans per class on Gope and 150 on USK.**
3. **Labelling 25 + 25 beans keeps 93% of good beans and finds 87% of defects; with good beans only, the best option (pooled training plus a cut-off on 100 good beans) keeps 90% but finds 75%.** (USK, Gope, j4ckdev; j4ckdev is a same-photo test.)

## Supplements

- **B2 factor runs, unseen balanced accuracy against the wave-1 baseline (Gope source):** bean-only images DINOv2-B +6.1 [+5.2, +6.9]; bean-only images ResNet-50 +8.3 [+5.0, +10.0]; background-only images DINOv2-B +2.8 [+1.0, +4.9]; background-only images ResNet-50 +2.1 [-1.4, +3.9]; strong augmentation DINOv2-B +4.2 [+3.5, +4.8]. `factor_b2.md`.
- **Consistency supplement (ResNet-50, USK source):** A: one view unseen 63.5 [61.8, 66.4]; C: three views unseen 68.8 [66.7, 72.4]; D: three views + consistency unseen 72.3 [69.4, 76.5]; B: AugMix + consistency unseen 74.2 [72.5, 77.1]. `../consistency/consistency_panel.md`.
- **Team audit:** both branches passed; merged into `integrate/team-runs` only. `TEAM_AUDIT.md`.

No paper text was changed.
