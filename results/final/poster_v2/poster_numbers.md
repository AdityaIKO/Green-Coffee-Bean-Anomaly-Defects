# Poster numbers, v2

Built 2026-12-03 00:08 by `src/eval/poster_v2.py`. Source files are in `results/final/poster_v2/`; old values come from
`results/cross/binary_drop_all.csv`, `results/fewshot/k95_ci_binary.csv` and `results/shift_fixes/summary.csv`.
`pending` = waits on a kernel. Old ladder values use the old splits without WS as a source.

| Number | v2 | Old | Source file |
|---|---|---|---|
| Drop over 8 models, 9 pairs, WS main (points) | 23.1 to 37.0 | 20.8 to 31.5 | `drop_9pairs.csv` |
| Drop, 9 pairs, WS all crops (sensitivity) | 22.8 to 36.9 | 23.1 to 35.1 | `drop_9pairs.csv` |
| Drop, 6 pairs without WS | 15.0 to 34.8 |  | `drop_9pairs.csv` |
| In-dataset balanced accuracy over 8 models | 91.8 to 95.4 | 87.7 to 92.1 | `drop_9pairs.csv` |
| Unseen balanced accuracy over 8 models | 55.8 to 69.2 | 58.0 to 68.6 | `drop_9pairs.csv` |
| k95 Gope, fine-tuned models (beans per class) | 10 [10, 30] | 25 (same sources), 25 (with WS source) | `k95_v2.csv` |
| k95 Gope, frozen models (beans per class) | 25 [5, 50] | 50 (same sources), 50 (with WS source) | `k95_v2.csv` |
| k95 Gope, all models (beans per class) | 17.5 [10, 37.5] | 25 (same sources), 25 (with WS source) | `k95_v2.csv` |
| k95 USK, fine-tuned models (beans per class) | 150 [100, 200] | 200 (same sources), 150 (with WS source) | `k95_v2.csv` |
| k95 USK, frozen models (beans per class) | 150 [100, 200] | 150 (same sources), 150 (with WS source) | `k95_v2.csv` |
| k95 USK, all models (beans per class) | 150 [100, 200] | 200 (same sources), 150 (with WS source) | `k95_v2.csv` |
| k95 j4ckdev (same photo), fine-tuned models (beans per class) | 17.5 [10, 25] | 10 (same sources), 10 (with WS source) | `k95_v2.csv` |
| k95 j4ckdev (same photo), frozen models (beans per class) | 25 [25, 50] | 25 (same sources), 25 (with WS source) | `k95_v2.csv` |
| k95 j4ckdev (same photo), all models (beans per class) | 25 [25, 25] | 25 (same sources), 25 (with WS source) | `k95_v2.csv` |
| without WS: No fix, all 8 models (good kept / defects found / balanced acc.) | 57.5 / 82.4 / 69.9 | 55.9 / 85.3 / 70.6 | `ladder.csv` |
| without WS: No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 50.1 / 85.4 / 67.7 | 47.0 / 88.7 / 67.9 | `ladder.csv` |
| without WS: Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 64.8 / 84.6 / 74.7 | 58.8 / 83.6 / 71.2 | `ladder.csv` |
| without WS: Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 88.6 / 62.9 / 75.8 | 88.4 / 64.8 / 76.6 | `ladder.csv` |
| without WS: Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 89.2 / 72.1 / 80.7 | 89.0 / 73.5 / 81.2 | `ladder.csv` |
| without WS: Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 89.6 / 75.2 / 82.4 | 87.0 / 79.3 / 83.1 | `ladder.csv` |
| without WS: PatchCore DINOv2-B, largest bank, cut-off on 50 good beans (good kept / defects found / balanced acc.) | 96.2 / 61.5 / 78.8 | 96.2 / 62.5 / 79.4 | `ladder.csv` |
| without WS: Few-shot, 3 fine-tuned models (good kept / defects found / balanced acc.) | 93.4 / 87.1 / 90.3 | 93.3 / 86.9 / 90.1 | `ladder.csv` |
| without WS: Few-shot, DINOv2-B (good kept / defects found / balanced acc.) | 93.2 / 85.1 / 89.2 | 94.2 / 84.4 / 89.3 | `ladder.csv` |
| without WS: Few-shot DINOv2-B + cut-off on 100 more good beans (A2) (good kept / defects found / balanced acc.) | 88.6 / 87.3 / 88.0 |  | `ladder.csv` |
| all targets: No fix, all 8 models (good kept / defects found / balanced acc.) | 46.1 / 81.7 / 63.9 | 44.6 / 84.7 / 64.6 | `ladder.csv` |
| all targets: No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 38.6 / 86.5 / 62.5 | 38.9 / 88.0 / 63.5 | `ladder.csv` |
| all targets: Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 53.8 / 84.7 / 69.3 | 46.2 / 86.8 / 66.5 | `ladder.csv` |
| all targets: Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 87.7 / 49.3 / 68.5 | 88.9 / 49.5 / 69.2 | `ladder.csv` |
| all targets: Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 86.3 / 58.2 / 72.3 | 89.0 / 57.3 / 73.1 | `ladder.csv` |
| all targets: Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 90.9 / 64.2 / 77.6 | 86.8 / 67.4 / 77.1 | `ladder.csv` |
| all targets: PatchCore DINOv2-B, largest bank, cut-off on 50 good beans (good kept / defects found / balanced acc.) | 94.6 / 53.5 / 74.0 | 95.9 / 50.2 / 73.0 | `ladder.csv` |
| USK: No fix, all 8 models (good kept / defects found / balanced acc.) | 31.4 / 92.3 / 61.8 | 27.8 / 94.1 / 60.9 | `ladder.csv` |
| USK: No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 22.0 / 95.4 / 58.7 | 16.9 / 96.3 / 56.6 | `ladder.csv` |
| USK: Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 47.7 / 96.6 / 72.2 | 16.4 / 99.0 / 57.6 | `ladder.csv` |
| USK: Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 89.2 / 49.3 / 69.3 | 89.1 / 50.6 / 69.9 | `ladder.csv` |
| USK: Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 89.8 / 58.1 / 74.0 | 90.2 / 58.8 / 74.5 | `ladder.csv` |
| USK: Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 89.3 / 74.1 / 81.7 | 89.2 / 71.6 / 80.4 | `ladder.csv` |
| USK: PatchCore DINOv2-B, largest bank, cut-off on 50 good beans (good kept / defects found / balanced acc.) | 96.4 / 34.3 / 65.3 | 96.4 / 34.3 / 65.3 | `ladder.csv` |
| USK: Few-shot, 3 fine-tuned models (good kept / defects found / balanced acc.) | 86.8 / 79.4 / 83.1 | 85.6 / 80.3 / 83.0 | `ladder.csv` |
| USK: Few-shot, DINOv2-B (good kept / defects found / balanced acc.) | 87.8 / 76.4 / 82.1 | 85.2 / 75.4 / 80.3 | `ladder.csv` |
| USK: Few-shot DINOv2-B + cut-off on 100 more good beans (A2) (good kept / defects found / balanced acc.) | 89.9 / 73.8 / 81.9 |  | `ladder.csv` |
| Gope: No fix, all 8 models (good kept / defects found / balanced acc.) | 63.1 [59.5, 66.4] / 79.4 [77.0, 81.8] / 71.2 [69.1, 73.3] (n = 37 good, 255 defects) | 63.1 / 82.1 / 72.6 | `ladder.csv` |
| Gope: No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 74.8 [70.4, 78.9] / 73.3 [70.1, 76.6] / 74.0 [71.3, 76.6] (n = 37 good, 255 defects) | 74.8 / 80.9 / 77.8 | `ladder.csv` |
| Gope: Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 91.9 [84.8, 97.4] / 78.2 [73.8, 82.6] / 85.0 [80.8, 88.6] (n = 37 good, 255 defects) | 98.2 / 65.6 / 81.9 | `ladder.csv` |
| Gope: Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 89.9 [85.3, 93.5] / 65.5 [62.6, 68.4] / 77.7 [75.1, 80.2] (n = 37 good, 255 defects) | 89.9 / 67.7 / 78.8 | `ladder.csv` |
| Gope: Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 91.0 [83.7, 97.0] / 78.5 [74.7, 82.1] / 84.7 [80.6, 88.4] (n = 37 good, 255 defects) | 91.0 / 82.7 / 86.8 | `ladder.csv` |
| Gope: Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 90.8 [82.6, 97.1] / 83.5 [79.2, 87.6] / 87.1 [82.6, 91.0] (n = 37 good, 255 defects) | 90.5 / 88.9 / 89.7 | `ladder.csv` |
| Gope: PatchCore DINOv2-B, largest bank, cut-off on 50 good beans (good kept / defects found / balanced acc.) | 98.2 [95.5, 100.0] / 69.8 [65.0, 74.4] / 84.0 [81.3, 86.5] (n = 37 good, 255 defects) | 98.2 / 73.0 / 85.6 | `ladder.csv` |
| Gope: Few-shot, 3 fine-tuned models (good kept / defects found / balanced acc.) | 93.8 [88.6, 97.4] / 89.1 [85.9, 92.0] / 91.5 [88.4, 93.9] (n = 37 good, 255 defects) | 94.9 / 87.2 / 91.1 | `ladder.csv` |
| Gope: Few-shot, DINOv2-B (good kept / defects found / balanced acc.) | 91.9 [86.0, 96.5] / 87.8 [84.3, 91.1] / 89.9 [86.4, 92.8] (n = 37 good, 255 defects) | 97.3 / 84.9 / 91.1 | `ladder.csv` |
| Gope: Few-shot DINOv2-B + cut-off on 100 more good beans (A2) (good kept / defects found / balanced acc.) | 89.8 [82.4, 95.5] / 89.7 [86.3, 92.7] / 89.7 [85.7, 93.1] (n = 37 good, 255 defects) |  | `ladder.csv` |
| j4ckdev (same photo): No fix, all 8 models (good kept / defects found / balanced acc.) | 78.0 / 75.5 / 76.7 | 76.7 / 79.7 / 78.2 | `ladder.csv` |
| j4ckdev (same photo): No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 53.6 / 87.5 / 70.5 | 49.4 / 89.0 / 69.2 | `ladder.csv` |
| j4ckdev (same photo): Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 54.8 / 79.2 / 67.0 | 61.9 / 86.3 / 74.1 | `ladder.csv` |
| j4ckdev (same photo): Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 86.7 / 74.0 / 80.4 | 86.2 / 76.0 / 81.1 | `ladder.csv` |
| j4ckdev (same photo): Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 86.8 / 79.8 / 83.3 | 85.9 / 78.9 / 82.4 | `ladder.csv` |
| j4ckdev (same photo): Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 88.8 / 67.9 / 78.4 | 81.3 / 77.3 / 79.3 | `ladder.csv` |
| j4ckdev (same photo): PatchCore DINOv2-B, largest bank, cut-off on 50 good beans (good kept / defects found / balanced acc.) | 94.0 / 80.4 / 87.2 | 94.0 / 80.4 / 87.2 | `ladder.csv` |
| j4ckdev (same photo): Few-shot, 3 fine-tuned models (good kept / defects found / balanced acc.) | 99.6 / 92.9 / 96.2 | 99.4 / 93.2 / 96.3 | `ladder.csv` |
| j4ckdev (same photo): Few-shot, DINOv2-B (good kept / defects found / balanced acc.) | 100.0 / 91.1 / 95.5 | 100.0 / 92.9 / 96.4 | `ladder.csv` |
| j4ckdev (same photo): Few-shot DINOv2-B + cut-off on 100 more good beans (A2) (good kept / defects found / balanced acc.) | 86.2 / 98.5 / 92.4 |  | `ladder.csv` |
| WS: No fix, all 8 models (good kept / defects found / balanced acc.) | 23.3 / 80.4 / 51.8 | 22.0 / 83.6 / 52.8 | `ladder.csv` |
| WS: No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 15.5 / 88.8 / 52.1 | 22.7 / 86.6 / 54.6 | `ladder.csv` |
| WS: Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 20.8 / 85.0 / 52.9 | 8.4 / 96.5 / 52.5 | `ladder.csv` |
| WS: Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 85.8 / 21.9 / 53.9 | 89.9 / 18.9 / 54.4 | `ladder.csv` |
| WS: Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 80.4 / 30.4 / 55.4 | 89.1 / 24.8 / 56.9 | `ladder.csv` |
| WS: Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 94.9 / 31.2 / 63.1 | 86.3 / 31.9 / 59.1 | `ladder.csv` |
| WS: PatchCore DINOv2-B, largest bank, cut-off on 50 good beans (good kept / defects found / balanced acc.) | 89.6 / 29.7 / 59.6 | 94.8 / 13.1 / 53.9 | `ladder.csv` |
| WS, all 18,223 crops: No fix, all 8 models (good kept / defects found / balanced acc.) | 25.5 / 80.7 / 53.1 |  | `ladder.csv` |
| WS, all 18,223 crops: No fix, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 21.6 / 88.8 / 55.2 |  | `ladder.csv` |
| WS, all 18,223 crops: Pooled training, DINOv2-B (good kept / defects found / balanced acc.) | 26.2 / 87.1 / 56.7 |  | `ladder.csv` |
| WS, all 18,223 crops: Cut-off on 100 good beans, all 8 models (good kept / defects found / balanced acc.) | 88.9 / 20.5 / 54.7 |  | `ladder.csv` |
| WS, all 18,223 crops: Cut-off on 100 good beans, DINOv2-B fine-tuned (good kept / defects found / balanced acc.) | 88.6 / 29.8 / 59.2 |  | `ladder.csv` |
| WS, all 18,223 crops: Pooled DINOv2-B + cut-off on 100 good beans (good kept / defects found / balanced acc.) | 90.3 / 35.1 / 62.7 |  | `ladder.csv` |
