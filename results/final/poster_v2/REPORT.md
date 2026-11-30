# Morning report, v2 rerun

Built 2026-12-01 01:12 WIB. Numbers: `poster_numbers.md`. Kernel list: `../resplit/OVERNIGHT.md`.

## Kernels

- Account A, 16 kernels: 4 done, 1 queued or running, 11 not pushed yet.
- Run time from the logs: A (author) 1.03 h in 4 kernels.
- Teammates: pooled files 0 of 12, PatchCore pending. Their GPU hours are known only after their logs arrive.

## Old against new

| Number | Old | v2 |
|---|---|---|
| Drop range, 8 models | 20.8 to 31.5 (12 pairs); 23.1 to 35.1 (9 pairs) | pending (5 of 8 models not complete; the 3 finished models: 23.1 to 24.3) |
| k95 Gope, fine-tuned / frozen | 25 / 50 | pending / 25 |
| k95 USK, fine-tuned / frozen | 200 / 150 | pending / 150 |
| No fix, all 8 models, without WS (good kept / defects found / bal. acc.) | 55.9 / 85.3 / 70.6 | pending / pending / pending |
| Pooled DINOv2-B + cut-off on 100 good beans, without WS (good kept / defects found / bal. acc.) | 87.0 / 79.3 / 83.1 | pending / pending / pending |
| PatchCore DINOv2-B, 100 + 50 good beans, without WS (good kept / defects found / bal. acc.) | 90.7 / 69.2 / 80.0 | pending / pending / pending |
| Few-shot, 3 fine-tuned models, without WS (good kept / defects found / bal. acc.) | 93.3 / 86.9 / 90.1 | pending / pending / pending |
| Few-shot DINOv2-B + cut-off on 100 more good beans (A2), without WS (good kept / defects found / bal. acc.) | - | pending / pending / pending |

## Findings (interim, written 2026-12-01 01:05, with seed 1 only for the new Gope models)

- **Compare like with like.** Removing WS as a source changes the old range by itself: 20.8 to 31.5 points (12 pairs, paper) becomes 23.1 to 35.1 (9 pairs, same old runs). Only the second range is comparable with v2.
- **Frozen probes are final.** Drop 23.1, 23.9 and 24.3 points (old, same pairs: 23.1, 26.3, 25.2). The conclusion holds. WS main against all crops differs by at most 0.4 points.
- **k95 on Gope, frozen probes: 50 falls to 25.** On USK it stays at 150 (4 of 6 cells reach 95%). The Gope v2 test has only 37 good beans, so this change needs its interval before any claim.
- **No-fix models on Gope v2:** all 8 models keep 63.1% of good beans (unchanged: the 37 good test beans are the same) and find 79.4% of defects (old 82.1).
- **WS has no 25 + 25 row**, because WS is an unseen target only. "All targets" therefore has no 25 + 25 value; use "without WS" for that comparison.
- **Old pooled models trained on WS,** the new ones do not. Old and new pooled rows differ in training data, not only in the split.
- **To watch:** new Gope ResNet-50, seed 1, is at or below chance on every unseen dataset (USK 50.1, j4ckdev 36.9, WS 46.5, all crops, balanced accuracy). Seeds 2 and 3 will show if that is one seed.

## Poster headlines

1. **Models trained on one dataset lose pending (5 of 8 models not complete; the 3 finished models: 23.1 to 24.3) points of balanced accuracy on beans from another.** (9 pairs, 8 models, WS scored on leak-free scenes.)
2. **To get back to 95% of in-dataset accuracy, fine-tuned models need pending labelled beans per class on Gope and pending on USK-Coffee.** (Frozen probes: 25 and 150.)
3. **Good beans alone keep pending% of good beans and find pending% of defects; 25 + 25 labelled beans keep pending% and find pending%.** (USK, Gope, j4ckdev; j4ckdev is a same-photo test.)

`pending` means that the number waits on a kernel. No paper text was changed.
