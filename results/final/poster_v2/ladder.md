# Options ladder: nothing / good beans only / 25 + 25 labelled

Binary task, target test split (WS: v2 scene test split), mean over models, sources and seeds. Sources: USK, Gope, j4ckdev.
Good kept = normal recall. Cut-off = rejects 10% of 100 good target train beans (10 draws). Old = same rule, old splits, without WS as a source
(old pooled models did train on WS). **j4ckdev is a same-photo test.** Gope v2 test has only 37 good beans.

## all targets

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 46.1 | 81.7 | 63.9 | 44.6 | 84.7 | 64.6 | final |
| nothing | No fix, DINOv2-B fine-tuned | 38.6 | 86.5 | 62.5 | 38.9 | 88.0 | 63.5 | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | 46.2 | 86.8 | 66.5 | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 87.7 | 49.3 | 68.5 | 88.9 | 49.5 | 69.2 | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 86.3 | 58.2 | 72.3 | 89.0 | 57.3 | 73.1 | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | 86.8 | 67.4 | 77.1 | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | 90.9 | 57.1 | 74.0 | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | - | - | - |  |  |  | not run (WS is an unseen target only) |
| 25 + 25 labelled | Few-shot, DINOv2-B | - | - | - |  |  |  | not run (WS is an unseen target only) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | - | - | - |  |  |  | not run (WS is an unseen target only) |

## without WS

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 57.5 | 82.4 | 69.9 | 55.9 | 85.3 | 70.6 | final |
| nothing | No fix, DINOv2-B fine-tuned | 50.1 | 85.4 | 67.7 | 47.0 | 88.7 | 67.9 | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | 58.8 | 83.6 | 71.2 | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 88.6 | 62.9 | 75.8 | 88.4 | 64.8 | 76.6 | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 89.2 | 72.1 | 80.7 | 89.0 | 73.5 | 81.2 | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | 87.0 | 79.3 | 83.1 | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | 90.7 | 69.2 | 80.0 | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | pending | pending | pending | 93.3 | 86.9 | 90.1 | pending (partial) |
| 25 + 25 labelled | Few-shot, DINOv2-B | pending | pending | pending | 94.2 | 84.4 | 89.3 | pending (partial) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | pending | pending | pending |  |  |  | pending (partial) |

## USK

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 31.4 | 92.3 | 61.8 | 27.8 | 94.1 | 60.9 | final |
| nothing | No fix, DINOv2-B fine-tuned | 22.0 | 95.4 | 58.7 | 16.9 | 96.3 | 56.6 | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | 16.4 | 99.0 | 57.6 | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 89.2 | 49.3 | 69.3 | 89.1 | 50.6 | 69.9 | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 89.8 | 58.1 | 74.0 | 90.2 | 58.8 | 74.5 | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | 89.2 | 71.6 | 80.4 | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | 93.9 | 45.1 | 69.5 | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | pending | pending | pending | 85.6 | 80.3 | 83.0 | pending (partial) |
| 25 + 25 labelled | Few-shot, DINOv2-B | pending | pending | pending | 85.2 | 75.4 | 80.3 | pending (partial) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | pending | pending | pending |  |  |  | pending (partial) |

## Gope

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 63.1 | 79.4 | 71.2 | 63.1 | 82.1 | 72.6 | final |
| nothing | No fix, DINOv2-B fine-tuned | 74.8 | 73.3 | 74.0 | 74.8 | 80.9 | 77.8 | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | 98.2 | 65.6 | 81.9 | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 89.9 | 65.5 | 77.7 | 89.9 | 67.7 | 78.8 | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 91.0 | 78.5 | 84.7 | 91.0 | 82.7 | 86.8 | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | 90.5 | 88.9 | 89.7 | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | 93.7 | 75.6 | 84.6 | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | pending | pending | pending | 94.9 | 87.2 | 91.1 | pending (partial) |
| 25 + 25 labelled | Few-shot, DINOv2-B | pending | pending | pending | 97.3 | 84.9 | 91.1 | pending (partial) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | pending | pending | pending |  |  |  | pending (partial) |

## j4ckdev (same photo)

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 78.0 | 75.5 | 76.7 | 76.7 | 79.7 | 78.2 | final |
| nothing | No fix, DINOv2-B fine-tuned | 53.6 | 87.5 | 70.5 | 49.4 | 89.0 | 69.2 | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | 61.9 | 86.3 | 74.1 | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 86.7 | 74.0 | 80.4 | 86.2 | 76.0 | 81.1 | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 86.8 | 79.8 | 83.3 | 85.9 | 78.9 | 82.4 | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | 81.3 | 77.3 | 79.3 | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | 84.5 | 86.9 | 85.7 | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | pending | pending | pending | 99.4 | 93.2 | 96.3 | pending (partial) |
| 25 + 25 labelled | Few-shot, DINOv2-B | pending | pending | pending | 100.0 | 92.9 | 96.4 | pending (partial) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | pending | pending | pending |  |  |  | pending (partial) |

## WS

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 23.3 | 80.4 | 51.8 | 22.0 | 83.6 | 52.8 | final |
| nothing | No fix, DINOv2-B fine-tuned | 15.5 | 88.8 | 52.1 | 22.7 | 86.6 | 54.6 | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | 8.4 | 96.5 | 52.5 | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 85.8 | 21.9 | 53.9 | 89.9 | 18.9 | 54.4 | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 80.4 | 30.4 | 55.4 | 89.1 | 24.8 | 56.9 | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | 86.3 | 31.9 | 59.1 | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | 91.6 | 20.8 | 56.2 | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | - | - | - |  |  |  | not run (WS is an unseen target only) |
| 25 + 25 labelled | Few-shot, DINOv2-B | - | - | - |  |  |  | not run (WS is an unseen target only) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | - | - | - |  |  |  | not run (WS is an unseen target only) |

## WS, all 18,223 crops

| Option | Method | Good kept | Defects found | Balanced acc. | Old good kept | Old defects found | Old balanced acc. | Status |
|---|---|---|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 25.5 | 80.7 | 53.1 |  |  |  | final |
| nothing | No fix, DINOv2-B fine-tuned | 21.6 | 88.8 | 55.2 |  |  |  | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending |  |  |  | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 88.9 | 20.5 | 54.7 |  |  |  | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 88.6 | 29.8 | 59.2 |  |  |  | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending |  |  |  | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | - | - | - |  |  |  | not run (PatchCore scores the WS test split only) |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | - | - | - |  |  |  | not run (WS is an unseen target only) |
| 25 + 25 labelled | Few-shot, DINOv2-B | - | - | - |  |  |  | not run (WS is an unseen target only) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | - | - | - |  |  |  | not run (WS is an unseen target only) |
## Gope with 95% intervals (group bootstrap, test split)

| Option | Method | Good kept (n = 37) | Defects found (n = 255) | Balanced acc. | Status |
|---|---|---|---|---|---|
| nothing | No fix, all 8 models | 63.1 [59.5, 66.4] | 79.4 [77.0, 81.8] | 71.2 [69.1, 73.3] | final |
| nothing | No fix, DINOv2-B fine-tuned | 74.8 [70.4, 78.9] | 73.3 [70.1, 76.6] | 74.0 [71.3, 76.6] | final |
| nothing | Pooled training, DINOv2-B | pending | pending | pending | pending |
| good beans only | Cut-off on 100 good beans, all 8 models | 89.9 [85.3, 93.5] | 65.5 [62.6, 68.4] | 77.7 [75.1, 80.2] | final |
| good beans only | Cut-off on 100 good beans, DINOv2-B fine-tuned | 91.0 [83.7, 97.0] | 78.5 [74.7, 82.1] | 84.7 [80.6, 88.4] | final |
| good beans only | Pooled DINOv2-B + cut-off on 100 good beans | pending | pending | pending | pending |
| good beans only | PatchCore DINOv2-B, 100 + 50 good beans | pending | pending | pending | pending |
| 25 + 25 labelled | Few-shot, 3 fine-tuned models | pending | pending | pending | pending (partial) |
| 25 + 25 labelled | Few-shot, DINOv2-B | pending | pending | pending | pending (partial) |
| 25 + 25 labelled | Few-shot DINOv2-B + cut-off on 100 more good beans (A2) | pending | pending | pending | pending (partial) |
