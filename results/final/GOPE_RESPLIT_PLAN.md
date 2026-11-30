# Plan: Gope re-split and retrain

Status: G-A is done, see `resplit/GATE_A_REPORT.md`. It replaces the bean counts below (1,788 defect beans, 2,038 crops, 533 of 721 test defects) and adds a WS problem to decide first. Nothing has run on Kaggle; no old split, number or paper file has changed.

## Why
At least 486 of 721 Gope test defects (67%) have a rotated or flipped copy in train (`checks/gope_copies_wide_facts.csv`). The duplicate audit missed them because hash distance does not survive rotation, so Gope in-dataset numbers are too high and Gope CIs too narrow.

## Proposed design
1. **One crop per bean.** Keep one crop per copy cluster and drop the rest. Prefer the plain-name crop, and log which were dropped. About 2,116 defects and the 252 normals stay (5,295 crops now). Reason: Methods says we kept one copy of every source photo, and copies would count several times in test scores and CIs.
   - Alternative: keep all crops and group copies into one split. Crop counts stay the same, but test beans still count several times.
2. **Keep the normals in their current split** (179 / 36 / 37). PatchCore banks and normal-only cut-offs stay the same.
3. **Keep each bean's split if all its copies share one.** Otherwise assign the cluster once, seed 0, to restore about 5:1:1 per class.
4. **8 normal crops share a cluster with defect crops.** Keep both crops in one split, as now, and report it. 51 defect clusters carry more than one fine label: the kept crop's label counts.
5. New files, old ones kept: `splits/gope_v2.csv`, `data/crops/index_gope_v2.csv`.

## Gates
**G-A, CPU, before any GPU.** Stop and show the author.
- A rotation-aware audit of all six datasets at angles every 15°, no hash filter. Quick check so far (DINOv2-B cosine >= 0.90, texture >= 0.85, pairs in different groups): USK 4 pairs (2 across splits), GCB 3 (2), Himawan 0, j4ckdev 0. WS test to train: 5 test beans of 2,606. These look small but need the full run. No other set has copy markers in its file names.
- By-eye check of 100 sampled pairs near the threshold.
- New Gope split: no cluster crosses; class counts per split. **Broken falls to 61 beans, about 9 in test.** This may make the Gope broken class too small to report; decide here.

**G-B, author approval.** Each of these needs its own yes: the private Kaggle upload (a new small dataset holding only `gope_v2.csv`, so old runs stay reproducible), the kernel pushes, and any GitHub push.

**G-C, smoke run.** One Gope ResNet-50 seed. Check the run reads v2 (about 2,370 rows) before the rest.

## What must be rerun
Measured from old logs, run time on a T4, before kernel start-up.

| Family | Runs | GPU h |
|---|---|---|
| Binary grid, Gope source (5 backbones x 3 seeds; CNNs in fp32) | 15 | 1.2 |
| Defect-type grid, Gope source | 15 | 0.9 |
| Few-shot, Gope as source or target (binary and defect type, 3 backbones x 3 seeds) | 540 cells | 6.2 |
| Background, border and degrade-train factor tests, Gope source | 24 | 2.0 |
| Degrade test on Gope checkpoints | 15 | about 0.4 |
| **Core** | | **10.7** |
| Shift fixes: pooled training with Gope in the pool (3 targets x 3 seeds) | 9 | 6.0 |
| Shift fixes: AdaBN pairs with Gope, strong augmentation, PatchCore on Gope | | about 1.0 |
| **Full** | | **17.7** |

Add about 2.5 h for kernel start-up and data loading. Smaller Gope training sets should cut the totals. Full plan: about 20 h, inside one 30 h week, about 2 to 3 days in 2 slots. Queues were slow last time.

**CPU only:** frozen probes and their few-shot runs, all Gope-as-target scores of models not trained on Gope (filter the saved predictions to the kept crops), pooled model on Gope, conformal lots, Amadea probe, all tables and figures.

**Not rerun:** models trained on USK, WS, j4ckdev, GCB or Himawan alone; embeddings (same crops); USK Grad-CAM; Amadea tile embeddings.

## Order
1. Audit and split script, G-A.
2. Retrain Gope sources, then few-shot (it needs the new Gope checkpoints; patch `fewshot_part.py` to take Gope checkpoints from the new kernels and the rest from the old ones).
3. Factor tests, then shift fixes.
4. CPU analyses into `results/v2/`, then one old-against-new table for every paper number that moves. The author reads it before any text changes.
5. Paper: Methods (audit rule, crop counts), Results 4.1, abstract, all Gope rows; README on GitHub (it repeats the 4.0% and the "every duplicate cluster on one side" claim).

## Also fix in the same rerun
Use one ceiling (target) for every "share of the gap recovered" (`checks/CHECKS_REPORT.md`, section 2), and redo AdaBN with cut-off beans outside the adaptation set.

## Risks
- About 37,766 crops becomes about 34,839 and every count in the paper moves.
- Conclusions may move for Gope in-dataset and few-shot; the cross-dataset drop mainly moves through the Gope ceiling.
- Retrained weights differ from the old ones, so old and new mix only where Gope is not in training.
