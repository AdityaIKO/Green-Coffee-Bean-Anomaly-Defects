# A1 checks report

No existing number, table or paper file was changed. Code: `src/eval/final_checks.py` (CPU only, run with `.venv/bin/python`). **Wrong** = needs the author's decision.

## 0. Wrong: Gope copies cross our splits (found during check 1)
- The Gope defect project holds saved rotated and flipped copies (`__rot90`, `__rot45`, `__fliph`, ...): 1,944 of 5,043 crops. `docs/datasets.md` says "not augmented".
- 512 base names have more than one crop. 379 of them fall in more than one of our splits. **309 of 721 test defects (43%) have a copy in train by file name.**
- **Correction, same day: at least 486 of 721 (67%).** Many copies have no marker in the name. A hash-free search (`gope_copies_wide_facts.csv`) found 3,157 more pairs; the 12 checked by eye were all the same bean. The 5,043 defect crops come from at most about 2,116 beans. 45° copies without a marker are still missed, so this is a lower bound. Test normals: 0.
- The audit missed them: hash distance of at most 8 does not survive rotation or flips, and the texture rule cannot see 45° turns. At 90° turns and flips 99% of copy pairs pass the texture rule. Crops were also checked by eye. A few base names hold two different beans (3 plain-name pairs found).
- **Published split:** 224 of 506 published test defects have a copy in train. The paper says 22 of 555 Gope test beans (4.0%).
- **Size of the effect, saved predictions, Gope in-dataset:** test defects without a copy score lower. Binary balanced accuracy falls 0.3–0.9 points (Swin-T 95.5 → 94.7). Defect-type score falls 0.06–0.09 (Swin-T 0.65 → 0.57). With the wider copy set (272 test beans left): 0.2–2.0 points and 0.08–0.13 (`gope_copies_wide_in_dataset.csv`). This is not a retrain: beans with and without copies also differ in other ways, so the true effect needs a retrain.
- **Touched:** Gope in-dataset scores and drops, Gope ceilings (gap shares, k95), RQ4 in-domain Gope, and Gope CIs (copies count as independent groups). Few-shot draws on Gope: 0.3% (k = 10) to 6.5% (k = 200) of test defects have a copy in the draw.
- **Not touched by train-test copies:** scores of models never trained on Gope (but copies count several times in Gope target scores), normal-only cut-offs and PatchCore (normals carry no copy marker).
- **Wrong text:** Methods (every duplicate cluster on one side), Results 4.1 and Discussion (4.0%). The abstract's "re-split after a duplicate audit" needs a qualifier.
- **Fix if wanted:** group Gope by base name, re-split, retrain Gope-source models (GPU), rerun all tables.

## 1. Overlap of bank, threshold and test beans
- Beans: **0 shared** between bank, threshold and test, every PatchCore draw (Gope, j4ckdev, USK, WS) and every normal-only draw. Split groups shared with test: 0. (`overlap_summary.csv`)
- Near-duplicates (all normal pairs, no hash filter): 0 cross into test. Two likely same-bean Gope pairs the audit missed are train/val.
- Near-twin in the bank: at most 2 of 50 threshold beans. Recomputed without them, n = 100 at 10%, balanced accuracy old → new: Gope DINOv2-B 84.64 → 84.50, WRN-50 82.69 → 82.55; j4ckdev (bank 89) DINOv2-B 85.71 → 85.42, WRN-50 79.76 → 79.76. Largest change at any n: 0.4 points. (`overlap_patchcore_old_new.csv`)
- WS: up to 40 of 50 threshold beans share a photo with the bank (not test). Not recomputed; not asked.
- **j4ckdev caveat:** all normal beans come from **one photo**, and each defect class from one photo. Beans are disjoint, photos are not, so every j4ckdev row is a same-photo test.
- Centring + cut-off: threshold beans were inside the centring mean. Disjoint mean: **no change** (balanced accuracy 72.07 both ways, n = 100 at 10%, as stored), because centring shifts all scores of a linear probe by one constant. So "Centring + threshold" is identical to the plain cut-off on the same probes (72.07) and is not a separate method.
- AdaBN + cut-off: the same overlap (unlabelled). Needs a GPU run, not recomputed.

## 2. Gap reference
- **Section 4.2 and `threshold_repick*` use the SOURCE ceiling. The k95 rule (`fewshot_rule.py`, `fewshot_ci.py`) uses the TARGET ceiling, as Methods says.** Mixed use is the inconsistency.
- Medians over cells, source → target ceiling (gap above 1 point; 274 → 285 cells):

| Number | Where | Source | Target |
|---|---|---|---|
| Threshold k = 25, random draws | paper 4.2, RQ2, Discussion ("14%") | 13.9 | 14.3 (still 14) |
| Threshold k = 10, random draws | `binary_recal.csv` | 9.9 | 10.6 |
| Best test threshold | paper 4.2 ("33%") | 33.2 | **32.1 → 32** |
| Re-picked k = 10 / 25 / 50 | `threshold_check.md`, REPORT (17%) | 11.7 / 16.9 / 18.8 | 12.2 / 16.6 / 17.0 |
| Fine-tuned few-shot k = 10 / 25 / 50 | same (79%) | 62.1 / 79.2 / 86.3 | **52.6 / 72.1 / 82.0** |

- All `*_recovered` columns of `threshold_repick.csv`, `threshold_repick_summary.csv` and `binary_recal.csv` change. Full list, by model and target: `gap_ceiling.csv`. Binary drop tables do not change (each dataset is source and target equally often). The fine-task drops are source-relative by definition.
- Shift-fix summaries store no gap share. Computed with the target ceiling (`gap_shift_fixes.csv`): few-shot k = 25 76%, pooled fine-tuned + cut-off 50%, PatchCore DINOv2-B 39%, cut-off only 22%.

## 3. Black beans
| Dataset | Train | Val | Test | Total | Original labels mapped to black |
|---|---|---|---|---|---|
| Gope | 789 | 157 | 158 | 1,104 | `black` (836 alone, 268 with other defects; black has priority) |
| GCB | 76 | 15 | 15 | 106 | `Full Black` (41), `Partial Black` (65) |
| j4ckdev | 72 | 14 | 14 | 100 | `Negros` (100, one photo) |
| USK, WS, Himawan | 0 | 0 | 0 | 0 | none |

- **0.3% is not mainly a lack of training beans.** Frozen Gope probes cut to 72 black beans find 78–90% of GCB's black beans; j4ckdev probes with the same 72 find 6–9%. 14 j4ckdev test beans: 100%.
- **It is a definition mismatch plus a photo-style mismatch.** 61% of GCB's black beans are `Partial Black`, which j4ckdev lacks. Swin-T calls 0% of them black (69% "other defect"). But `Full Black` fails too (0.8% black, 60% called cherry), so label names alone do not explain it. Median bean grey level: Negros 36, Full Black 72, Partial Black 134. Every Negros bean is one photo, so colour, background and camera cannot be told apart.
- All eight models: 0.3–8.5% from j4ckdev to GCB. Private grids (not committed): `_private/checks/black_grid_{gope,gcb_sca,j4ckdev_colombia}.png`.

## 4. Amadea
- **Not used** to train the defect probe, or in the bias correction of simulated lots (Gope and j4ckdev only).
- **Used:** per-grade medians are fitted on 40% of the photos and the conformal cut-off is calibrated on another 30%, with grade labels; the last 30% is scored. Boxes are used for evaluation only.
- So: tile AUROC and Spearman are unseen (no Amadea fitting). Grade sets (90% coverage, 1.97 grades, 57%) are not. **Correct wording: "never used for training the defect model; the grade mapping was fitted and calibrated on Amadea photos".** Not "fully unseen". The present text ("no part of them was used for training") is right only for the probe.
- Each grade is one block of camera numbers (e.g. specialty 900–1175), so grade and photo session coincide. Ranking by grade may partly rank sessions.

## 5. Dataset table
`dataset_table.md` and `.csv`, 9 rows (7 used, 2 downloaded and unused). The inventory has no visual/semantic label type, so that column is "not stated" throughout; country is stated for USK and GCB, unconfirmed for j4ckdev, Gope and Himawan.
