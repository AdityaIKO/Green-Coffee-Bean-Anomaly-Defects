# Can we cut false alarms on new datasets without new beans? Report

Binary task, 12 unseen pairs, 3 seeds, scored on the target test split only. Any target data a method used came
from the target train split (column `target_data` in `summary.csv`). Full tables: `summary.md`; per-cell CIs:
`summary_ci.csv`; figure: `fig_shift_fixes.pdf/png`, poster `poster_shift_fixes.png` (300 dpi).
Code: `src/eval/shift_fixes.py`, `src/train/make_shift_kernels.py`, `src/figures/shift_fixes_figure.py`.

## Answer
**No fix that uses only unlabelled or normal target beans reaches 10% false reject without losing many defects.**
- Reference, with no fix: normal recall 44.6%, defect recall 83.8%, balanced accuracy 64.2%.
- Few-shot fine-tuning with 25 + 25 labelled beans: normal recall 86.7%, defect recall 81.5%.
- Best fix without defect labels: pooled training on the 3 other datasets, with the threshold set to reject 10% of
  100 normal target beans (fine-tuned DINOv2-B).
  - Normal recall 86.8%, defect recall 67.4%, balanced accuracy 77.1% [74.3, 80.2].
  - The same model without the threshold gets 63.7%.
- Rejecting 10% or less of good beans, on average over the 12 pairs:
  - The normal-only threshold does it by construction, but defect recall falls to 43–53%.
  - PatchCore DINOv2-B (n = 100): 90.9% normal recall, 57.1% defect recall.
  - Pooled frozen DINOv2-B plus the threshold: 90.2% normal recall, 61.3% defect recall.

**Per target** (normal / defect recall, `summary.md` section 2):

| Target | Best result without defect labels | With labels |
|---|---|---|
| Gope | Solved without labels. Pooled fine-tuned + threshold: 91 / 89. Pooled frozen + threshold: 96 / 83. PatchCore DINOv2-B: 94 / 76. | Few-shot k = 25: 96 / 87 |
| USK | Nearly. Pooled fine-tuned + threshold: 89 / 72. Pooled frozen + threshold: 90 / 68. | |
| j4ckdev | Not at 10%. Pooled frozen + threshold: 83 / 82. PatchCore DINOv2-B: 85 / 87. | Few-shot: 98–99% normal recall |
| WS | Not fixable. Every method that reaches 90% normal recall keeps only 12–21% of defects. Label-free AUROC is 55–67. | Few-shot k = 200: 76 / 66 |

**Why it works where it does:** pooling and PatchCore improve the **ranking**, while the threshold only chooses the
operating point.
- AUROC of the same model with no fix:
  - pooled fine-tuned: 84.1 vs 81.3;
  - pooled frozen: 82.8 vs 80.8;
  - PatchCore DINOv2-B: 84.6, with no source data.
- Gope AUROC rises from 90.9 to 94.3 (fine-tuned) and 96.1 (frozen).

## Cost of each fix
GPU hours are measured Kaggle T4 time (total 12.6 h against the 15.1 h plan).

| Fix | Target beans and labels | Other cost |
|---|---|---|
| Normal-only threshold | 25–200 normal beans (label: "good" only) | none |
| Feature centring, standardisation | all unlabelled train images | CPU |
| AdaBN | all unlabelled train images | 1.1 GPU h (24 checkpoints) |
| PatchCore | 75–250 normal beans; no source data | 0.6 GPU h (2 feature types, 4 targets) |
| Pooled training, fine-tuned | none, plus 100 normal beans for the threshold | 8.0 GPU h (3 seeds) |
| Pooled training, frozen | none, plus 100 normal beans for the threshold | CPU |
| Bean-only images | needs bean masks at test time | 0 (factor-test runs) |
| Stronger augmentation | none | 2.9 GPU h |
| Few-shot fine-tuning (reference) | k normal + k defect labelled beans | from the paper |

## What made things worse
- **AdaBN.**
  - Compared with the same kernel run without it: AUROC 69.2 → 68.8, defect recall 83.7 → 70.9.
  - Normal recall rose only from 34.9 to 49.9.
  - It helps USK (AUROC 62.3 → 70.9) and hurts Gope (76.9 → 71.7) and j4ckdev (82.7 → 78.1).
  - With the normal-only threshold, defect recall drops to 38.6%.
- **Feature centring and standardisation.** For the same probes: balanced accuracy 67.1 → 62.8 and 63.0, defect
  recall 82.2 → 72.3.
- **Pooled training on WS.** Normal recall falls to 8.4% (fine-tuned) and 7.0% (frozen), against 22.7% and 29.3% for
  single-source models.
- **Bean-only images and stronger augmentation** change little: balanced accuracy 64.5 and 66.2 vs 63.7.
  Augmentation helps Gope most (79.9 vs 77.1).

## Changed from the brief or skipped
- **E1 at k = 25 with a target threshold: skipped.** The few-shot runs saved test-split scores only and no
  checkpoints. Their default-threshold recalls at k = 10/25/50/200 are reported.
- **E6 ran all 12 pairs.** Bean-only reuses the "masked" factor-test runs.
- **PatchCore banks** stop at 129 (Gope) and 89 (j4ckdev) normals after the 50 held out. Rows keep the nominal n.
- **AdaBN** is compared with the unadapted logits from the same run. These match the saved fp32 predictions: median
  decision agreement 99.8%, rank correlation 0.9999. The exception is EfficientNet-B0 on targets where its logits
  reach the thousands.
- **Paper loaders protected.** `cross_analysis.py`, `error_analysis.py` and `summarize_cross.py` now skip `cs-sf-*`
  runs, because pooled files would otherwise count as new sources. They load the same 96 binary runs as before, so
  no paper number changes.

## Suggested poster wording
> With no new labels, the best fix (train on three datasets, set the cut-off on 100 good beans) keeps 87% of good beans but finds only 67% of defects.
> Labelling 25 good and 25 defective beans does better: 87% of good beans kept and 82% of defects found.

## Proposed paper changes (not made; for the author to decide)
1. **Discussion:** one paragraph, "Fixes without labels".
   - A normal-only threshold trades defects for good beans (normal recall 88.7%, defect recall 50.7%).
   - Pooling plus that threshold is the best label-free option (balanced accuracy 77.1%) and solves Gope.
   - Few-shot labels remain the fix.
2. **Discussion, practical advice:** "If no defect labels exist, pool all available datasets and set the threshold on
   about 100 good beans from the new site; then label 25 beans per class as soon as possible."
3. **Limitations:** WS cannot be fixed without labels (label-free AUROC 55–67). Its gap is ranking, not threshold.
4. **Supplement:** a new section S5 with the `summary.md` table and `fig_shift_fixes`.
5. **Methods:** one sentence each on the leave-one-dataset-out pooling and PatchCore, citing Roth et al. 2022.
