# Error analysis: report

Built by `src/eval/error_analysis.py` and `src/figures/error_figures.py` from the saved per-bean predictions.
No retraining. All new outputs are in this folder; the paper draft was extended (see the end).

## What was computed
- **Inventory** (`inventory.md`, `inventory.csv`): all 1,356 expected prediction files found (100%):
  - 96 binary cross-dataset files;
  - 72 fine-grained cross-dataset files;
  - 648 binary few-shot files;
  - 540 fine-grained few-shot files.

  Only fp32 predictions are used, chosen as in the paper. The 48 older fp16 binary files are listed as superseded and not used; 9 of them contain NaNs. No chosen file has a non-finite value, so nothing was skipped.
- **Binary metrics** (`binary_metrics.csv/.md`): for 8 models × 16 cells, seed-averaged, with 95% group-bootstrap CIs (1,000 draws, photo groups as in the paper). Metrics: balanced accuracy, defect recall, normal recall, defect precision, defect F1, AUROC, and predicted vs true defect share.
- **Threshold check** (`threshold_check.md`, `threshold_flags.csv`, `threshold_repick*.csv`):
  - flags cells with AUROC ≥ 0.80 and balanced accuracy ≤ 0.65;
  - re-picks the threshold on the *same* k = 10/25/50 labelled target beans as the few-shot runs (their draw reproduced exactly), and compares the result with few-shot fine-tuning and the frozen-probe few-shot heads.
- **Fine-grained per class** (`perclass_*.csv`, `confusion_*.csv/.png`, `perclass_summary.md`):
  - best fine-tuned model: Swin-T; best frozen model: CLIP probe (by mean shared-class macro F1 on unseen datasets);
  - per-class precision, recall, F1 and support, plus row-normalised confusion matrices for every pair.
- **Calibration** (`calibration*.csv`, `reliability_swin_t.png/.pdf`): ECE with 15 bins, in-dataset and unseen.
- **Figures:** `fig_confusion_pair`, `fig_defect_recall` (also in `paper/figures/`), `poster_confusion.png` (3,160 × 2,961 px, 300 dpi).

## Skipped or changed from the brief
- **Frozen-probe few-shot:** per-bean predictions were not saved for k > 0, so only their scores (`results/fewshot/probe_*.csv`) are compared. No per-class or ECE results exist for them.
- **`fig_defect_recall`** has a second panel for normal recall. That is where the drop is, and defect recall alone would hide it.
- **Threshold flag:** this analysis uses the brief's rule, balanced accuracy ≤ 0.65 on seed-averaged cells (14 of 96 cells). The paper keeps its own rule, ≤ 0.60 on per-seed cells (30 of 288). Both are reported, and neither changes the other.
- **"Unseen (k = 0)" column** in `threshold_check.md`: scored on the target *test split*, to match the few-shot runs. The headline unseen numbers use every target crop (Table 3), so Swin-T, for example, shows 68.1 here against 68.6 there.
- **Discussion:** not changed, and nothing flagged in `self_review.md`. Threshold re-picking does not recover much of the gap (see finding 3).

## Five main findings
1. **On new datasets the models still find defects but lose the normal beans.**
   - Defect recall goes from 86–90% in-dataset to 78–88% unseen.
   - Normal recall falls from 89–95% to 35–58%.
   - The models call 65–82% of unseen beans defective, against a true 53%.
2. **Confidence does not drop with accuracy.**
   - ECE rises from 2.5–4.5% in-dataset to 24–39% unseen.
   - Swin-T trained on USK-Coffee and tested on WS is right only about 45% of the time even when about 95% confident (ECE 43.7%).
3. **Moving the threshold is not the fix.**
   - 14 unseen cells rank beans well (AUROC ≥ 0.80) but score ≤ 65% balanced accuracy.
   - Re-picking the threshold on the same labelled beans that fine-tuning uses recovers a median 17% of the gap at k = 25. Fine-tuning on those beans recovers 79%.
   - This agrees with the paper's Section 4.2 (14% with random draws).
4. **Dried cherry survives a change of dataset best; broken beans worst.**
   - Swin-T unseen recall: 65% for dried cherry, 42% for broken.
   - Black beans are the most label-sensitive. From j4ckdev to GCB, 0.3% of black beans are called black (48% are called "other defect"). From j4ckdev to Gope, 4%.
5. **Gope pairs mix an image shift with a label shift.**
   - From j4ckdev to Gope, 60% of Gope's black beans are called sour or brown.
   - Gope labels many beans with several defects at once, and its "fade" beans count as sour or brown in the shared map.

## Numbers that disagreed with existing tables
None. Balanced accuracy matches `results/cross/binary_cells_ci.csv` in all 128 binary cells (largest difference 0.0). The fine-grained chance-corrected scores of the chosen pairs equal `results/cross/fine_cells_ci.csv`.

## Paper changes (draft)
- **Results:** new subsection 4.5, "Per-class errors under shift" (about 230 words). It comes with Table 6 (per-class recall, close vs distant pair), Fig. 5 (defect and normal recall) and Fig. 6 (confusion pair).
- **Methods:** one paragraph defining the new metrics and stating that headline percentages are balanced accuracy.
- **Supplement:** section S4 with Tables S4 (precision, recall, AUROC) and S5 (ECE, defect share).
- **Renumbering:** the new Table 6 moves the RQ2 table to Table 7 and the later figures to Figs. 7–9. The two hard-coded "Table 6" references (S1 caption, supplement text) now say Table 7, and the submission figure files are now Figure_1–9.
- **Number check:** `check_numbers.py` now also checks the supplement's prose. 424 prose numbers are traced (29 new), with 0 untraced, and all tables match.

## Suggested poster wording (confusion matrix)
> Trained on Colombian beans, tested on a Thai set: black beans were called "black" 0.3% of the time.
> The class names match, but the beans do not: half of the black beans landed in "other defect".
