# Paper outline, key numbers and figures (Gate G6, 2026-11-15)

Working title: Green coffee bean defect models under dataset shift: a cross-dataset benchmark, label budgets and
conformal batch grading.

Target journal: **Computers and Electronics in Agriculture (CEA)** first; fallback **Smart Agricultural Technology
(SAT)**. Checked 2026-11-16 on each journal's ScienceDirect Guide for Authors.

| Item | CEA | SAT |
| --- | --- | --- |
| Metrics on journal page | IF 10.3, CiteScore 17.3 | IF 7.1, CiteScore 8.6 (open access only) |
| Scimago (secondary sources; scimagojr.com blocked by a bot check, confirm by hand) | Q1; SJR 1.834 (2024), 2.165 in the newest listing | Q1; SJR 0.908 (2024) |
| Article type | Original research paper (no word, page, figure or table limit stated) | Same; no limits stated |
| Abstract | max 250 words | max 250 words |
| Keywords | 1 to 7 | 1 to 7 |
| Highlights | required, 3 to 5 bullets, max 85 characters each, separate file | same |
| Graphical abstract | encouraged, at least 1328 px wide, readable at 13 cm | same |
| Research data | Option C: **must deposit** data and link it, or state why not | Option B: encouraged |
| Generative AI | declaration section before the references, if AI tools were used | same |
| Other statements | competing interests (declarations tool), funding sentence, CRediT roles | same |
| Figures | separate files, 300 dpi photos, vector PDF/EPS charts, colour-blind safe | same |
| Tables | editable text, no vertical rules, used sparingly | same |

**CEA scope risk (read before submitting there).** CEA's aims and scope say that work prototyped on previously
published datasets is "preliminary", and that authors should first collect a rigorous dataset under controlled,
reported conditions. It also sends papers that apply off-the-shelf software without investigator-developed tools
to SAT. This paper uses only public datasets and standard backbones, so a desk rejection at CEA is likely unless:
1. we add a small own target set (for example 50 to 100 beans per class photographed with one phone under a
   recorded setup), which would also test the practical rule directly; and
2. we frame the contribution as investigator-developed tools: the two-stage leakage audit, the shared label map
   with SNI weights, the factor-test protocol (outer-frame test) and bias-corrected conformal batch grading.
SAT's scope names "primary product sorting or grading" and "product quality assessment" directly, so the paper
fits SAT as it is.

**Writing to CEA's limits.** No length cap is stated; aim for about 8,000 words of main text, 7 figures and 5
tables, with the rest in the supplement (single-label Gope check, full matrices, fine-grained per-cell CIs,
Grad-CAM panels beyond two examples).

Draft highlights (each at most 85 characters):
- Defect models lose 21 to 32 points of balanced accuracy on an unseen bean dataset
- Frozen foundation features transfer as well as fine-tuned transformers; CNNs worst
- 25 to 50 labelled beans per class reach 95% of in-dataset accuracy on 2 of 4 targets
- Background cues explain part of the drop in one dataset; label definitions in another
- Batch SNI intervals hold 90% coverage in-domain but only 0 to 22% under shift

Required end matter: data availability (Zenodo DOI for code, splits, label map, results; raw images linked to
their original licences), CRediT, competing interests, funding, generative AI declaration (draft in
paper/ai_declaration_draft.md, the author decides the wording).

All binary numbers: mean of 3 seeds; balanced accuracy unless stated. Source file in brackets.

## 1. Introduction
- Published defect models report 95 to 100% accuracy, almost always trained and tested inside one dataset.
- Questions: RQ1 the cross-dataset drop; RQ2 how many labelled beans recover it; RQ3 foundation vs CNN vs
  supervised transformer; RQ4 whether a batch SNI grade with a conformal interval survives the shift.
- Contributions: a six-dataset benchmark with leak-free splits and a shared label map; the drop and what causes
  it; a practical labelling rule; conformal batch grading under shift.

## 2. Related work
- Coffee defect classifiers (single-dataset), cross-dataset/domain shift in agricultural vision, foundation
  models for plant images, conformal prediction. Source: docs/related_work.md (not yet written).

## 3. Datasets and label map
- Six public sets, 37,766 bean crops; Amadea grade photos (900) for RQ4 only. [data/crops/index_*.csv]
- Leakage in published splits: Gope 4.0%, WS 1.1% plus 44 of 406 photos in several splits; label conflicts
  among duplicates. [paper/sections/results_leakage_draft.tex]

## 4. Methods
Drafted: paper/sections/methods.tex.

## 5. Results
Drafted for RQ1, RQ3, factor tests: paper/sections/results_rq1_rq3_factors.tex. RQ2 and RQ4 wait for runs.

### RQ1 key numbers
| Backbone | In-dataset | Unseen datasets | Drop | Drop without WS |
| --- | --- | --- | --- | --- |
| ResNet-50 | 89.5 | 58.0 | 31.5 | 31.6 |
| EfficientNet-B0 | 89.8 | 60.7 | 29.1 | 27.4 |
| Swin-T | 92.0 | 68.6 | 23.5 | 19.6 |
| DINOv2-S fine-tuned | 88.2 | 61.5 | 26.7 | 29.1 |
| DINOv2-B fine-tuned | 90.6 | 64.0 | 26.6 | 26.9 |
| DINOv2-S probe | 87.7 | 66.9 | 20.8 | 15.2 |
| DINOv2-B probe | 89.3 | 66.4 | 22.9 | 18.9 |
| CLIP B/16 probe | 89.6 | 67.9 | 21.6 | 16.8 |
[results/cross/binary_drop_all.csv, binary_drop_no_ws.csv]

- Median 95% CI width per cell 3.0 points; seed SD of the drop 0.4 to 2.3 points.
- 39 of 288 cross cells predict one class for >98% of beans; 30 cells have AUROC >= 0.80 with BA <= 0.60.
- Threshold re-tuning on 25 beans/class recovers a median 14% of the drop; best possible threshold 33%.
  WS target AUROC 0.58. [binary_cells.csv, binary_recal.csv]
- Fine-grained, chance-corrected on shared classes: in-dataset 0.76 to 0.85, unseen 0.22 to 0.46. [fine_drop.csv]

### RQ3 key numbers
- Holm-corrected Wilcoxon, 36 matched cells: Swin-T > ResNet-50 (+9.2), Swin-T > EffNet-B0 (+6.4),
  Swin-T > DINOv2-S ft (+3.7); all probes > ResNet-50 (+5.7 to +7.8); CLIP probe > EffNet-B0 (+4.5);
  DINOv2-B ft > ResNet-50 (+3.1). Swin-T, DINOv2-B ft and the probes not separable (p_Holm = 1.0).
  [binary_backbone_tests.csv]
- Fine-tuning DINOv2 gains 0.5 to 1.3 points in-dataset, loses 2.4 to 5.4 points on unseen data.
- Fine-grained ranking: Swin-T 0.46 > CLIP probe 0.40 > DINOv2 0.33 to 0.34 ~ ResNet-50 0.31 > EffNet 0.22.
- **Message:** CNNs transfer worst; frozen foundation features match fine-tuned transformers without training.
  Do not claim "DINOv2 is best": it is not separable from Swin-T.

### Factor tests key numbers (3 seeds, ResNet-50 and DINOv2-B) [results/factor/]
- USK: outer-frame-only 73.4 / 71.5% in-dataset -> moderate background cue; with outline 90.7 / 85.1%.
- j4ckdev, Gope: outer-frame-only at chance -> their background-only scores came from shape.
- No background cue transfers (48 to 54% on unseen data).
- Bean-only input helps CNN transfer (ResNet trained on WS 57.1 -> 76.1%), not Gope (50 to 59%).
- Gope: no capture shortcut (8 shared beans, cosine 0.98, probe scores copies alike); label definitions differ.
- Resolution: at 39 px, in-dataset loss DINOv2-B 1.7, Swin-T 7.3, EffNet 17.2, ResNet 19.7 points;
  training with shrinking moves WS by -3 to +5.

### RQ2 (probes and fine-tuned, 3 seeds)
Full table with 95% bootstrap CIs: results/fewshot/rq2_table.md (regenerated by src/eval/fewshot_rule.py).
Binary medians [CI]: fine-tuned 25 [10 to 50] for all three; probes 37.5 to 112.5 [25 to 112.5].
Cells on j4ckdev (84 test beans; defect types 6 to 56) are too small to carry a conclusion alone.
Defect types, fine-tuned [CI]: Swin-T 17.5 [10 to 25], DINOv2-B 25 [10 to 25], ResNet-50 30 [10 to 50]; probes 37.5 to 75.
- Binary probe curve (BA): k=0 0.67, 10 0.70-0.73, 25 0.78-0.82, 50 0.82-0.85, 200 0.87-0.89.
- Labelled beans per class to reach 95% of in-dataset: median 50 (DINOv2-B probe), 37.5 (CLIP), 112.5
  (DINOv2-S). By target: j4ckdev 25, Gope 50, USK 150, WS 200 or never. [results/fewshot/rule_binary*.csv]
- Fine-tuned, binary: median 25 per class for ResNet-50, Swin-T and DINOv2-B; from 10 beans per class the
  fine-tuned models lead the probes (about 80 vs 70 to 73%). [curve_binary.csv, rule_binary_summary.csv]
- Fine-grained (reference scored on the same shared classes): fine-tuned DINOv2-B 25, probes 37.5 to 75;
  by target j4ckdev 10, Gope and GCB 50, Himawan 200. [rule_fine*.csv]

### RQ4 (simulated lots, bias-corrected split conformal, alpha = 0.1) [results/conformal/]
- In-domain: coverage 0.90, width 44 to 72 SNI points, 1.8 to 2.2 grades per interval, true grade covered 99%.
- New dataset with source calibration: coverage 0.00 to 0.22; mean error 110 to 720 points (prior shift:
  defect-enriched training sets make models over-count defects in normal-heavy lots).
- Recalibrated with k = 25 / 50 target beans per class: coverage 0.43 to 0.81; true grade covered 0.61 to 0.97.
- Pending: Amadea field check (tile embeddings queued on Kaggle).
- Must state plainly that lots are simulated.

## 6. Discussion
- Practical rule for cooperatives and labs: label about 50 beans per class from your own camera and lot before
  trusting a public model; expect more for small or Robusta beans.
- Limitations: public datasets only; Gope label definitions; WS low resolution; simulated lots; multi-label
  priority rule; fade/fungus have no SNI weight.

## 7. Conclusion

## Figures (paper/figures/, from src/figures/make_figures.py)
1. fig_drop_binary: in-dataset vs unseen, all datasets and without WS.
2. fig_matrix_binary: source x target matrices, four backbones.
3. fig_factor_background: four input variants, in-dataset and unseen.
4. fig_factor_resolution: in-dataset accuracy vs bean size.
5. fig_fewshot: few-shot curves (probes now; fine-tuned added when runs land).
6. fig_conformal: coverage by setting.
7. Grad-CAM panels (kernel cs-gradcam, queued).

## Tables
1. Datasets. 2. Leakage. 3. Binary drop with CIs. 4. Fine-grained chance-corrected. 5. Backbone tests.
6. Few-shot rule. 7. Conformal coverage and grade sets.
