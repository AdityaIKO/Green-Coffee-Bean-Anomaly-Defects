# Green coffee defect models under dataset shift

Code, splits and results for a cross-dataset study of green coffee bean defect classification.

Published defect models report accuracies close to 100%, but they are almost always tested on beans from their own training dataset. This project tests them on beans from *other* datasets, measures how much they lose and why, and checks what a new user has to do to get reliable results on their own beans.

Author: Aditya Wahyu Wijanarko, Universitas Gadjah Mada.

## Main findings

- **Large drop on unseen datasets.** For normal vs defect beans, balanced accuracy falls from 88–92% in-dataset to 58–69% on unseen datasets, across eight backbone settings from ResNet-50 to DINOv2 and CLIP.
- **No backbone removes the drop.** Frozen foundation features with a linear head transfer about as well as a fine-tuned Swin-T and lose fewer points than the CNNs.
- **The models over-reject good beans.** On unseen datasets, defect recall stays at 78–88%, but normal recall falls from 89–95% to 35–58%. Confidence stays high while accuracy falls (ECE 2.5–4.5% in-dataset, 24–39% unseen).
- **Known causes.** Factor tests trace part of the drop to a background cue in USK-Coffee and to label definitions in Gope. WS green_beans uses quality-based labels, and no image-only fix gets it far above chance.
- **About 25 labelled beans per class.** Fine-tuning on about 25 labelled target beans per class (95% CIs 10–50 per backbone) reaches 95% of in-dataset accuracy on Gope and j4ckdev. USK-Coffee needs about 150 and WS about 200 or more.
- **Lot grades need local calibration.** Conformal intervals on the SNI defect value of simulated lots hold 90% coverage in-domain but only 0–22% on a new dataset. On 900 field photos with real lot grades, a frozen DINOv2 probe ranks lots by grade (Spearman 0.87) but overestimates defects.
- **Fixes without defect labels** (`results/shift_fixes/`):
  - Training on three datasets at once, then setting the cut-off on about 100 good beans from the new source, keeps 87% of good beans and finds 67% of defects on average.
  - This works for Gope and nearly for USK-Coffee, not for j4ckdev or WS.
  - Few-shot fine-tuning with 25 good and 25 defective beans reaches 87% and 82%.
  - These numbers are still being checked (see Status).

## Research questions

| RQ | Question | Main results |
|---|---|---|
| RQ1 | How much do defect models lose on beans from another dataset? | `results/cross/` |
| RQ2 | How many labelled target beans per class win the loss back? | `results/fewshot/rq2_table.md` |
| RQ3 | What causes the drop (background, label definitions, resolution)? | `results/factor/` |
| RQ4 | Do lot-level SNI grade intervals stay valid under shift? Field check on real lot grades | `results/conformal/` |
| RQ5 (in progress) | What can a new user do with no or few labels? | `results/shift_fixes/`, `results/error_analysis/` |

## Datasets

All datasets are public. Images are **not** included in this repository. Only split files, the label map and derived results are tracked. Details in `docs/datasets.md` and `docs/licences.md`; versions and checksums in `data/manifest.csv` (local, git-ignored).

| ID | Origin | Crops | Normal / defect | Labels | Task | Role |
|---|---|---|---|---|---|---|
| `usk_coffee` | Aceh, Indonesia | 8,000 | 6,000 / 2,000 | Visual | Binary | Source and target |
| `gope` | Not stated (Gope et al. 2024) | 5,295 | 252 / 5,043 | Visual, multi-label | Binary, fine-grained | Source and target |
| `ws_green_beans` | Not stated | 18,223 | 13,314 / 4,909 | Quality-based | Binary | Source and target |
| `j4ckdev_colombia` | Colombia | 582 | 195 / 387 | Visual | Binary, fine-grained | Source and target (small) |
| `gcb_sca` | Thailand (Arwatchananukul et al. 2024) | 966 | 0 / 966 | Visual, SCA classes | Fine-grained | Source and target |
| `himawan_sni` | Indonesia | 4,700 | 0 / 4,700 | Visual, SNI classes | Fine-grained | Source and target |
| Amadea grade sets | Not stated (Amadea et al. 2024) | 900 photos | Lot grades | Lot grade | RQ4 field check | Never used for training |

Total: 37,766 bean crops from the six bean-level datasets (`results/data/dataset_counts.csv`).

**Licences.** Several sources are CC BY 4.0. j4ckdev is CC BY-NC-SA 4.0. USK-Coffee and the original of GCB state no licence. Cite the original authors when using any of them, and do not redistribute images.

## Method in short

1. **One label scheme.** All classes are mapped to seven classes based on SNI 01-2907-2008 (`labelmap/label_map.yaml`):
   - normal, peaberry, black, cherry, sour/brown, broken, other defect;
   - binary task: normal vs defect;
   - multi-defect beans: black > cherry > sour/brown > broken.
2. **Crops.** Bean box plus 10% padding, padded to a square, 224 px for training (`src/prep/make_crops.py`).
3. **Duplicate audit.** pHash candidates, confirmed by correlation (`src/prep/leakage_audit.py`). It found leaking published splits in two datasets (`docs/leakage_summary.md`).
4. **Splits.** Per dataset, stratified by class and grouped by source photo and duplicate cluster: 5 parts train, 1 validation, 1 test (`splits/`). Datasets are never pooled, except in the leave-one-dataset-out runs of `results/shift_fixes/`.
5. **Models.**
   - Fine-tuned: ResNet-50, EfficientNet-B0, Swin-T, DINOv2-S/B.
   - Frozen + linear head: DINOv2-S/B, CLIP ViT-B/16.
   - AdamW, at most 15 epochs, early stopping on source validation macro F1, fp32 validation, seeds 1–3.
6. **Evaluation.** Train on dataset A, test on every other dataset B.
   - Metrics: balanced accuracy (the headline metric), macro F1, AUROC, and per-class precision and recall.
   - 95% CIs by group bootstrap. Wilcoxon tests with Holm correction across cells.
7. **Further analyses:**
   - few-shot curves (k = 10–200 beans per class);
   - factor tests (bean only, background only, outer frame only, resolution);
   - split-conformal lot intervals;
   - error analysis (`results/error_analysis/`);
   - fixes for false alarms (`results/shift_fixes/`).

## Repository layout

```
configs/      factor test settings
docs/         datasets, licences, leakage audit, compute notes, related work
env/          activate.sh: project venv and local caches
kaggle/       kernel runner, scheduler and watcher; kaggle/runs/<slug>/ holds every kernel pushed to Kaggle
labelmap/     SNI-based 7-class label map
paper/        manuscript (LaTeX), figures, tables, supplement, submission files
results/      all derived results (CSV, Markdown, figures) used in the paper
splits/       one CSV per dataset: crop_id, group, fine label, binary label, split
src/prep/     download, crops, bean masks, duplicate audit, splits
src/train/    training template and kernel generators
src/eval/     cross-dataset analysis, few-shot rule, factor tests, error analysis, shift fixes
src/conformal/  lot-level grading and the Amadea field check
src/figures/  figures, tables and a check that every number in the text traces to a results file
src/tools/    packaging, GPU budget, paper export
```

## Reproducing

### 1. Environment
Python 3.12. Main packages: `torch`, `timm`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `Pillow`, `PyYAML`, `requests`, `python-dotenv`, `kaggle`.
```
python3.12 -m venv .venv
source env/activate.sh
python -m pip install torch timm numpy pandas scikit-learn scipy matplotlib pillow pyyaml requests python-dotenv kaggle
cp .env.example .env        # add ROBOFLOW_API_KEY; never commit .env
```
On macOS with an exFAT drive, `._*` sidecar files are ignored by every loader. Delete them before uploads (`dot_clean`).

### 2. Data (local, CPU)
```
python src/prep/download_roboflow.py          # fixed Roboflow versions, logged in data/manifest.csv
python src/prep/make_crops.py                 # data/crops/<dataset>/
python src/prep/leakage_audit.py              # results/leakage/
python src/prep/make_splits.py                # splits/
python src/tools/pack_crops.py <out_dir>      # zips for a private Kaggle dataset
```
USK-Coffee and the j4ckdev and GCB originals are downloaded from their own sites (see `docs/datasets.md`).

### 3. Training (Kaggle GPU)
Training runs as Kaggle script kernels on a Tesla T4, reading the private dataset `coffee-shift-crops`.
```
python src/train/make_kernel.py <slug> binary resnet50,swin_t 1,2,3   # writes kaggle/runs/<slug>/
kaggle kernels push -p kaggle/runs/<slug>
```
`kaggle/scheduler.py` and `kaggle/watcher.py` queue kernels within the weekly GPU quota and download their outputs into `results/runs/`. Measured step times per backbone are in `docs/compute.md`.

### 4. Analysis, figures and paper (local, CPU)
```
python src/eval/cross_analysis.py
python src/eval/fewshot_ci.py
python src/eval/error_analysis.py
python src/eval/shift_fixes.py
python src/figures/make_figures.py
python src/figures/make_tables.py
python src/figures/check_numbers.py           # every number in the text must trace to a results file
```

## Status (29 November 2026)

- **Complete:** cross-dataset grid, few-shot curves, factor tests, conformal and Amadea field check, error analysis, label-free fixes. The full draft is in `paper/`.
- **Checks in progress:**
  - no overlap between bank, threshold and test beans for Gope and j4ckdev;
  - the target-based reference for "share of gap recovered";
  - the black-bean definitions across datasets;
  - few-shot fine-tuning combined with a cut-off from good beans.
- **Planned, as a supplement:** a consistency-loss experiment, following a teammate's roadmap. It compares lighting and noise views with and without a Jensen–Shannon consistency loss, against AugMix and pooled training. Team runs go to `results/teamruns/` on separate branches.

## Working rules for contributors

- Use your own Kaggle account and key. Never commit `.env`, `kaggle.json` or any token.
- Run on your own branch (`exp/<task>-<name>`). Do not push to `main`. Merging is done after review.
- Use the existing splits, label map and seeds. Use target data only from the target train split, and score only on the target test split.
- Do not add images to the repository.

## Citation

Paper in preparation. Until it is published, please cite the repository:
```
Wijanarko, A. W. (2026). Green coffee defect models under dataset shift [Code and data splits].
https://github.com/AdityaIKO/green-coffee-bean-anomaly-defects
```
Please also cite the original dataset authors listed in `docs/datasets.md`.

## Licence

No licence has been chosen for the code yet. The datasets keep their own licences (`docs/licences.md`). Images are not redistributed.
