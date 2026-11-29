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

## Research questions and results

The study asks four questions (RQ1 to RQ4). Two further analyses explain the results, and a fifth question on practical fixes is in progress. All numbers come from the files named under each question. "In-dataset" means tested on the held-out test split of the training dataset. "Unseen" means tested on the other datasets.

### Before the RQs: data audit
**Why.** If test beans also appear in training, in-dataset accuracy rewards memorisation, and every later comparison is inflated.

**How.** Near-duplicate audit of all 37,766 crops, using perceptual hashes confirmed by greyscale and high-pass correlation over eight rotations and flips (`src/prep/leakage_audit.py`).

**Results** (`results/leakage/`, `docs/leakage_summary.md`)
- **Two published splits leak.**
  - Gope: 22 of 555 published test beans (4.0%) have a duplicate in training.
  - WS green_beans: 44 of 406 source photos sit in more than one split, putting 1,060 crops in both train and test.
- **Smaller leaks:** Himawan 1.7%, USK-Coffee 0.19%. The Thai SCA and Colombian sets have none.
- **No duplicate crosses from one dataset to another.**
- **Duplicates expose label noise.** In Gope, 28 of 230 duplicate pairs carry different labels. In WS, 37 of 167 disagree on normal vs defect.
- **All splits were rebuilt** so that every photo and duplicate cluster falls on one side only. The published USK-Coffee split and a cleaned version are included in `splits/` for comparison with earlier papers.

### RQ1. How much accuracy does a defect model lose on a dataset it has not seen?
**Why.** Published models report 95 to 100%, but almost always on test beans from the same dataset. A farm, cooperative or roaster will use them on its own beans.

**How.** Each of eight backbone settings is trained on one dataset and tested on every other: 12 source-target pairs for the binary task (normal vs defect), 3 seeds, group-bootstrap CIs.

**Results** (`results/cross/`)
- **Binary task.** Balanced accuracy falls from 87.7–92.0% in-dataset to 58.0–68.6% on unseen datasets, a drop of 20.8 to 31.5 points. Seed-to-seed variation is small (SD 0.4 to 2.3 points).
- **WS is the hardest target** (mean 53.1%). Without WS the drop is still 15.2 to 31.6 points, so WS does not drive the result.
- **The threshold is not the main problem.** Re-tuning it on 25 labelled target beans per class recovers a median 14% of the drop. Even the best possible threshold, chosen on the test split itself, recovers only 33%.
- **Defect types (fine-grained task) lose more.** Chance-corrected scores fall from 0.76–0.85 to 0.22–0.46.

### RQ2. How many labelled beans from the new dataset recover the loss?
**Why.** If a model cannot be used as-is, the practical question is how much labelling a new user must do.

**How.** Fine-tune (or retrain the linear head) on k = 10, 25, 50, 100 and 200 labelled target beans per class. Then find the smallest k that reaches 95% of in-dataset accuracy on that target (k95), with bootstrap CIs.

**Results** (`results/fewshot/rq2_table.md`)
- **Fine-tuned models recover most of the loss.** From 57.9–68.1% with no labels, they reach 79.3–80.9% with 10 beans per class and 87.8–90.1% with 200.
- **Frozen probes start at the same level but gain less from few labels** (70.0–72.8% at 10 beans per class).
- **Median k95 is 25 beans per class for all three fine-tuned backbones** (per-backbone 95% CIs 10 to 50). Frozen probes need 37.5 to 112.5.
- **The target matters more than the model.**
  - Gope and j4ckdev: 25 beans per class.
  - USK-Coffee: 150.
  - WS green_beans: 200, and only 22% of its cells reach the mark at all.
- **So "about 25 beans per class" holds where adaptation works, not for every target.**

### RQ3. Do foundation backbones transfer better than CNNs and a supervised transformer?
**Why.** Large self-supervised models (DINOv2, CLIP) are often claimed to generalise better. If so, choosing the backbone would be enough.

**How.** Compare ResNet-50, EfficientNet-B0, Swin-T and DINOv2 (fine-tuned) with frozen DINOv2 and CLIP plus a linear head. Wilcoxon tests on the 12 cells with Holm correction.

**Results** (`results/cross/binary_backbone_tests*.csv`)
- **CNNs lose the most:** ResNet-50 31.5 points, EfficientNet-B0 29.1.
- **The others lose less:** Swin-T 23.5, fine-tuned DINOv2 26.6–26.7, frozen probes 20.8–22.9.
- **Only one difference survives correction:** Swin-T over EfficientNet-B0 (6.7 points). Swin-T, fine-tuned DINOv2-B and the frozen probes cannot be told apart.
- **Fine-tuning DINOv2 does not improve transfer over its frozen features.** It gains 0.5 to 1.3 points in-dataset and loses 2.4 to 5.4 points on unseen data.
- **Defect types:** Swin-T transfers best (0.46 chance-corrected), then the CLIP probe (0.40).
- **No backbone removes the drop.**

### What drives the drop
**How.** Train and test on images with parts removed: background only, bean outline only, outer 7% frame only, bean only. Shrink test beans to WS size. Compare capture settings of Gope's two source projects. Grad-CAM maps.

**Results** (`results/factor/`)
- **Background cue in USK-Coffee.** A model that sees only the outer frame still scores 71–73% on USK-Coffee, but chance on j4ckdev and Gope. None of these cues transfer.
- **Label definitions in Gope.** The same beans appear in both Gope projects, labelled good or peaberry in one and sour or fade in the other. Gope models fail everywhere, even with backgrounds removed.
- **Resolution matters for CNNs.** Shrinking beans to the WS median size (39 px) costs ResNet-50 19.7 points and EfficientNet-B0 17.2, but DINOv2-B only 1.7.
- **The models mostly look at the bean.** In Grad-CAM, 86–88% of the map lies on the bean area.

### Errors per class (`results/error_analysis/`)
- **On unseen datasets the models keep finding defects but reject good beans.** Defect recall stays at 78–88%, while normal recall falls from 89–95% to 35–58%. Models call 65–82% of unseen beans defective, against a true 53%.
- **Confidence does not warn you.** Calibration error rises from 2.5–4.5% in-dataset to 24–39% unseen.
- **Defect types:** dried cherry survives a change of dataset best (65% recall) and broken beans worst (42%).
- **Black is defined differently across datasets.** From j4ckdev to GCB, black beans are almost never called black.

### RQ4. Can per-bean predictions give a lot-level SNI defect value and grade with a valid interval after the shift?
**Why.** Traders grade lots, not single beans. A grade interval that is valid only on the training dataset gives false confidence.

**How.** Simulate 300 g lots (about 1,800 beans) from single-bean test sets, sum SNI defect values, and build bias-corrected split-conformal 90% intervals. Field check on 900 Amadea photos with real lot grades, never used for training.

**Results** (`results/conformal/`)
- **In-domain, intervals hold coverage:** 89.6–90.7% of lots fall inside the 90% interval, and the true grade is in the grade set for about 99% of lots.
- **On a new dataset, coverage collapses to 0–21.6%.** The lot error reaches 110 to 722 points per 300 g, more than any SNI grade band. Most models overestimate defects.
- **Recalibrating on 25 labelled target beans per class helps but does not restore coverage** (43–77%, at most 81% with 50 per class).
- **Field check:**
  - A frozen DINOv2-B probe ranks Amadea lots by grade almost as well as the annotated defect counts (Spearman 0.87 vs 0.91).
  - But it overestimates the defect level (mean tile probability 0.43 vs 3.7% defective tiles).
  - A score-to-grade mapping fitted on 40% of the photos gives 90% coverage with about 2 of 5 grades per set.

### RQ5 (in progress). What can a new user do with no or few labels?
**Why.** RQ2 needs labelled defects. Good beans are much easier to collect.

**How.** Each dataset in turn plays "the new user's beans". Fixes tested:
- **Need nothing:** bean-only images, stronger augmentation.
- **Need unlabelled target beans:** feature centring, AdaBN.
- **Need good beans only:** a cut-off set on about 100 good beans, PatchCore, pooled training on three datasets plus the cut-off.
- **Need labelled beans:** few-shot fine-tuning on 25 + 25.

**Results so far** (`results/shift_fixes/`, still being checked)

| What the user has | Best option | Good beans kept | Defects found |
|---|---|---|---|
| Nothing | Published model as-is | 45% | 84% |
| About 100 good beans | Pooled training + cut-off from good beans | 87% | 67% |
| 25 good + 25 defective labelled beans | Few-shot fine-tuning | 87% | 82% |

- **Without defect labels**, the problem is solved for Gope (91% good beans kept, 89% defects found) and nearly for USK-Coffee. It isn't solved for j4ckdev (small test set) or WS (quality-based labels, near chance under every fix).
- **These made things worse or changed nothing:** AdaBN, feature centring, bean-only images, stronger augmentation.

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
