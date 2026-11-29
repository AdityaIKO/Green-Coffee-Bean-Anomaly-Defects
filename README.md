# Green coffee defect models under dataset shift

**Do coffee bean defect models still work on beans from somewhere else?** This repository holds the code, splits, trained-model results and paper for a cross-dataset study of green coffee defect classification.

Published defect models report accuracies close to 100%, but almost always on test beans from their own training dataset. We train on one public dataset, test on the others, measure how much accuracy is lost and why, and test what a new user can do about it.

Author: Aditya Wahyu Wijanarko, Universitas Gadjah Mada · Status: experiments complete, paper in revision, team experiments in progress (see [Status](#status)).

---

## Contents

| If you want to... | Go to |
|---|---|
| Get the whole study in two minutes | [The study at a glance](#the-study-at-a-glance) |
| See the headline results | [Main findings](#main-findings) |
| Understand each research question and its answer | [Research questions and results](#research-questions-and-results) |
| See every experiment and how many models were trained | [Experiments and models](#experiments-and-models) |
| Know the datasets | [Datasets](#datasets) |
| Look up a term (balanced accuracy, k95, conformal...) | [Glossary](#glossary) |
| Find a file or result | [Where to find things](#where-to-find-things) |
| Start working as a teammate | [Teammate quick start](#teammate-quick-start) |
| Reproduce the pipeline | [Reproducing](#reproducing) |

---

## The study at a glance

```mermaid
flowchart LR
    A["6 public bean datasets<br/>37,766 crops"] --> B["One label map<br/>SNI 01-2907-2008, 7 classes"]
    B --> C["Duplicate audit<br/>leaks found in 2 datasets"]
    C --> D["New splits per dataset<br/>train / val / test, grouped by photo"]
    D --> E["Train on dataset A<br/>8 backbone settings, 3 seeds"]
    E --> F["Test on A's test split<br/>(in-dataset)"]
    E --> G["Test on every other dataset B<br/>(unseen)"]
    F --> H["Compare: how much is lost?"]
    G --> H
    H --> I["Why? factor tests,<br/>per-class errors"]
    H --> J["Fix? few labels,<br/>good-bean cut-off, pooling"]
    H --> K["Lot grades:<br/>conformal intervals, field check"]
```

**Train on A, test on B.** Every dataset takes a turn as the training source, and every other dataset is used as an unseen target. Datasets are never mixed, except in the pooled experiments of RQ5.

```mermaid
flowchart TB
    subgraph R["One round"]
      S["Source A: train split"] -->|train| M["Model"]
      V["Source A: validation split"] -->|early stopping| M
      M -->|score| T1["Source A: test split<br/>in-dataset score"]
      M -->|score| T2["Target B: all beans<br/>unseen score"]
    end
```

---

## Main findings

| | Finding | Number |
|---|---|---|
| 1 | Models lose a lot on an unseen dataset | Balanced accuracy 88–92% in-dataset, 58–69% unseen |
| 2 | No backbone removes the drop | CNNs lose most (29–32 points), frozen DINOv2/CLIP least (21–23) |
| 3 | The models over-reject good beans | Normal recall 89–95% falls to 35–58%; defect recall stays 78–88% |
| 4 | Confidence gives no warning | Calibration error 2.5–4.5% in-dataset, 24–39% unseen |
| 5 | Causes are known | Background cue (USK-Coffee), label definitions (Gope), quality-based labels (WS) |
| 6 | A few labels win most of it back | About 25 labelled beans per class on 2 of 4 targets; 150–200 on the others |
| 7 | Lot grades need local calibration | 90% interval coverage in-domain, 0–22% on a new dataset |
| 8 | Good beans alone help on close targets | Pooled training + cut-off on 100 good beans: 87% good kept, 67% defects found (being checked) |

<p align="center">
  <img src="paper/figures/fig_drop_binary.png" width="48%" alt="In-dataset vs unseen balanced accuracy per backbone">
  <img src="paper/figures/fig_fewshot.png" width="48%" alt="Accuracy against labelled target beans per class">
</p>
<p align="center"><sub>Left: in-dataset vs unseen accuracy per backbone. Right: accuracy as labelled target beans are added.</sub></p>

---

## Research questions and results

Click a question to open it. Each one gives **why it matters**, **how it was tested**, the **results**, and **where the files are**.

<details>
<summary><b>Before the RQs: data audit.</b> Two published splits leak test beans into training.</summary>

**Why.** If test beans also appear in training, in-dataset accuracy rewards memorisation, and every later comparison is inflated.

**How.** Near-duplicate audit of all 37,766 crops. Candidates come from perceptual hashes and are confirmed by greyscale and high-pass correlation over eight rotations and flips (`src/prep/leakage_audit.py`). Hashes alone were not enough: on USK-Coffee they flagged thousands of different beans as pairs.

**Results**

| Dataset | Published test beans with a training twin | Note |
|---|---|---|
| Gope | 22 of 555 (4.0%) | 28 of 230 duplicate pairs have different labels |
| WS green_beans | 16 of 1,511 (1.1%) | Plus 44 of 406 source photos across splits (1,060 crops in train and test) |
| Himawan | 8 of 459 (1.7%) | |
| USK-Coffee | 3 of 1,600 (0.19%) | |
| GCB, j4ckdev | 0 | |

- No duplicate crosses from one dataset to another.
- All splits were rebuilt so every photo and duplicate cluster sits on one side only. The published USK-Coffee split and a cleaned version are kept in `splits/` for comparison with earlier papers.

**Files:** `results/leakage/`, `docs/leakage_summary.md`
</details>

<details>
<summary><b>RQ1. How much accuracy does a defect model lose on a dataset it has not seen?</b> About 21 to 32 points of balanced accuracy.</summary>

**Why.** Published models report 95 to 100%, but on beans from the same dataset. A farm, cooperative or roaster will use them on its own beans.

**How.** Each of eight backbone settings is trained on one dataset and tested on every other: 4 sources × 3 targets = 12 pairs for normal vs defect, 3 seeds each, with group-bootstrap CIs.

**Results**

| Backbone | In-dataset | Unseen | Drop (points) |
|---|---|---|---|
| ResNet-50 | 89.5 | 58.0 | 31.5 |
| EfficientNet-B0 | 89.8 | 60.7 | 29.1 |
| Swin-T | 92.1 | 68.6 | 23.5 |
| DINOv2-S fine-tuned | 88.2 | 61.5 | 26.7 |
| DINOv2-B fine-tuned | 90.6 | 64.0 | 26.6 |
| DINOv2-S frozen + linear | 87.7 | 66.9 | 20.8 |
| DINOv2-B frozen + linear | 89.3 | 66.4 | 22.9 |
| CLIP ViT-B/16 frozen + linear | 89.6 | 67.9 | 21.7 |

<sub>Balanced accuracy (%), binary task, mean over 12 pairs and 3 seeds (`results/cross/binary_drop_all.csv`).</sub>

- **WS is the hardest target** (mean 53.1%). Without WS the drop is still 15–32 points, so WS doesn't drive the result.
- **Seeds barely matter** (SD 0.4–2.3 points).
- **The threshold isn't the main problem.** Re-tuning it on 25 labelled target beans per class recovers a median 14% of the drop. Even the best possible threshold, chosen on the test split itself, recovers only 33%.
- **Defect types lose more.** Chance-corrected scores fall from 0.76–0.85 to 0.22–0.46.

<p align="center"><img src="paper/figures/fig_matrix_binary.png" width="70%" alt="Source by target balanced accuracy matrix"></p>

**Files:** `results/cross/`, `src/eval/cross_analysis.py`
</details>

<details>
<summary><b>RQ2. How many labelled beans from the new dataset recover the loss?</b> About 25 per class where adaptation works, 150 to 200 elsewhere.</summary>

**Why.** If a model can't be used as-is, the practical question is how much labelling a new user must do.

**How.** Fine-tune (or refit the linear head) on k = 10, 25, 50, 100 and 200 labelled target beans per class, drawn from the target's train split, and score on its test split. k95 = the smallest k that reaches 95% of in-dataset accuracy on that target, with bootstrap CIs.

**Results**

| Model | Score at k = 0 / 50 / 200 | Median k95 (95% CI) | Cells reaching 95% |
|---|---|---|---|
| ResNet-50 fine-tuned | 57.9 / 84.9 / 87.8 | 25 (10–50) | 75% |
| Swin-T fine-tuned | 68.1 / 86.3 / 89.8 | 25 (10–37.5) | 67% |
| DINOv2-B fine-tuned | 63.7 / 85.8 / 90.1 | 25 (25–50) | 83% |
| Frozen probes | 66.7–67.5 / 82.4–84.9 / 86.6–88.5 | 37.5–112.5 | 50–100% |

| Target | Median k95 | Cells reaching 95% |
|---|---|---|
| Gope | 25 | 100% |
| j4ckdev | 25 | 100% |
| USK-Coffee | 150 | 78% |
| WS green_beans | 200 | 22% |

- **Fine-tuning turns a few labels into more accuracy than refitting a frozen probe.**
- **The target matters more than the model.** "About 25 beans per class" holds where adaptation works, not for every target.

**Files:** `results/fewshot/rq2_table.md`, `src/eval/fewshot_ci.py`
</details>

<details>
<summary><b>RQ3. Do foundation backbones transfer better than CNNs and a supervised transformer?</b> Somewhat better than CNNs, but none removes the drop.</summary>

**Why.** Self-supervised models such as DINOv2 and CLIP are often said to generalise better. If they did, choosing the backbone would be enough.

**How.** Five fine-tuned backbones and three frozen backbones with a linear head (see [Models](#models-trained)). Paired Wilcoxon tests on the 12 cells with Holm correction over 28 pairs.

**Results**
- **CNNs lose the most** (ResNet-50 31.5 points, EfficientNet-B0 29.1). Frozen probes lose the least (20.8–22.9).
- **Only Swin-T over EfficientNet-B0 survives correction** (6.7 points, p<sub>Holm</sub> = 0.041). Swin-T, fine-tuned DINOv2-B and the frozen probes can't be told apart.
- **Fine-tuning DINOv2 doesn't help transfer.** It gains 0.5–1.3 points in-dataset and loses 2.4–5.4 points on unseen data.
- **Frozen DINOv2-B features transfer better than frozen ImageNet ResNet-50 features** (66.4 vs 59.5%), but not significantly with 12 cells.
- **Defect types:** Swin-T transfers best (0.46 chance-corrected), then the CLIP probe (0.40).

**Files:** `results/cross/binary_backbone_tests*.csv`, `src/eval/stats_backbones.py`
</details>

<details>
<summary><b>What drives the drop?</b> A background cue in USK-Coffee, label definitions in Gope, resolution for CNNs.</summary>

**How.** Train and test on images with parts removed, shrink beans to WS size, compare Gope's two source projects, and look at Grad-CAM maps.

| Test | What changes | Result |
|---|---|---|
| Background + outline only | Bean interior greyed out | USK-Coffee 85–91%, j4ckdev 82–88%: outline and background carry signal |
| Outer frame only | Everything but the outer 7% greyed | USK-Coffee 71–73% (a real background cue); j4ckdev and Gope at chance |
| Bean only | Background replaced by grey | Helps some sources (ResNet-50 from WS: 57 → 76%), doesn't rescue Gope |
| Resolution | Test beans shrunk to 27/39/56 px | At 39 px: ResNet-50 −19.7, EfficientNet-B0 −17.2, Swin-T −7.3, DINOv2-B −1.7 points |
| Gope acquisition | Compare Gope's normal-bean and defect projects | Same beans labelled good or peaberry in one, sour or fade in the other: a label-definition shift |
| Grad-CAM | Where models look | 86–88% of the map lies on the bean area |

<p align="center">
  <img src="paper/figures/fig_factor_background.png" width="48%" alt="Background factor test">
  <img src="paper/figures/fig_factor_resolution.png" width="48%" alt="Resolution factor test">
</p>

**Files:** `results/factor/`, `configs/factor_tests.yaml`
</details>

<details>
<summary><b>Errors per class.</b> On unseen beans the models keep finding defects but reject good beans.</summary>

- **Defect recall stays at 78–88%,** while normal recall falls from 89–95% to 35–58%. Models call 65–82% of unseen beans defective, against a true 53%.
- **Confidence doesn't follow the errors:** calibration error goes from 2.5–4.5% to 24–39%. USK-Coffee → WS is right about 45% of the time even at 95% confidence.
- **Defect types:** dried cherry survives a change of dataset best (65% recall), broken beans worst (42%).
- **"Black" means different things in different datasets.** From j4ckdev to GCB, black beans are almost never called black. From j4ckdev to Gope, 60% of black beans are called sour or brown.

<p align="center">
  <img src="results/error_analysis/fig_defect_recall.png" width="60%" alt="Defect and normal recall in-dataset vs unseen">
</p>

**Files:** `results/error_analysis/`, `src/eval/error_analysis.py`
</details>

<details>
<summary><b>RQ4. Can per-bean predictions give a valid lot grade after the shift?</b> In-domain yes; on a new dataset, no, without local calibration.</summary>

**Why.** Traders grade lots, not single beans. A grade interval that holds only on the training dataset gives false confidence.

**How.**
- **Simulated lots.** 300 g lots of about 1,800 beans are drawn from single-bean test sets, and their SNI defect values summed. Bias-corrected split-conformal 90% intervals. Sources with a normal class: Gope and j4ckdev.
- **Field check.** 900 Amadea photos with real lot grades, never used for training, scored by a frozen DINOv2-B probe on 120-px tiles.

**Results**
- **In-domain, the intervals hold:** 89.6–90.7% coverage, and the true grade is in the set for about 99% of lots.
- **On a new dataset, coverage collapses to 0–21.6%.** Lot error is 110–722 points per 300 g, more than any SNI grade band. Most models overestimate defects.
- **Recalibrating on 25 labelled target beans per class helps but doesn't restore coverage** (43–77%; at most 81% with 50 per class).
- **Field check:**
  - The probe ranks lots by grade almost as well as the annotated defect counts (Spearman 0.87 vs 0.91).
  - It overestimates the level (mean tile probability 0.43 vs 3.7% defective tiles).
  - A score-to-grade mapping fitted on 40% of the photos gives 90% coverage with about 2 of 5 grades.

<p align="center">
  <img src="paper/figures/fig_conformal.png" width="48%" alt="Conformal coverage in-domain vs shifted">
  <img src="paper/figures/fig_amadea.png" width="48%" alt="Amadea field check">
</p>

**Files:** `results/conformal/`, `src/conformal/`
</details>

<details>
<summary><b>RQ5 (in progress). What can a new user do with no or few labels?</b> Good beans alone fix close targets; a few labelled beans fix most.</summary>

**Why.** RQ2 needs labelled defects. Good beans are much easier to collect.

**How.** Each binary dataset in turn plays "the new user's beans". Target data comes from its train split only; its test split is for scoring.

| What the method needs from the new source | Methods tested |
|---|---|
| Nothing | Bean-only images, stronger augmentation |
| Unlabelled beans | Feature centring, AdaBN |
| Good beans only | Cut-off set on ~100 good beans, PatchCore, pooled training on 3 datasets + cut-off |
| Labelled beans | Few-shot fine-tuning, 25 good + 25 defective |

**Results so far** (being checked)

| What the user has | Best option | Good beans kept | Defects found |
|---|---|---|---|
| Nothing | Published model as-is | 45% | 84% |
| About 100 good beans | Pooled training + cut-off | 87% | 67% |
| 25 + 25 labelled beans | Few-shot fine-tuning | 87% | 82% |

- **Per target:** Gope is solved without defect labels (91% good kept, 89% defects found), and USK-Coffee nearly. j4ckdev (small test set) and WS (quality-based labels) are not.
- **No help, or worse:** AdaBN, feature centring, bean-only images, stronger augmentation.

<p align="center"><img src="results/shift_fixes/fig_shift_fixes.png" width="70%" alt="Good beans kept vs defects found per method"></p>

**Planned supplement (team):** a consistency loss across lighting, noise and background views, compared with AugMix and pooled training. See [Status](#status).

**Files:** `results/shift_fixes/`, `src/eval/shift_fixes.py`
</details>

---

## Experiments and models

### Models trained

| Backbone | Type | Pretrained weights (timm) | Base learning rate |
|---|---|---|---|
| ResNet-50 | CNN, fine-tuned | `resnet50.a1_in1k` | 2e-4 |
| EfficientNet-B0 | CNN, fine-tuned | `efficientnet_b0.ra_in1k` | 3e-4 |
| Swin-T | Supervised transformer, fine-tuned | `swin_tiny_patch4_window7_224.ms_in1k` | 1e-4 |
| DINOv2-S/14 | Self-supervised ViT, fine-tuned | `vit_small_patch14_dinov2.lvd142m` | 5e-5 |
| DINOv2-B/14 | Self-supervised ViT, fine-tuned | `vit_base_patch14_dinov2.lvd142m` | 2e-5 |
| DINOv2-S/14, DINOv2-B/14 | Frozen features + linear head | same as above | logistic regression |
| CLIP ViT-B/16 | Frozen features + linear head | CLIP image encoder | logistic regression |
| ResNet-50 (control) | Frozen ImageNet features + linear head | `resnet50.a1_in1k` | logistic regression |

<details>
<summary><b>Training settings</b> (click)</summary>

| Setting | Value |
|---|---|
| Input | 224 × 224 crops (bean box + 10% padding, padded to a square) |
| Optimiser | AdamW, weight decay 0.05; head learning rate = 10 × base |
| Batch, epochs | 32, at most 15 epochs |
| Early stopping | Patience 3 on source validation macro F1 |
| Precision | Mixed-precision training, fp32 validation and prediction |
| Seeds | 1, 2, 3 |
| Frozen probes | L2-normalised embeddings, logistic regression with balanced class weights, C from {0.01 ... 10,000} chosen on source validation macro F1 |
| Few-shot probes | C by 3-fold CV inside the k-shot sample |
| Hardware | Kaggle Tesla T4 (16 GB); step times in `docs/compute.md` |

</details>

### Every experiment

Each family is a set of Kaggle kernels in `kaggle/runs/<name>/`, with outputs in `results/runs/<name>/`.

| Experiment | Kernels | Models trained or fitted | Answers | Results |
|---|---|---|---|---|
| Cross-dataset grid, binary | `cs-bin-*`, `cs-bin-fp32-*` | 60 fine-tuned (5 backbones × 4 sources × 3 seeds) | RQ1, RQ3 | `results/cross/` |
| Cross-dataset grid, defect types | `cs-fine-*` | 60 fine-tuned | RQ1, RQ3 | `results/cross/fine_*` |
| Frozen probes | `cs-embed`, `cs-embed-r50`, `src/eval/linear_probe.py` | 48 probe fits (CPU, cached embeddings) | RQ1, RQ3 | `results/runs/linear_probe/` |
| Few-shot curves, binary | `cs-fs-bin-*` | 648 (3 backbones × 12 pairs × 6 values of k × 3 seeds) | RQ2 | `results/fewshot/` |
| Few-shot curves, defect types | `cs-fs-fine-*` | 540 | RQ2 | `results/fewshot/` |
| Factor tests | `cs-fac-*`, `cs-gradcam` | 144 | Causes | `results/factor/` |
| Lot grading and field check | `cs-amadea-embed`, `src/conformal/` | Reuses trained models + probes | RQ4 | `results/conformal/` |
| Error analysis | none (saved predictions) | 0 new | Errors per class | `results/error_analysis/` |
| Fixes for new users | `cs-sf-*` | 24 pooled / augmented + PatchCore and AdaBN runs | RQ5 | `results/shift_fixes/` |

In total about 1,500 models were trained or fitted. Old fp16 binary CNN runs (`cs-bin-*` for ResNet-50 and EfficientNet-B0) were superseded by `cs-bin-fp32-*` after an fp16 NaN issue and are not used.

---

## Datasets

All datasets are public. **Images are not included in this repository**; only splits, the label map and derived results are. Details: `docs/datasets.md`, `docs/licences.md`.

| ID | Origin | Crops | Normal / defect | Labels | Used for |
|---|---|---|---|---|---|
| `usk_coffee` | Aceh, Indonesia | 8,000 | 6,000 / 2,000 | Visual | Binary |
| `gope` | Not stated (Gope et al. 2024) | 5,295 | 252 / 5,043 | Visual, multi-label | Binary, defect types |
| `ws_green_beans` | Not stated | 18,223 | 13,314 / 4,909 | Quality-based | Binary |
| `j4ckdev_colombia` | Colombia | 582 | 195 / 387 | Visual | Binary, defect types (small) |
| `gcb_sca` | Thailand (Arwatchananukul et al. 2024) | 966 | 0 / 966 | Visual, SCA classes | Defect types |
| `himawan_sni` | Indonesia | 4,700 | 0 / 4,700 | Visual, SNI classes | Defect types |
| Amadea grade sets | Not stated (Amadea et al. 2024) | 900 photos | lot grades | Lot grade | RQ4 field check only, never trained on |

<details>
<summary><b>Label map and splits</b> (click)</summary>

- **Seven classes based on SNI 01-2907-2008** (`labelmap/label_map.yaml`): normal, peaberry, black, cherry, sour/brown, broken, other defect.
- **Binary task:** normal vs defect.
- **Beans with several defects** take one label: black > cherry > sour/brown > broken.
- **Splits** (`splits/<dataset>.csv`): per dataset, stratified by class, grouped by source photo and duplicate cluster, 5 : 1 : 1 for train : validation : test.

</details>

**Licences.**
- Several sources are CC BY 4.0, and j4ckdev is CC BY-NC-SA 4.0.
- USK-Coffee and the original GCB state no licence.
- Cite the original authors, and don't redistribute images.

---

## Glossary

<details>
<summary>Click to open</summary>

| Term | Meaning here |
|---|---|
| In-dataset | Tested on the held-out test split of the dataset the model was trained on |
| Unseen / cross-dataset | Tested on a different dataset |
| Balanced accuracy | Average of recall per class. A model that calls every bean "normal" scores 50%, not the share of normal beans. Headline metric. |
| Normal recall / defect recall | Share of good beans kept / share of defects caught |
| False alarm | A good bean flagged as defective (false positive; "defect" is the positive class) |
| AUROC | How often a random defect bean scores higher than a random good bean (0.5 = coin flip). Independent of the cut-off. |
| ECE | Expected calibration error: how far the model's confidence is from its real accuracy |
| Chance-corrected score | Defect-type balanced accuracy rescaled so that guessing = 0 |
| k, few-shot | Number of labelled target beans per class used to adapt the model |
| k95 | Smallest k that reaches 95% of in-dataset accuracy on that target |
| Frozen probe | Pretrained features kept fixed; only a linear classifier is trained |
| Cut-off from good beans | Decision threshold set so a chosen share (e.g. 10%) of good target beans is rejected |
| Pooled training | Training on several datasets at once, testing on the one left out |
| Conformal interval | An interval with a coverage guarantee (here 90%) when calibration and test data come from the same source |
| SNI defect value | Sum of defect weights per 300 g sample under SNI 01-2907-2008 (e.g. black 1, brown 1/4, broken 1/5) |

</details>

---

## Where to find things

| Looking for | Path |
|---|---|
| Paper (LaTeX, PDF, figures, supplement) | `paper/` |
| Cross-dataset matrices and drops | `results/cross/` |
| Few-shot curves and the labelling rule | `results/fewshot/` |
| Factor tests | `results/factor/` |
| Lot grading, Amadea | `results/conformal/` |
| Per-class errors, confusion matrices, calibration | `results/error_analysis/` |
| Fixes for new users | `results/shift_fixes/` |
| Raw per-run metrics and predictions | `results/runs/<kernel>/` |
| Kaggle kernel code exactly as pushed | `kaggle/runs/<kernel>/` |
| Splits, label map | `splits/`, `labelmap/` |
| Data prep code | `src/prep/` |
| Training templates and kernel generators | `src/train/` |
| Analysis code | `src/eval/`, `src/conformal/` |
| Figures, tables, number check | `src/figures/` |

---

## Teammate quick start

```mermaid
flowchart LR
    A["Get access:<br/>GitHub collaborator +<br/>Kaggle group pmml-project"] --> B["Clone repo,<br/>new branch exp/task-name"]
    B --> C["Generate the kernel<br/>for your task"]
    C --> D["Smoke kernel<br/>on your Kaggle account"]
    D --> E["Full runs<br/>(within your quota)"]
    E --> F["Download outputs to<br/>results/teamruns/task/"]
    F --> G["Push your branch,<br/>share kernels with the group"]
    G --> H["Aditya reviews<br/>and merges"]
```

1. **Get access.** Accept the GitHub collaborator invite and join the Kaggle group `pmml-project`. The crops dataset `adityawahyuwijanarko/coffee-shift-crops` is shared there.
2. **Set up Kaggle.** Put your own `kaggle.json` in `~/.kaggle/`. Never share it or commit it.
3. **Pick your task.** Use the team task sheet (task IDs T1–T5) and follow the common setup plus your task instructions.
4. **Work on your own branch:** `exp/<task>-<name>`. Never push to `main`.
5. **Run a smoke kernel first,** then the full runs within your weekly GPU quota, keeping 4 hours spare.
6. **Report back:** push your branch, share your kernels with `pmml-project`, and send Aditya the branch name, kernel names and GPU hours used.

**Rules**
- Same splits, label map and seeds 1–3 as the paper.
- Target data only from the target train split. Score only on the target test split. Never tune on a target.
- No images in the repo, no keys, no edits to `paper/` or existing results.

---

## Reproducing

<details>
<summary><b>1. Environment</b></summary>

Python 3.12. Main packages: `torch`, `timm`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `Pillow`, `PyYAML`, `requests`, `python-dotenv`, `kaggle`.
```
python3.12 -m venv .venv
source env/activate.sh
python -m pip install torch timm numpy pandas scikit-learn scipy matplotlib pillow pyyaml requests python-dotenv kaggle
cp .env.example .env        # add ROBOFLOW_API_KEY; never commit .env
```
On macOS with an exFAT drive, `._*` sidecar files are skipped by every loader; delete them before uploads (`dot_clean`).
</details>

<details>
<summary><b>2. Data (local, CPU)</b></summary>

```
python src/prep/download_roboflow.py          # fixed Roboflow versions, logged in data/manifest.csv
python src/prep/make_crops.py                 # data/crops/<dataset>/
python src/prep/leakage_audit.py              # results/leakage/
python src/prep/make_splits.py                # splits/
python src/tools/pack_crops.py <out_dir>      # zips for the private Kaggle dataset
```
USK-Coffee and the j4ckdev and GCB originals come from their own sites (`docs/datasets.md`).
</details>

<details>
<summary><b>3. Training (Kaggle GPU)</b></summary>

```
python src/train/make_kernel.py <slug> binary resnet50,swin_t 1,2,3   # writes kaggle/runs/<slug>/
kaggle kernels push -p kaggle/runs/<slug>
```
`kaggle/scheduler.py` and `kaggle/watcher.py` queue kernels within the weekly GPU quota and download outputs into `results/runs/`. Few-shot and shift-fix kernels have their own generators in `src/train/`.
</details>

<details>
<summary><b>4. Analysis, figures and paper (local, CPU)</b></summary>

```
python src/eval/cross_analysis.py
python src/eval/fewshot_ci.py
python src/eval/error_analysis.py
python src/eval/shift_fixes.py
python src/figures/make_figures.py
python src/figures/make_tables.py
python src/figures/check_numbers.py           # every number in the text must trace to a results file
```
</details>

---

## Status

*Updated 29 November 2026.*

| Item | State |
|---|---|
| Data audit, RQ1–RQ4, factor tests, error analysis | Done; full draft in `paper/` |
| RQ5 fixes for new users | Done; checks running (bank/threshold/test overlap, gap reference, black-bean definitions, few-shot + cut-off) |
| Consistency-loss supplement (team, T1–T5) | Planned: C vs D on USK-Coffee, AugMix, pooled training with consistency, perturbation test |
| Poster (A1) | In preparation |
| Paper submission | After the checks and team runs |

---

## Citation

Paper in preparation. Until then, please cite the repository:
```
Wijanarko, A. W. (2026). Green coffee defect models under dataset shift [Code and data splits].
https://github.com/AdityaIKO/green-coffee-bean-anomaly-defects
```
Please also cite the original dataset authors listed in `docs/datasets.md`.

## Licence

No licence has been chosen for the code yet. The datasets keep their own licences (`docs/licences.md`). Images are not redistributed.
