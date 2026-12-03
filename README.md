<div align="center">

# ☕ Green Coffee Bean Defect Models Under Dataset Shift

### A Leak-Free Cross-Dataset Benchmark, Label Budgets & Adaptation Options

[![Thesis PDF](https://img.shields.io/badge/Final_Project_PDF-74_Pages-1B365D?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](paper/thesis/Final%20Project%20PMML%20Coffee%20Bean.pdf)
[![Splits](https://img.shields.io/badge/Splits-Leak--Free_v2-1F5E3B?style=for-the-badge)](#3-datasets--rotation-aware-leakage-audit-ch-iii--4142)
[![Standard](https://img.shields.io/badge/Label_Map-SNI_01--2907--2008-8C4A1E?style=for-the-badge)](labelmap/label_map.yaml)
[![Notebook](https://img.shields.io/badge/Synthesis-Jupyter_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](deliverables/experiment_synthesis.ipynb)
[![Poster](https://img.shields.io/badge/A1_Poster-Interactive_HTML-4A5568?style=for-the-badge)](paper/A1%20Research%20Poster%20Coffee%20Defects%20Under%20Dataset%20Shift%20%E2%80%93%20A1%20poster%20%28594%20x%20841%20mm%29.html)

**Aditya Wahyu Wijanarko** · Master Program in Artificial Intelligence, Universitas Gadjah Mada (2026)  
*Integrated with teammate experiments (`B1` Pooled LODO, `B2` Factor Probes & PatchCore, `T1/T2` Consistency) and the leak-free `v2` thesis flow.*

---

[Quick Flow](#1-end-to-end-research-flow) •
[Headline Results](#2-executive-summary--headline-numbers) •
[Leakage Audit](#3-datasets--rotation-aware-leakage-audit-ch-iii--4142) •
[Shift Benchmark (RQ1 & RQ3)](#4-rq1--rq3-cross-dataset-drop--backbone-comparison-ch-iv-4344) •
[Shift Drivers](#5-what-drives-the-drop-background-resolution--calibration-ch-iv-4546) •
[Label Budgets & Grading (RQ2 & RQ4)](#6-rq2--rq4-label-budgets-k95--conformal-batch-grading-ch-iv-4849) •
[Adaptation Ladder & Consistency (Ch. V)](#7-adaptation-options-ladder--consistency-study-ch-v) •
[Practical Rule & Repo](#8-practical-deployment-rule--repository-guide-ch-vi--vii)

</div>

> **Flow Alignment:** Every section below mirrors the exact chapter flow of the Final Project report — **[`Final Project PMML Coffee Bean.pdf`](paper/thesis/Final%20Project%20PMML%20Coffee%20Bean.pdf)** — connecting each research question (`RQ1`–`RQ4`), figure, and table directly to its underlying scripts, audited CSVs, teammate reports, and deliverables.

---

## 1. End-to-End Research Flow

Published green coffee defect classifiers report **95–100%** accuracy when tested on splits of their own training dataset, yet real coffee mills deploy models on **unseen beans, cameras, lighting, and grading conventions**. Worse, a rotation-aware duplicate audit revealed severe train/test leakage inside two public datasets (`74%` of Gope test defects and `85%` of WS video-frame test crops).

```mermaid
flowchart LR
    A["Ch. III §3.1–3.4<br/>6 Public Datasets + SNI Map<br/>Rotation-Aware Audit (224M pairs)"] --> B["Leak-Free v2 Splits<br/>Gope v2 (1 crop/bean)<br/>WS v2 (by scene, target-only)"]
    B --> C["Ch. IV §4.3–4.4 (RQ1 & RQ3)<br/>8 Backbones × 9 Unseen Pairs<br/>Drop: 23.1 to 37.0 pp"]
    B --> D["Ch. IV §4.5–4.6 (Factors)<br/>Background, Bean-Only, StrongAug,<br/>Resolution (39 px) & Calibration"]
    C --> E["Ch. IV §4.8 (RQ2)<br/>Few-Shot Curves & k95<br/>Gope: 10 vs USK: 150"]
    C --> F["Ch. IV §4.9 (RQ4)<br/>Conformal Batch Grading<br/>& Amadea Field Check"]
    D --> G["Ch. V §5.1–5.5 (Adaptation)<br/>Options Ladder: No Fix → Good-Only<br/>(B1 Pooled + B2 PatchCore) → 25+25<br/>+ Multi-Seed Consistency Study"]
    E --> H["Ch. VI–VII<br/>Practical Deployment Rule<br/>& Conclusions"]
    F --> H
    G --> H
```

<details>
<summary><b>📑 Chapter-by-Chapter Map to <code>Final Project PMML Coffee Bean.pdf</code> &amp; Repo Artifacts</b></summary>

| Thesis Chapter / Section | Research Focus | Key Local Data &amp; Scripts |
|---|---|---|
| **Ch. I–II** (pp. 1–8) | Problem statement, SNI 01-2907-2008 context, 18-study literature comparison (`Table 2.1–2.2`) | [Thesis PDF](paper/thesis/Final%20Project%20PMML%20Coffee%20Bean.pdf) · [Shared Label Map](labelmap/label_map.yaml) |
| **Ch. III &amp; §4.1–4.2** (pp. 9–19) | 6 datasets (`Table 3.1`), 224M-pair rotation-aware audit, Gope v2 &amp; WS v2 rebuild (`Table 4.1–4.2`) | [`src/prep/rotation_audit.py`](src/prep/rotation_audit.py) · [`src/prep/make_gope_v2.py`](src/prep/make_gope_v2.py) · [`src/prep/make_ws_v2.py`](src/prep/make_ws_v2.py) |
| **Ch. IV §4.3–4.4** (pp. 19–23) | **RQ1** shift drop &amp; **RQ3** frozen vs. fine-tuned backbones (`Table 4.3–4.5`) | [`src/eval/stats_backbones_v2.py`](src/eval/stats_backbones_v2.py) · [`results/final/poster_v2/drop_9pairs.md`](results/final/poster_v2/drop_9pairs.md) |
| **Ch. IV §4.5–4.6** (pp. 23–29) | Background/shape/resolution probes (`Table 4.6–4.8`) &amp; ECE/defect-bias (`Table 4.9`) | [`src/eval/factor_summary.py`](src/eval/factor_summary.py) · [`results/final/poster_v2/factor_b2.md`](results/final/poster_v2/factor_b2.md) · [B2 Report](data/teammates_experiments/B2_REPORT_integrated.md) |
| **Ch. IV §4.7–4.9** (pp. 30–37) | Fine-grained task, **RQ2** `k95` label budgets (`Table 4.12`), **RQ4** conformal lot grading (`Table 4.14–4.15`) | [`src/eval/fewshot_ci.py`](src/eval/fewshot_ci.py) · [`src/conformal/batch_grading.py`](src/conformal/batch_grading.py) · [`src/conformal/amadea_field.py`](src/conformal/amadea_field.py) |
| **Ch. V §5.1–5.4** (pp. 38–42) | Options ladder (`Table 5.1`), B1 LODO pooling, B2 PatchCore normal-only, `25 + 25` few-shot | [`src/eval/poster_v2.py`](src/eval/poster_v2.py) · [`results/final/poster_v2/ladder.md`](results/final/poster_v2/ladder.md) · [B1 Report](data/teammates_experiments/B1_REPORT_3seeds.md) |
| **Ch. V §5.5** (pp. 42–45) | Multi-seed consistency &amp; AugMix study (`Table 5.2–5.5`) + T1/T2 perturbation runs | [`src/eval/consistency_panel.py`](src/eval/consistency_panel.py) · [`results/final/consistency/consistency_panel.md`](results/final/consistency/consistency_panel.md) · [T1/T2 Reports](data/teammates_experiments/T1_REPORT_FINAL.md) |
| **Ch. VI–VII &amp; App. A–D** (pp. 47–66) | Practical rule, limitations, conclusions &amp; per-cell tables | [Thesis PDF](paper/thesis/Final%20Project%20PMML%20Coffee%20Bean.pdf) · [DOCX Synthesis](deliverables/thesis_report.docx) · [Notebook](deliverables/experiment_synthesis.ipynb) |

</details>

---

## 2. Executive Summary & Headline Numbers

| Research Question | Headline Leak-Free `v2` Result | PDF Reference |
|---|---|---|
| **Audit (§4.1–4.2)** | **74%** (`533/721`) of published Gope test defects and **85%** (`2,211/2,606`) of WS test crops had copies in training; rebuilt into **Gope v2** (1 crop/bean) &amp; **WS v2** (by scene, unseen target only). | Tables `4.1`–`4.2` |
| **RQ1: Shift Drop (§4.3)** | Balanced accuracy falls from **91.8–95.4%** in-dataset to **55.8–69.2%** unseen — a drop of **23.1 to 37.0 pp** across 8 backbones and 9 pairs (`15.0–34.8 pp` without WS). | Tables `4.3`–`4.4` |
| **RQ3: Backbones (§4.4)** | Frozen probes lose **23.1–24.3 pp** vs. **26.8–37.0 pp** fine-tuned (`p = 0.055`, 9 cells); **0 of 28** pairs survive Holm correction over 9 cells; `"CNNs lose most"` no longer holds (`DINOv2-S ft` loses `35.6` vs. `EffNet-B0` `33.9`). | Table `4.5` |
| **RQ2: Label Budget (§4.8)** | Reaching 95% of in-dataset accuracy (`k95`) takes **25** labeled beans/class (median `[17.5, 25]` fine-tuned): **10** `[10, 30]` on Gope, **17.5** `[10, 25]` on j4ckdev, **150** `[100, 200]` on USK-Coffee. | Table `4.12` |
| **RQ4: Batch Grading (§4.9)** | Split conformal 90% lot intervals hold **90%** coverage in-domain (`89.6–90.7%`), collapse to **0–22%** on a new dataset, and reach **43–80.7%** after `25–50` target-bean recalibration (earlier splits). | Tables `4.14`–`4.15` |
| **Ch. V: Adaptation (§5.1–5.5)** | Without defect labels (w/o WS): **B1 Pooled + 100-good-bean cut-off** hits **89.6% good kept / 75.2% defects found** (`82.4%` BA); **B2 PatchCore** hits **96.2% / 61.5%**. Only **`25 + 25` labeled** gets both above 85% (**93.4% / 87.1%**, `90.3%` BA). **AugMix + JSD** stabilizes ResNet-50 (`74.2%` BA, `2.0 pp` seed range). | Tables `5.1`–`5.5` |

---

## 3. Datasets & Rotation-Aware Leakage Audit (Ch. III & §4.1–4.2)

All public datasets are standardized to `224 × 224` crops (bean spanning ~83% of the frame) and mapped to a single seven-class **SNI 01-2907-2008** hierarchy (`normal`, `peaberry`, `black`, `cherry`, `sour or brown`, `broken`, `other defect`), where `peaberry` counts as normal in the binary task.

<p align="center">
  <img src="figures/figs/fig_beans.png" alt="Sample crops across the four binary coffee bean datasets" width="92%">
  <br>
  <em><b>Figure 1</b> (<a href="figures/figs/fig_beans.png"><code>fig_beans.png</code></a>): Visual domain shift across USK-Coffee, Gope, WS Green Beans (low-resolution video frames, median 39 px), and j4ckdev Colombia.</em>
</p>

| Dataset | Task | Crops (`v2`) | Independent Groups | Normal | Defect | Train / Val / Test | Role in Leak-Free `v2` |
|---|---:|---:|---:|---:|---:|---:|---|
| **USK-Coffee** | Binary (`B`) | 8,000 | 7,935 | 6,000 | 2,000 | 5,714 / 1,143 / 1,143 | Source &amp; target (consistency study source) |
| **Gope (`v2`)** | `B`, `F` | 2,038 | 2,022 | 250 | 1,788 | 1,457 / 289 / 292 | Source &amp; target (**1 crop per defect bean**) |
| **WS green_beans (`v2`)** | `B` (target only) | 18,223 | 31 scenes | 13,314 | 4,909 | 13,524 / 3,038 / 1,661 | **Strictly unseen target** (scored on 12 test scenes) |
| **j4ckdev Colombia** | `B`, `F` | 582 | 582 | 195 | 387 | 415 / 83 / 84 | Source &amp; target (same-photo split) |
| **GCB (Thai SCA)** | Fine (`F`) | 966 | 962 | 0 | 966 | 689 / 138 / 139 | Fine-grained defect-type task (earlier splits) |
| **Himawan** | Fine (`F`) | 4,700 | 550 | 0 | 4,700 | 3,352 / 671 / 677 | Fine-grained defect-type task (earlier splits) |
| **Total** | `B` + `F` | **34,509** | **12,082** | **19,759** | **14,750** | **25,151 / 5,362 / 3,996** | Audited across **224M pairwise alignments** |

<p align="center">
  <img src="figures/figs/fig_leakage.png" alt="Rotation-aware leakage audit across published splits" width="82%">
  <br>
  <em><b>Figure 2</b> (<a href="figures/figs/fig_leakage.png"><code>fig_leakage.png</code></a>; Thesis Table 4.1): Comparing every crop pair every 3.75° (with mirroring) exposed rotated Gope copies (74%) and WS video-frame copies (85%) missed by perceptual-hash deduplication.</em>
</p>

<details>
<summary><b>🔍 Click to expand: What Changed vs. Held After Rebuilding Leak-Free v2 Splits (Thesis §4.1–4.2, Tables 4.1–4.2)</b></summary>

* **Gope `v2`:** Joined pairs scoring $\ge 0.735$ surface correlation and kept one crop per defect bean (`5,295 → 2,038` crops; test defect copies in training dropped from **`533 of 721` → `0 of 255`**).
* **WS `v2`:** Linked 394 video frames into 31 scenes via box motion, whole-photo keypoints, and layout matching; look-alike cross-split pairs ($\ge 0.80$) fell from **`6,681` → `18`**. Because `18%` of same-bean pairs carry conflicting normal/defect labels across frames, WS is excluded from training and used strictly as an unseen evaluation target.
* **Three conclusions changed on `v2`:**
  1. **Backbone ranking:** On 9 pairs, the smallest possible Holm $p$-value over 28 pairs is `0.11`, so **0 of 28** pairs survive Holm correction (vs. 1 pair before), and fine-tuned `DINOv2-S` (`35.6 pp` loss) loses more than `EfficientNet-B0` (`33.9 pp`).
  2. **Bean-only masking:** Previously `"changed little"`, now raises Gope unseen BA by **`+6.1 pp`** (`DINOv2-B`) and **`+8.3 pp`** (`ResNet-50`) with no in-dataset loss.
  3. **AdaBN:** Shifted from slightly negative (`59.6 → 59.0%`) to slightly positive (`58.3 → 60.8%`), still trading defect recall for normal recall.
* **What held steady:** The overall `23–37 pp` shift drop, the `k95` label budgets (`Gope 10 [10, 30]`, `USK 150 [100, 200]`), and the entire adaptation options ladder (every `v2` row within `4.1 pp` of earlier values).

</details>

---

## 4. RQ1 & RQ3: Cross-Dataset Drop & Backbone Comparison (Ch. IV §4.3–4.4)

<p align="center">
  <img src="figures/figs/fig_drop.png" alt="Every model loses 23 to 37 points on unseen beans" width="84%">
  <br>
  <em><b>Figure 3</b> (<a href="figures/figs/fig_drop.png"><code>fig_drop.png</code></a>; Thesis Fig. 4.1): Frozen foundation probes lose 23.1–24.3 pp on unseen datasets, while fine-tuned models lose 26.8–37.0 pp.</em>
</p>

### In-Dataset vs. Unseen Balanced Accuracy Across All 8 Backbones (Thesis Table 4.3)

```mermaid
xychart-beta
    title "Balanced Accuracy (%): In-Dataset vs. Unseen (9 Leak-Free Pairs, 3-Seed Mean)"
    x-axis ["ResNet-50", "EffNet-B0", "Swin-T", "DINOv2-S ft", "DINOv2-B ft", "DINOv2-S lin", "DINOv2-B lin", "CLIP lin"]
    y-axis "Balanced Accuracy (%)" 45 --> 100
    bar [92.8, 94.7, 95.4, 94.5, 95.4, 91.8, 92.6, 93.5]
    bar [55.8, 60.8, 68.5, 58.9, 62.9, 68.7, 68.7, 69.2]
```

| Backbone | Mode | In-Dataset `[95% CI]` | Unseen (9 pairs) `[95% CI]` | Drop (pp) `[95% CI]` | Unseen AUROC | Drop w/o WS (6 pairs) |
|---|---|---:|---:|---:|---:|---:|
| **ResNet-50** | Fine-tuned | 92.8 `[90.5, 94.9]` | 55.8 `[54.3, 58.2]` | **37.0** `[33.7, 39.4]` | 62.7 | 34.8 |
| **EfficientNet-B0** | Fine-tuned | 94.7 `[92.9, 96.2]` | 60.8 `[59.7, 61.8]` | **33.9** `[32.1, 35.8]` | 66.1 | 29.5 |
| **Swin-T** | Fine-tuned | **95.4** `[93.4, 97.0]` | 68.5 `[67.2, 70.4]` | **26.8** `[24.1, 28.9]` | 79.5 | 18.1 |
| **DINOv2-S** | Fine-tuned | 94.5 `[92.6, 96.0]` | 58.9 `[58.2, 60.6]` | **35.6** `[33.1, 37.3]` | 68.7 | 30.3 |
| **DINOv2-B** | Fine-tuned | **95.4** `[93.6, 96.9]` | 62.9 `[61.6, 65.0]` | **32.6** `[29.8, 34.5]` | 78.4 | 27.2 |
| **DINOv2-S** | Frozen + linear | 91.8 `[88.8, 94.5]` | 68.7 `[67.1, 70.7]` | **23.1** `[19.6, 26.1]` | 78.5 | **15.0** |
| **DINOv2-B** | Frozen + linear | 92.6 `[89.7, 95.1]` | 68.7 `[66.8, 70.5]` | **23.9** `[20.5, 27.1]` | **79.6** | 16.8 |
| **CLIP ViT-B/16** | Frozen + linear | 93.5 `[91.3, 95.5]` | **69.2** `[66.2, 72.6]` | **24.3** `[20.3, 27.9]` | 75.9 | 16.1 |

<details>
<summary><b>📊 Click to expand: Full Source → Target Matrix &amp; Statistical Tests (Thesis Tables 4.4–4.5)</b></summary>

* **Source matters (`Table 4.4`):** Averaged over unseen targets, models trained on `USK-Coffee` keep **`71.5%`**, `Gope` **`61.2%`**, and `j4ckdev` **`59.9%`**. Fine-tuned `Swin-T` trained on Gope transfers best among fine-tuned models (`82.3%` on USK, `85.8%` on j4ckdev), whereas fine-tuned `ResNet-50` trained on `j4ckdev` collapses to **`50.0%`** on every unseen dataset.
* **Frozen vs. fine-tuned (`Table 4.5`):** Frozen probes beat fine-tuned models in **7 of 9** cells by a median **`+6.4 pp`** (unadjusted Wilcoxon `p = 0.055`; `p = 0.0001` across 27 seed-cells). Fine-tuning DINOv2 adds `~2.7–2.8 pp` in-dataset while **losing `5.8–9.8 pp`** on unseen datasets.
* **Holm correction reality:** Over `9` source-target cells (`28` pairwise tests), the minimum possible exact two-sided Holm $p$-value is `0.11` (`p_unadj = 0.004` for `DINOv2-B lin > DINOv2-S ft` and `Swin-T > DINOv2-S ft`, both `p_Holm = 0.109`). We therefore conclude cautiously that *frozen probes tended to lose less*, rather than claiming a definitive backbone winner.

</details>

---

## 5. What Drives the Drop: Background, Resolution & Calibration (Ch. IV §4.5–4.6)

Combining the thesis factor experiments (`Tables 4.6–4.9`) with **Teammate B2's** deep-dive diagnostics ([`B2_REPORT_integrated.md`](data/teammates_experiments/B2_REPORT_integrated.md) &amp; [`factor_b2.md`](results/final/poster_v2/factor_b2.md)) isolates four failure drivers:

| Factor / Probe (Gope v2 Source, 3 Seeds) | Backbone | In-Dataset BA (Base) | Unseen BA (Base) | Unseen Change `[95% CI]` | Diagnostic Takeaway |
|---|---|---:|---:|---:|---|
| **Bean-only (masked)** | `DINOv2-B` | 94.1 (94.6) | 58.9 (52.8) | **`+6.1`** `[+5.2, +6.9]` | Removing background helps unseen (`+16.3` good kept), but leaves a `35.2 pp` gap |
| **Bean-only (masked)** | `ResNet-50` | 94.5 (92.5) | 57.6 (49.3) | **`+8.3`** `[+5.0, +10.0]` | Helps both normal (`+7.1`) and defect (`+9.6`) recall on unseen sets |
| **Background-only** | `DINOv2-B` | 57.9 (94.6) | 55.6 (52.8) | `+2.8` `[+1.0, +4.9]` | Gope label sits inside the bean (unlike USK, where outer-frame cue scores `73.4%`) |
| **Background-only** | `ResNet-50` | 67.4 (92.5) | 51.3 (49.3) | `+2.1` `[−1.4, +3.9]` | Residual silhouette/acquisition signal (`79.5%` Gope AUROC); chance on outer 7% frame (`51.3%`) |
| **Strong augmentation** | `DINOv2-B` | 93.1 (94.6) | 57.0 (52.8) | **`+4.2`** `[+3.5, +4.8]` | Cuts defect bias (`+10.4` good kept), does not solve WS (`50.4%`) |
| **Shrunk beans (`39 px` WS median)** | `ResNet-50` / `DINOv2-B` | `92.6 → 68.5` / `94.5 → 90.0` | `49.3 → 54.9` / `52.8 → 57.3` | `+5.6` / `+4.5` | CNNs lose `24.1 pp` at `39 px` (`27 px`: `66.3%`), yet shrinking training beans does not rescue WS |

> **Why Balanced Accuracy Collapses Even When AUROC Is High (`§4.6, Table 4.9` &amp; `B2`):**  
> Under shift, defect recall stays high (`74.1–87.1%`) while **normal recall plunges from `89.8–95.8%` to `32.9–64.4%`**. Models label **`58.6–81.0%`** of unseen beans defective (vs. `53.8%` true share), Expected Calibration Error spikes from `2.7–5.4%` to `22.5–38.5%`, and in **13 of 216** unseen cells `AUROC ≥ 0.80` co-occurs with `BA ≤ 0.60` (positive normal logit margins).

---

## 6. RQ2 & RQ4: Label Budgets (`k95`) & Conformal Batch Grading (Ch. IV §4.8–4.9)

<p align="center">
  <img src="figures/figs/fig_k95.png" alt="Labelled target beans per class to reach 95% of in-dataset accuracy" width="84%">
  <br>
  <em><b>Figure 4</b> (<a href="figures/figs/fig_k95.png"><code>fig_k95.png</code></a>; Thesis Table 4.12): Fine-tuned models recover 95% of full-target accuracy with 10 beans/class on Gope v2 and 17.5 on j4ckdev, whereas USK-Coffee needs 150 beans/class.</em>
</p>

<details>
<summary><b>📏 Click to expand: Complete <code>k95</code> Table (Table 4.12) &amp; RQ4 Conformal Lot Grading (Tables 4.14–4.15)</b></summary>

#### RQ2 — Target Labels Needed (`k95`, Leak-Free Splits, Binary Task)

| Group | `k95` `[95% CI]` | Cells Reaching Mark ($\le 200$) | Reached by `k = 25` | Balanced Acc. at `k = 0 / 25 / 200` (%) |
|---|---:|---:|---:|---:|
| **ResNet-50** (fine-tuned) | **10** `[10, 37.5]` | 100% of 6 | 67% | 57.9 / 90.0 / 93.6 |
| **Swin-T** (fine-tuned) | **25** `[10, 25]` | 100% of 6 | 67% | 77.1 / 91.6 / 95.1 |
| **DINOv2-B** (fine-tuned) | **37.5** `[25, 100]` | 100% of 6 | 50% | 67.8 / 89.2 / 95.0 |
| **Fine-tuned (pooled, 18 cells)** | **25** `[17.5, 25]` | **100% of 18** | **61%** | — |
| **Frozen + linear (pooled, 18 cells)** | **37.5** `[25, 50]` | 89% of 18 | 44% | — |
| *Target: Gope v2* | **17.5** `[10, 37.5]` | 100% of 12 | 75% | Fine-tuned alone: **10** `[10, 30]` |
| *Target: j4ckdev* | **25** `[25, 25]` | 100% of 12 | 83% | Fine-tuned alone: **17.5** `[10, 25]` |
| *Target: USK-Coffee* | **150** `[100, 200]` | 83% of 12 | 0% | Fine-tuned alone: **150** `[100, 200]` |

#### RQ4 — Batch Grading with Conformal Intervals (Earlier Splits, §4.9)

* **Simulated 300 g lots (1,800 beans, $\alpha = 0.1$, SNI defect sum):** Bias-corrected split conformal intervals hold **89.6–90.7%** coverage in-domain (width `44–72` SNI points; true grade in set `98.9–99.5%`), but drop to **0–21.6%** coverage under shift (`MAE 110–722` pts) due to per-bean defect over-prediction. Recalibrating on `k = 25` (`k = 50`) target beans raises coverage to **43.0–76.5%** (**47.1–80.7%**), short of nominal `90%` because small per-bean bias compounds across 1,800 beans.
* **Amadea Real-Lot Field Check (900 photos, 5 grades):** A frozen `DINOv2-B` probe separates defect-bearing `120 px` tiles (`AUROC 0.76`) and ranks whole photos by grade nearly as well as human boxes (Spearman **`0.87`** vs. `0.91` ceiling), though uncalibrated probabilities over-predict (`0.43` vs. `3.7%` annotated). Split conformal grade sets fitted on 40% of photos achieve **`90%`** coverage with **`1.97`** grades per set.

</details>

---

## 7. Adaptation Options Ladder & Consistency Study (Ch. V)

### 7.1 The Adaptation Options Ladder (Thesis Table 5.1 + Teammates B1 & B2)

<p align="center">
  <img src="figures/figs/fig_ladder.png" alt="Options ladder: only labelled target beans raise both good kept and defects found" width="76%">
  <br>
  <em><b>Figure 5</b> (<a href="figures/figs/fig_ladder.png"><code>fig_ladder.png</code></a>; Thesis Table 5.1): Without defect labels, Pooled + cut-off and PatchCore shift up-right on good-bean retention; only <code>25 + 25</code> labeled beans puts both metrics above 85%.</em>
</p>

| Target Data Available | Method | Good Kept (%) `[95% CI]` | Defects Found (%) `[95% CI]` | Balanced Acc. (%) `[95% CI]` |
|---|---|---:|---:|---:|
| **None** | No fix, all 8 models | 57.5 `[56.0, 59.0]` | 82.4 `[80.2, 84.5]` | 69.9 `[68.5, 71.2]` |
| **None** | No fix, DINOv2-B fine-tuned | 50.1 `[48.3, 52.0]` | 85.4 `[83.1, 87.5]` | 67.7 `[66.3, 69.2]` |
| **None** | **B1 Pooled LODO, DINOv2-B** | 64.8 `[59.1, 70.5]` | 84.7 `[81.0, 88.1]` | 74.7 `[71.3, 78.1]` |
| **Good beans only** | Cut-off on 100 good beans, all 8 models | 88.6 `[86.7, 90.5]` | 62.9 `[60.8, 65.0]` | 75.8 `[74.3, 77.2]` |
| **Good beans only** | Cut-off on 100 good beans, DINOv2-B ft | 89.2 `[85.9, 92.4]` | 72.1 `[69.1, 75.1]` | 80.7 `[78.5, 82.8]` |
| **Good beans only** | **B1 Pooled DINOv2-B + 100-good cut-off** *(best label-free)* | **89.6** `[85.4, 93.3]` | **75.2** `[70.9, 79.2]` | **82.4** `[79.5, 85.2]` |
| **Good beans only** | **B2 PatchCore DINOv2-B** *(max bank, P95 of 50 good)* | **96.2** `[92.9, 98.6]` | 61.5 `[57.5, 65.1]` | 78.8 `[76.3, 81.1]` |
| **25 + 25 labeled** | **Few-shot, 3 fine-tuned models** *(best overall)* | **93.4** `[91.6, 94.7]` | **87.1** `[84.7, 89.2]` | **90.3** `[88.7, 91.5]` |
| **25 + 25 labeled** | Few-shot, DINOv2-B | 93.2 `[91.3, 94.8]` | 85.1 `[82.4, 87.5]` | 89.2 `[87.5, 90.6]` |
| **25 + 25 labeled** | Few-shot DINOv2-B + cut-off on 100 more good (`A2`) | 88.6 `[85.1, 91.8]` | 87.3 `[85.8, 89.0]` | 88.0 `[86.1, 89.7]` |

<table>
<tr>
<td width="50%" align="center">
  <img src="figures/figs/fig_pooled.png" alt="B1 Pooled LODO balanced accuracy" width="100%">
  <br><sub><b>Figure 6a</b> (<a href="figures/figs/fig_pooled.png"><code>fig_pooled.png</code></a>): <b>B1 LODO Pooling</b> (<a href="data/teammates_experiments/B1_REPORT_3seeds.md">B1 report</a>) lifts Gope &amp; USK, while WS stays near 56.7%.</sub>
</td>
<td width="50%" align="center">
  <img src="figures/figs/fig_patchcore.png" alt="B2 PatchCore normal vs defect recall" width="100%">
  <br><sub><b>Figure 6b</b> (<a href="figures/figs/fig_patchcore.png"><code>fig_patchcore.png</code></a>): <b>B2 PatchCore P95</b> (<a href="data/teammates_experiments/B2_REPORT_integrated.md">B2 report</a>) keeps 90–98% normal beans without defect labels, missing subtler defects on USK/WS.</sub>
</td>
</tr>
</table>

<p align="center">
  <img src="results/final/poster_v2/fig_options_by_target.png" alt="Adaptation options broken down by target dataset" width="96%">
  <br>
  <em><b>Figure 7</b> (<a href="results/final/poster_v2/fig_options_by_target.png"><code>fig_options_by_target.png</code></a>; Thesis Fig. 5.1 / Appendix C): Per-target breakdown across Gope, USK, j4ckdev (same-photo), and WS test scenes.</em>
</p>

---

### 7.2 Consistency & AugMix Study (Thesis §5.5, Commit `3bfd748` + `T1/T2`)

To test whether training-time invariance improves transfer **without** target data, ResNet-50 was trained on `USK-Coffee` across 3 seeds under four conditions: **A** (1 view), **C** (3 views: light &amp; noise, mean CE), **D** (3 views + JSD consistency, $\lambda = 1$), and **B** (AugMix + JSD consistency, $\lambda = 12$).

<p align="center">
  <img src="results/final/consistency/poster_consistency.png" alt="Consistency panel with single seeds and perturbation flips" width="96%">
  <br>
  <em><b>Figure 8</b> (<a href="results/final/consistency/poster_consistency.png"><code>poster_consistency.png</code></a>; Thesis Fig. 5.2): Unseen balanced accuracy (with 95% test-bean bootstrap bars and <code>×</code> single-seed markers), good/defect trade-off, and USK perturbation flip rates.</em>
</p>

<p align="center">
  <img src="figures/figs/fig_robustness.png" alt="Multi-view training cuts lighting drift by more than half" width="76%">
  <br>
  <em><b>Figure 9</b> (<a href="figures/figs/fig_robustness.png"><code>fig_robustness.png</code></a>; <a href="data/teammates_experiments/PERTURBATION_SUMMARY.md"><code>PERTURBATION_SUMMARY.md</code></a>): In T1, multi-view training (<code>C/D</code>) cuts bright <code>×1.6</code> probability drift from <code>+0.259</code> (<code>A</code>) down to <code>+0.102 / +0.109</code>.</em>
</p>

> **Crucial Statistical Caveat (Test-Bean CIs vs. Training-Seed Variance):**  
> Test-bean group-bootstrap intervals (`D − C: +3.5 [+2.1, +4.8]`, `C − A: +5.3 [+3.1, +7.2]`, `B − C: +5.4 [+3.7, +7.0]`) hold the 3 trained checkpoints fixed and **do not resample training seeds**. When paired by seed number, **only `D − A` maintains the same positive sign across all 3 seeds (`+7.6, +13.0, +5.8`)**, whereas `D − C`, `C − A`, and `B − C` flip signs. With $n = 3$ seeds, we frame consistency loss cautiously as **promising** rather than definitively proven; what the seeds *do* clearly establish is that **AugMix + JSD (`B`) stabilizes training** (range **`2.0 pp`** vs. `12.5–17.0 pp`) and cuts perturbation flips from `18.0–20.5%` to **`7.9%`**.

<details>
<summary><b>🔬 Click to expand: Per-Seed Breakdown, Seed-Paired Differences &amp; T1/T2 Perturbation Summary (Tables 5.2–5.5)</b></summary>

#### Unseen Balanced Accuracy by Seed (`consistency_seeds.csv` / Thesis Table 5.4)

| Condition | Seed 1 | Seed 2 | Seed 3 | Mean | Seed Range | Overall USK Flips (%) |
|---|---:|---:|---:|---:|---:|---:|
| **A: one view** | 55.2 | 63.1 | 72.3 | **63.5** | 17.0 | 18.0 `[17.3, 18.7]` |
| **C: three views** | 75.6 | 63.1 | 67.7 | **68.8** | 12.5 | 19.8 `[19.2, 20.4]` |
| **D: three views + JSD ($\lambda=1$)** | 62.8 | 76.1 | 78.1 | **72.3** | 15.3 | 20.5 `[19.8, 21.1]` |
| **B: AugMix + JSD ($\lambda=12$)** | 74.2 | 75.2 | 73.2 | **74.2** | **2.0** | **7.9** `[7.3, 8.6]` |

#### Seed-Paired Differences (Percentage Points)

| Contrast | Seed 1 | Seed 2 | Seed 3 | Test-Bean 95% Bootstrap CI | Same Sign in All 3 Seeds? |
|---|---:|---:|---:|---:|:---:|
| `D − C` | −12.8 | +13.0 | +10.4 | `+3.5 [+2.1, +4.8]` | **no** |
| `C − A` | +20.4 | −0.0 | −4.6 | `+5.3 [+3.1, +7.2]` | **no** *(seed 2: `−0.0038 pp`)* |
| `B − C` | −1.4 | +12.1 | +5.5 | `+5.4 [+3.7, +7.0]` | **no** |
| **`D − A`** | **+7.6** | **+13.0** | **+5.8** | `+8.8 [+5.7, +11.6]` | **yes** |

* **Teammate T1 &amp; T2 Kaggle Runs:** Across 15 final T1 (`light_noise_bgcrop`) and T2 (`light_noise`) runs ([`T1_REPORT_FINAL.md`](data/teammates_experiments/T1_REPORT_FINAL.md), [`T2_REPORT.md`](data/teammates_experiments/T2_REPORT.md)), Condition `D` reduced single-seed Gope collapse seen in `A` (`0.1125` seed 1) and T2 `C` (`0.1125` seed 2). However, as shown in **Thesis Table 5.5**, training on weak Gaussian noise ($\sigma \le 0.02$) in `C`/`D` did not generalize to strong noise ($\sigma = 0.10$, losing `36.1`/`29.9 pp` vs. `17.7` in `A` and `17.0` in `B`).

</details>

---

## 8. Practical Deployment Rule & Repository Guide (Ch. VI–VII)

```mermaid
flowchart TD
    S["Deploying a Public Coffee Defect Model to a New Mill / Camera"] --> Q1{"Can you label<br/>~25 good + 25 defect<br/>local beans?"}
    Q1 -- "Yes (50 labels)" --> F1["Fine-tune model on 25 + 25 local beans<br/>& test on held-out local beans (§6.1)"]
    F1 --> Q2{"Reaches ≥ 95% of<br/>expected accuracy?"}
    Q2 -- "Yes (e.g., Gope k95=10)" --> OK["Deploy: ~93.4% good kept,<br/>~87.1% defects found (90.3% BA)"]
    Q2 -- "No (e.g., USK k95=150)" --> MORE["Label more local beans<br/>(up to ~150 per class)"]
    Q1 -- "No defect labels<br/>(Good beans only)" --> G1["Use B1 Pooled DINOv2-B + cut-off<br/>on 100 good beans (89.6% / 75.2%)<br/>or B2 PatchCore (96.2% / 61.5%)"]
    G1 --> WARN["Present as first-pass screen only<br/>(misses ~1 in 4 defects; WS fails)"]
```

### Repository Structure & Key Deliverables

| Directory / File | Contents |
|---|---|
| [`paper/thesis/Final Project PMML Coffee Bean.pdf`](paper/thesis/Final%20Project%20PMML%20Coffee%20Bean.pdf) | Complete 74-page Final Project PDF (Chapters I–VII, References, Appendices A–D) |
| [`deliverables/thesis_report.docx`](deliverables/thesis_report.docx) | Master's thesis-style Word synthesis integrating commit `3bfd748` + `B1` + `B2` + `T1/T2` |
| [`deliverables/experiment_synthesis.ipynb`](deliverables/experiment_synthesis.ipynb) | Reproducible Jupyter notebook verifying `consistency_seeds.csv` and teammate tables |
| [`deliverables/poster_handoff_prompt.md`](deliverables/poster_handoff_prompt.md) | Standalone A1 poster design handoff prompt |
| [`paper/A1 Research Poster...html`](paper/A1%20Research%20Poster%20Coffee%20Defects%20Under%20Dataset%20Shift%20%E2%80%93%20A1%20poster%20%28594%20x%20841%20mm%29.html) | Interactive A1 academic poster layout (`594 × 841 mm`) |
| [`data/teammates_experiments/`](data/teammates_experiments) | Permanent archive of all 7 teammate reports (`B1`, `B2`, `T1`, `T2`, `Perturbation`, `Smoke`) |
| [`results/final/poster_v2/`](results/final/poster_v2) &amp; [`results/final/consistency/`](results/final/consistency) | Audited `v2` summary tables, group-bootstrap CIs, `TEAM_AUDIT.md`, and `poster_consistency.png` |
| [`src/prep/`](src/prep), [`src/train/`](src/train), [`src/eval/`](src/eval), [`src/conformal/`](src/conformal) | Crop/split builders, rotation-aware audit, training templates, statistical evaluators, and conformal grading |
| [`configs/`](configs) &amp; [`labelmap/label_map.yaml`](labelmap/label_map.yaml) | Experiment YAML configs (`consistency.yaml`, `factor_tests.yaml`) &amp; SNI 01-2907-2008 mapping |

### Quick Verification & Reproduction

```bash
# 1. Verify multi-seed consistency panel & seed-paired signs
python src/eval/consistency_panel.py

# 2. Rebuild v2 options ladder, B2 factor diffs, and poster tables
python src/eval/poster_v2.py

# 3. Inspect consistency experiment configs
cat configs/consistency.yaml
```

---

<div align="center">
<sub>Built from the audited <code>v2</code> splits, teammate experiments (<code>B1</code>, <code>B2</code>, <code>T1/T2</code>), and commit <code>3bfd748</code> · <a href="paper/thesis/Final%20Project%20PMML%20Coffee%20Bean.pdf">Read the Full Report (PDF)</a></sub>
</div>
