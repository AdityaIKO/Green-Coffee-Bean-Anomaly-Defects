# Methods revision notes: data preparation, labelling, SNI, two tasks

Compiled 2026-12-04 after the poster session (lecturer comments on pre-processing, labelling and the word "SNI").
**Applied 2026-12-05 to the v2 thesis/report** (`paper/thesis/v2/`; PDF rebuilt with `src/tools/paper_thesis.py`, 83 pages):
Ch. 3 gets Fig. 1 (task overview), the dataset gallery, sections "Two classification tasks", "Label harmonisation"
and "Use of SNI 01-2907-2008", the preprocessing, label, audit, backbone, factor-input, consistency and grading
figures, the fine-grained pairs sentence, the experiment table (`tab_v2_experiments`), the Arabica grade note and the
j4ckdev crop fix; Table `tab:v2-datasets` gets a Why column (generator `thesis_v2_assets.dataset_table`); Ch. 1 gets
the two-task clause and the SNI contribution wording; Ch. 6 gets the SNI wording and the label-map limitations;
the abstract's SNI sentence is reworded. Not applied: the journal paper (`paper/main.tex`, earlier splits), the
poster, and the thesis .docx. Correction: "black + broken 149" in Section 5 is 165 (every Gope bean whose labels
include both; 36 are exactly black|broken).

Sections are ordered for the Methods chapter.

Sources checked: `paper/thesis/generated/chapter1.tex`, `chapter3.tex`, `chapter6.tex`, `paper/sections/methods.tex`,
`paper/main.tex`, `labelmap/label_map.yaml`, `src/prep/make_crops.py`, `src/conformal/batch_grading.py`,
`refs/standards/sni_2907_2008_cctcid.txt`.

---

## 1. What the Methods currently say (and do not say)

### Already present

| Where | Content |
|---|---|
| Datasets (thesis Ch. 3 l. 9-11; paper methods l. 10-12) | Which datasets form the binary task and which the fine-grained task (two sentences) |
| Dataset table caption | Column "B: binary task, F: fine-grained task" |
| Bean crops (Ch. 3) | Box + 10% padding, square, border-colour padding, 224 x 224; USK re-framed; WS edge boxes skipped |
| Shared label map (Ch. 3 l. 64-72) | Seven shared classes; peaberry = normal in binary; multi-label Gope bean takes highest priority, citing SNI's "largest defect" rule |
| Metrics (Ch. 3 l. 200-202) | Fine-grained cells scored on shared classes, chance-corrected balanced accuracy |
| RQ4 methods (Ch. 3 l. 261-270) | Per-bean SNI Table 7 weight from original labels; simulated 1,800-bean lots; conformal; grades |
| Limitations (Ch. 6 l. 178) | Grade 4b, fade and fungus have no SNI weight |

### Missing

| # | Gap | Fixed by |
|---|---|---|
| M1 | No overview / flow figure of the study (no figure at all before results) | Section 7 |
| M2 | No figure of example images per class or of the label mapping | Section 7 (figures already built) |
| M3 | Not stated that binary and fine-grained models are trained **separately** (different output layers) | Section 3 |
| M4 | Not stated **why** each dataset is in its task (USK/WS: no defect types; GCB/Himawan: no normal class) | Section 3 |
| M5 | Not stated that each crop stores original label, shared class and binary label, and each task reads its own column | Sections 2, 3 |
| M6 | Protocols only describe binary pairs; fine-grained pairs and source-dependent output size not described | Section 3 |
| M7 | No statement that no model is tested across tasks (e.g. USK -> Himawan) | Section 3 |
| M8 | Chapter 1 / abstract never mention two tasks or which RQ each serves | Section 3 |
| M9 | Mapping process not described: who wrote it, fixed table, no relabelling, no expert validation | Section 2 |
| M10 | SNI role not scoped: "label map based on the SNI defect list" reads as SNI-labelled data | Section 4 |
| M11 | Merging effect on lot values not in limitations (sour+broken, fade, black+broken move up a class) | Section 5 |
| M12 | SNI covers 20 defect types; we use a subset; not stated | Sections 4, 5 |
| M13 | Arabica grade scale (grade 4 = 45-80, 4a/4b Robusta only) not stated | Section 4 |

---

## 2. Proposed text: Label harmonisation (replaces/extends "Shared label map")

> **Label harmonisation.** Every crop keeps the label given by the dataset's creators (its *original label*). The
> datasets use different conventions: SCA terms in GCB (e.g. Full Black, Partial Sour), Spanish terms in j4ckdev
> (e.g. Negros, MarronAVinagre), SNI terms in Himawan (biji cokelat, kopi-gelondong) and coarse classes in USK-Coffee
> and WS (premium, defect). We mapped original labels to seven shared classes (normal, peaberry, black, cherry,
> sour/brown, broken, other defect) with a fixed table written by us (`labelmap/label_map.yaml`); no image was
> relabelled and the mapping was not validated by a grader. Defects that a dataset does not specify (USK-Coffee
> and WS "defect") are kept as *defect, type not given* and used only in the binary task. A Gope bean with several
> defect labels takes its most serious defect (black, then cherry, then sour/brown, then broken), following the
> SNI 01-2907-2008 rule that a bean with several defects is counted once at its largest value. Each crop
> therefore stores three labels: the original label, the shared class and a binary label derived from the shared
> class (normal and peaberry = normal; every other class = defect). Figure X shows examples.

Figure X = `results/final/poster_v2/fig_label_harmonisation.pdf`.

## 3. Proposed text: Two classification tasks (after the Datasets paragraph)

> **Two classification tasks.** We ran two tasks with separately trained models. In the *binary task* (normal
> versus defect) the model has two outputs; it uses the four datasets with both normal and defective beans:
> USK-Coffee, Gope, j4ckdev and WS green_beans (WS only as a target on the v2 splits). In the *fine-grained task*
> the model predicts the shared defect classes present in its source, so its number of outputs depends on the
> source (e.g. five for GCB, two for Himawan); it uses the four datasets that name defect types: Gope, GCB,
> Himawan and j4ckdev. USK-Coffee and WS label defects only as "defect" and cannot enter the fine-grained task;
> GCB and Himawan contain no normal beans and cannot enter the binary task; Gope and j4ckdev enter both. Each task
> reads its own label column, and no model is tested across tasks. Cross-dataset cells of the fine-grained task are
> scored only on the classes shared by source and target, with chance-corrected balanced accuracy, so binary and
> fine-grained scores are not compared directly. The binary task carries the main results (RQ1-RQ3 and the
> adaptation options); the fine-grained task is a secondary benchmark on the earlier splits and supplies the
> per-class probabilities used for lot grading (RQ4).

Also:
- **Protocols section:** add one sentence on fine-grained pairs (sources and targets among Gope, GCB, Himawan,
  j4ckdev; earlier splits) next to the binary "9 pairs" sentence.
- **Chapter 1 / abstract:** one clause, e.g. "a binary (normal vs defect) benchmark as the main task and a
  defect-type benchmark as a secondary task".

Short poster line:
> Two tasks, trained separately: **binary** (normal vs defect: USK, Gope, j4ckdev, WS) and **defect type**
> (Gope, GCB, Himawan, j4ckdev). Main results are binary.

## 4. SNI: scope and wording

### What SNI does in the study

| Part | Uses SNI? | Effect if SNI removed |
|---|---|---|
| Images, labels, crops, audit, splits | No | None |
| Shared class names | Yes, as common vocabulary | Classes need another reference (SCA, ISO 10470) |
| Multi-label rule | Yes (Table 7 note: count once at largest value) | Priority order loses its justification |
| Binary results (RQ1-RQ3, adaptation) | Only via class names | None |
| RQ4 lot grading | Yes: Table 7 values, Table 6 grades, 300 g sample | RQ4 cannot exist |

### Decision: explicit, but only in its two roles

| Option | Verdict |
|---|---|
| A. Everywhere, unqualified (current poster) | Reject: implies SNI-labelled images |
| **B. Explicit in two roles (label vocabulary + multi-label rule; RQ4 values and grades)** | **Use** |
| C. Footnote only | Acceptable on the poster if space is short; too thin for thesis |
| D. Remove | Reject: loses RQ4, Indonesian context and the source of the numbers |

Reasons to keep it: pivot vocabulary across SCA/Spanish/SNI/coarse labels; source of the multi-label rule; RQ4
needs a grading standard; Indonesian context (UGM, USK from Aceh, Himawan); honest source of the defect values.
Reasons the current wording fails: suggests SNI images exist; invites "why not all 20 types"; implies compliance;
appears where it matters least (data caption) and is thin where it matters most (RQ4).

### Proposed Methods paragraph ("Use of SNI 01-2907-2008")

> **Use of SNI 01-2907-2008.** The public datasets use different labelling conventions (SCA terms in GCB, Spanish
> terms in j4ckdev, SNI terms in Himawan). We used the Indonesian green coffee standard SNI 01-2907-2008 as a
> common reference in two places. First, original labels were mapped, through a fixed table and without
> relabelling any image, to seven shared classes named after SNI defect types (normal, peaberry, black, cherry,
> sour/brown, broken, other defect); a bean with several labels takes its most serious defect, following the
> standard's rule that a multi-defect bean is counted once at its largest value. Second, for RQ4 only, each bean's
> defect value follows Table 7 of the standard and lot values are mapped to the grade ranges of Table 6 (per
> 300 g, Arabica scale: grade 4 covers 45-80; the 4a/4b split applies to Robusta only). The standard contains no
> images; the seven classes cover a subset of its 20 defect types and merge some of them. The binary experiments
> (RQ1-RQ3) depend on SNI only through the class names.

### Wording replacements

| Place | Current | Replace with |
|---|---|---|
| Thesis Ch. 1 contributions (l. 59) | "a shared label map based on the SNI defect list" | "a shared label map whose classes are named after SNI 01-2907-2008 defect types, with merged categories" |
| Thesis Ch. 6 (l. 101) | "(here following the SNI 01-2907-2008 defect list)" | "(here named after the SNI 01-2907-2008 defect types)" |
| Poster data caption | "(34,509 bean images) standardized under SNI defect categories" | "34,509 bean crops from six public datasets; creators' labels mapped to seven shared classes" |
| Poster pipeline | "shared seven-class label scheme aligned with SNI 01-2907-2008" | "creators' labels mapped to seven shared classes named after SNI 01-2907-2008 defect types (no relabelling)" |
| Poster RQ4 | "batch SNI defect value and grade" | keep, add "(SNI Table 7 values, simulated lots)" |
| Title, abstract headline | - | keep SNI out |

Stop using: "SNI labels", "SNI classes", "SNI-standardized images", "SNI-aligned dataset", "SNI-compliant grading".
Use: "shared classes named after SNI defect types", "SNI-referenced lot grading".

## 5. Proposed limitations text (add to Ch. 6 limitations)

> The seven shared classes cover a subset of the 20 defect types of SNI 01-2907-2008 and merge some of them; the
> public datasets do not annotate the others (husk size, foreign matter) and two datasets do not name defect types
> at all. Merging changes lot values: in Gope, beans labelled sour + broken (1,452 crops), fade (409),
> broken + fade (280) and black + broken (149) are trained as a class whose SNI value is higher than their true
> value (e.g. black + broken: class value 1, true value 1/2), which pushes predicted lot values upward; the
> bias-corrected intervals absorb this in-domain but not under shift. Fade, fungus, floater, shell and withered
> have no Table 7 row and count 0. The mapping was written by us and not validated by a grader. Lot grading is an
> SNI-referenced estimate on simulated lots, not a certified grading.

(Counts are from `data/crops/index_gope.csv`, before the Gope v2 re-split.)

## 6. Ready answers for examiners

- **"Is there a picture of the SNI labels you trained on?"** No. SNI is a written standard with defect
  definitions, a defect value per type (Table 7) and grade ranges per 300 g (Table 6); it has no images. All
  training images come from six public datasets with their creators' labels; we mapped those labels to seven
  shared classes named after SNI defect types. No image was relabelled.
- **"Why not all 20 SNI types?"** No public dataset annotates them all (husk without size, USK/WS only "defect",
  twigs/soil/stones are not beans).
- **"Who made the mapping?"** We did, as a fixed table; not grader-validated; weakest choice fade -> sour/brown.
- **"Do the main results depend on SNI?"** No; they are normal vs defect.
- **"Is the grading SNI-compliant?"** No; SNI-referenced estimate on simulated 300 g lots, earlier splits.

20-second version:
> "SNI is not a dataset and we never trained on SNI images. It is the Indonesian standard we used as a dictionary
> to unify six datasets' labels into seven shared classes and, for the lot-grading question only, as the rulebook
> for defect values and grades. Our main results are normal vs defect and do not depend on it."

## 7. Figures for the Methods section

| Figure | Status | Purpose |
|---|---|---|
| **Study overview / data flow** (new Fig. 1) | Built: `results/final/poster_v2/fig_study_overview.{png,pdf}` (script `src/figures/study_overview_fig.py`) | Whole design on one page: datasets -> crops -> label mapping -> audit and re-split -> two tasks -> protocols -> RQs |
| Preprocessing example | Built: `results/final/poster_v2/fig_preprocessing_pipeline.{png,pdf}` | Real photo -> boxes -> 224 px crops -> label row; multi-label Gope bean |
| Label harmonisation | Built: `results/final/poster_v2/fig_label_harmonisation.{png,pdf}` | Real crops per shared class with original label, binary label, SNI name and value |

Script: `src/figures/poster_labelling_figs.py`.

Suggested caption (Fig. 1): *Study overview. Six public datasets are cropped to single beans, their original
labels are mapped to shared classes, and a duplicate audit fixes the splits. The binary task (v2 splits) answers
RQ1-RQ3; the defect-type task and lot grading (earlier splits) answer RQ4. SNI 01-2907-2008 is used only for
class names and for defect values and grade bands (yellow tags); no image comes from SNI.*

**Chosen (2026-12-05): `fig_study_overview_tasks` is Fig. 1.** The original stays as a lighter option for the poster/slides.

Fig. 1 variants to compare (same script; `python src/figures/study_overview_fig.py original tasks`):

- `fig_study_overview` (original): four preparation steps feed two task lanes; each lane opens with a
  "Datasets" box. Lighter, but it reads as if the audit (step 4) splits the tasks.
- `fig_study_overview_tasks` (variant): a "3b Which task each dataset serves" table between the preparation
  column and the lanes (datasets x Binary / Defect type, with the reason: defects not typed / no normal class /
  normal + types), a note that each task has its own models, and the split version per task. Arrows: step 3
  "labels" and step 4 "splits" into the table; table "binary" and "type" into the lanes. The lane "Datasets"
  boxes are folded into the benchmark boxes. Wider (18 x 9.2 in) and denser.
- Third option: keep the original layout and add only the tick table as a small inset under step 3. Not built.
Whichever is chosen, Table 1 of the paper still needs the Task and Reason columns (counts per task).

Mention it in the first Methods paragraph: "Figure 1 summarises the data preparation and the analyses."
The mermaid draft below is kept for reference; the built figure supersedes it.

Proposed content of the overview figure (draft):

```mermaid
flowchart TD
    A["Six public datasets<br/>(USK, Gope, WS, j4ckdev, GCB, Himawan)<br/>+ Amadea lot photos (RQ4 only)"] --> B["Bean crops<br/>box + 10%, square, 224 x 224<br/>37,766 crops"]
    B --> C["Label harmonisation<br/>original label -> shared class -> binary<br/>(class names from SNI 01-2907-2008)"]
    C --> D["Duplicate audit and re-split<br/>rotation-aware; Gope v2 one crop per bean;<br/>WS by scene, target only -> 34,509 crops"]
    D --> E["Binary task<br/>USK, Gope, j4ckdev, WS"]
    D --> F["Defect-type task<br/>Gope, GCB, Himawan, j4ckdev"]
    E --> G["Train on A, test on A and B<br/>8 backbones x 9 pairs x 3 seeds<br/>RQ1, RQ3"]
    G --> H["Why: factor tests<br/>background, resolution, labels"]
    G --> I["What to do: adaptation options<br/>few-shot k95 (RQ2), cut-off, pooled,<br/>PatchCore, AdaBN, consistency"]
    F --> J["Defect-type benchmark<br/>(earlier splits)"]
    F --> K["Lot grading RQ4<br/>SNI Table 7 values, Table 6 grades,<br/>conformal intervals, Amadea check"]
```

### 7b. Further Methods figures (all built 2026-12-05)

Existing figures (paper `main.tex`, thesis Ch. 4-5) are all results. Gaps that only a picture closes:

| Priority | Figure | Shows | Answers the question | Place |
|---|---|---|---|---|
| **Must** | M-A Dataset gallery ("what shift looks like") | 2-3 raw photos and crops per dataset; background, lighting, camera, bean size in px (WS 27-56 px vs 143-415 px elsewhere) | "Why would a model fail on another dataset?" Makes the shift visible before RQ1 | Methods, Datasets (paper Fig. 2) |
| **Must** | M-B Duplicate-audit example | One rotated/flipped duplicate pair that sat in train and test of the published split, with before/after counts (Gope 533/721, WS 2,211/2,606) | "Why are there earlier and v2 splits, and why did numbers change?" | Methods, Splits (paper Fig. 3, small) |
| **Must** | M-C Lot-grading pipeline (RQ4) | Per-bean probabilities -> expected SNI Table 7 value -> sum over a simulated 300 g lot (1,800 beans) -> conformal interval -> set of Table 6 grades | The second SNI role, the most complex method; nobody can read the conformal results without it | Methods, Batch grading |
| Should | M-D Factor-test input variants | One bean as original, bean only, background and outline only, shrunk to 56/39/27 px | Readers of `fig_factor_background` never see what the variants look like | Methods, Factor tests (or panel above the factor result) |
| Should | M-E Experiment matrix (a **table**, not a figure) | Rows: each experiment; columns: task, splits (earlier/v2), sources and targets, backbones, seeds, RQ | Removes the earlier-vs-v2 and binary-vs-defect-type confusion in one place | Methods, end of Protocols |
| Optional | M-F Consistency perturbations | Gain, noise, AugMix examples (script exists: `src/figures/make_transform_grid.py`) | What conditions A-D do to an image | Supplement / thesis Ch. 3 |
| Optional | M-G Backbone set-up | Fine-tuned vs frozen probe (which layers train) | RQ3 design; text already covers it | Skip unless space allows |

Built (script `src/figures/methods_figs.py`, outputs in `results/final/poster_v2/`):

- `fig_dataset_gallery` (M-A). Caption: *The six public datasets as stored (creator's boxes in yellow) and two
  224 x 224 crops each, with the creators' labels. Capture setup and bean size (median longer box side) differ
  widely; WS beans are enlarged about six times, Gope beans shrunk about two times.*
- `fig_audit_example` (M-B). Caption: *Copies of the same bean across the published splits. (a) The eight
  rotated and flipped copies of one Gope bean fell in train, val and test; 533 of 721 test defects had a copy in
  train. (b) Consecutive WS video frames 430-432 show the same beans in test, train and val; 2,211 of 2,606
  test crops match a training crop. The v2 splits group copies (Gope) and split by scene (WS).*
- `fig_grading_pipeline` (M-C). Caption: *Batch grading (RQ4). Each bean's softmax gives an expected SNI Table 7
  value; values are summed over simulated 1,800-bean (about 300 g) lots; bias-corrected split conformal
  prediction gives a 90% interval, mapped to the set of Table 6 grades it overlaps. Panel numbers are
  illustrative.*

Built (script `src/figures/methods_figs_extra.py`; images made with the training code itself, read from
`src/prep/bean_mask.py`, `train_template.py`, `consistency_template.py`, `make_shift_kernels.py`):

- `fig_factor_inputs` (M-D). Caption: *Factor-test inputs for a Gope bean (v2 factor tests) and a USK-Coffee bean
  (earlier splits): bean only, background and outline, outer frame only (train and test); beans shrunk to 56, 39
  and 27 px, the 90th, 50th and 10th percentile of WS bean size (test); two strong-augmentation draws (training).
  A real WS crop is shown for comparison.*
- `tab_experiment_matrix.{md,tex,png}` (M-E). LaTeX `\label{tab:experiments}`, ready for `\input`. 13 rows:
  every experiment with question, task, split version, data, backbones and seeds. Cells checked against Ch. 3-5
  (strong augmentation and factor tests: v2 with the Gope source; field check: frozen DINOv2-B and CLIP).
- `fig_consistency_views` (M-F). Caption: *Consistency study on USK-Coffee (ResNet-50). Top: training views of
  condition A (one view), C/D (base, light gain, noise; D adds a Jensen-Shannon term) and B (clean + two AugMix
  views). Bottom: the nine fixed test perturbations used to count prediction flips.*
- `fig_backbone_setup` (M-G). Caption: *The two ways a pretrained backbone is used: fine-tuned in full (five
  backbones) or frozen with a logistic-regression head on L2-normalised embeddings (three backbones).*

Placement: paper Methods gets Fig. 1 (overview, task variant), dataset gallery, label harmonisation, audit
example, grading pipeline and Table `tab:experiments`; M-D, M-F and M-G go to the supplement or thesis Ch. 3
(M-D can also sit above the factor-test results in Ch. 4).

Not used: `src/figures/make_transform_grid.py` (an early draft with continuous gain and a "bgcrop" view that is
not one of the final conditions A-D); `fig_consistency_views` replaces it.

Text error found while building M-A (thesis Ch. 3 l. 53): "single-bean photographs (USK-Coffee, GCB, j4ckdev)"
is wrong for j4ckdev. j4ckdev is one photo per class (11 photos, no boxes; README counts sum to 582 beans),
and we segmented each bean from those photos. Suggested fix: "For photographs without boxes (single-bean images
of USK-Coffee and GCB, and the one-photo-per-class images of j4ckdev) we segmented each bean ...". This also
means j4ckdev splits cannot group by photo; check how its 582 groups are defined before stating it.

Suggested paper order before Results: Fig. 1 overview -> Fig. 2 dataset gallery -> Fig. 3 label harmonisation
(with the multi-label example from `fig_preprocessing_pipeline`) -> Fig. 4 audit example -> Fig. 5 lot-grading
pipeline; Table M-E at the end of Methods. Thesis Ch. 3 can carry all of them plus M-D and M-F.
If the page limit bites: merge M-A into the label figure (it already shows crops per dataset) and M-B into the
overview as an inset; keep M-C.

## 8. Other open items from earlier in the session

- **k95 scope on the poster:** use one scope per panel. Fine-tuned: Gope 10, j4ckdev 17.5, USK 150. All models:
  Gope 17.5, j4ckdev 25, USK 150 (`results/final/poster_v2/fewshot/k95_family_ci.csv`).
- **Done (PR #7, merged):** fixed consistency code on main; grade "4a" -> "4" for the Arabica 45-80 band;
  label_map grade comment cites Table 6.
- **Not done:** thesis text still describes the grade sets without the Arabica note (add with Section 4 paragraph).
