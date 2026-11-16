# Related work notes

One row per paper: data, model, test protocol, reported result, limitation for our question.
"Read" says what the row is based on: PDF = full text in refs/pdf (text in refs/pdftext), abstract = abstract
only (refs/abstracts, from OpenAlex or arXiv), note = our earlier reading recorded in _private/DECISIONS.md.
Rows based on the abstract alone must not be cited for details beyond the abstract.
Checked 2026-11-16.

## Green coffee defect classification and detection

| Key | Data | Model | Test protocol | Reported result | Limitation for cross-dataset use | Read |
| --- | --- | --- | --- | --- | --- | --- |
| febriana2022usk | USK-Coffee, 8,000 single-bean images, 4 classes (Aceh) | MobileNetV2, ResNet-18 | Fixed split within the dataset | 81.31% and 81.12% accuracy | One dataset; no external test | abstract (paywalled) |
| muchtar2025access | USK-Coffee | ResNet-34, VGG-16, EfficientNet-B7, DenseNet121, InceptionV4, ViT, Swin, ConvNeXt, FocalNet; Grad-CAM; Jetson edge | Within USK-Coffee | Compares accuracy, recall, specificity, F-score, run time | One dataset | abstract |
| syaputra2025jaic | USK-Coffee | ViT-B/16, EfficientNet-B0 | Within USK-Coffee | 85% and 87% test accuracy | One dataset | PDF |
| gope2024scirep | 4,032 train and 506 test images; black background | YOLOv3 to v8, custom YOLOv8n | Within one dataset | High precision, recall, F1, mAP for custom YOLOv8n | One capture setup | abstract |
| gope2025aims | 4,367 images from Bangladesh, 6 classes, white paper background | EfficientNet, ResNet-50, Faster R-CNN, YOLOv3 to v10 | 75/15/10 split within the dataset | YOLOv10-N precision 0.992, recall 0.984, mAP 0.995 | One dataset; authors ask for more diverse data | PDF |
| arwatchananukul2024sat | 979 original images, 17 SCA defect types (Thailand), rotated to 6,853 | MobileNetV2/V3, EfficientNetV2, InceptionV2, ResNetV2 | 5-fold CV, plus a test on unseen data | 98.78 to 99.84% in CV; 88.63% on unseen data | Augmented before CV; unseen set from the same source | abstract |
| chang2021applsci | Eight types of coffee beans | CNN with a new dimensionality-reduction step | Within one dataset | 95.2% (eight types), 100% (defect or not) | One dataset | abstract |
| ji2024jfpp | Green bean images with varied light and backgrounds | YOLOv8n with WIoUv3, ECA, C3Ghost | Within one dataset | 99.0% accuracy | One dataset | abstract |
| ardian2026ilkom | 4,080 Arabica images, 24.2 MP macro camera, controlled light | Modified VGG16, Slim-CNN | Within one dataset | 86.7% test accuracy | Authors call for larger datasets and wider evaluation | abstract |
| jiao2025swinhssam | Proprietary set plus one public set | Swin-HSSAM (Swin with feature pyramid and attention) | Within each dataset | 96.34% average grading accuracy | Each dataset tested on itself | PDF |
| betancourt2026ingenius | USK-Coffee plus own Ecuadorian set | Swin Transformer V2 | Own test set plus an external set of 400 images with other light and backgrounds | 100% on 150 test images, 93% on the external set | External set from the same team; still one origin | abstract |
| hong2026crfs | Curated set, 7 SCA defect categories | Improved YOLOv10 | 5-fold CV; "cross-dataset analyses across processing states" | 99.2% mAP@50 | Their cross-dataset analysis is CV inside each dataset, not train on A and test on B | abstract + note |
| siamese2025lwt | 3,220 images, sound beans and 6 defect types (Yunnan) | Siamese ResNet-18 | Few-shot within one dataset | 94.95% accuracy | Few-shot inside one dataset, not across datasets | abstract |
| deepcofenet2026 | Public SCAA-standard images | GAN multi-view plus dual-attention MobileNet | Within one dataset | 98.96% accuracy | One dataset | abstract |
| mdpi2026dualsided | 9,600 images (augmented), 12 classes, two 16 MP cameras | VGG-16/19, ResNet-50, YOLOv8 | Within one dataset | YOLOv8 precision 97.4%, recall 99.6%; dual-sided imaging raises per-class accuracy from 0.727 to 0.908 | One apparatus | abstract |
| amadea2024acm | Arabica grade photos (the Amadea sets we use for RQ4) | DETR, YOLOv8 | Within one dataset | Qualitative comparison of DETR and YOLOv8 | Detection only, no grade estimate | abstract (paywalled) |
| ijeti2024roasted | Raw (source) and roasted (target) beans | Domain-adversarial training | Raw to roasted transfer | "High-performance" inspection, no number in abstract | Shift between processing stages, not between public datasets | abstract |
| cho_sensmat | Green (source) and roasted (target) beans | ViT with class-aware unsupervised domain adaptation, pruning and distillation | Green to roasted transfer | High accuracy (no number in abstract) | Processing-stage shift | abstract (PDF encrypted) |
| oncu2025preprint | | | | | Withdrawn; not cited | abstract |

## Dataset shift and generalisation precedent

| Key | Domain | Finding used | Read |
| --- | --- | --- | --- |
| zech2018plosmed | Chest radiographs, three hospital systems | Models were worse on other hospitals in 3 of 5 comparisons, and CNNs identified the hospital from the image almost perfectly (a site shortcut) | PDF |
| ahmad2023access | Corn disease, five datasets (lab and field) | Train-on-one, test-on-another design; best generalisation 81.60% with background removal | abstract |
| salman2025fpls | Plant disease in the wild | Accuracy drops from lab to field; 68% from PlantVillage to PlantDoc | PDF |
| ferentinos2018compag | Plant disease (PlantVillage-type data) | Reported performance falls on field images when trained on lab images (to confirm in PDF; paywalled, no abstract available) | none yet |
| gulrajani2020domainbed | Domain generalisation benchmarks | Careful ERM matches most domain generalisation methods when model selection is fair | PDF |
| koh2021wilds | In-the-wild shift benchmarks | Large gaps between in-distribution and out-of-distribution performance across many domains | PDF |
| benito2026dinov2drift | Plant species segmentation, years, countries, drone | DINOv2 backbone keeps a large lead under moderate and extreme shift (F1 0.77 vs 0.24; 0.44 vs 0.14) | PDF |
| agsmultirumex2026 | Weed images, ground vehicle to drone | ResNets generalise poorly; self-supervised ViTs (DINOv2, DINOv3) handle the shift well | PDF |

## Methods

| Key | Use | Read |
| --- | --- | --- |
| oquab2023dinov2 | DINOv2 backbones | PDF |
| guo2017calibration | Calibration of neural networks (motivation for intervals) | PDF |
| angelopoulos2021gentle | Split conformal prediction | PDF |
| tibshirani2019covshift | Weighted conformal under covariate shift (not run; discussed) | PDF |
| shen2025conformalseg | Conformal guarantees for industrial defect detection | PDF |

## Comparison with prior coffee work (Table 1 of the paper)

Columns: public data used; test on another dataset (train on A, test on B); label-budget curve; foundation
backbone; shared label map across datasets; uncertainty or intervals; batch grade output.
Only what the abstract or PDF states is marked yes.

| Key | Public data | Other-dataset test | Label budget | Foundation model | Shared label map | Uncertainty | Batch grade |
| --- | --- | --- | --- | --- | --- | --- | --- |
| febriana2022usk | yes | no | no | no | no | no | no |
| muchtar2025access | yes | no | no | no | no | no | no |
| syaputra2025jaic | yes | no | no | no | no | no | no |
| gope2024scirep | likely (Roboflow coffeebean, unconfirmed) | no | no | no | no | no | no |
| gope2025aims | no (no data statement) | no | no | no | no | no | no |
| arwatchananukul2024sat | yes (Kaggle original of our GCB set) | no (unseen data from the same source) | no | no | no | no | no |
| jiao2025swinhssam | partly | no | no | no | no | no | no |
| betancourt2026ingenius | partly | partly (own external set) | no | no | no | no | no |
| hong2026crfs | not stated in abstract | no (CV inside each set) | no | no | no | no | no |
| siamese2025lwt | not stated | no | partly (few-shot in one set) | no | no | no | no |
| mdpi2026dualsided | yes | no | no | no | no | no | no (counts per class) |
| This study | yes (6 sets) | yes (all ordered pairs) | yes (k = 0 to 200) | yes (DINOv2, CLIP) | yes | yes (conformal) | yes (SNI value and grade) |
