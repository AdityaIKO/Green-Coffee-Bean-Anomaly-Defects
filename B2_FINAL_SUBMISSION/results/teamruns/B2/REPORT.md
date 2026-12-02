# REPORT B2 — Integrated Experimental Report

## Analysis Disclaimer

This report contains supplementary exploratory analyses
conducted as part of the B2 experiments.

The thresholds, metric calculations, aggregation methods,
and interpretations presented in this report are B2-specific
analysis choices.

In particular, PatchCore classification metrics were computed
using the 95th percentile (P95) of anomaly scores from 50
held-out normal samples. P90 and P99 are included as
sensitivity analyses.

These results are preliminary and should not be treated
as the final official experimental results.

All official metrics and comparative results will be
recomputed from the raw kernel outputs using the shared
evaluation pipeline.

The original prediction data and kernel code remain unchanged.
Original metrics JSON files are copied directly from Kaggle outputs without modification.

## Pembaruan B2 — 2 Desember 2026

### Status Baseline Gope V2

Berdasarkan konfirmasi anggota tim, baseline Gope V2
telah tersedia melalui cs2-bin-s1, cs2-bin-s2, dan
cs2-bin-s3 dengan backbone dan seed yang sepadan.

Analisis perbandingan baseline akan dilakukan oleh
anggota tim terkait. Tidak diperlukan pengulangan
eksperimen baseline oleh B2.

Kesimpulan tentang efektivitas masking dan augmentation
terhadap baseline menunggu hasil perbandingan tersebut.

### Temuan Utama PatchCore untuk Poster

DINOv2-B/14, maximum memory bank per target, tiga draw,
dan threshold P95 dari 50 held-out normal.

| Dataset | Bank | Recall Normal (%) | Recall Defect (%) | BA (%) | AUROC (%) |
|---|---:|---:|---:|---:|---:|
| Gope | 129 | 98.20 | 69.80 | 84.00 | 94.49 |
| USK | 200 | 96.39 | 34.27 | 65.33 | 85.38 |
| j4ckdev | 89 | 94.05 | 80.36 | 87.20 | 94.62 |
| Mean tanpa WS | - | 96.21 | 61.48 | 78.84 | 91.50 |
| WS | 200 | 89.59 | 29.68 | 59.64 | 67.33 |
| Mean seluruh dataset | - | 94.56 | 53.53 | 74.04 | 85.46 |

Tanpa contoh defect berlabel untuk pembangunan memory bank
dan kalibrasi threshold, PatchCore mencapai recall normal
sekitar 96% dan recall defect sekitar 61.5% pada tiga
dataset selain WS.

Ringkasan ini merupakan macro-average antardataset,
bukan pooling seluruh citra. Label defect tetap digunakan
untuk evaluasi.

WS tetap dilaporkan agar keterbatasan metode tidak
tersembunyi. Hasil tanpa WS bukan pengganti hasil
evaluasi seluruh dataset.

### Suggested Poster Wording

**Normal-Only Target Adaptation**

Without labeled defective samples for memory bank
construction or threshold calibration, DINOv2-based
PatchCore achieved an average normal recall of 96.2%
and defect recall of 61.5% across Gope, USK, and j4ckdev.

Performance remained limited on WS Green Beans.
Results use maximum memory banks per target and P95
normal-only calibration, macro-averaged across datasets.

### Status Eksekusi B2

| Kernel | Status | Runtime (seconds) |
|---|---|---:|
| cs2-sf-patchcore | DONE | 1500.8 |
| cs2-sf-aug | DONE | 979.5 |
| cs2-fac-masked | DONE | 1311.4 |
| cs2-fac-bgonly | DONE | 1507.7 |
| Total | 4/4 DONE | 5299.4 |

Total runtime sekitar 1 jam 28 menit 19 detik.
Runtime bukan pemakaian kuota GPU resmi.

Warning scheduler, HF Hub, dan notebook conversion
tidak menyebabkan kegagalan eksperimen.

Checkpoint dan model weights tidak disertakan dalam
paket penyerahan; file tersebut tetap berada di Kaggle.

Seluruh angka resmi akan dihitung ulang melalui
shared evaluation pipeline.

---


**Penelitian:** Green Coffee Bean Defect Classification under Cross-Dataset Shift  
**Fokus:** RQ2 (investigasi faktor dataset shift) dan RQ3 (strategi generalisasi dan adaptasi)  
**Status eksperimen:** Keempat kernel selesai berdasarkan laporan masing-masing.

## Ringkasan dan susunan laporan

Dokumen ini menggabungkan secara lengkap empat laporan eksperimen B2, termasuk metodologi, konfigurasi, validasi data, hasil evaluasi, analisis per seed/draw, keterbatasan, rekomendasi, dan seluruh lampiran yang tersedia pada laporan sumber.

| Bagian | Eksperimen | Fokus |
|---|---|---|
| I | `cs2-fac-bgonly.py` | Investigasi sinyal prediktif background dan siluet (RQ2) |
| II | `cs2-fac-masked.py` | Investigasi pengurangan background dan generalisasi (RQ2) |
| III | `cs2-sf-aug.py` | Evaluasi strong augmentation (RQ2/RQ3) |
| IV | `cs2-sf-patchcore.py` | Adaptasi normal-only pada domain target (RQ3) |

## Catatan membaca laporan gabungan

- Isi masing-masing laporan sumber dipertahankan secara lengkap; hanya hierarki judul disesuaikan dan bagian pengantar ini ditambahkan. Tidak ada penghitungan ulang metrik.
- Catatan validasi dan status perbandingan dalam tiap bagian mencerminkan tahap analisis ketika laporan tersebut disusun. Bagian Masked memuat pemeriksaan lintas eksperimen yang lebih lanjut, termasuk kecocokan ID dan label test PatchCore dengan subset supervised.
- Untuk perbandingan lintas metode, bedakan evaluasi `cross_all` dengan `test_split`. PatchCore menggunakan contoh normal target dan kalibrasi tambahan P95, berbeda dengan supervised source-only. Baseline original V2 telah tersedia; analisis perbandingan masih diperlukan untuk menyimpulkan efek masking atau augmentasi.
- Perbedaan kecil pembulatan dan catatan konvensi tie logit pada laporan sumber dipertahankan, bukan diselaraskan tanpa analisis ulang.


---

## Bagian I — Background Only

### Laporan Eksperimen B2 — Background Only (cs2-fac-bgonly)

#### 1. Ringkasan dan tujuan

Eksperimen ini menguji apakah informasi yang tersisa setelah bagian utama biji kopi ditutupi dapat digunakan untuk klasifikasi normal/defect pada Gope V2 dan dataset eksternal. Fokus: RQ2, kemungkinan shortcut learning dan dataset shift. Hasil menunjukkan sinyal prediktif pada kondisi background-only, tetapi tidak membuktikan bahwa background murni merupakan penyebab utama kegagalan generalisasi.

#### 2. Konfigurasi dan integritas data

- Source: Gope V2 (2.038 crop dimuat, 292 crop test); model ResNet-50 (LR 0,0002) dan DINOv2-B/14 (LR 0,00002), masing-masing 3 seed.
- GPU T4 x2; PyTorch 2.11.0+cu130; timm 1.0.30; durasi 1.507,7 detik; output 657,89 MB; seluruh enam run selesai.
- Enam CSV, 27.097 baris per file (162.582 prediksi total, bukan citra unik sebanyak itu). Tidak ada nilai kosong atau duplikasi pasangan dataset/crop_id per file. Label dan split identik antarrun.
- Evaluasi utama memakai Gope test dan seluruh citra eksternal (cross_all). Evaluasi tambahan memakai test_split eksternal. Label 0=normal dan 1=defect. Prediksi kelas diperoleh dari argmax dua logit (tie dipilih kelas 0); AUROC dihitung dari logit_1 - logit_0. Delapan tie logit yang dibulatkan terdapat pada dua run DINOv2. BA, Macro-F1, dan accuracy hasil rekalkulasi konsisten dengan JSON pada presisi yang dilaporkan.

| Dataset | Normal | Defect | Total | Peran |
|---|---:|---:|---:|---|
| Gope | 37 | 255 | 292 | In-dataset test |
| USK-Coffee | 6.000 | 2.000 | 8.000 | Cross-all |
| WS Green Beans | 13.314 | 4.909 | 18.223 | Cross-all |
| j4ckdev Colombia | 195 | 387 | 582 | Cross-all |

#### 3. Hasil utama (mean ± sample SD, n=3 seed, dalam %)

| Model | Dataset | Balanced accuracy | Macro-F1 | Accuracy | AUROC |
|---|---|---:|---:|---:|---:|
| ResNet50 | Gope | 67.35 ± 5.14 | 61.67 ± 2.20 | 77.28 ± 1.76 | 79.53 ± 0.79 |
| ResNet50 | USK-Coffee | 50.14 ± 0.19 | 20.77 ± 1.11 | 25.46 ± 0.66 | 51.82 ± 4.15 |
| ResNet50 | WS Green Beans | 50.04 ± 0.09 | 21.60 ± 0.60 | 27.14 ± 0.33 | 49.73 ± 3.44 |
| ResNet50 | j4ckdev Colombia | 53.92 ± 7.12 | 47.41 ± 13.10 | 68.04 ± 3.13 | 76.25 ± 6.96 |
| DINOv2 | Gope | 57.93 ± 7.84 | 53.79 ± 6.96 | 78.31 ± 8.22 | 62.76 ± 21.25 |
| DINOv2 | USK-Coffee | 52.00 ± 2.40 | 29.38 ± 8.92 | 31.55 ± 6.49 | 67.74 ± 12.39 |
| DINOv2 | WS Green Beans | 51.10 ± 0.95 | 30.78 ± 10.51 | 33.60 ± 7.74 | 54.14 ± 2.91 |
| DINOv2 | j4ckdev Colombia | 63.82 ± 12.51 | 59.74 ± 17.37 | 70.16 ± 3.69 | 78.59 ± 1.80 |

AUROC merupakan hasil perhitungan tambahan dari CSV, bukan metrik yang tercantum pada JSON. Standar deviasi menggambarkan variasi tiga seed, bukan confidence interval.

#### 4. Pemeriksaan subset test eksternal

| Model | Dataset | n | BA cross-all | BA test | AUROC test |
|---|---|---:|---:|---:|---:|
| ResNet50 | USK-Coffee | 1143 | 50.14 | 50.04 | 53.05 |
| ResNet50 | WS Green Beans | 1661 | 50.04 | 49.95 | 42.67 |
| ResNet50 | j4ckdev Colombia | 84 | 53.92 | 51.79 | 75.13 |
| DINOv2 | USK-Coffee | 1143 | 52.00 | 51.75 | 66.95 |
| DINOv2 | WS Green Beans | 1661 | 51.10 | 51.08 | 56.58 |
| DINOv2 | j4ckdev Colombia | 84 | 63.82 | 61.90 | 72.79 |

#### 5. Analisis hasil

- ResNet-50 pada Gope mencapai BA 67,35% dan AUROC 79,53%; semua seed memiliki BA di atas 50%. Ini mendukung adanya informasi prediktif pada kondisi background-only, tetapi sumbernya belum dapat dipisahkan dari siluet, sisa piksel biji, artefak masking atau proses akuisisi citra.
- DINOv2 seed 1 memprediksi semua citra sebagai defect. Pada Gope accuracy 87,33%, tetapi BA 50% dan Macro-F1 46,62%. Confusion matrix: TN=0, FP=37, FN=0, TP=255. Accuracy tinggi disebabkan distribusi label, bukan kemampuan mengenali kedua kelas.
- Pada USK dan WS, ResNet-50 memprediksi defect rata-rata 99,29% dan 99,64% citra, dengan BA dekat 50%. DINOv2 juga cenderung memprediksi defect (89,90% dan 87,43%).
- DINOv2 pada j4ckdev mencapai BA 63,82 ± 12,51% dan AUROC 78,59 ± 1,80% pada cross-all. BA per seed 50,00%, 67,09%, 74,38%. AUROC yang relatif stabil menunjukkan sinyal ranking yang masih tersedia walaupun keputusan argmax tidak stabil. Pada subset test, BA 61,90% dan AUROC 72,79%.
- Rata-rata BA tiga dataset eksternal (bobot sama per dataset, dihitung per seed): ResNet-50 51,37 ± 2,42%; DINOv2 55,64 ± 5,21%. Tidak ada uji signifikansi; jangan menyatakan keunggulan pasti.

#### 6. Perbandingan sementara dengan eksperimen B2 lain

| Model / variant | Gope | USK | WS | j4ckdev |
|---|---:|---:|---:|---:|
| ResNet-50 masked | 94,47 | 54,98 | 51,18 | 65,68 |
| ResNet-50 bgonly | 67,35 | 50,14 | 50,04 | 53,92 |
| DINOv2 strongaug | 93,14 | 61,49 | 50,42 | 59,42 |
| DINOv2 masked | 94,10 | 63,67 | 53,32 | 61,29 |
| DINOv2 bgonly | 57,93 | 52,00 | 51,10 | 63,82 |

Angka masked/strongaug berasal dari log sebelumnya, belum diaudit terhadap CSV/JSON asli. Pada j4ckdev, bgonly DINOv2 lebih tinggi 2,53 poin persentase daripada masked secara deskriptif, tetapi variasi seed besar dan tidak ada bukti signifikansi. Baseline citra asli V2 telah tersedia berdasarkan konfirmasi tim; analisis perbandingan masih diperlukan.

#### 7. Keterbatasan dan tindak lanjut

- Audit implementasi dan contoh visual mask untuk mengetahui apakah siluet, luas mask, posisi objek, atau piksel biji tersisa. Gunakan kontrol background dengan bentuk mask seragam bila diizinkan tim.
- Bandingkan dengan baseline V2 tanpa masking/strong augmentation, pada backbone, split dan seed yang sepadan. Jangan menyimpulkan bahwa model baseline pasti menggunakan background berdasarkan bgonly yang dilatih ulang.
- Laporkan BA, Macro-F1, AUROC dan confusion matrix; hindari accuracy sebagai metrik tunggal. Analisis threshold menggunakan validation source atau protokol adaptasi yang telah disepakati, bukan label test eksternal.
- Warning lr_scheduler.step() sebelum optimizer.step() perlu dicatat; dampak belum diukur. Warning HF Hub dan nbconvert tidak menyebabkan kegagalan. Tidak mengubah atau mengulang kernel tanpa persetujuan tim.
- Tiga seed belum memadai untuk klaim statistik kuat; kesamaan ID antarrun bukan audit kebocoran train/test atau duplikasi visual.

#### 8. Kesimpulan

Eksperimen background-only menunjukkan bahwa sinyal yang tersisa setelah penghilangan informasi biji dapat berkorelasi dengan label. Sinyal tersebut berbeda antar dataset dan model. Hasil mendukung hipotesis shortcut learning sebagai salah satu faktor potensial dataset shift, tetapi belum membuktikan bahwa background murni adalah penyebab utama. Pada USK dan WS, keputusan klasifikasi mendekati chance-level BA; pada j4ckdev terdapat sinyal ranking pada DINOv2 yang perlu ditelusuri lebih lanjut.

Sumber: enam CSV prediksi bgonly, enam JSON metrics yang diberikan dalam percakapan, log Kaggle bgonly, dan log masked/strongaug untuk perbandingan sementara. Tidak menggunakan sumber eksternal. Laporan khusus bgonly, bukan REPORT.md final seluruh B2.


---

## Bagian II — Masked

### REPORT B2 — Masked (cs2-fac-masked.py)

Penelitian: Green Coffee Bean Defect Classification under Cross-Dataset Shift  
Fokus: RQ2 — investigasi kontribusi informasi background dan generalisasi.  
Status: 6/6 run selesai, berdasarkan log Kaggle (ALL DONE).

#### 1. Ringkasan eksekutif
ResNet-50 dan DINOv2-B/14 masing-masing mencapai BA internal 94,47% dan 94,10%, tetapi BA eksternal hanya 57,28% dan 59,43%. AUROC eksternal 73,60% dan 81,10%. Generalization gap masing-masing 37,20 dan 34,67 pp (selisih dihitung sebelum pembulatan). Masking tidak menghapus gap; efeknya terhadap baseline original belum dapat ditetapkan. DINOv2 seed 2 jauh lebih seimbang dalam pengambilan keputusan dibanding seed 1/3, walaupun validation Macro-F1 sumbernya justru paling rendah.

#### 2. Tujuan dan sumber
Mengukur kemampuan supervised classifier setelah background dikurangi, membandingkan dengan Background Only dan Strong Augmentation, serta mengidentifikasi apakah ranking skor tetap informatif meskipun klasifikasi gagal. Sumber: enam CSV *masked.csv yang diunggah, enam JSON metrics yang ditempel, log Kaggle, kode asli account_b2.zip (account_b2/cs2-fac-masked/cs2-fac-masked.py), sembilan CSV pembanding bgonly/strongaug, dan patchcore_scores.csv untuk pemeriksaan subset test. Tidak menggunakan sumber eksternal, tidak mengubah kernel atau training.

#### 3. Metodologi aktual
Citra RGB di-resize bicubic 224x224. bean_mask() memperkirakan background dari median RGB strip 4 piksel di setiap sisi, menghitung jarak Euclidean warna, memakai threshold max(Otsu,25), fill holes dan binary opening 2 iterasi, lalu memilih komponen pusat atau alternatif berdasarkan area. Jika tidak ada komponen atau luas mask <=2%, mask menjadi seluruh citra (background asli tetap). bean_masked() mengisi background dengan RGB 128 dan mempertahankan piksel mask. Masking diterapkan sebelum train/val/test pada semua dataset. Tidak ada audit mask aktual atau hitungan fallback; background residual, artefak segmentasi dan hilangnya bagian biji mungkin terjadi.
Background Only memakai mask yang sama, dilatasi 3 iterasi, mengisi area biji dengan abu-abu; siluet tetap dapat terlihat, sehingga bukan background murni.

#### 4. Konfigurasi
Gope V2 sebagai source, binary normal=0 dan defect=1, 2 backbone pretrained timm (resnet50.a1_in1k dan vit_base_patch14_dinov2.lvd142m), fine-tuning seluruh parameter. Base LR 2e-4 / 2e-5, head 10x. AdamW weight decay 0.05, weighted cross entropy berbobot inverse-frequency, batch train 32/inference 256, maksimal 15 epoch, patience 3, warm-up dan cosine decay, mixed precision FP16, checkpoint terbaik validation Macro-F1 Gope. Augmentasi standar saat training: rotasi, skala, translasi, flip, brightness/contrast ringan. GPU T4 x2 tersedia (kode menggunakan cuda tanpa paralelisasi multi-GPU eksplisit). PyTorch 2.11.0+cu130, timm 1.0.30. Masking 157 s, kernel 1311.4 s, output 657.9 MB. Durasi bukan kuota GPU aktual.

#### 5. Validasi dan protokol
28.843 citra dimuat: Gope 2038, USK 8000, WS 18223, j4ckdev 582. Evaluasi setiap run 27097: 292 Gope test (37 normal,255 defect); 8000 USK (6000,2000); 18223 WS (13314,4909); 582 j4ckdev (195,387). Total 162582 baris prediksi, enam kolom crop_id,dataset,split,y,logit_0,logit_1. Tidak ada NA, non-finite logit, duplikasi dataset+crop_id dalam file. ID, label dan split konsisten pada semua 15 file masked/bgonly/strongaug. Semua 90 kombinasi PatchCore juga memakai ID/label test subset yang sama. Ini tidak membuktikan bebas kebocoran tingkat grup/duplikasi visual.

Prediksi = argmax logit (tie memilih 0); AUROC dan AP dihitung dari margin logit_1-logit_0, defect positif. BA=(recall normal+recall defect)/2; Macro-F1 rata-rata F1 kedua kelas. Semua metrik persen, SD sampel antarseed (n=3), bukan confidence interval. External average bobot sama per dataset. Full = Gope test + cross_all target. Test = held-out test masing-masing dataset; subset tidak independen dari full. Satu tie pada USK DINOv2 seed 2 (usk_train_peaberry_918), prediksi normal. Metrik direproduksi dari CSV konsisten dengan JSON hingga pembulatan, kecuali Accuracy USK DINOv2 seed 2: 0.81525 (81.525%) membulat berbeda menurut aturan floating point, JSON 0.8153. Logit disimpan 4 desimal.

#### 6. Training
| b           |   s |   epochs |   best_epoch |   val |   seconds |
|:------------|----:|---------:|-------------:|------:|----------:|
| DINOv2-B/14 |   1 |        9 |            6 | 94.38 |       161 |
| DINOv2-B/14 |   2 |        6 |            3 | 88.63 |       107 |
| DINOv2-B/14 |   3 |       11 |            8 | 96.75 |       194 |
| ResNet-50   |   1 |       12 |            9 | 90.26 |        66 |
| ResNet-50   |   2 |        8 |            5 | 87.21 |        41 |
| ResNet-50   |   3 |        5 |            2 | 83.61 |        26 |

Best validation F1 rata-rata ±SD ResNet 87.03±3.33%, DINOv2 93.25±4.18%; rata-rata waktu training 44.33s vs 154s. History loss pada kode adalah loss batch terakhir per epoch, bukan rata-rata epoch. Warning scheduler step sebelum optimizer step muncul dalam log meskipun urutan kode scaler.step, scaler.update, sched.step. Kemungkinan update dilewati GradScaler akibat non-finite gradient, tetapi tidak dikonfirmasi. Dokumentasikan tanpa mengubah kernel.

#### 7. Hasil full (mean, SD)
| b           | ds      |    BA |   BA_SD |    F1 |   F1_SD |   Accuracy |   AUROC |   AUROC_SD |    AP |
|:------------|:--------|------:|--------:|------:|--------:|-----------:|--------:|-----------:|------:|
| DINOv2-B/14 | Gope    | 94.09 |    1.49 | 87.83 |    1.63 |      93.72 |   98.03 |       0.45 | 99.72 |
| DINOv2-B/14 | j4ckdev | 61.29 |   19.01 | 54.21 |   22.65 |      71.42 |   86.16 |       3.91 | 93.75 |
| DINOv2-B/14 | USK     | 63.67 |   15.47 | 46.17 |   27.49 |      48.80 |   89.31 |       1.81 | 78.40 |
| DINOv2-B/14 | WS      | 53.32 |    5.64 | 30.39 |   15.55 |      34.16 |   67.82 |       4.28 | 46.90 |
| ResNet-50   | Gope    | 94.47 |    0.44 | 86.85 |    0.48 |      93.04 |   98.19 |       0.12 | 99.74 |
| ResNet-50   | j4ckdev | 65.67 |    9.36 | 65.23 |   11.05 |      72.57 |   80.62 |       8.15 | 90.71 |
| ResNet-50   | USK     | 54.98 |    4.94 | 32.52 |   12.34 |      34.70 |   79.51 |       4.55 | 65.39 |
| ResNet-50   | WS      | 51.18 |    0.92 | 25.66 |    3.29 |      29.67 |   60.67 |       0.68 | 34.82 |

AP dipengaruhi prevalensi kelas; jangan membandingkan AP lintas dataset tanpa konteks. Gope sangat didominasi defect.

##### Rata-rata eksternal per seed
| b           |   s |    ba |    f1 |   acc |   auc |    rn |    rd |    pd |
|:------------|----:|------:|------:|------:|------:|------:|------:|------:|
| DINOv2-B/14 |   1 | 52.03 | 31.67 | 42.45 | 79.37 |  4.63 | 99.43 | 96.46 |
| DINOv2-B/14 |   2 | 74.86 | 68.85 | 70.39 | 84.19 | 68.60 | 81.12 | 53.16 |
| DINOv2-B/14 |   3 | 51.40 | 30.25 | 41.54 | 79.73 |  3.09 | 99.70 | 97.71 |
| ResNet-50   |   1 | 60.23 | 43.89 | 47.16 | 78.20 | 24.77 | 95.69 | 87.34 |
| ResNet-50   |   2 | 52.45 | 32.98 | 41.09 | 71.50 |  7.12 | 97.78 | 95.91 |
| ResNet-50   |   3 | 59.15 | 46.54 | 48.68 | 71.09 | 31.86 | 86.43 | 76.96 |

##### Rata-rata eksternal antarseed
| b           |   ba_mean |   ba_std |   f1_mean |   f1_std |   acc_mean |   acc_std |   auc_mean |   auc_std |
|:------------|----------:|---------:|----------:|---------:|-----------:|----------:|-----------:|----------:|
| DINOv2-B/14 |     59.43 |    13.37 |     43.59 |    21.89 |      51.46 |     16.40 |      81.10 |      2.69 |
| ResNet-50   |     57.28 |     4.21 |     41.14 |     7.19 |      45.64 |      4.01 |      73.60 |      3.99 |

DINOv2 seed 2 BA eksternal 74.86%, seed 1 52.03%, seed 3 51.40%. Seed 2 memiliki best validation F1 terendah (88.63%) tetapi BA eksternal tertinggi. DINOv2 rata-rata eksternal lebih tinggi 2.15 pp BA dan 7.50 pp AUROC, tetapi SD BA 13.37 pp vs 4.21 pp. Tidak ada bukti signifikansi.

#### 8. Analisis kesalahan dan skor
| b           | ds      |    rn |    rd |    pd |
|:------------|:--------|------:|------:|------:|
| DINOv2-B/14 | Gope    | 94.59 | 93.59 | 82.42 |
| DINOv2-B/14 | j4ckdev | 30.60 | 91.99 | 84.42 |
| DINOv2-B/14 | USK     | 33.93 | 93.42 | 72.91 |
| DINOv2-B/14 | WS      | 11.79 | 94.85 | 90.00 |
| ResNet-50   | Gope    | 96.40 | 92.55 | 81.28 |
| ResNet-50   | j4ckdev | 44.79 | 86.56 | 76.06 |
| ResNet-50   | USK     | 14.42 | 95.53 | 88.07 |
| ResNet-50   | WS      |  4.55 | 97.81 | 96.09 |

Recall normal WS DINOv2 rata-rata 11.79%, ResNet 4.55%; recall defect 94.85% dan 97.81%. Pada DINOv2 seed 3 WS, TN=17, FP=13297, FN=2, TP=4907: BA 50.04%, AUROC 66.86%. USK seed 2 DINOv2 TN=4893 FP=1107 FN=371 TP=1629; BA 81.50%, recall normal 81.55%, recall defect 81.45%. Pada j4ckdev seed 1 dan 3 DINOv2, prediksi defect 98.80% dan 99.48%; seed 2 54.98%.

AUROC mengukur ranking, bukan keberhasilan keputusan di threshold nol. Gap AUROC-BA DINOv2 USK 25.63 pp; WS 14.51 pp; j4ckdev 24.87 pp. Median margin kelas normal positif pada semua seed WS dan semua seed ResNet USK; pada DINOv2 USK/j4ckdev seed 2 median normal negatif (lebih seimbang), sedangkan seed 1/3 positif. Skor kelas normal dan defect dapat tetap terurut meskipun keduanya berada di sisi defect dari threshold. Hipotesis score/decision shift didukung secara deskriptif, tidak membuktikan kalibrasi sebagai satu-satunya solusi. Jangan memilih threshold berdasarkan target test labels.

#### 9. Test subset
| b           | ds      |    BA |   BA_SD |    F1 |   F1_SD |   Accuracy |   AUROC |   AUROC_SD |    AP |
|:------------|:--------|------:|--------:|------:|--------:|-----------:|--------:|-----------:|------:|
| DINOv2-B/14 | Gope    | 94.09 |    1.49 | 87.83 |    1.63 |      93.72 |   98.03 |       0.45 | 99.72 |
| DINOv2-B/14 | j4ckdev | 59.52 |   15.73 | 52.74 |   19.38 |      69.84 |   81.99 |       4.99 | 91.46 |
| DINOv2-B/14 | USK     | 63.74 |   15.97 | 46.10 |   28.01 |      48.73 |   88.53 |       2.13 | 77.92 |
| DINOv2-B/14 | WS      | 51.62 |    2.63 | 34.73 |    8.71 |      44.19 |   61.61 |       5.53 | 53.96 |
| ResNet-50   | Gope    | 94.47 |    0.44 | 86.85 |    0.48 |      93.04 |   98.19 |       0.12 | 99.74 |
| ResNet-50   | j4ckdev | 60.12 |    5.94 | 59.71 |    7.14 |      68.65 |   75.45 |       9.92 | 88.69 |
| ResNet-50   | USK     | 55.22 |    4.69 | 32.37 |   11.73 |      34.53 |   78.97 |       5.24 | 64.16 |
| ResNet-50   | WS      | 52.16 |    3.65 | 36.21 |    8.73 |      44.87 |   58.89 |       4.33 | 48.25 |

Jumlah test USK=1143, WS=1661, j4ckdev=84. Rata-rata BA eksternal test DINOv2 58.30%, ResNet 55.83%; AUROC 77.38% vs 71.10%. WS AUROC DINOv2 turun 67.82% (cross_all) ke 61.61% (test); j4ckdev 86.16% ke 81.99%. Komposisi subset dan korelasi grup berpotensi memengaruhi hasil; tidak dianggap uji independen.

#### 10. Perbandingan tiga varian pada sampel identik
| b           | ds      |   ba_bgonly |   ba_masked | ba_strongaug      |   auc_bgonly |   auc_masked | auc_strongaug     |
|:------------|:--------|------------:|------------:|:------------------|-------------:|-------------:|:------------------|
| DINOv2-B/14 | Gope    |       57.93 |       94.09 | 93.14255431902491 |        62.76 |        98.03 | 98.3642465995407  |
| DINOv2-B/14 | j4ckdev |       63.82 |       61.29 | 59.41496057775128 |        78.59 |        86.16 | 83.3083769517878  |
| DINOv2-B/14 | USK     |       52.00 |       63.67 | 61.49722222222223 |        67.74 |        89.31 | 86.36562777777777 |
| DINOv2-B/14 | WS      |       51.10 |       53.32 | 50.42443979092561 |        54.14 |        67.82 | 68.00326250206821 |
| ResNet-50   | Gope    |       67.35 |       94.47 | —                 |        79.53 |        98.19 | —                 |
| ResNet-50   | j4ckdev |       53.92 |       65.67 | —                 |        76.25 |        80.62 | —                 |
| ResNet-50   | USK     |       50.14 |       54.98 | —                 |        51.82 |        79.51 | —                 |
| ResNet-50   | WS      |       50.04 |       51.18 | —                 |        49.73 |        60.67 | —                 |

Masked vs Background Only Gope: +27.12 pp BA (ResNet), +36.17 pp (DINOv2). Informasi area biji yang dipertahankan tampak berguna untuk klasifikasi internal, tetapi tidak mengisolasi kontribusi background murni. Pada j4ckdev DINOv2, masked BA 61.29% vs bgonly 63.82%, sementara AUROC masked 86.16% vs bgonly 78.59%. Ini menunjukkan ranking yang lebih baik dapat disertai keputusan lebih buruk. Masked vs Strong Augmentation DINOv2 external BA 59.43% vs 57.11%, AUROC 81.10% vs 79.23%; hasil deskriptif, tidak menunjukkan peningkatan atas baseline original. Perbandingan seed yang sama tidak menghilangkan faktor confound antarvarian.

##### Perbandingan test subset dengan PatchCore (P95, bank maksimum per target)
| b           | ds      | variant   |    ba |   auc |
|:------------|:--------|:----------|------:|------:|
| DINOv2-B/14 | Gope    | bgonly    | 57.93 | 62.76 |
| DINOv2-B/14 | Gope    | masked    | 94.09 | 98.03 |
| DINOv2-B/14 | Gope    | strongaug | 93.14 | 98.36 |
| DINOv2-B/14 | j4ckdev | bgonly    | 61.90 | 72.79 |
| DINOv2-B/14 | j4ckdev | masked    | 59.52 | 81.99 |
| DINOv2-B/14 | j4ckdev | strongaug | 57.44 | 79.67 |
| DINOv2-B/14 | USK     | bgonly    | 51.75 | 66.95 |
| DINOv2-B/14 | USK     | masked    | 63.74 | 88.53 |
| DINOv2-B/14 | USK     | strongaug | 60.91 | 86.41 |
| DINOv2-B/14 | WS      | bgonly    | 51.08 | 56.58 |
| DINOv2-B/14 | WS      | masked    | 51.62 | 61.61 |
| DINOv2-B/14 | WS      | strongaug | 50.08 | 57.45 |
| ResNet-50   | Gope    | bgonly    | 67.35 | 79.53 |
| ResNet-50   | Gope    | masked    | 94.47 | 98.19 |
| ResNet-50   | j4ckdev | bgonly    | 51.79 | 75.13 |
| ResNet-50   | j4ckdev | masked    | 60.12 | 75.45 |
| ResNet-50   | USK     | bgonly    | 50.04 | 53.05 |
| ResNet-50   | USK     | masked    | 55.22 | 78.97 |
| ResNet-50   | WS      | bgonly    | 49.95 | 42.67 |
| ResNet-50   | WS      | masked    | 52.16 | 58.89 |
| b              | ds      |    ba |   auc |
|:---------------|:--------|------:|------:|
| DINOv2-B/14    | Gope    | 84.00 | 94.49 |
| DINOv2-B/14    | j4ckdev | 87.20 | 94.62 |
| DINOv2-B/14    | USK     | 65.33 | 85.38 |
| DINOv2-B/14    | WS      | 59.64 | 67.33 |
| Wide ResNet-50 | Gope    | 75.95 | 90.44 |
| Wide ResNet-50 | j4ckdev | 80.06 | 90.84 |
| Wide ResNet-50 | USK     | 67.55 | 80.76 |
| Wide ResNet-50 | WS      | 58.30 | 66.04 |

PatchCore menggunakan data normal target untuk bank dan 50 held normal untuk threshold P95 (aturan analisis tambahan), berbeda dari supervised source-only. ID/label test cocok pada 90 konfigurasi PatchCore. Tidak menyatakan superioritas metode secara mutlak. Wide ResNet-50 bukan ResNet-50 biasa.

#### 11. Interpretasi RQ2
(1) Mengurangi background belum mengatasi dataset shift. (2) Background Only dapat menghasilkan sinyal prediktif, tetapi siluet dan artefak mask masih ada; ketergantungan baseline belum dibuktikan. (3) Model tetap mempunyai ranking informatif pada sebagian target walaupun keputusan kelas bias ke defect; ini mendukung investigasi score shift/threshold. (4) WS tetap rendah pada kedua backbone; resolusi, label dan karakteristik domain adalah hipotesis, bukan penyebab terbukti. (5) Variasi seed penting; performa validasi source tidak menjamin performa target.

#### 12. Keterbatasan dan rencana
Baseline original V2 telah tersedia; untuk analisis perbandingan, gunakan split, backbone, seed, preprocessing dan metrik yang sama. Audit visual mask dengan sampel berstrata per dataset dan kelas; catat fallback, distribusi luas mask dan bagian objek yang hilang, bila tersedia ground truth segmentasi gunakan IoU. Gunakan border-only sebagai kontrol tambahan jika tersedia, tidak menyamakan bgonly dengan background murni. Analisis ROC/PR, distribusi margin dan validasi threshold pada data kalibrasi independen, bukan test. Audit group-level split, resolusi dan label. Hanya tiga seed, satu source, tidak ada inferensi statistik formal. Checkpoint disimpan oleh kernel; ikuti aturan tim terkait file besar. Jangan mengklaim dua GPU benar-benar digunakan atau dampak warning scheduler tanpa verifikasi.

#### 13. Kesimpulan dan poster
Masked mempertahankan BA internal >94%, tetapi BA eksternal hanya 57–59%. DINOv2 external AUROC 81.10% vs BA 59.43% menunjukkan perbedaan ranking dan keputusan. Seed 2 DINOv2 generalisasi jauh lebih baik daripada seed lain walaupun validation F1 terendah. Eksperimen merupakan bukti bahwa masking saja belum menghasilkan generalisasi yang andal, bukan bukti bahwa masking memperbaiki baseline atau bahwa background adalah penyebab tunggal.

Suggested poster wording: "Background masking preserved in-domain performance but did not eliminate cross-dataset degradation. External discrimination remained partially preserved, whereas classification decisions were seed-sensitive and frequently biased toward the defect class."

#### Lampiran A — Full, semua run
| b           |   s | ds      |     n |    ba |    f1 |   acc |   auc |    ap |   tn |    fp |   fn |   tp |    rn |    rd |    pd |   med0 |   med1 |
|:------------|----:|:--------|------:|------:|------:|------:|------:|------:|-----:|------:|-----:|-----:|------:|------:|------:|-------:|-------:|
| DINOv2-B/14 |   1 | Gope    |   292 | 95.32 | 88.18 | 93.84 | 98.33 | 99.76 |   36 |     1 |   17 |  238 | 97.30 | 93.33 | 81.85 |  -4.45 |  10.25 |
| DINOv2-B/14 |   1 | j4ckdev |   582 | 50.25 | 41.30 | 66.32 | 83.00 | 92.34 |    3 |   192 |    4 |  383 |  1.54 | 98.97 | 98.80 |   6.98 |  10.86 |
| DINOv2-B/14 |   1 | USK     |  8000 | 55.76 | 32.25 | 33.94 | 90.99 | 82.11 |  727 |  5273 |   12 | 1988 | 12.12 | 99.40 | 90.76 |   3.59 |  10.59 |
| DINOv2-B/14 |   1 | WS      | 18223 | 50.08 | 21.47 | 27.09 | 64.10 | 40.60 |   31 | 13283 |    4 | 4905 |  0.23 | 99.92 | 99.81 |   8.10 |   9.34 |
| DINOv2-B/14 |   2 | Gope    |   292 | 94.53 | 86.05 | 92.47 | 97.52 | 99.66 |   36 |     1 |   21 |  234 | 97.30 | 91.76 | 80.48 |  -3.48 |   6.96 |
| DINOv2-B/14 |   2 | j4ckdev |   582 | 83.25 | 80.37 | 81.27 | 90.54 | 95.73 |  174 |    21 |   88 |  299 | 89.23 | 77.26 | 54.98 |  -2.25 |   4.35 |
| DINOv2-B/14 |   2 | USK     |  8000 | 81.50 | 77.84 | 81.53 | 89.53 | 76.84 | 4893 |  1107 |  371 | 1629 | 81.55 | 81.45 | 34.20 |  -2.17 |   3.10 |
| DINOv2-B/14 |   2 | WS      | 18223 | 59.83 | 48.34 | 48.38 | 72.51 | 57.12 | 4661 |  8653 |  753 | 4156 | 35.01 | 84.66 | 70.29 |   1.03 |   3.94 |
| DINOv2-B/14 |   3 | Gope    |   292 | 92.44 | 89.25 | 94.86 | 98.25 | 99.75 |   33 |     4 |   11 |  244 | 89.19 | 95.69 | 84.93 |  -4.02 |  12.13 |
| DINOv2-B/14 |   3 | j4ckdev |   582 | 50.38 | 40.97 | 66.67 | 84.94 | 93.18 |    2 |   193 |    1 |  386 |  1.03 | 99.74 | 99.48 |   7.39 |  11.42 |
| DINOv2-B/14 |   3 | USK     |  8000 | 53.76 | 28.42 | 30.94 | 87.40 | 76.27 |  487 |  5513 |   12 | 1988 |  8.12 | 99.40 | 93.76 |   4.78 |  11.56 |
| DINOv2-B/14 |   3 | WS      | 18223 | 50.04 | 21.36 | 27.02 | 66.86 | 42.97 |   17 | 13297 |    2 | 4907 |  0.13 | 99.96 | 99.90 |  10.29 |  11.43 |
| ResNet-50   |   1 | Gope    |   292 | 93.96 | 87.41 | 93.49 | 98.33 | 99.76 |   35 |     2 |   17 |  238 | 94.59 | 93.33 | 82.19 |  -3.96 |   8.71 |
| ResNet-50   |   1 | j4ckdev |   582 | 75.22 | 76.38 | 80.07 | 89.81 | 95.41 |  118 |    77 |   39 |  348 | 60.51 | 89.92 | 73.02 |  -0.40 |   5.10 |
| ResNet-50   |   1 | USK     |  8000 | 53.82 | 28.45 | 30.98 | 84.71 | 71.90 |  488 |  5512 |   10 | 1990 |  8.13 | 99.50 | 93.77 |   2.91 |   7.04 |
| ResNet-50   |   1 | WS      | 18223 | 51.65 | 26.85 | 30.44 | 60.07 | 33.87 |  754 | 12560 |  116 | 4793 |  5.66 | 97.64 | 95.23 |   3.37 |   4.37 |
| ResNet-50   |   2 | Gope    |   292 | 94.73 | 86.57 | 92.81 | 98.11 | 99.72 |   36 |     1 |   20 |  235 | 97.30 | 92.16 | 80.82 |  -2.77 |   7.24 |
| ResNet-50   |   2 | j4ckdev |   582 | 56.52 | 54.27 | 69.24 | 77.77 | 89.30 |   35 |   160 |   19 |  368 | 17.95 | 95.09 | 90.72 |   1.75 |   4.54 |
| ResNet-50   |   2 | USK     |  8000 | 50.72 | 22.73 | 26.70 | 76.22 | 58.91 |  161 |  5839 |   25 | 1975 |  2.68 | 98.75 | 97.67 |   4.21 |   6.91 |
| ResNet-50   |   2 | WS      | 18223 | 50.12 | 21.94 | 27.33 | 60.53 | 34.54 |   96 | 13218 |   24 | 4885 |  0.72 | 99.51 | 99.34 |   2.45 |   3.07 |
| ResNet-50   |   3 | Gope    |   292 | 94.73 | 86.57 | 92.81 | 98.12 | 99.73 |   36 |     1 |   20 |  235 | 97.30 | 92.16 | 80.82 |  -2.16 |   5.75 |
| ResNet-50   |   3 | j4ckdev |   582 | 65.29 | 65.04 | 68.38 | 74.27 | 87.40 |  109 |    86 |   98 |  289 | 55.90 | 74.68 | 64.43 |  -0.14 |   1.62 |
| ResNet-50   |   3 | USK     |  8000 | 60.39 | 46.39 | 46.41 | 77.60 | 65.37 | 1946 |  4054 |  233 | 1767 | 32.43 | 88.35 | 72.76 |   0.71 |   3.45 |
| ResNet-50   |   3 | WS      | 18223 | 51.77 | 28.18 | 31.24 | 61.40 | 36.05 |  967 | 12347 |  183 | 4726 |  7.26 | 96.27 | 93.69 |   1.40 |   2.05 |

#### Lampiran B — Test split, semua run
| b           |   s | ds      |    n |    ba |    f1 |   acc |   auc |    ap |   tn |   fp |   fn |   tp |    rn |     rd |     pd |   med0 |   med1 |
|:------------|----:|:--------|-----:|------:|------:|------:|------:|------:|-----:|-----:|-----:|-----:|------:|-------:|-------:|-------:|-------:|
| DINOv2-B/14 |   1 | Gope    |  292 | 95.32 | 88.18 | 93.84 | 98.33 | 99.76 |   36 |    1 |   17 |  238 | 97.30 |  93.33 |  81.85 |  -4.45 |  10.25 |
| DINOv2-B/14 |   1 | j4ckdev |   84 | 50.89 | 43.19 | 66.67 | 79.02 | 89.70 |    1 |   27 |    1 |   55 |  3.57 |  98.21 |  97.62 |   7.29 |  10.34 |
| DINOv2-B/14 |   1 | USK     | 1143 | 55.65 | 31.83 | 33.60 | 89.98 | 81.68 |  100 |  758 |    1 |  284 | 11.66 |  99.65 |  91.16 |   3.58 |  10.69 |
| DINOv2-B/14 |   1 | WS      | 1661 | 50.16 | 29.82 | 41.96 | 55.22 | 46.62 |    3 |  964 |    0 |  694 |  0.31 | 100.00 |  99.82 |   8.69 |   9.13 |
| DINOv2-B/14 |   2 | Gope    |  292 | 94.53 | 86.05 | 92.47 | 97.52 | 99.66 |   36 |    1 |   21 |  234 | 97.30 |  91.76 |  80.48 |  -3.48 |   6.96 |
| DINOv2-B/14 |   2 | j4ckdev |   84 | 77.68 | 75.04 | 76.19 | 87.76 | 94.39 |   23 |    5 |   15 |   41 | 82.14 |  73.21 |  54.76 |  -1.50 |   3.14 |
| DINOv2-B/14 |   2 | USK     | 1143 | 82.14 | 78.37 | 81.98 | 89.51 | 76.86 |  702 |  156 |   50 |  235 | 81.82 |  82.46 |  34.21 |  -2.17 |   3.09 |
| DINOv2-B/14 |   2 | WS      | 1661 | 54.66 | 44.78 | 48.77 | 65.01 | 58.76 |  182 |  785 |   66 |  628 | 18.82 |  90.49 |  85.07 |   2.47 |   4.05 |
| DINOv2-B/14 |   3 | Gope    |  292 | 92.44 | 89.25 | 94.86 | 98.25 | 99.75 |   33 |    4 |   11 |  244 | 89.19 |  95.69 |  84.93 |  -4.02 |  12.13 |
| DINOv2-B/14 |   3 | j4ckdev |   84 | 50.00 | 40.00 | 66.67 | 79.21 | 90.29 |    0 |   28 |    0 |   56 |  0.00 | 100.00 | 100.00 |   8.05 |  11.12 |
| DINOv2-B/14 |   3 | USK     | 1143 | 53.44 | 28.10 | 30.62 | 86.08 | 75.21 |   68 |  790 |    3 |  282 |  7.93 |  98.95 |  93.79 |   4.92 |  11.51 |
| DINOv2-B/14 |   3 | WS      | 1661 | 50.05 | 29.59 | 41.84 | 64.59 | 56.51 |    1 |  966 |    0 |  694 |  0.10 | 100.00 |  99.94 |  10.79 |  11.57 |
| ResNet-50   |   1 | Gope    |  292 | 93.96 | 87.41 | 93.49 | 98.33 | 99.76 |   35 |    2 |   17 |  238 | 94.59 |  93.33 |  82.19 |  -3.96 |   8.71 |
| ResNet-50   |   1 | j4ckdev |   84 | 66.96 | 67.92 | 73.81 | 85.33 | 93.81 |   13 |   15 |    7 |   49 | 46.43 |  87.50 |  76.19 |   0.19 |   4.87 |
| ResNet-50   |   1 | USK     | 1143 | 53.73 | 28.40 | 30.88 | 84.76 | 71.07 |   70 |  788 |    2 |  283 |  8.16 |  99.30 |  93.70 |   2.99 |   7.13 |
| ResNet-50   |   1 | WS      | 1661 | 49.89 | 31.50 | 42.08 | 54.14 | 46.98 |   23 |  944 |   18 |  676 |  2.38 |  97.41 |  97.53 |   3.96 |   4.48 |
| ResNet-50   |   2 | Gope    |  292 | 94.73 | 86.57 | 92.81 | 98.11 | 99.72 |   36 |    1 |   20 |  235 | 97.30 |  92.16 |  80.82 |  -2.77 |   7.24 |
| ResNet-50   |   2 | j4ckdev |   84 | 57.14 | 54.89 | 70.24 | 75.51 | 88.57 |    5 |   23 |    2 |   54 | 17.86 |  96.43 |  91.67 |   1.90 |   4.37 |
| ResNet-50   |   2 | USK     | 1143 | 51.46 | 23.14 | 27.12 | 74.57 | 55.22 |   25 |  833 |    0 |  285 |  2.91 | 100.00 |  97.81 |   4.38 |   6.72 |
| ResNet-50   |   2 | WS      | 1661 | 50.22 | 30.85 | 42.20 | 59.95 | 46.67 |   14 |  953 |    7 |  687 |  1.45 |  98.99 |  98.74 |   2.32 |   3.12 |
| ResNet-50   |   3 | Gope    |  292 | 94.73 | 86.57 | 92.81 | 98.12 | 99.73 |   36 |    1 |   20 |  235 | 97.30 |  92.16 |  80.82 |  -2.16 |   5.75 |
| ResNet-50   |   3 | j4ckdev |   84 | 56.25 | 56.34 | 61.90 | 65.50 | 83.68 |   11 |   17 |   15 |   41 | 39.29 |  73.21 |  69.05 |   0.42 |   1.34 |
| ResNet-50   |   3 | USK     | 1143 | 60.47 | 45.58 | 45.58 | 77.57 | 66.21 |  264 |  594 |   28 |  257 | 30.77 |  90.18 |  74.45 |   0.83 |   3.49 |
| ResNet-50   |   3 | WS      | 1661 | 56.37 | 46.28 | 50.33 | 62.59 | 51.09 |  190 |  777 |   48 |  646 | 19.65 |  93.08 |  85.67 |   0.99 |   2.07 |

#### Lampiran C — Definisi
TN=normal dikenali normal; FP=normal diprediksi defect; FN=defect diprediksi normal; TP=defect dikenali defect. rn/rd=recall normal/defect; pd=proporsi prediksi defect; med0/med1=median margin logit per label aktual. BA/F1/ACC/AUROC/AP/RN/RD/PD persen; SD dalam poin persentase; margin dalam unit logit. Seluruh perhitungan menggunakan CSV, bukan menjalankan ulang kernel.


---

## Bagian III — Strong Augmentation

### REPORT B2 — Strong Augmentation

**Kernel:** `cs2-sf-aug.py`  
**Task:** Green Coffee Bean Defect Classification under Cross-Dataset Shift  
**Source:** Gope V2 | **Backbone:** DINOv2-B/14 | **Variant:** strongaug | **Seeds:** 1, 2, 3  
**Status:** 3/3 runs berhasil.

#### 1. Ringkasan eksekutif
Balanced Accuracy (BA) internal 93,14 ± 3,31%; BA eksternal 57,11 ± 7,25%; selisih 36,03 poin persentase. AUROC eksternal 79,23 ± 2,80%. Strong augmentation belum menghasilkan generalisasi yang konsisten. Perbedaan antara AUROC dan BA, serta tingginya false positive pada kelas normal, menunjukkan bahwa pemisahan skor dan klasifikasi pada batas keputusan bawaan merupakan dua masalah yang berbeda. Efek kausal augmentasi terhadap baseline belum dapat dinilai sebelum analisis perbandingan dengan baseline V2 yang telah tersedia.

#### 2. Tujuan dan konfigurasi
Tujuan: mengevaluasi performa model pada domain asal dan tiga domain eksternal setelah penerapan strong augmentation; menilai stabilitas antarseed dan menelusuri kegagalan klasifikasi (RQ2/RQ3).

| Parameter | Nilai |
|---|---|
| Task / kelas | Binary; normal (0), defect (1) |
| Model ID | `vit_base_patch14_dinov2.lvd142m` |
| Learning rate | 2e-5 |
| Source / variant | Gope V2 / strongaug |
| Seeds | 1, 2, 3 |
| Runtime | 979,5 s (16 menit 19,5 detik) |
| Accelerator / software | GPU T4 x2; torch 2.11.0+cu130; timm 1.0.30 |
| Output Kaggle | 826,61 kB |

Jenis transformasi, probabilitas, batch size dan optimizer belum dikonfirmasi karena kode kernel asli tidak diperiksa. Durasi runtime bukan angka pemakaian kuota GPU resmi.

#### 3. Data dan validasi prediksi
Input: coffee-shift-crops dan coffee-shift-splits-v2. Log menunjukkan 28.843 crops dimuat (Gope 2.038, USK 8.000, WS 18.223, j4ckdev 582). Data evaluasi per seed:

| Dataset | Normal | Defect | n | Role |
|---|---:|---:|---:|---|
| Gope V2 | 37 | 255 | 292 | in_dataset_test |
| USK-Coffee | 6000 | 2000 | 8000 | cross_all |
| WS Green Beans | 13314 | 4909 | 18223 | cross_all |
| j4ckdev Colombia | 195 | 387 | 582 | cross_all |
| Total | 19546 | 7551 | 27097 | |

Tiga CSV (81.291 baris), masing-masing 27.097 baris, enam kolom (`crop_id`, `dataset`, `split`, `y`, `logit_0`, `logit_1`). Tidak ada missing value, logit non-finite, atau duplikasi pasangan dataset/crop_id per file. ID, label, dan split identik antarseed. Hal ini tidak membuktikan ketiadaan leakage atau duplikasi visual.

Prediksi defect jika logit_1 ≥ logit_0; terdapat satu tie pada WS seed 1. Konvensi tie ini dipilih agar cocok dengan JSON pada empat desimal. Logit tersimpan mungkin telah dibulatkan. AUROC menggunakan margin logit_1 − logit_0, bukan label keras. BA = (recall normal + recall defect)/2; Macro-F1 = rata-rata F1 kedua kelas. SD adalah sample SD (n−1, tiga seed). Seluruh angka persentase kecuali hitungan dan durasi. AUROC adalah perhitungan tambahan dari CSV, bukan metrik yang dilaporkan JSON.

#### 4. Training history
| Seed | Epoch dijalankan | Epoch validasi terbaik | Best val Macro-F1 (%) | Training (s) |
|---|---:|---:|---:|---:|
| 1 | 6 | 3 | 92,07 | 116 |
| 2 | 12 | 9 | 93,11 | 227 |
| 3 | 8 | 5 | 93,33 | 153 |

Best validation Macro-F1 rata-rata 92,84 ± 0,67%. Seed 3 terbaik pada validasi tetapi terburuk pada rata-rata BA eksternal; seleksi berdasarkan validasi source tidak menjamin generalisasi. Pola berhenti tiga epoch setelah puncak konsisten dengan early stopping patience 3, tetapi kode belum dikonfirmasi.

#### 5. Hasil evaluasi per seed
| Dataset | Seed | BA (%) | Macro-F1 (%) | Accuracy (%) | AUROC (%) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gope V2 | 1 | 94.55 | 89.09 | 94.52 | 98.16 | 35 | 2 | 14 | 241 |
| Gope V2 | 2 | 95.51 | 88.73 | 94.18 | 98.46 | 36 | 1 | 16 | 239 |
| Gope V2 | 3 | 89.36 | 89.82 | 95.55 | 98.47 | 30 | 7 | 6 | 249 |
| USK-Coffee | 1 | 63.88 | 47.39 | 47.40 | 88.96 | 1855 | 4145 | 63 | 1937 |
| USK-Coffee | 2 | 70.28 | 58.04 | 58.63 | 88.37 | 2818 | 3182 | 128 | 1872 |
| USK-Coffee | 3 | 50.32 | 20.72 | 25.49 | 81.77 | 39 | 5961 | 0 | 2000 |
| WS Green Beans | 1 | 50.20 | 21.69 | 27.24 | 71.50 | 56 | 13258 | 1 | 4908 |
| WS Green Beans | 2 | 51.01 | 23.93 | 28.66 | 67.84 | 340 | 12974 | 26 | 4883 |
| WS Green Beans | 3 | 50.06 | 21.37 | 27.03 | 64.67 | 18 | 13296 | 1 | 4908 |
| j4ckdev Colombia | 1 | 56.27 | 53.73 | 69.24 | 82.15 | 33 | 162 | 17 | 370 |
| j4ckdev Colombia | 2 | 72.26 | 73.06 | 76.98 | 86.25 | 113 | 82 | 52 | 335 |
| j4ckdev Colombia | 3 | 49.72 | 43.06 | 64.60 | 81.53 | 9 | 186 | 20 | 367 |

#### 6. Ringkasan mean ± sample SD
| Dataset | BA (%) | Macro-F1 (%) | Accuracy (%) | AUROC (%) |
|---|---:|---:|---:|---:|
| Gope V2 | 93.14 ± 3.31 | 89.22 ± 0.56 | 94.75 ± 0.71 | 98.36 ± 0.18 |
| USK-Coffee | 61.50 ± 10.19 | 42.05 ± 19.22 | 43.84 ± 16.85 | 86.37 ± 3.99 |
| WS Green Beans | 50.42 ± 0.51 | 22.33 ± 1.40 | 27.64 ± 0.89 | 68.00 ± 3.42 |
| j4ckdev Colombia | 59.41 ± 11.59 | 56.62 ± 15.20 | 70.27 ± 6.25 | 83.31 ± 2.56 |
| External macro-average | 57.11 ± 7.25 | 40.33 ± 11.66 | 47.25 ± 7.88 | 79.23 ± 2.80 |

Eksternal: setiap dataset berbobot sama, kemudian dihitung rata-rata dan SD antarseed. Bukan pooling citra, bukan confidence interval. BA eksternal per seed: 56,78%; 64,52%; 50,04%. Generalization gap BA: 36,03 pp. Tidak memilih seed terbaik berdasarkan hasil target untuk klaim utama.

#### 7. Analisis kesalahan
| Dataset | Predicted defect (%) | Recall normal (%) | Recall defect (%) | AUROC − BA (pp) |
|---|---:|---:|---:|---:|
| Gope V2 | 84.36 | 90.99 | 95.29 | 5.22 |
| USK-Coffee | 79.57 | 26.18 | 96.82 | 24.87 |
| WS Green Beans | 99.19 | 1.04 | 99.81 | 17.58 |
| j4ckdev Colombia | 86.03 | 26.50 | 92.33 | 23.89 |

WS: seed 3 hanya mengenali 18 dari 13.314 citra normal; 13.296 false positive, 4.908 true positive, satu false negative. BA 50,06% dan AUROC 64,67%. USK seed 3: 39 true negative, 5.961 false positive, nol false negative dan 2.000 true positive; BA 50,32% tetapi AUROC 81,77%. Model memprediksi hampir semua sampel sebagai defect. AUROC menunjukkan sinyal pengurutan skor masih tersedia; belum membuktikan bahwa threshold tunggal akan menyelesaikan dataset shift. AUROC tidak mengukur kalibrasi probabilitas dan tidak langsung menunjukkan performa pada batas keputusan tertentu.

Median margin skor (logit defect − logit normal) per kelas:
| Dataset | Seed | Median normal | Median defect |
|---|---:|---:|---:|
| Gope V2 | 1 | -1.688 | 6.857 |
| Gope V2 | 2 | -3.271 | 9.715 |
| Gope V2 | 3 | -1.790 | 8.570 |
| USK-Coffee | 1 | 0.930 | 5.740 |
| USK-Coffee | 2 | 0.169 | 6.861 |
| USK-Coffee | 3 | 4.368 | 7.471 |
| WS Green Beans | 1 | 4.011 | 5.271 |
| WS Green Beans | 2 | 6.456 | 8.367 |
| WS Green Beans | 3 | 5.127 | 5.936 |
| j4ckdev Colombia | 1 | 2.823 | 6.604 |
| j4ckdev Colombia | 2 | -0.528 | 6.553 |
| j4ckdev Colombia | 3 | 2.587 | 5.957 |

Margin normal positif pada seluruh seed WS dan USK, tetapi negatif pada Gope. Ini mendukung adanya pergeseran skor antar domain, bukan bukti kausal sumber pergeseran. Hipotesis: distribusi kelas, karakteristik citra, label, resolusi, atau artefak domain dapat berperan. Periksa distribusi training dan sampling, transformasi, label, serta kalibrasi. Jika threshold diadaptasi menggunakan target, gunakan validation/calibration split terpisah dan laporkan sebagai target adaptation; jangan tuning pada test set.

#### 8. Cross-all versus test split
| Dataset | n test | BA cross-all (%) | BA test (%) | Macro-F1 test (%) | AUROC test (%) |
|---|---:|---:|---:|---:|---:|
| USK-Coffee | 1143 | 61.50 | 60.91 | 41.64 | 86.41 |
| WS Green Beans | 1661 | 50.42 | 50.08 | 30.02 | 57.45 |
| j4ckdev Colombia | 84 | 59.41 | 57.44 | 54.66 | 79.67 |

WS AUROC turun dari 68,00% cross-all menjadi 57,45% test split. Perbedaan komposisi subset dapat memengaruhi hasil; jangan menggabungkan protokol. Cross-all tidak identik dengan held-out target test dan dua kelompok tersebut tidak independen karena test merupakan subset.

#### 9. Perbandingan sementara dengan eksperimen lain
| Dataset | Strongaug BA (%) | Masked BA (%) | Background-only BA (%) |
|---|---:|---:|---:|
| Gope | 93,14 | 94,10 | 57,93 |
| USK | 61,50 | 63,67 | 52,00 |
| WS | 50,42 | 53,32 | 51,10 |
| j4ckdev | 59,42 | 61,29 | 63,82 |

Perbandingan DINOv2-B/14 tiga seed dari log Masked dan JSON/log Background Only, bukan baseline citra asli. Selisih tidak menunjukkan efek kausal atau signifikansi. PatchCore memakai protokol berbeda sehingga tidak dimasukkan.

#### 10. Implikasi RQ2 dan RQ3
RQ2: generalization gap tetap besar; pergeseran skor dan bias keputusan terhadap defect teramati. Penyebab spesifik belum terisolasi. RQ3: strong augmentation saja belum cukup menghasilkan klasifikasi eksternal yang andal; perlu baseline sepadan untuk mengetahui apakah metode memperbaiki atau memperburuk performa. Evaluasi ranking dan keputusan bersama-sama, tanpa mengubah threshold berdasarkan test labels.

#### 11. Keterbatasan dan tindak lanjut
- Baseline V2 telah tersedia dengan backbone dan seed yang sepadan berdasarkan konfirmasi tim; kesesuaian split dan protokol perlu diperiksa; jangan menyatakan augmentasi gagal meningkatkan performa dibanding baseline.
- Hanya tiga seed, satu source training dan tiga target; SD deskriptif, tidak ada uji signifikansi.
- Warning `lr_scheduler.step()` sebelum `optimizer.step()` pada log; dapat melewati nilai awal schedule; efek aktual belum diketahui. Tidak ada error fatal, tidak ada perubahan atau rerun kode dalam analisis ini.
- Warning HF Hub tanpa autentikasi dan warning nbconvert tidak menghentikan eksekusi.
- Jenis dan intensitas augmentasi serta group-level leakage belum diverifikasi.
- Periksa baseline, distribusi margin, class prior training, group-level evaluation, dan kalibrasi terpisah. Laporkan hasil seluruh seed.

#### 12. Kesimpulan
Strong augmentation pada DINOv2-B/14 mencapai BA internal 93,14%, tetapi external macro-average hanya 57,11%. AUROC eksternal 79,23% menunjukkan adanya kemampuan pengurutan skor yang belum diterjemahkan menjadi keputusan kelas yang andal. Kesalahan utama pada USK dan WS berupa false positive kelas normal, disertai sensitivitas terhadap seed. Hasil ini tidak membuktikan bahwa augmentasi memperburuk atau memperbaiki generalisasi terhadap baseline. Evaluasi lanjutan dengan baseline V2 sepadan dan protokol kalibrasi terpisah diperlukan.

#### 13. Sumber hasil
JSON metrics tiga seed dan log Kaggle yang diberikan dalam percakapan; CSV prediksi berikut:
- `binary__gope__dinov2_b14__s1__strongaug.csv`
- `binary__gope__dinov2_b14__s2__strongaug.csv`
- `binary__gope__dinov2_b14__s3__strongaug.csv`

Tidak ada pencarian eksternal. Tidak ada perubahan kode, commit/push, atau verifikasi kuota GPU dalam analisis ini.


---

## Bagian IV — PatchCore

### Laporan Eksperimen B2 — PatchCore

**Kernel:** `cs2-sf-patchcore.py`  
**Penelitian:** Green Coffee Bean Defect Classification under Cross-Dataset Shift  
**Fokus:** RQ3 — target-domain normal-only adaptation.  
**Sumber:** `patchcore_scores.csv` (80.316 baris), log Kaggle yang disampaikan sebelumnya, dan JSON Strong Augmentation sebelumnya untuk perbandingan terbatas. Tidak menggunakan web atau repositori eksternal.

#### 1. Ringkasan eksekutif

Pada bank terbesar per target, DINOv2 menghasilkan AUROC rata-rata empat dataset 85,46% dan BA 74,04%, sedangkan Wide ResNet-50 menghasilkan AUROC 82,02% dan BA 70,47%. BA dihitung ulang menggunakan persentil ke-95 skor 50 held normal per konfigurasi (bukan threshold kernel yang terverifikasi). Gope dan j4ckdev menunjukkan diskriminasi skor yang kuat; WS masih sulit. Pada USK dan WS recall defect rendah pada threshold P95. Hasil mendukung kelayakan adaptasi normal-only pada beberapa domain, bukan klaim kesiapan produksi atau zero-shot.

#### 2. Tujuan dan metode

PatchCore secara umum menyimpan representasi fitur citra normal pada memory bank dan menilai anomali citra baru berdasarkan perbedaannya terhadap referensi. Eksperimen menguji dua backbone (wrn50 dan dinov2_b14), empat dataset target, tiga draw, dan beberapa ukuran bank. CSV tidak memuat kode ekstraksi fitur, metrik jarak, coreset, penggabungan patch, daftar anggota bank, maupun threshold asli. Seluruh detail ini perlu diverifikasi pada kernel sebelum paper. Draw adalah pengulangan, bukan nilai seed yang terkonfirmasi.

Log mencatat CUDA aktif, GPU T4 x2, PyTorch 2.11.0+cu130, timm 1.0.30, 37.766 JPG tersedia dan 28.843 crops dimuat pada empat dataset. Eksekusi berakhir ALL DONE sekitar 1.490,6 detik, konversi notebook sekitar 1.500,8 detik. Warning HF Hub tanpa autentikasi dan konversi notebook tidak menghentikan run. Penggunaan kuota GPU resmi tidak tersedia.

#### 3. Integritas data dan desain evaluasi

- 80.316 baris, 8 kolom: features, target, draw, n_bank, role, crop_id, y, score.
- 90 konfigurasi; 75.816 baris test; 4.500 baris held_normal; tidak ada missing value, skor non-finite atau duplikasi ID dalam konfigurasi dan role.
- ID dan label test sama pada seluruh konfigurasi target yang sama; label per ID konsisten. Set held normal konsisten antarbackbone/bank untuk target dan draw sama. Tidak ada irisan ID held normal dan test dalam konfigurasi.
- Tidak ada daftar anggota memory bank; tidak dapat mengaudit pemisahan bank dari kalibrasi/test atau kebocoran berbasis grup/duplikasi visual.
- `n_bank` adalah ukuran bank yang dicatat; interpretasi sebagai jumlah contoh normal mengikuti rancangan eksperimen. Setiap konfigurasi memiliki 50 held normal. Jika bank dan kalibrasi terpisah, bank 25 berarti 75 contoh normal total, bukan 25. Anggaran pada bank maksimum: Gope 179, USK/WS 250, j4ckdev 139.


| Target | Normal test | Defect test | Total test | Bank |
| --- | --- | --- | --- | --- |
| Gope | 37 | 255 | 292 | 25, 50, 100, 129 |
| USK | 858 | 285 | 1143 | 25, 50, 100, 200 |
| WS | 967 | 694 | 1661 | 25, 50, 100, 200 |
| j4ckdev | 28 | 56 | 84 | 25, 50, 89 |


#### 4. Protokol penghitungan metrik

AUROC dan Average Precision (AP) dihitung pada role test, y=1 defect, skor lebih tinggi dianggap lebih anomali. AP baseline acak mengikuti prevalensi defect, sehingga tidak dibandingkan mentah lintas dataset. Threshold tambahan menggunakan numpy percentile (interpolasi linear) terhadap skor 50 held normal secara terpisah untuk setiap konfigurasi. Prediksi defect jika score > threshold. P95 digunakan sebagai ringkasan utama, P90 dan P99 sebagai sensitivitas; bukan pemilihan threshold berdasarkan label test. Pada held normal sendiri, P90/P95/P99 menghasilkan proporsi exceedance masing-masing 10%/6%/2% karena ukuran sampel 50; bukan jaminan FPR test. BA=(recall normal + recall defect)/2; Macro-F1 memberi bobot setara kedua kelas. Mean ± SD menggunakan sample SD (ddof=1) antar 3 draw. Semua angka metrik dalam persen, SD dalam poin persentase. Rata-rata lintas dataset berbobot sama, tidak pooling citra. Draw berulang menggunakan test yang sama dan tidak independen sebagai sampel populasi.

#### 5. Hasil semua ukuran memory bank


##### Wide ResNet-50

| Target | Bank | AUROC ± SD | AP ± SD | BA P95 ± SD | Macro-F1 P95 ± SD | Recall normal | Recall defect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gope | 25 | 88,23 ± 1,11 | 98,02 ± 0,19 | 68,58 ± 4,80 | 43,67 ± 7,61 | 98,20 | 38,95 |
| Gope | 50 | 88,31 ± 2,46 | 98,00 ± 0,55 | 70,11 ± 2,84 | 47,73 ± 3,66 | 94,59 | 45,62 |
| Gope | 100 | 89,83 ± 1,53 | 98,37 ± 0,29 | 74,92 ± 5,61 | 52,48 ± 9,04 | 98,20 | 51,63 |
| Gope | 129 | 90,44 ± 0,70 | 98,50 ± 0,16 | 75,95 ± 4,09 | 53,46 ± 6,35 | 99,10 | 52,81 |
| USK | 25 | 77,62 ± 0,85 | 58,39 ± 2,03 | 65,17 ± 1,39 | 67,32 ± 1,44 | 94,91 | 35,44 |
| USK | 50 | 78,72 ± 0,43 | 60,76 ± 0,39 | 65,86 ± 3,15 | 67,99 ± 3,45 | 95,22 | 36,49 |
| USK | 100 | 79,43 ± 0,43 | 61,83 ± 0,98 | 67,40 ± 1,71 | 69,85 ± 1,77 | 95,03 | 39,77 |
| USK | 200 | 80,76 ± 0,34 | 63,57 ± 1,20 | 67,55 ± 1,26 | 70,21 ± 1,33 | 95,80 | 39,30 |
| WS | 25 | 64,13 ± 1,97 | 54,40 ± 2,81 | 54,39 ± 2,12 | 49,09 ± 5,24 | 92,11 | 16,67 |
| WS | 50 | 65,63 ± 1,83 | 56,19 ± 2,24 | 55,44 ± 3,53 | 50,45 ± 7,59 | 90,42 | 20,46 |
| WS | 100 | 65,25 ± 0,70 | 56,99 ± 0,79 | 56,93 ± 2,11 | 53,56 ± 4,22 | 90,52 | 23,34 |
| WS | 200 | 66,04 ± 0,75 | 57,93 ± 0,32 | 58,30 ± 2,48 | 56,23 ± 4,45 | 87,00 | 29,59 |
| j4ckdev | 25 | 83,21 ± 3,90 | 90,02 ± 3,64 | 71,43 ± 5,36 | 67,25 ± 5,97 | 82,14 | 60,71 |
| j4ckdev | 50 | 86,56 ± 2,04 | 92,79 ± 1,31 | 75,30 ± 1,36 | 71,72 ± 0,73 | 83,33 | 67,26 |
| j4ckdev | 89 | 90,84 ± 0,19 | 95,26 ± 0,20 | 80,06 ± 1,36 | 78,26 ± 4,22 | 80,95 | 79,17 |

##### DINOv2-B/14

| Target | Bank | AUROC ± SD | AP ± SD | BA P95 ± SD | Macro-F1 P95 ± SD | Recall normal | Recall defect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gope | 25 | 88,14 ± 1,32 | 97,76 ± 0,33 | 70,43 ± 8,19 | 47,77 ± 13,63 | 94,59 | 46,27 |
| Gope | 50 | 88,73 ± 3,92 | 97,73 ± 1,04 | 75,76 ± 3,12 | 57,20 ± 9,01 | 90,99 | 60,52 |
| Gope | 100 | 93,94 ± 1,11 | 99,11 ± 0,19 | 80,88 ± 3,07 | 61,74 ± 6,59 | 96,40 | 65,36 |
| Gope | 129 | 94,49 ± 0,76 | 99,20 ± 0,17 | 84,00 ± 5,78 | 65,72 ± 9,17 | 98,20 | 69,80 |
| USK | 25 | 80,04 ± 1,19 | 54,18 ± 0,16 | 60,28 ± 6,04 | 60,37 ± 8,25 | 94,13 | 26,43 |
| USK | 50 | 82,45 ± 1,21 | 59,68 ± 2,51 | 62,17 ± 7,40 | 62,77 ± 9,32 | 95,45 | 28,89 |
| USK | 100 | 83,74 ± 0,43 | 63,62 ± 0,10 | 64,32 ± 4,48 | 66,14 ± 5,24 | 96,00 | 32,63 |
| USK | 200 | 85,38 ± 0,24 | 67,51 ± 0,73 | 65,33 ± 5,05 | 67,36 ± 6,05 | 96,39 | 34,27 |
| WS | 25 | 67,94 ± 1,09 | 59,19 ± 1,10 | 58,14 ± 1,66 | 55,02 ± 3,22 | 92,21 | 24,06 |
| WS | 50 | 67,70 ± 1,04 | 59,00 ± 0,58 | 58,37 ± 2,46 | 55,41 ± 4,75 | 91,00 | 25,74 |
| WS | 100 | 68,35 ± 0,99 | 59,28 ± 0,97 | 60,15 ± 0,14 | 58,74 ± 0,11 | 88,69 | 31,60 |
| WS | 200 | 67,33 ± 0,76 | 58,88 ± 0,99 | 59,64 ± 1,49 | 57,84 ± 2,28 | 89,59 | 29,68 |
| j4ckdev | 25 | 92,09 ± 2,49 | 95,58 ± 1,37 | 81,55 ± 2,73 | 78,15 ± 3,86 | 89,29 | 73,81 |
| j4ckdev | 50 | 93,03 ± 2,30 | 96,15 ± 1,49 | 82,44 ± 4,92 | 78,32 ± 6,42 | 92,86 | 72,02 |
| j4ckdev | 89 | 94,62 ± 0,65 | 96,98 ± 0,35 | 87,20 ± 1,86 | 84,15 ± 2,66 | 94,05 | 80,36 |


#### 6. Perbandingan pada anggaran bank setara dan terbesar

Bank 25 dan 50 tersedia untuk semua target. Bank maksimum berbeda sesuai dataset, sehingga ringkasan bank maksimum bukan anggaran seragam. Peningkatan bank 25 ke maksimum umumnya meningkatkan AUROC dan BA, tetapi DINOv2 WS mencapai mean AUROC tertinggi pada bank 100 (68,35%) lalu turun ke 67,33% pada bank 200. Pada USK, DINOv2 bank 200 lebih tinggi AUROC daripada WRN50 tetapi BA lebih rendah pada P95, menunjukkan kualitas ranking tidak identik dengan performa keputusan.


| Backbone | Bank | AUROC | BA P95 | Macro-F1 P95 | Recall normal | Recall defect |
| --- | --- | --- | --- | --- | --- | --- |
| Wide ResNet-50 | 25 | 78,30 | 64,89 | 56,83 | 91,84 | 37,94 |
| Wide ResNet-50 | 50 | 79,81 | 66,68 | 59,47 | 90,89 | 42,46 |
| Wide ResNet-50 | Maks per target | 82,02 | 70,47 | 64,54 | 90,72 | 50,22 |
| DINOv2-B/14 | 25 | 82,05 | 67,60 | 60,33 | 92,56 | 42,65 |
| DINOv2-B/14 | 50 | 82,98 | 69,69 | 63,42 | 92,58 | 46,80 |
| DINOv2-B/14 | Maks per target | 85,46 | 74,04 | 68,77 | 94,56 | 53,53 |


##### Bank terbesar per target

| Backbone | Target | Bank | AUROC ± SD | AP | BA ± SD | Macro-F1 | Accuracy | Recall normal | Recall defect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wide ResNet-50 | Gope | 129 | 90,44 ± 0,70 | 98,50 | 75,95 ± 4,09 | 53,46 | 58,68 | 99,10 | 52,81 |
| Wide ResNet-50 | USK | 200 | 80,76 ± 0,34 | 63,57 | 67,55 ± 1,26 | 70,21 | 81,71 | 95,80 | 39,30 |
| Wide ResNet-50 | WS | 200 | 66,04 ± 0,75 | 57,93 | 58,30 ± 2,48 | 56,23 | 63,01 | 87,00 | 29,59 |
| Wide ResNet-50 | j4ckdev | 89 | 90,84 ± 0,19 | 95,26 | 80,06 ± 1,36 | 78,26 | 79,76 | 80,95 | 79,17 |
| DINOv2-B/14 | Gope | 129 | 94,49 ± 0,76 | 99,20 | 84,00 ± 5,78 | 65,72 | 73,40 | 98,20 | 69,80 |
| DINOv2-B/14 | USK | 200 | 85,38 ± 0,24 | 67,51 | 65,33 ± 5,05 | 67,36 | 80,90 | 96,39 | 34,27 |
| DINOv2-B/14 | WS | 200 | 67,33 ± 0,76 | 58,88 | 59,64 ± 1,49 | 57,84 | 64,56 | 89,59 | 29,68 |
| DINOv2-B/14 | j4ckdev | 89 | 94,62 ± 0,65 | 96,98 | 87,20 ± 1,86 | 84,15 | 84,92 | 94,05 | 80,36 |


#### 7. Sensitivitas threshold

| Backbone | Target | BA P90 | BA P95 | BA P99 |
| --- | --- | --- | --- | --- |
| Wide ResNet-50 | Gope | 79,61 | 75,95 | 67,06 |
| Wide ResNet-50 | USK | 71,12 | 67,55 | 59,67 |
| Wide ResNet-50 | WS | 60,20 | 58,30 | 55,70 |
| Wide ResNet-50 | j4ckdev | 79,76 | 80,06 | 77,68 |
| DINOv2-B/14 | Gope | 87,15 | 84,00 | 77,46 |
| DINOv2-B/14 | USK | 73,46 | 65,33 | 58,68 |
| DINOv2-B/14 | WS | 61,19 | 59,64 | 55,27 |
| DINOv2-B/14 | j4ckdev | 85,71 | 87,20 | 77,38 |


P90 meningkatkan mean BA pada sebagian besar target, tetapi bukan semua (contoh DINOv2 j4ckdev dan WRN50 j4ckdev). P99 menurunkan BA pada seluruh target bank maksimum dibanding P95. P90 tidak boleh dipilih sebagai threshold final hanya karena test BA lebih tinggi; pilih berdasarkan biaya kesalahan/target FPR dan validasi independen. P95 dari 50 normal hanya estimasi tail yang kasar. Tambah sampel kalibrasi representatif dan evaluasi ulang pada test baru.

#### 8. Analisis kesalahan

Pada DINOv2 bank maksimum, recall normal/defect: Gope 98,20/69,80%; USK 96,39/34,27%; WS 89,59/29,68%; j4ckdev 94,05/80,36%. Pada USK dan WS, P95 terlalu konservatif untuk mendeteksi banyak defect: model cenderung memprediksi normal, kebalikan dari bias defect Strong Augmentation. Contoh WS DINOv2 bank 200 draw 1: TN=869, FP=98, FN=500, TP=194; BA=58,91%. USK DINOv2 bank 200 draw 1: TN=841, FP=17, FN=224, TP=61; BA=59,71% meski AUROC=85,12%. Ini membuktikan adanya tradeoff ranking/decision, bukan bahwa threshold saja menyelesaikan masalah. AUROC WS sekitar 66–68% menunjukkan separasi skor memang terbatas. Perbedaan resolusi, definisi label, atau representasi fitur merupakan hipotesis, bukan hasil uji kausal file ini.

#### 9. Perbandingan terbatas dengan Strong Augmentation

Gunakan test_split (bukan cross_all) dari JSON Strong Augmentation. Jumlah test per dataset cocok, tetapi kecocokan ID dan grup antar eksperimen belum diaudit di laporan ini. PatchCore memakai normal target, Strong Augmentation dilatih dengan label Gope tanpa normal target untuk adaptasi; anggaran dan tujuan berbeda. Gope pada Strong Augmentation adalah in-domain. Tabel merupakan perbandingan deskriptif, bukan klaim superioritas.

| Dataset | StrongAug DINOv2 BA | PatchCore DINOv2 BA P95 (bank maksimum) |
| --- | --- | --- |
| Gope | 93,14 | 84,00 |
| USK | 60,91 | 65,33 |
| WS | 50,08 | 59,64 |
| j4ckdev | 57,44 | 87,20 |


#### 10. Jawaban RQ3 dan rekomendasi

Normal-only adaptation layak diuji apabila pengguna memiliki sejumlah contoh normal target tetapi tidak memiliki defect berlabel. Pada bank 25 + 50 held normal (asumsi terpisah), DINOv2 memberikan mean BA 67,60% dan AUROC 82,05%. Pada bank maksimum, mean BA 74,04% dan AUROC 85,46%; variasi lintas target besar. Gope dan j4ckdev lebih menjanjikan; USK memiliki ranking yang baik tetapi recall defect rendah; WS masih sulit bahkan dengan 200 contoh. Tidak ada minimum universal yang dapat direkomendasikan tanpa kriteria kelayakan operasional.

Langkah lanjutan: audit bank, kalibrasi dan test pada tingkat grup; periksa kode ekstraksi fitur dan scoring; gunakan data normal yang beragam dan bersih; tentukan target FPR/recall defect berdasarkan biaya kesalahan; pisahkan data kalibrasi dari test; laporkan anggaran normal total, memori dan waktu inferensi; bandingkan dengan few-shot dan zero-shot pada test yang sama dengan anggaran yang transparan. Gunakan confidence interval berbasis grup jika tersedia, bukan menganggap 90 konfigurasi sebagai 90 sampel independen. Tidak ada uji signifikansi yang dilakukan.

#### 11. Kesimpulan

PatchCore memberikan alternatif untuk target-domain adaptation tanpa contoh defect dalam bank. DINOv2 umumnya menghasilkan ranking yang lebih baik dibanding WRN50, tetapi bukan unggul pada semua kondisi BA. Penambahan bank sering membantu, tetapi manfaatnya tidak selalu monoton. Kinerja WS yang tetap terbatas dan recall defect rendah pada USK/WS menegaskan kebutuhan kalibrasi dan audit representasi fitur sebelum penerapan operasional. Hasil tidak membuktikan bahwa PatchCore menghilangkan dataset shift atau merupakan model terbaik secara universal.

#### 12. Lampiran: hasil setiap konfigurasi

Threshold menggunakan skor mentah masing-masing backbone, tidak dapat dibandingkan langsung antara backbone. TN/FP/FN/TP mengacu pada label defect sebagai positif. Semua metrik dalam persen.

| Backbone | Target | Draw | Bank | AUROC | AP | P95 threshold | BA | Macro-F1 | TN | FP | FN | TP | BA P90 | BA P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dinov2_b14 | Gope | 1 | 25 | 88,34 | 97,65 | 42.37894 | 72,63 | 53,70 | 33 | 4 | 112 | 143 | 74,99 | 58,06 |
| dinov2_b14 | Gope | 1 | 50 | 88,55 | 97,43 | 41.41927 | 75,55 | 56,35 | 34 | 3 | 104 | 151 | 80,87 | 61,98 |
| dinov2_b14 | Gope | 1 | 100 | 95,09 | 99,32 | 40.33509 | 77,84 | 55,55 | 37 | 0 | 113 | 142 | 83,53 | 72,75 |
| dinov2_b14 | Gope | 1 | 129 | 94,76 | 99,27 | 39.02183 | 83,92 | 64,14 | 37 | 0 | 82 | 173 | 89,65 | 75,69 |
| dinov2_b14 | Gope | 2 | 25 | 86,73 | 97,49 | 42.56385 | 77,30 | 57,43 | 35 | 2 | 102 | 153 | 80,85 | 72,79 |
| dinov2_b14 | Gope | 2 | 50 | 84,90 | 96,87 | 39.61391 | 78,97 | 66,60 | 30 | 7 | 59 | 196 | 79,95 | 74,97 |
| dinov2_b14 | Gope | 2 | 100 | 92,89 | 98,96 | 38.66251 | 83,99 | 68,68 | 34 | 3 | 61 | 194 | 86,01 | 79,80 |
| dinov2_b14 | Gope | 2 | 129 | 95,07 | 99,32 | 38.11415 | 89,83 | 75,57 | 36 | 1 | 45 | 210 | 91,59 | 81,37 |
| dinov2_b14 | Gope | 3 | 25 | 89,35 | 98,13 | 45.26448 | 61,37 | 32,18 | 37 | 0 | 197 | 58 | 71,02 | 59,22 |
| dinov2_b14 | Gope | 3 | 50 | 92,74 | 98,88 | 42.67518 | 72,75 | 48,64 | 37 | 0 | 139 | 116 | 75,69 | 67,84 |
| dinov2_b14 | Gope | 3 | 100 | 93,84 | 99,06 | 39.85232 | 80,81 | 61,00 | 36 | 1 | 91 | 164 | 81,79 | 75,51 |
| dinov2_b14 | Gope | 3 | 129 | 93,63 | 99,01 | 39.72455 | 78,26 | 57,44 | 36 | 1 | 104 | 151 | 80,22 | 75,32 |
| dinov2_b14 | j4ckdev | 1 | 25 | 90,50 | 94,68 | 42.02412 | 83,93 | 82,11 | 24 | 4 | 10 | 46 | 83,93 | 81,25 |
| dinov2_b14 | j4ckdev | 1 | 50 | 90,37 | 94,43 | 41.40765 | 82,14 | 79,81 | 24 | 4 | 12 | 44 | 82,14 | 75,00 |
| dinov2_b14 | j4ckdev | 1 | 89 | 93,88 | 96,58 | 40.15783 | 85,71 | 82,53 | 26 | 2 | 12 | 44 | 84,82 | 78,57 |
| dinov2_b14 | j4ckdev | 2 | 25 | 94,96 | 97,17 | 42.68163 | 82,14 | 77,96 | 26 | 2 | 16 | 40 | 83,04 | 75,89 |
| dinov2_b14 | j4ckdev | 2 | 50 | 94,39 | 97,03 | 42.48251 | 77,68 | 71,28 | 27 | 1 | 23 | 33 | 84,82 | 76,79 |
| dinov2_b14 | j4ckdev | 2 | 89 | 94,90 | 97,13 | 40.02746 | 86,61 | 82,71 | 27 | 1 | 13 | 43 | 85,71 | 75,00 |
| dinov2_b14 | j4ckdev | 3 | 25 | 90,82 | 94,90 | 43.31743 | 78,57 | 74,39 | 25 | 3 | 18 | 38 | 83,04 | 66,96 |
| dinov2_b14 | j4ckdev | 3 | 50 | 94,32 | 96,99 | 41.25889 | 87,50 | 83,86 | 27 | 1 | 12 | 44 | 88,39 | 72,32 |
| dinov2_b14 | j4ckdev | 3 | 89 | 95,09 | 97,24 | 39.00472 | 89,29 | 87,22 | 26 | 2 | 8 | 48 | 86,61 | 78,57 |
| dinov2_b14 | USK | 1 | 25 | 78,70 | 54,34 | 43.37015 | 61,12 | 62,43 | 802 | 56 | 203 | 82 | 64,17 | 58,31 |
| dinov2_b14 | USK | 1 | 50 | 83,43 | 62,35 | 42.07862 | 62,35 | 64,12 | 829 | 29 | 205 | 80 | 68,78 | 56,32 |
| dinov2_b14 | USK | 1 | 100 | 83,30 | 63,73 | 41.53548 | 59,77 | 60,64 | 839 | 19 | 223 | 62 | 68,49 | 56,20 |
| dinov2_b14 | USK | 1 | 200 | 85,12 | 66,73 | 40.50255 | 59,71 | 60,54 | 841 | 17 | 224 | 61 | 70,24 | 53,86 |
| dinov2_b14 | USK | 2 | 25 | 80,44 | 54,18 | 44.96990 | 53,86 | 51,29 | 843 | 15 | 258 | 27 | 69,91 | 50,35 |
| dinov2_b14 | USK | 2 | 50 | 81,10 | 57,37 | 43.50528 | 54,68 | 52,84 | 839 | 19 | 252 | 33 | 67,38 | 50,29 |
| dinov2_b14 | USK | 2 | 100 | 83,76 | 63,56 | 40.27693 | 64,45 | 66,71 | 826 | 32 | 192 | 93 | 67,90 | 50,29 |
| dinov2_b14 | USK | 2 | 200 | 85,42 | 68,18 | 39.07885 | 66,79 | 69,49 | 827 | 31 | 179 | 106 | 75,40 | 54,21 |
| dinov2_b14 | USK | 3 | 25 | 80,97 | 54,01 | 41.52430 | 65,86 | 67,40 | 778 | 80 | 168 | 117 | 66,74 | 64,05 |
| dinov2_b14 | USK | 3 | 50 | 82,84 | 59,31 | 40.33429 | 69,49 | 71,34 | 789 | 69 | 151 | 134 | 71,19 | 66,38 |
| dinov2_b14 | USK | 3 | 100 | 84,16 | 63,55 | 39.42792 | 68,72 | 71,06 | 806 | 52 | 161 | 124 | 72,12 | 66,97 |
| dinov2_b14 | USK | 3 | 200 | 85,60 | 67,63 | 38.41105 | 69,48 | 72,06 | 813 | 45 | 159 | 126 | 74,75 | 67,96 |
| dinov2_b14 | WS | 1 | 25 | 68,05 | 58,98 | 47.48460 | 59,96 | 58,58 | 853 | 114 | 474 | 220 | 63,11 | 56,13 |
| dinov2_b14 | WS | 1 | 50 | 66,50 | 58,34 | 45.83607 | 61,04 | 60,41 | 821 | 146 | 436 | 258 | 62,81 | 59,09 |
| dinov2_b14 | WS | 1 | 100 | 67,39 | 58,36 | 45.25456 | 59,99 | 58,71 | 848 | 119 | 470 | 224 | 62,64 | 59,00 |
| dinov2_b14 | WS | 1 | 200 | 66,52 | 57,88 | 44.86388 | 58,91 | 56,88 | 869 | 98 | 500 | 194 | 60,37 | 56,66 |
| dinov2_b14 | WS | 2 | 25 | 66,81 | 58,21 | 48.95505 | 56,70 | 52,32 | 914 | 53 | 563 | 131 | 60,43 | 51,41 |
| dinov2_b14 | WS | 2 | 50 | 68,29 | 59,46 | 48.29970 | 56,20 | 50,95 | 928 | 39 | 580 | 114 | 60,29 | 51,07 |
| dinov2_b14 | WS | 2 | 100 | 69,38 | 60,29 | 45.46131 | 60,23 | 58,87 | 857 | 110 | 473 | 221 | 62,21 | 52,22 |
| dinov2_b14 | WS | 2 | 200 | 68,03 | 59,85 | 44.16678 | 61,35 | 60,43 | 848 | 119 | 451 | 243 | 62,65 | 52,54 |
| dinov2_b14 | WS | 3 | 25 | 68,97 | 60,38 | 48.80940 | 57,76 | 54,15 | 908 | 59 | 544 | 150 | 61,21 | 52,87 |
| dinov2_b14 | WS | 3 | 50 | 68,32 | 59,19 | 47.28327 | 57,89 | 54,87 | 891 | 76 | 530 | 164 | 60,90 | 53,34 |
| dinov2_b14 | WS | 3 | 100 | 68,27 | 59,18 | 45.57270 | 60,23 | 58,65 | 868 | 99 | 481 | 213 | 61,17 | 54,29 |
| dinov2_b14 | WS | 3 | 200 | 67,45 | 58,93 | 45.08540 | 58,65 | 56,20 | 882 | 85 | 513 | 181 | 60,56 | 56,62 |
| wrn50 | Gope | 1 | 25 | 88,87 | 98,13 | 2.76994 | 69,63 | 45,77 | 36 | 1 | 148 | 107 | 79,48 | 61,18 |
| wrn50 | Gope | 1 | 50 | 90,65 | 98,57 | 2.69976 | 72,75 | 48,64 | 37 | 0 | 139 | 116 | 77,84 | 59,41 |
| wrn50 | Gope | 1 | 100 | 91,07 | 98,61 | 2.69682 | 69,22 | 43,78 | 37 | 0 | 157 | 98 | 75,90 | 64,71 |
| wrn50 | Gope | 1 | 129 | 91,23 | 98,68 | 2.63068 | 74,31 | 50,77 | 37 | 0 | 131 | 124 | 78,63 | 66,08 |
| wrn50 | Gope | 2 | 25 | 86,94 | 97,80 | 2.87225 | 63,33 | 35,23 | 37 | 0 | 187 | 68 | 79,89 | 58,82 |
| wrn50 | Gope | 2 | 50 | 85,74 | 97,48 | 2.67402 | 70,48 | 50,86 | 33 | 4 | 123 | 132 | 78,73 | 65,49 |
| wrn50 | Gope | 2 | 100 | 88,12 | 98,05 | 2.55732 | 80,43 | 61,82 | 35 | 2 | 86 | 169 | 77,27 | 68,63 |
| wrn50 | Gope | 2 | 129 | 89,90 | 98,39 | 2.55732 | 80,61 | 60,72 | 36 | 1 | 92 | 163 | 79,19 | 67,84 |
| wrn50 | Gope | 3 | 25 | 88,87 | 98,13 | 2.76382 | 72,77 | 50,01 | 36 | 1 | 132 | 123 | 74,59 | 67,06 |
| wrn50 | Gope | 3 | 50 | 88,52 | 97,94 | 2.73423 | 67,10 | 43,70 | 35 | 2 | 154 | 101 | 75,36 | 65,10 |
| wrn50 | Gope | 3 | 100 | 90,29 | 98,44 | 2.63631 | 75,10 | 51,83 | 37 | 0 | 127 | 128 | 81,63 | 67,45 |
| wrn50 | Gope | 3 | 129 | 90,19 | 98,43 | 2.63631 | 72,94 | 48,90 | 37 | 0 | 138 | 117 | 81,02 | 67,25 |
| wrn50 | j4ckdev | 1 | 25 | 86,73 | 93,02 | 2.69496 | 76,79 | 73,93 | 23 | 5 | 16 | 40 | 77,68 | 68,75 |
| wrn50 | j4ckdev | 1 | 50 | 86,48 | 92,69 | 2.63911 | 75,00 | 72,55 | 22 | 6 | 16 | 40 | 75,00 | 73,21 |
| wrn50 | j4ckdev | 1 | 89 | 90,62 | 95,15 | 2.45922 | 81,25 | 81,25 | 21 | 7 | 7 | 49 | 82,14 | 80,36 |
| wrn50 | j4ckdev | 2 | 25 | 83,86 | 91,08 | 2.79927 | 71,43 | 65,35 | 25 | 3 | 26 | 30 | 73,21 | 65,18 |
| wrn50 | j4ckdev | 2 | 50 | 88,65 | 94,14 | 2.70818 | 76,79 | 71,17 | 26 | 2 | 22 | 34 | 78,57 | 71,43 |
| wrn50 | j4ckdev | 2 | 89 | 90,88 | 95,13 | 2.65767 | 78,57 | 73,43 | 26 | 2 | 20 | 36 | 82,14 | 72,32 |
| wrn50 | j4ckdev | 3 | 25 | 79,02 | 85,97 | 2.76147 | 66,07 | 62,45 | 21 | 7 | 24 | 32 | 74,11 | 60,71 |
| wrn50 | j4ckdev | 3 | 50 | 84,57 | 91,54 | 2.67891 | 74,11 | 71,45 | 22 | 6 | 17 | 39 | 76,79 | 70,54 |
| wrn50 | j4ckdev | 3 | 89 | 91,01 | 95,49 | 2.46443 | 80,36 | 80,09 | 21 | 7 | 8 | 48 | 75,00 | 80,36 |
| wrn50 | USK | 1 | 25 | 78,60 | 60,70 | 2.93700 | 65,56 | 67,89 | 818 | 40 | 183 | 102 | 70,66 | 62,29 |
| wrn50 | USK | 1 | 50 | 78,81 | 60,46 | 2.85315 | 67,55 | 70,00 | 813 | 45 | 170 | 115 | 69,13 | 65,21 |
| wrn50 | USK | 1 | 100 | 78,95 | 61,27 | 2.78451 | 68,14 | 70,58 | 811 | 47 | 166 | 119 | 69,08 | 63,86 |
| wrn50 | USK | 1 | 200 | 80,37 | 62,35 | 2.75935 | 66,32 | 68,84 | 822 | 36 | 180 | 105 | 70,77 | 63,28 |
| wrn50 | USK | 2 | 25 | 77,05 | 56,88 | 2.88560 | 66,33 | 68,39 | 801 | 57 | 173 | 112 | 68,15 | 55,03 |
| wrn50 | USK | 2 | 50 | 79,10 | 61,20 | 2.81119 | 67,79 | 69,98 | 802 | 56 | 165 | 120 | 68,61 | 57,72 |
| wrn50 | USK | 2 | 100 | 79,76 | 61,25 | 2.79145 | 65,45 | 67,83 | 822 | 36 | 185 | 100 | 66,85 | 57,25 |
| wrn50 | USK | 2 | 200 | 80,90 | 63,60 | 2.72468 | 68,84 | 71,50 | 817 | 41 | 164 | 121 | 72,41 | 56,84 |
| wrn50 | USK | 3 | 25 | 77,23 | 57,58 | 2.94577 | 63,63 | 65,69 | 824 | 34 | 196 | 89 | 66,39 | 52,63 |
| wrn50 | USK | 3 | 50 | 78,26 | 60,62 | 2.93333 | 62,23 | 64,01 | 836 | 22 | 208 | 77 | 68,55 | 51,64 |
| wrn50 | USK | 3 | 100 | 79,59 | 62,96 | 2.79000 | 68,61 | 71,13 | 813 | 45 | 164 | 121 | 70,07 | 53,28 |
| wrn50 | USK | 3 | 200 | 81,01 | 64,76 | 2.77413 | 67,49 | 70,28 | 827 | 31 | 175 | 110 | 70,19 | 58,89 |
| wrn50 | WS | 1 | 25 | 62,53 | 51,65 | 3.17372 | 56,27 | 54,36 | 825 | 142 | 505 | 189 | 57,89 | 51,58 |
| wrn50 | WS | 1 | 50 | 65,66 | 55,20 | 3.07246 | 59,47 | 59,21 | 760 | 207 | 414 | 280 | 60,99 | 54,05 |
| wrn50 | WS | 1 | 100 | 64,49 | 56,18 | 2.99912 | 59,13 | 58,23 | 812 | 155 | 456 | 238 | 59,24 | 55,06 |
| wrn50 | WS | 1 | 200 | 65,19 | 58,02 | 2.92012 | 60,49 | 60,22 | 777 | 190 | 412 | 282 | 60,81 | 59,09 |
| wrn50 | WS | 2 | 25 | 63,53 | 54,30 | 3.25471 | 52,09 | 43,87 | 928 | 39 | 637 | 57 | 55,68 | 51,24 |
| wrn50 | WS | 2 | 50 | 63,79 | 54,62 | 3.17307 | 52,88 | 45,69 | 921 | 46 | 621 | 73 | 55,60 | 50,97 |
| wrn50 | WS | 2 | 100 | 65,39 | 57,03 | 3.08339 | 54,92 | 50,00 | 902 | 65 | 579 | 115 | 58,16 | 53,92 |
| wrn50 | WS | 2 | 200 | 66,63 | 58,20 | 3.02101 | 55,61 | 51,43 | 893 | 74 | 563 | 131 | 59,52 | 52,44 |
| wrn50 | WS | 3 | 25 | 66,34 | 57,26 | 3.23810 | 54,79 | 49,05 | 919 | 48 | 593 | 101 | 57,36 | 52,25 |
| wrn50 | WS | 3 | 50 | 67,46 | 58,75 | 3.19876 | 53,97 | 46,45 | 942 | 25 | 621 | 73 | 58,44 | 52,77 |
| wrn50 | WS | 3 | 100 | 65,88 | 57,76 | 3.07722 | 56,74 | 52,46 | 912 | 55 | 561 | 133 | 60,33 | 54,22 |
| wrn50 | WS | 3 | 200 | 66,30 | 57,57 | 2.97136 | 58,78 | 57,04 | 854 | 113 | 491 | 203 | 60,26 | 55,57 |
