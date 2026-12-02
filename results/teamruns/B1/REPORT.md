> Pilihan ambang, subset evaluasi, dan penyajian metrik dalam laporan ini merupakan pilihan analisis pribadi penulis laporan. Angka resmi akan dihitung ulang dari keluaran mentah oleh pipeline bersama tim. Ambang P95 dari 50 biji normal belum diterapkan. Penanggung jawab analisis akan menghitung angka pooled dan ambang berbasis biji normal dari file preds.

# Laporan eksperimen B1 â€” Tiga seed

Dua belas JSON metrik dan dua belas CSV.GZ prediksi hasil ketiga seed telah tersedia dari ZIP output Kaggle yang diunduh pemilik akun. Masing-masing seed memuat keempat skenario sampai tahap penyimpanan hasil. Log ketiga seed sudah diperiksa dan memuat cuda: True serta ALL DONE. Empat ringkasan evaluasi pada setiap log konsisten dengan JSON metrik.

## Status dan kelengkapan

| Seed | Status hasil | Log akhir | Notebook |
| --- | --- | --- | --- |
| 1 | Done, empat pasangan output tervalidasi | Tersedia, ALL DONE terverifikasi | [Seed 1](https://www.kaggle.com/code/stsyakirah/cs2-sf-lodo-s1) |
| 2 | Done, empat pasangan output tervalidasi | Tersedia, ALL DONE terverifikasi | [Seed 2](https://www.kaggle.com/code/stsyakirah/cs2-sf-lodo-s2) |
| 3 | Done, empat pasangan output tervalidasi | Tersedia, ALL DONE terverifikasi | [Seed 3](https://www.kaggle.com/code/stsyakirah/cs2-sf-lodo-s3) |

## Metode

Setiap seed melakukan fine-tuning DINOv2 ViT-Base/14 untuk klasifikasi normal dan cacat pada empat konfigurasi leave-one-dataset-out. WS Green Beans dikeluarkan dari seluruh gabungan training dan validation. Hyperparameter berasal dari kode paket tim. Input adalah coffee-shift-crops dan coffee-shift-splits-v2 milik adityawahyuwijanarko.

| Target ditahan | Sumber train dan validation |
| --- | --- |
| USK Coffee | GOPE, J4ckdev Colombia |
| GOPE | USK Coffee, J4ckdev Colombia |
| WS Green Beans | USK Coffee, GOPE, J4ckdev Colombia |
| J4ckdev Colombia | USK Coffee, GOPE |

## Hasil per seed

Angka berikut disalin dari JSON keluaran kernel. Macro-F1 cross_all menggunakan seluruh crop target, sedangkan Macro-F1 test menggunakan bagian test target. Nilai dinyatakan dalam persen. Tabel ini menyajikan metrik individual tanpa memilih ambang tambahan atau menghitung angka pooled resmi.

| Seed | Target ditahan | Epoch | F1 validasi terbaik | Macro-F1 cross_all | Balanced accuracy cross_all | Macro-F1 test |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | GOPE | 7 | 95.94 | 69.76 | 85.07 | 71.32 |
| 1 | J4ckdev Colombia | 15 | 97.17 | 72.02 | 71.85 | 63.79 |
| 1 | USK Coffee | 15 | 97.06 | 58.39 | 71.92 | 58.05 |
| 1 | WS Green Beans | 15 | 97.23 | 44.48 | 56.73 | 43.90 |
| 2 | GOPE | 15 | 97.77 | 68.61 | 85.81 | 66.48 |
| 2 | J4ckdev Colombia | 15 | 97.47 | 70.90 | 71.20 | 61.01 |
| 2 | USK Coffee | 15 | 96.63 | 59.80 | 72.95 | 59.25 |
| 2 | WS Green Beans | 7 | 95.86 | 43.85 | 57.91 | 44.99 |
| 3 | GOPE | 13 | 97.34 | 73.69 | 85.95 | 73.84 |
| 3 | J4ckdev Colombia | 15 | 97.85 | 78.44 | 80.43 | 75.55 |
| 3 | USK Coffee | 13 | 95.73 | 61.58 | 73.39 | 60.69 |
| 3 | WS Green Beans | 15 | 97.58 | 38.96 | 55.36 | 44.69 |

Pada ketiga seed, Macro-F1 validasi sumber berada pada kisaran 95,73â€“97,85%. Pada target yang ditahan, Macro-F1 cross_all berada pada kisaran 58,39â€“61,58% untuk USK Coffee, 68,61â€“73,69% untuk GOPE, 70,90â€“78,44% untuk J4ckdev Colombia, dan 38,96â€“44,48% untuk WS Green Beans. Kinerja pada sumber baru lebih rendah daripada validasi sumber pada skenario ini. Hasil ini belum menetapkan penyebab penurunan atau manfaat pooling dibanding baseline sumber tunggal.

## Validasi keluaran mentah

Seluruh JSON berhasil diparse dan memiliki seed, backbone dinov2_b14, serta variant none yang sesuai. Seluruh CSV.GZ dibaca sampai akhir. Kolomnya crop_id, dataset, split, y, logit_0, dan logit_1. Label bernilai 0 atau 1, seluruh logit terbaca sebagai angka finite, dan tidak ditemukan duplikasi pasangan dataset dan crop_id dalam setiap file.

Untuk setiap seed, jumlah baris prediksi adalah 26.599 pada lodo-usk_coffee, 21.488 pada lodo-gope, 19.742 pada lodo-ws_green_beans, dan 20.240 pada lodo-j4ckdev_colombia. Jumlah ini konsisten antar-seed. Validasi ini memeriksa integritas berkas, tanpa menghitung ulang metrik pipeline resmi.

## Durasi dan kuota GPU

Jumlah train_s empat skenario pada masing-masing seed sebagai berikut. Nilai ini merupakan durasi yang dilaporkan kode, dan terpisah dari konsumsi kuota akun Kaggle.

| Seed | Total train_s | Menit |
| --- | ---: | ---: |
| 1 | 3895 | 64.92 |
| 2 | 3558 | 59.30 |
| 3 | 4494 | 74.90 |

Seed 1 mencatat ALL DONE sekitar 4.494 detik sejak eksekusi dimulai. Pembacaan kuota akun terakhir yang berhasil sebelum seed 2 dan 3 berjalan menunjukkan 3,74 jam digunakan dan 26,26 jam tersisa. Penggunaan akhir dan penggunaan individual kedua seed belum terverifikasi.

## Kegagalan dan penyerahan

Percobaan awal seed 1 berhenti sebelum training karena GPU tidak terdeteksi. Run berikutnya berhasil dengan cuda: True. Seed 2 dan 3 dikirim masing-masing sebagai versi 1 dengan konfigurasi privat Tesla T4, tanpa retry yang dilakukan dalam pekerjaan ini.

Unduhan otomatis dan pemeriksaan kuota sempat terblokir karena koneksi telemetri tambahan dari Kaggle CLI. ZIP hasil akhir kemudian diunduh pemilik akun melalui browser. Berkas metrics dan preds dipertahankan sesuai byte pada ZIP. Metadata tambahan __huggingface_repos__.json dikecualikan dari penyerahan sesuai daftar file yang diizinkan tim.

Kode dan metadata kernel ditempatkan di subfolder kernel masing-masing slug. Bobot model dan checkpoint dikecualikan. Ketiga log akhir tersedia. Konfirmasi Share ke grup pmml-project dengan Can view masih diperlukan. Visibilitas pada metadata ketiga kernel adalah Private. Akses grup belum terverifikasi karena kontrol browser gagal tersambung.

Penyerahan lokal berisi 12 JSON metrik, 12 CSV.GZ prediksi, tiga log, enam file kode dan metadata kernel, serta laporan ini. Daftar file dan ukuran diperiksa sebelum commit dan push. Batas individual adalah 50 MB dan total 200 MB.

Durasi hingga ALL DONE seed 2 adalah 4.031,3 detik (67,19 menit), dan seed 3 adalah 5.131,7 detik (85,53 menit). Ketiga seed memerlukan sekitar 3,79 jam waktu eksekusi jika dijumlahkan. Angka ini bukan konsumsi kuota GPU terukur. Log seed 2 dan 3 merupakan salinan teks halaman Kaggle yang disimpan pemilik akun. Peringatan HF Hub dan konversi HTML muncul, tetapi keempat skenario mencapai ALL DONE.
