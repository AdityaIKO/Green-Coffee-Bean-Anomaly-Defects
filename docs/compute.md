# Compute and storage

Measured on 2026-11-12.

## Laptop
| Item | Value |
| --- | --- |
| Machine | Apple M2, 8 GB unified memory, macOS (Darwin 24.6) |
| GPU | Apple MPS only; no CUDA |
| Internal disk free | 4.7 GB of 228 GB |
| Python | 3.12.3 (python.org framework build) in `.venv/` on the external drive |

Decision: training runs on Kaggle GPUs. Data prep, hashing, statistics, figures and writing run locally on CPU.
The 200-step timing per backbone will be measured on Kaggle (Gate G4).

## External drive
| Item | Value |
| --- | --- |
| Device | WD My Passport 25E1 (2.5-inch portable hard disk, spinning) |
| Volume | "Aditya IKO " (trailing space), exFAT, 931 GB, 417 GB free |
| Link | USB at 480 Mb/s (USB 2.0 speed), though the drive supports USB 3 |
| Sequential write | 39 MB/s (1 GB file) |
| Sequential read | 33 MB/s (1 GB file) |
| Small-file read | 67 files/s (1,600 USK JPGs of 8 KB) |

Downloads were running during the test, so these are lower bounds.

Consequences and mitigations:
- Reading many small crops is slow. Crops will be packed into a few large shard files (one per
  dataset and split) for training and for the Kaggle upload.
- Plugging the drive straight into a USB-C/USB 3 port with a USB 3 cable should give about
  3 to 4 times the throughput. Worth trying before data prep.
- exFAT: macOS writes `._*` sidecar files. They are git-ignored, skipped by every loader, and
  excluded from the release. Python 3.11.7 crashed on `._*.pth` files in the venv; Python 3.12.3
  ignores hidden `.pth` files, so the venv uses 3.12. `uv pip install` fails on some wheels
  because of the sidecars; `python -m pip install` works.

## GPU budget
To be updated at G4 from the measured 200-step timings.
