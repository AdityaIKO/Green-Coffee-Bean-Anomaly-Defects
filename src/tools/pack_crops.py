"""Pack data/crops into one zip per dataset for the private Kaggle dataset upload.

Usage: python src/tools/pack_crops.py <out_dir> [dataset ...]
Images are stored without recompression; index CSVs and split files are added.
Skips macOS sidecar files (._*).
"""
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
CROPS = ROOT / "data" / "crops"


def main(out_dir, only=()):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in CROPS.iterdir() if p.is_dir() and not p.name.startswith("._")):
        if only and d.name not in only:
            continue
        files = sorted(f for f in d.glob("*.jpg") if not f.name.startswith("._"))
        with zipfile.ZipFile(out / f"{d.name}.zip", "w", zipfile.ZIP_STORED) as z:
            for f in files:
                z.write(f, f"{d.name}/{f.name}")
        print(d.name, len(files))
    for f in list(CROPS.glob("index_*.csv")) + list((ROOT / "splits").glob("*.csv")):
        if not f.name.startswith("._"):
            (out / f.name).write_bytes(f.read_bytes())
    (out / "label_map.yaml").write_bytes((ROOT / "labelmap" / "label_map.yaml").read_bytes())


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2:]))
