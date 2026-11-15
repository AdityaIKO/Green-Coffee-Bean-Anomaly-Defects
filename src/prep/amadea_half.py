"""Half-resolution copies of the Amadea grade photos and their defect boxes, for the RQ4 field test.

Usage: python src/prep/amadea_half.py
Raw files are read only. Writes data/amadea_half/<grade>/<file>.jpg (2120 x 1192, JPEG q92) and
data/amadea_half/boxes.csv (grade, file, roboflow split, box in half-resolution pixels) and photos.csv.
"""
import csv
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data/amadea_half"
GRADES = ["specialty", "premium", "exchange", "below", "off"]


def one(args):
    grade, split, fn = args
    dst = OUT / grade / fn
    if not dst.exists():
        im = Image.open(ROOT / f"data/raw/amadea_{grade}/{split}/{fn}").convert("RGB")
        im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(dst, quality=92)
    return fn


def main():
    jobs, boxes, photos = [], [], []
    for g in GRADES:
        (OUT / g).mkdir(parents=True, exist_ok=True)
        for split in ("train", "valid", "test"):
            f = ROOT / f"data/raw/amadea_{g}/{split}/_annotations.coco.json"
            if not f.exists():
                continue
            d = json.load(open(f))
            for im in d["images"]:
                if im["file_name"].startswith("._"):
                    continue
                jobs.append((g, split, im["file_name"]))
                photos.append({"grade": g, "split": split, "file": im["file_name"]})
                for a in d["annotations"]:
                    if a["image_id"] == im["id"]:
                        x, y, w, h = a["bbox"]
                        boxes.append({"grade": g, "split": split, "file": im["file_name"],
                                      "x": round(x / 2, 1), "y": round(y / 2, 1), "w": round(w / 2, 1), "h": round(h / 2, 1)})
    with ThreadPoolExecutor(4) as ex:
        n = sum(1 for _ in ex.map(one, jobs))
    for name, rows in (("boxes.csv", boxes), ("photos.csv", photos)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(n, "photos,", len(boxes), "boxes")


if __name__ == "__main__":
    main()
