"""Download a Roboflow classification project that has no exported version.

Lists every image with the search API, saves the original file, and writes
labels.csv (image_id, file, split, label). Appends one row to data/manifest.csv.

Usage: python src/prep/download_roboflow_images.py
The API key is read from .env and never printed or saved.
"""
import csv
import datetime as dt
import hashlib
import json
import os
import pathlib
import re

import requests
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
KEY = os.environ.get("ROBOFLOW_API_KEY", "")
API = "https://api.roboflow.com"

DS_ID = "gcb_sca"
SLUG = "green-coffee-bean-defects/gcb-defect-detection"
DEST = ROOT / "data" / "raw" / DS_ID
MANIFEST = ROOT / "data" / "manifest.csv"


def list_images():
    out, offset = [], 0
    while True:
        r = requests.post(f"{API}/{SLUG}/search", params={"api_key": KEY}, timeout=120,
                          json={"limit": 250, "offset": offset, "fields": ["id", "name", "split", "owner"]})
        r.raise_for_status()
        page = r.json()
        out += page["results"]
        offset += len(page["results"])
        if not page["results"] or offset >= page["total"]:
            return out


def main():
    if not KEY:
        raise SystemExit("ROBOFLOW_API_KEY missing in .env")
    images = list_images()
    DEST.mkdir(parents=True, exist_ok=True)
    rows, digest = [], hashlib.sha256()
    for im in sorted(images, key=lambda x: x["id"]):
        d = requests.get(f"{API}/{SLUG}/images/{im['id']}", params={"api_key": KEY}, timeout=120).json()["image"]
        labels = d.get("labels") or []
        label = labels[0] if len(labels) == 1 else "|".join(labels)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", im["name"])
        rel = pathlib.Path(im["split"]) / re.sub(r"[^A-Za-z0-9]+", "_", label) / f"{im['id']}_{safe}"
        path = DEST / rel
        if not path.exists():
            blob = requests.get(d["urls"]["original"], timeout=120)
            blob.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob.content)
        digest.update(path.read_bytes())
        rows.append({"image_id": im["id"], "file": str(rel), "split": im["split"], "label": label,
                     "original_name": im["name"]})
    with (DEST / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = json.loads((ROOT / "data/raw/_meta" / f"{SLUG.replace('/', '__')}.json").read_text())["project"]
    with MANIFEST.open() as f:
        mrows = list(csv.DictReader(f))
        fields = list(mrows[0].keys())
    mrows = [r for r in mrows if r["dataset_id"] != DS_ID]
    mrows.append({
        "dataset_id": DS_ID, "source": "Roboflow Universe", "url": f"https://universe.roboflow.com/{SLUG}",
        "version": f"no version exported; project state updated {dt.date.fromtimestamp(meta['updated'])}",
        "format": "original JPG per image + labels.csv", "files_in_export": len(rows),
        "augmentation": "{}", "preprocessing": "{} (originals, not the 640 px resize)",
        "licence": meta.get("license", ""), "downloaded_on": dt.date.today().isoformat(),
        "method": "Roboflow search + image API, original files", "local_path": f"data/raw/{DS_ID}",
        "sha256": digest.hexdigest() + " (over all images in id order)",
        "notes": "Single-bean classification set, 17 SCA classes, 500x500 originals.",
    })
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(mrows)
    print(f"{DS_ID}: {len(rows)} images")


if __name__ == "__main__":
    main()
