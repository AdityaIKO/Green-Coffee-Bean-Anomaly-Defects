"""Download fixed Roboflow dataset versions and log them in data/manifest.csv.

Usage: python src/prep/download_roboflow.py
The API key is read from .env and never printed or saved.
"""
import csv
import datetime as dt
import hashlib
import io
import json
import os
import pathlib
import time
import zipfile

import requests
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
KEY = os.environ.get("ROBOFLOW_API_KEY", "")
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"
FIELDS = [
    "dataset_id", "source", "url", "version", "format", "files_in_export", "augmentation",
    "preprocessing", "licence", "downloaded_on", "method", "local_path", "sha256", "notes",
]

# (dataset_id, workspace/project, version, format, notes)
TARGETS = [
    ("gope_coffeebean", "hira-lal-gope/coffeebean-dwr6t", 11, "coco",
     "Least-augmented version (v11, no augmentation; v10 has same counts). Defect classes only."),
    ("gope_gpbean", "hira-lal-gope/g_p_bean", 3, "coco",
     "Same Gope workspace; good and peaberry classes, no augmentation."),
    ("ws_green_beans", "ws-kfoki/green_beans-9dpn9", 1, "coco",
     "Only version; train split has 3 augmented copies per source (flip, rotate 15). Dedupe by source name."),
    ("ws_coffee_grade", "ws-kfoki/coffee-grade-h3okf", 1, "coco",
     "Candidate. Only version; augmented (flip, rotate, brightness). Dedupe by source name."),
    ("amadea_specialty", "vania-amadea-bjyua/defects-in-specialty-grade-green-arabica-coffee", 6, "coco",
     "Grade set, no augmentation or preprocessing. Only defect beans are boxed."),
    ("amadea_premium", "vania-amadea-bjyua/defects-in-premium-grade-green-arabica-coffee", 2, "coco",
     "Grade set, no augmentation; auto-orient only."),
    ("amadea_exchange", "vania-amadea-bjyua/defects-in-exchange-grade-green-arabica-coffee", 2, "coco",
     "Grade set, no augmentation or preprocessing."),
    ("amadea_below", "vania-amadea-bjyua/defects-in-below-grade-green-arabica-coffee", 2, "coco",
     "Grade set, no augmentation or preprocessing."),
    ("amadea_off", "vania-amadea-bjyua/defects-in-off-grade-green-arabica-coffee", 1, "coco",
     "Grade set, no augmentation or preprocessing."),
    ("amadea_types", "vania-amadea-bjyua/defects-in-green-arabica-coffee-2", 2, "coco",
     "Small fine-grained set (broken, black, fungus, parchment), no augmentation."),
    ("himawan_sni", "nur-muhammad-himawan/arabica-green-coffee-bean-defect", 4, "coco",
     "Indonesian labels kopi-gelondong (coffee cherry) and biji cokelat (brown bean); v4 has no "
     "augmentation or preprocessing. Defect classes only."),
]


def scrub(s: str) -> str:
    return s.replace(KEY, "<KEY>") if KEY else s


def safe_extract(data: bytes, dest: pathlib.Path) -> int:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        for n in names:
            p = (dest / n).resolve()
            if not str(p).startswith(str(dest.resolve())):
                raise RuntimeError(f"unsafe path in zip: {n}")
        zf.extractall(dest)
    return sum(1 for n in names if not n.endswith("/"))


def read_manifest():
    if not MANIFEST.exists():
        return []
    with MANIFEST.open() as f:
        return list(csv.DictReader(f))


def write_manifest(rows):
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    if not KEY:
        raise SystemExit("ROBOFLOW_API_KEY missing in .env")
    rows = read_manifest()
    done = {r["dataset_id"] for r in rows}
    meta_dir = RAW / "_meta"
    for ds_id, slug, ver, fmt, notes in TARGETS:
        if ds_id in done:
            print(f"{ds_id}: already in manifest, skipped")
            continue
        meta = json.loads((meta_dir / f"{slug.replace('/', '__')}.json").read_text())
        vinfo = next(v for v in meta["versions"] if v["id"].endswith(f"/{ver}"))
        for _ in range(60):  # export may still be building (HTTP 202)
            r = requests.get(f"https://api.roboflow.com/{slug}/{ver}/{fmt}", params={"api_key": KEY}, timeout=120)
            if r.status_code != 202:
                break
            time.sleep(10)
        if r.status_code != 200:
            print(f"{ds_id}: export HTTP {r.status_code} {scrub(r.text)[:200]}")
            continue
        link = r.json()["export"]["link"]
        z = requests.get(link, timeout=1800)
        z.raise_for_status()
        dest = RAW / ds_id
        dest.mkdir(parents=True, exist_ok=True)
        (RAW / f"{ds_id}.zip").write_bytes(z.content)
        n = safe_extract(z.content, dest)
        rows.append({
            "dataset_id": ds_id,
            "source": "Roboflow Universe",
            "url": f"https://universe.roboflow.com/{slug}/dataset/{ver}",
            "version": ver,
            "format": fmt,
            "files_in_export": n,
            "augmentation": json.dumps(vinfo.get("augmentation", {})),
            "preprocessing": json.dumps(vinfo.get("preprocessing", {})),
            "licence": meta["project"].get("license", ""),
            "downloaded_on": dt.date.today().isoformat(),
            "method": "Roboflow REST export API",
            "local_path": f"data/raw/{ds_id}",
            "sha256": hashlib.sha256(z.content).hexdigest(),
            "notes": notes,
        })
        write_manifest(rows)
        print(f"{ds_id}: {n} files, {len(z.content) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
