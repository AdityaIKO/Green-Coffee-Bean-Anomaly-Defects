"""Query Roboflow project metadata (versions, augmentation, counts, licence).

Usage: python src/prep/roboflow_inspect.py workspace/project [workspace/project ...]
Writes one JSON per project to data/raw/_meta/ and prints a short summary.
The API key is read from .env and never printed or saved.
"""
import json
import os
import pathlib
import sys

import requests
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
KEY = os.environ.get("ROBOFLOW_API_KEY", "")
OUT = ROOT / "data" / "raw" / "_meta"


def scrub(text: str) -> str:
    return text.replace(KEY, "<KEY>") if KEY else text


def get(url: str):
    r = requests.get(url, params={"api_key": KEY}, timeout=60)
    return r.status_code, scrub(r.text)


def main(slugs):
    if not KEY:
        sys.exit("ROBOFLOW_API_KEY missing in .env")
    OUT.mkdir(parents=True, exist_ok=True)
    for slug in slugs:
        code, text = get(f"https://api.roboflow.com/{slug}")
        name = slug.replace("/", "__")
        (OUT / f"{name}.json").write_text(text)
        if code != 200:
            print(f"{slug}: HTTP {code} {text[:200]}")
            continue
        data = json.loads(text)
        proj = data.get("project", {})
        print(f"== {slug}")
        for k in ("name", "type", "images", "license", "annotation", "created", "updated"):
            if k in proj:
                print(f"  {k}: {proj[k]}")
        print(f"  classes: {proj.get('classes')}")
        for v in data.get("versions", []):
            vid = v.get("id", "").split("/")[-1]
            print(
                f"  v{vid}: images={v.get('images')} splits={v.get('splits')} "
                f"aug={json.dumps(v.get('augmentation', {}))[:160]} "
                f"pre={json.dumps(v.get('preprocessing', {}))[:160]}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
