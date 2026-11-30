"""Put your Kaggle username into the kernel files in this folder.  Usage: python set_owner.py <your-kaggle-username>"""
import json
import pathlib
import re
import sys

user = sys.argv[1].strip()
assert re.fullmatch(r"[A-Za-z0-9_-]+", user), "give only your Kaggle username, no key"
for f in sorted(pathlib.Path(__file__).resolve().parent.glob("cs2-*/kernel-metadata.json")):
    m = json.loads(f.read_text())
    m["id"] = f"{user}/{m['title']}"
    f.write_text(json.dumps(m, indent=2))
    print(m["id"])
