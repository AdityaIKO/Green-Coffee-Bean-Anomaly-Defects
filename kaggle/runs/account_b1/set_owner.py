"""Put your Kaggle username into the kernels in this folder.  Usage: python set_owner.py <your-kaggle-username>

It also checks that each kernel is private, uses a Tesla T4 and has both datasets attached. It needs no key.
"""
import json
import pathlib
import re
import sys

DATA = ["adityawahyuwijanarko/coffee-shift-crops", "adityawahyuwijanarko/coffee-shift-splits-v2"]
if len(sys.argv) != 2 or not re.fullmatch(r"[A-Za-z0-9-]{3,50}", sys.argv[1]) or sys.argv[1] == "YOUR-KAGGLE-USERNAME":
    sys.exit("Usage: python set_owner.py <your-kaggle-username>   (the name in your profile link; no key, no password)")
user = sys.argv[1].lower()
files = sorted(pathlib.Path(__file__).resolve().parent.glob("cs2-*/kernel-metadata.json"))
if not files:
    sys.exit("No kernel folders found. Unzip the whole package first.")
for f in files:
    m = json.loads(f.read_text(encoding="utf-8"))
    ok = m["is_private"] is True and m["enable_gpu"] is True and m["machine_shape"] == "NvidiaTeslaT4" and m["dataset_sources"] == DATA
    if not ok:
        sys.exit(f"{f.parent.name}: settings were changed. Unzip the package again.")
    m["id"] = f"{user}/{m['title']}"
    f.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print("ready:", m["id"])
