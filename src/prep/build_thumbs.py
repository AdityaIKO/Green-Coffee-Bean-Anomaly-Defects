"""Cache 64x64 greyscale thumbnails of every crop (data/crops/_thumbs.npz) for duplicate verification."""
import csv
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
CROPS = ROOT / "data" / "crops"


def thumb(p):
    return np.asarray(Image.open(ROOT / p).convert("L").resize((64, 64), Image.BILINEAR), dtype=np.uint8)


def main():
    ids, paths = [], []
    for f in sorted(CROPS.glob("index_*.csv")):
        if f.name.startswith("._"):
            continue
        for r in csv.DictReader(f.open()):
            ids.append(r["crop_id"])
            paths.append(r["path"])
    cache = {}
    if (CROPS / "_thumbs.npz").exists():
        old = np.load(CROPS / "_thumbs.npz")
        cache = dict(zip(old["ids"].tolist(), old["thumbs"]))
    todo = [k for k, c in enumerate(ids) if c not in cache]
    with ThreadPoolExecutor(8) as ex:
        new = list(ex.map(thumb, [paths[k] for k in todo], chunksize=64))
    for k, t in zip(todo, new):
        cache[ids[k]] = t
    print("reused", len(ids) - len(todo), "new", len(todo))
    arr = np.stack([cache[c] for c in ids])
    np.savez(CROPS / "_thumbs.npz", ids=np.array(ids), thumbs=arr)
    print("thumbs", arr.shape)


if __name__ == "__main__":
    main()
