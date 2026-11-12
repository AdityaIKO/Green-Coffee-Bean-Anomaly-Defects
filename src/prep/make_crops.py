"""Turn every dataset into 224x224 single-bean crops with shared labels and perceptual hashes.

Usage: python src/prep/make_crops.py [dataset ...]
Writes data/crops/<dataset>/<crop_id>.jpg and data/crops/index_<dataset>.csv.
Crops: bean box + 10% padding on each side, padded to a square with the photo's border colour.
"""
import csv
import json
import pathlib
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import imagehash
import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "crops"
SIZE = 224
PAD = 0.10
LM = yaml.safe_load((ROOT / "labelmap" / "label_map.yaml").read_text())
FINE = LM["fine_classes"]
FIELDS = ["crop_id", "dataset", "source_image", "published_split", "orig_label", "fine", "binary",
          "box_w", "box_h", "path", "phash", "dhash", "src_phash", "note"]


def visible(p: pathlib.Path) -> bool:
    return not p.name.startswith("._")


def map_label(ds_key, orig):
    return LM["datasets"][ds_key]["map"].get(orig)


def pick(labels):
    """Highest-priority fine label among several."""
    labels = [l for l in labels if l]
    return min(labels, key=lambda l: FINE[l]["priority"]) if labels else None


def border_colour(a):
    b = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(b, 0))


def square_crop(img, box, fill):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1 + 2 * PAD)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L, T = int(round(cx - side / 2)), int(round(cy - side / 2))
    S = int(round(side))
    canvas = Image.new("RGB", (S, S), fill)
    cl, ct = max(L, 0), max(T, 0)
    cr, cb = min(L + S, img.width), min(T + S, img.height)
    if cr > cl and cb > ct:
        canvas.paste(img.crop((cl, ct, cr, cb)), (cl - L, ct - T))
    return canvas.resize((SIZE, SIZE), Image.BICUBIC)


def otsu(x):
    hist, edges = np.histogram(x, bins=256)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return edges[np.nanargmax(sb)]


def fg_mask(a):
    """Foreground = pixels far from the border colour (works on plain light or black backgrounds)."""
    bg = np.array(border_colour(a), float)
    d = np.sqrt(((a.astype(float) - bg) ** 2).sum(-1))
    m = d > max(otsu(d), 25)
    return ndimage.binary_opening(ndimage.binary_fill_holes(m), iterations=2)


def save(img, ds, cid, meta, src_hash):
    path = OUT / ds / f"{cid}.jpg"
    img.save(path, quality=95)
    meta.update(crop_id=cid, dataset=ds, path=str(path.relative_to(ROOT)),
                phash=str(imagehash.phash(img)), dhash=str(imagehash.dhash(img)), src_phash=src_hash)
    return meta


# ---------- per-dataset workers (each handles one source image) ----------

def job_usk(p):
    img = Image.open(p).convert("RGB")
    sp, lab = p.parent.parent.name, p.parent.name
    fine = map_label("usk_coffee", lab)
    h = str(imagehash.phash(img))
    # published frames are loose (bean ~0.61 of the side); re-frame like every other dataset
    box, note = largest_object_box(img)
    out = square_crop(img, box, border_colour(np.asarray(img)))
    cid = f"usk_{sp}_{lab}_{p.stem}"
    return [save(out, "usk_coffee", cid, dict(source_image=f"{sp}/{lab}/{p.name}", published_split=sp, orig_label=lab,
                                              fine=fine, binary=FINE[fine]["binary"], box_w=box[2] - box[0],
                                              box_h=box[3] - box[1], note=note), h)]


def largest_object_box(img):
    a = np.asarray(img)
    m = fg_mask(a)
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        ys, xs = np.where(lab == int(np.argmax(sizes)) + 1)
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        if (box[2] - box[0]) * (box[3] - box[1]) >= 0.01 * img.width * img.height:
            return box, ""
    return (0, 0, img.width, img.height), "segmentation failed; whole image"


def job_gcb(row):
    p = RAW / "gcb_sca" / row["file"]
    img = Image.open(p).convert("RGB")
    a = np.asarray(img)
    m = fg_mask(a)
    lab, n = ndimage.label(m)
    note = ""
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        ys, xs = np.where(lab == k)
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        if (box[2] - box[0]) * (box[3] - box[1]) < 0.01 * img.width * img.height:
            box, note = (0, 0, img.width, img.height), "segmentation failed; whole image"
    else:
        box, note = (0, 0, img.width, img.height), "segmentation failed; whole image"
    fine = map_label("gcb_sca", row["label"])
    out = square_crop(img, box, border_colour(a))
    return [save(out, "gcb_sca", f"gcb_{row['image_id']}", dict(
        source_image=row["file"], published_split=row["split"], orig_label=row["label"], fine=fine,
        binary=FINE[fine]["binary"], box_w=box[2] - box[0], box_h=box[3] - box[1], note=note), str(imagehash.phash(img)))]


def job_gope(args):
    ds_raw, p, split, anns = args
    img = Image.open(p).convert("RGB")
    a = np.asarray(img)
    m = a.max(-1) > 12  # beans were pre-segmented onto pure black
    m = ndimage.binary_opening(ndimage.binary_fill_holes(m), iterations=2)
    lab, n = ndimage.label(m)
    rows, h = [], str(imagehash.phash(img))
    if not n:
        return rows
    objs = ndimage.find_objects(lab)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    for k, sl in enumerate(objs, start=1):
        if sizes[k - 1] < 0.003 * a.shape[0] * a.shape[1]:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        labels = []
        for name, (bx, by, bw, bh) in anns:
            cx, cy = int(bx + bw / 2), int(by + bh / 2)
            if 0 <= cy < lab.shape[0] and 0 <= cx < lab.shape[1] and lab[cy, cx] == k:
                labels.append(name)
            elif x0 <= cx < x1 and y0 <= cy < y1:
                labels.append(name)
        if not labels:
            continue  # bean with no annotation: label unknown, dropped
        fine = pick([map_label("gope", l) for l in labels])
        cid = f"gope_{ds_raw.split('_')[1]}_{re.sub(r'[^A-Za-z0-9]+', '_', p.stem)[:60]}_{k}"
        out = square_crop(img, (x0, y0, x1, y1), (0, 0, 0))
        rows.append(save(out, "gope", cid, dict(
            source_image=f"{ds_raw}/{p.name}", published_split=split, orig_label="|".join(sorted(set(labels))),
            fine=fine, binary=FINE[fine]["binary"], box_w=x1 - x0, box_h=y1 - y0,
            note="multi-label" if len(set(labels)) > 1 else ""), h))
    return rows


def job_boxes(args):
    ds, key, p, split, src, anns = args
    img = Image.open(p).convert("RGB")
    a = np.asarray(img)
    fill = border_colour(a)
    h = str(imagehash.phash(img))
    rows = []
    for i, (name, (bx, by, bw, bh)) in enumerate(anns):
        fine = map_label(key, name)
        if fine is None or bw < 4 or bh < 4:
            continue
        if bx <= 2 or by <= 2 or bx + bw >= img.width - 2 or by + bh >= img.height - 2:
            continue  # bean cut off by the photo edge
        out = square_crop(img, (bx, by, bx + bw, by + bh), fill)
        cid = f"{ds}_{re.sub(r'[^A-Za-z0-9]+', '_', src)[:120]}_{i}"
        rows.append(save(out, ds, cid, dict(source_image=src, published_split=split, orig_label=name, fine=fine,
                                            binary=FINE[fine]["binary"], box_w=round(bw), box_h=round(bh), note=""), h))
    return rows


def job_j4ck(p):
    img = Image.open(p).convert("RGB")
    a = np.asarray(img)
    m = fg_mask(a)
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    big = sizes[sizes > 0.0005 * m.size]
    med = np.median(big) if len(big) else 0
    fine = map_label("j4ckdev_colombia", p.stem)
    h = str(imagehash.phash(img))
    fill = border_colour(a)
    rows = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        s = sizes[k - 1]
        if s < 0.3 * med:
            continue
        note = "possible touching beans" if s > 1.8 * med else ""
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        out = square_crop(img, (x0, y0, x1, y1), fill)
        rows.append(save(out, "j4ckdev_colombia", f"j4ck_{p.stem}_{k}", dict(
            source_image=p.name, published_split="", orig_label=p.stem, fine=fine, binary=FINE[fine]["binary"],
            box_w=x1 - x0, box_h=y1 - y0, note=note), h))
    return rows


# ---------- job builders ----------

def coco_items(ds_raw):
    for js in sorted((RAW / ds_raw).rglob("_annotations.coco.json")):
        if not visible(js):
            continue
        j = json.loads(js.read_text())
        cats = {c["id"]: c["name"] for c in j["categories"]}
        anns = defaultdict(list)
        for a in j["annotations"]:
            anns[a["image_id"]].append((cats[a["category_id"]], a["bbox"]))
        for im in j["images"]:
            yield js.parent.name, js.parent / im["file_name"], anns.get(im["id"], [])


def source_name(fn):
    return re.sub(r"\.rf\.[0-9a-f]+\.\w+$", "", fn)


def build(ds):
    if ds == "usk_coffee":
        return job_usk, sorted(p for p in (RAW / "usk_coffee").rglob("*.jpg") if visible(p))
    if ds == "gcb_sca":
        with (RAW / "gcb_sca" / "labels.csv").open() as f:
            return job_gcb, list(csv.DictReader(f))
    if ds == "gope":
        jobs = [(d, p, sp, an) for d in ("gope_coffeebean", "gope_gpbean") for sp, p, an in coco_items(d)]
        return job_gope, jobs
    if ds == "ws_green_beans":
        best = {}
        for sp, p, an in coco_items("ws_green_beans"):
            src = source_name(p.name)
            rank = 0 if sp in ("valid", "test") else 1  # valid/test copies are not augmented
            if src not in best or rank < best[src][0]:
                best[src] = (rank, sp, p, an)
        splits = defaultdict(set)
        for sp, p, an in coco_items("ws_green_beans"):
            splits[source_name(p.name)].add(sp)
        jobs = [("ws_green_beans", "ws_green_beans", p, "|".join(sorted(splits[s])), s, an)
                for s, (_, sp, p, an) in sorted(best.items())]
        return job_boxes, jobs
    if ds == "himawan_sni":
        # camera file names repeat across shooting sessions (81 names, all different photos),
        # so the full exported name identifies a photo here; this set is not augmented
        jobs = [("himawan_sni", "himawan_sni", p, sp, p.stem, an) for sp, p, an in coco_items("himawan_sni")]
        return job_boxes, jobs
    if ds == "j4ckdev_colombia":
        return job_j4ck, sorted(p for p in (RAW / "j4ckdev_colombia").glob("*.jpg") if visible(p))
    raise SystemExit(f"unknown dataset {ds}")


def main(names):
    for ds in names:
        fn, jobs = build(ds)
        (OUT / ds).mkdir(parents=True, exist_ok=True)
        rows = []
        with ProcessPoolExecutor(max_workers=4) as ex:
            for r in ex.map(fn, jobs, chunksize=8):
                rows += r
        ids = [r["crop_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{ds}: {len(ids) - len(set(ids))} repeated crop ids; files would overwrite each other")
        with (OUT / f"index_{ds}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"{ds}: {len(jobs)} source items -> {len(rows)} crops", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["usk_coffee", "gcb_sca", "gope", "ws_green_beans", "j4ckdev_colombia", "himawan_sni"])
