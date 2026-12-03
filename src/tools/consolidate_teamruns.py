"""Consolidate T1/T2 run outputs into their correct task folders.

SAFE BY DEFAULT: runs in DRY-RUN mode (prints planned actions, changes nothing).
Pass --apply to actually move files.

What it does:
  1. Moves T2-D checkpoints (consistency_D__..._vlight_noise.pt) that are sitting in
     T1/outputs/<slug>/ into T2/outputs/t2-d-novj/ (where the matching run lives).
  2. Optionally removes duplicate run folders from the wrong tree after verifying they
     are byte-identical to the canonical copy.

Canonical layout target:
  results/teamruns/T1/outputs/  -> t1-a-bgcrop, t1-c-bgcrop, t1-d-bgcrop (+ historical pilot/smoke)
  results/teamruns/T2/outputs/  -> t2-c-novj, t2-d-novj
"""
import glob
import hashlib
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "teamruns")
APPLY = "--apply" in sys.argv

T1 = os.path.join(ROOT, "T1", "outputs")
T2 = os.path.join(ROOT, "T2", "outputs")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def act(msg):
    print(("[APPLY] " if APPLY else "[DRY]   ") + msg)


print(f"Mode: {'APPLY' if APPLY else 'DRY-RUN (pass --apply to change files)'}")
print(f"Root: {ROOT}\n")

# --- 1. Move misplaced T2-D checkpoints out of T1 tree into T2/t2-d-novj ---
print("== Step 1: relocate T2-D (.pt) checkpoints found under T1 ==")
t2d_pt_in_t1 = glob.glob(os.path.join(T1, "*", "consistency_D__resnet50__s*_vlight_noise.pt"))
print(f"  found {len(t2d_pt_in_t1)} T2-D checkpoint(s) inside T1 tree")
dest_dir = os.path.join(T2, "t2-d-novj")
for p in t2d_pt_in_t1:
    name = os.path.basename(p)
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest):
        same = md5(p) == md5(dest)
        act(f"skip (already in T2): {name} identical={same}")
        if same and APPLY:
            os.remove(p)
            print(f"          removed duplicate from T1: {name}")
        continue
    act(f"move {os.path.relpath(p, ROOT)}  ->  T2/t2-d-novj/{name}")
    if APPLY:
        os.makedirs(dest_dir, exist_ok=True)
        shutil.move(p, dest)

# --- 2. Report duplicate folders across trees ---
print("\n== Step 2: duplicate run folders across T1/T2 trees ==")
for slug in ["t1-a-bgcrop", "t1-c-bgcrop", "t1-d-bgcrop", "t2-c-novj", "t2-d-novj"]:
    da, db = os.path.join(T1, slug), os.path.join(T2, slug)
    if os.path.isdir(da) and os.path.isdir(db):
        fa = {f for f in os.listdir(da)}
        fb = {f for f in os.listdir(db)}
        if fa == fb and all(md5(os.path.join(da, f)) == md5(os.path.join(db, f)) for f in fa):
            print(f"  {slug}: IDENTICAL in both trees ({len(fa)} files) -> safe to remove one copy")
        else:
            print(f"  {slug}: differs or partial (T1={len(fa)}, T2={len(fb)}) -> inspect manually, NOT touched")

print("\nDone. Re-run with --apply to perform the moves above.")
