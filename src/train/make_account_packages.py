"""Zip the overflow kernels of kaggle/account_b/ into two packages for teammates.

Usage: python src/train/make_account_packages.py
Writes results/final/resplit/account_b1.zip and account_b2.zip (kernel folders, set_owner.py, README.md). The zips hold
code only: no images, no data, no keys, no ._ files. Pushes nothing. The folders are read, not changed.
"""
import json
import pathlib
import re
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "kaggle/account_b"
OUT = ROOT / "results/final/resplit"
DATA = ["adityawahyuwijanarko/coffee-shift-crops", "adityawahyuwijanarko/coffee-shift-splits-v2"]
PACKS = {
    "account_b1": [("cs2-sf-lodo-s1", "Pooled training without WS, seed 1", "1.1, up to 2.7"),
                   ("cs2-sf-lodo-s2", "Pooled training without WS, seed 2", "1.1, up to 2.7"),
                   ("cs2-sf-lodo-s3", "Pooled training without WS, seed 3", "1.1, up to 2.7")],
    "account_b2": [("cs2-sf-aug", "Strong augmentation, Gope, 3 seeds", "0.4"),
                   ("cs2-sf-patchcore", "PatchCore, 4 targets (no training)", "0.6"),
                   ("cs2-fac-masked", "Bean-only images, Gope, 6 runs", "0.7"),
                   ("cs2-fac-bgonly", "Background-only images, Gope, 6 runs", "0.7")]}
TOTAL = {"account_b1": "about 3.2 GPU hours, and up to 8.0 if training does not stop early",
         "account_b2": "about 2.4 GPU hours, 2.9 with a 20% margin"}
EXTRA = {"account_b1": """Each kernel trains four pooled models. Near the start of each one, the log also shows a `pool lodo-...` line. No
pool may contain `ws_green_beans` crops. (The name `lodo-ws_green_beans` is fine: it means WS is left out.)""",
         "account_b2": """`cs2-sf-patchcore` does not train a model, so its log has no `ep` lines. It shows `done ... banks ...` lines instead.
The two `cs2-fac-*` kernels spend some minutes changing the images before the first `ep` line."""}

SET_OWNER = '''"""Put your Kaggle username into the kernels in this folder.  Usage: python set_owner.py <your-kaggle-username>

It also checks that each kernel is private, uses a Tesla T4 and has both datasets attached. It needs no key.
"""
import json
import pathlib
import re
import sys

DATA = %s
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
    f.write_text(json.dumps(m, indent=2) + "\\n", encoding="utf-8")
    print("ready:", m["id"])
''' % json.dumps(DATA)

README = """# Kaggle kernels: {name}

{n} GPU kernels to run on **your own** Kaggle account. They do not need the output of any other kernel.
Total: {total}.

| Order | Kernel | What | GPU hours |
|---|---|---|---|
{table}

There is no key or password in this package. Please do not add one. The images are private: do not make a kernel or a
dataset public, and do not copy the images.

## 1. Before you start
1. Your Kaggle account must be phone-verified (needed for GPU and internet) and have enough GPU quota left.
2. You must be in the Kaggle group `pmml-project`. Open both datasets in your browser while logged in. If one does not
   open, stop and ask the author:
   - https://www.kaggle.com/datasets/{d0}
   - https://www.kaggle.com/datasets/{d1}
3. Install the Kaggle command line tool and log in with your own account. These files were checked with version 2.2.5.

       pip install -U kaggle

## 2. Put in your username
Unzip the package, open a terminal in this folder, and run (use `python3` on a Mac):

    python set_owner.py <your-kaggle-username>

It prints one `ready:` line per kernel. Use the name in your profile link.

## 3. Push the first kernel only

    kaggle kernels push -p {first}

If the output says that a dataset source is not valid, cancel the run on Kaggle and tell the author.

Open the kernel page on Kaggle and check:
- **Private:** the kernel is private.
- **Accelerator:** GPU T4 (Tesla T4).
- **Input:** `coffee-shift-crops` and `coffee-shift-splits-v2` are both attached.

## 4. Check that it trains before you push the rest
A kernel may wait in the queue for hours. Wait until the log shows all of these:

    cuda: True
    v2 split for gope 2038 rows
    v2 split for ws_green_beans 18223 rows
    ... ep1 loss ... val F1 ...
    ... ep2 loss ... val F1 ...

Loading the images takes about 4 minutes before the first `ep` line. {extra}

If a line is missing, the row counts differ, the loss is `nan`, or the kernel ends with an error: stop, do not push the
rest, and send the log to the author.

## 5. Push the rest

{rest}

Kaggle runs at most 2 GPU kernels at once, and a queued kernel also holds a slot. Push the next one when a slot is free.
Push each kernel once. Do not edit the code.

## 6. When a kernel ends
1. The last line of our code in the log must be `ALL DONE`.
2. Share the kernel: on its page choose **Share**, keep it **Private**, add the group `pmml-project` as a collaborator
   with **Can view**, and save. If the group cannot be chosen there, add the user `adityawahyuwijanarko` with
   **Can view** and tell the author.
3. Tell the author that it is done. If the author asks for the files, download them and send `preds/`, `metrics/` (or
   the other result folders) and the log. `ckpt/` is not needed.

       kaggle kernels output <your-kaggle-username>/{first} -p out/{first}
"""

BAD = re.compile(r"(?i)api[_-]?key|password\s*[:=]|token\s*=|KAGGLE_KEY|ROBOFLOW|/Volumes/|/Users/|@gmail")


def main():
    for pack, ks in PACKS.items():
        names = [k for k, _, _ in ks]
        assert sorted(p.name for p in SRC.glob("cs2-*") if p.is_dir()) == sorted(k for v in PACKS.values() for k, _, _ in v)
        files = {"set_owner.py": SET_OWNER, "README.md": README.format(
            name=pack, n=len(ks), total=TOTAL[pack], d0=DATA[0], d1=DATA[1], first=names[0], extra=EXTRA[pack],
            table="\n".join(f"| {i} | `{k}` | {w} | {h} |" for i, (k, w, h) in enumerate(ks, 1)),
            rest="\n".join(f"    kaggle kernels push -p {k}" for k in names[1:]))}
        for k in names:
            m = json.loads((SRC / k / "kernel-metadata.json").read_text())
            assert m["id"] == f"YOUR_KAGGLE_USERNAME/{k}" and m["title"] == k and m["code_file"] == f"{k}.py", k
            assert m["is_private"] and m["enable_gpu"] and m["machine_shape"] == "NvidiaTeslaT4", k
            assert m["dataset_sources"] == DATA and not m["kernel_sources"], k
            code = (SRC / k / f"{k}.py").read_text()
            assert 'V2 = {"gope": 2038, "ws_green_beans": 18223}' in code, k
            files[f"{k}/{k}.py"] = code
            files[f"{k}/kernel-metadata.json"] = json.dumps(m, indent=2) + "\n"
        for f, t in files.items():
            assert not BAD.search(t), (f, BAD.search(t))
        with zipfile.ZipFile(OUT / f"{pack}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f, t in sorted(files.items()):
                z.writestr(zipfile.ZipInfo(f"{pack}/{f}", (2026, 11, 30, 0, 0, 0)), t, zipfile.ZIP_DEFLATED)
        print(pack, len(files), "files")


if __name__ == "__main__":
    main()
