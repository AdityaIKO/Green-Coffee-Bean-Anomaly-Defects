# Overflow kernels for a second Kaggle account

Seven GPU kernels for a teammate to run. They need no output of any other kernel. There is no key or password in this
folder. Please do not add one.

| Kernel | What | Estimated GPU h |
|---|---|---|
| cs2-sf-lodo-s1, -s2, -s3 | pooled training without WS | 1.0 each, up to 2.6 each |
| cs2-sf-aug | strong augmentation, Gope | 0.35 |
| cs2-sf-patchcore | PatchCore, 4 targets | 0.57 |
| cs2-fac-masked | bean-only factor test, Gope | 0.62 |
| cs2-fac-bgonly | background-only factor test, Gope | 0.60 |

Total about 5.6 h with start-up, and up to about 10.3 h if pooled training does not stop early.

## Before you start
1. You must be in the Kaggle group `pmml-project`, and the dataset `coffee-shift-splits-v2` must be shared with it
   (`coffee-shift-crops` already is). Check that you can open both:
   - https://www.kaggle.com/datasets/adityawahyuwijanarko/coffee-shift-crops
   - https://www.kaggle.com/datasets/adityawahyuwijanarko/coffee-shift-splits-v2
2. Your account must be phone-verified (GPU and internet access).
3. Log in to the Kaggle CLI with **your own** account.

The images are private. Do not make the kernels or datasets public.

## Run
From this folder, with your own username:

    python set_owner.py <your-kaggle-username>
    kaggle kernels push -p cs2-sf-lodo-s1

Push one folder at a time. Kaggle runs at most 2 GPU kernels at once, and queued runs also hold a slot.

Each log must show these lines near the start. If not, stop and tell the author:

    v2 split for gope 2038 rows
    v2 split for ws_green_beans 18223 rows

## Send back
When a kernel ends with `ALL DONE`:

    kaggle kernels output <your-kaggle-username>/cs2-sf-lodo-s1 -p out/cs2-sf-lodo-s1

Send the `preds/` and `metrics/` folders and the log to the author. `ckpt/` is not needed. If you share the kernel
instead, share it as view only.
