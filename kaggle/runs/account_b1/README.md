# Kaggle kernels: account_b1

3 GPU kernels to run on **your own** Kaggle account. They do not need the output of any other kernel.
Total: about 3.2 GPU hours, and up to 8.0 if training does not stop early.

| Order | Kernel | What | GPU hours |
|---|---|---|---|
| 1 | `cs2-sf-lodo-s1` | Pooled training without WS, seed 1 | 1.1, up to 2.7 |
| 2 | `cs2-sf-lodo-s2` | Pooled training without WS, seed 2 | 1.1, up to 2.7 |
| 3 | `cs2-sf-lodo-s3` | Pooled training without WS, seed 3 | 1.1, up to 2.7 |

There is no key or password in this package. Please do not add one. The images are private: do not make a kernel or a
dataset public, and do not copy the images.

## 1. Before you start
1. Your Kaggle account must be phone-verified (needed for GPU and internet) and have enough GPU quota left.
2. You must be in the Kaggle group `pmml-project`. Open both datasets in your browser while logged in. If one does not
   open, stop and ask the author:
   - https://www.kaggle.com/datasets/adityawahyuwijanarko/coffee-shift-crops
   - https://www.kaggle.com/datasets/adityawahyuwijanarko/coffee-shift-splits-v2
3. Install the Kaggle command line tool and log in with your own account. These files were checked with version 2.2.5.

       pip install -U kaggle

## 2. Put in your username
Unzip the package, open a terminal in this folder, and run (use `python3` on a Mac):

    python set_owner.py <your-kaggle-username>

It prints one `ready:` line per kernel. Use the name in your profile link.

## 3. Push the first kernel only

    kaggle kernels push -p cs2-sf-lodo-s1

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

Loading the images takes about 4 minutes before the first `ep` line. Each kernel trains four pooled models. Near the start of each one, the log also shows a `pool lodo-...` line. No
pool may contain `ws_green_beans` crops. (The name `lodo-ws_green_beans` is fine: it means WS is left out.)

If a line is missing, the row counts differ, the loss is `nan`, or the kernel ends with an error: stop, do not push the
rest, and send the log to the author.

## 5. Push the rest

    kaggle kernels push -p cs2-sf-lodo-s2
    kaggle kernels push -p cs2-sf-lodo-s3

Kaggle runs at most 2 GPU kernels at once, and a queued kernel also holds a slot. Push the next one when a slot is free.
Push each kernel once. Do not edit the code.

## 6. When a kernel ends
1. The last line of our code in the log must be `ALL DONE`.
2. Share the kernel: on its page choose **Share**, keep it **Private**, add the group `pmml-project` as a collaborator
   with **Can view**, and save. If the group cannot be chosen there, add the user `adityawahyuwijanarko` with
   **Can view** and tell the author.
3. Tell the author that it is done. If the author asks for the files, download them and send `preds/`, `metrics/` (or
   the other result folders) and the log. `ckpt/` is not needed.

       kaggle kernels output <your-kaggle-username>/cs2-sf-lodo-s1 -p out/cs2-sf-lodo-s1
