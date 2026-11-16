"""Detached companion to kaggle/scheduler.py (author instructions of 2026-11-16).

1. Smoke fix: at 01:10 WIB on 16 Nov, if cs-fs-smoke is still queued, delete it (author approved). If no job is
   pushed by the scheduler within 30 minutes, log it in STATUS and try once more (delete any of our kernels that
   is still queued), then wait another 30 minutes and log the outcome. Never asks; never stops the scheduler.
2. Every 10 minutes: when new results land (few-shot metrics, Grad-CAM figures, Amadea embeddings), rerun the CPU
   analyses (few-shot curves and 95% rule, Amadea field check, figures) and commit results and figures.
3. When the scheduler process has ended: final analyses, then a short summary at the top of _private/STATUS.md
   (RQ2 and RQ4 numbers, figures, failures, GPU hours). Never pushes to GitHub.
Run: nohup .venv/bin/python kaggle/watcher.py > _private/watcher_stdout.txt 2>&1 &
"""
import datetime as dt
import json
import pathlib
import re
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
OWNER = "adityawahyuwijanarko"
WIB = dt.timezone(dt.timedelta(hours=7))
SMOKE_AT = dt.datetime(2026, 11, 16, 1, 10, tzinfo=WIB)
QLOG = ROOT / "_private/kaggle_queue.md"
FAILED_ANALYSES = set()
KG = "source env/activate.sh >/dev/null 2>&1; kaggle"
PY = "source env/activate.sh >/dev/null 2>&1; python"


def now():
    return dt.datetime.now(WIB)


def sh(cmd, timeout=3600, rc=False):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=ROOT, executable="/bin/bash")
        out = (r.stdout + r.stderr).strip()
        return (r.returncode, out) if rc else out
    except subprocess.TimeoutExpired:
        return (-1, "TIMEOUT") if rc else "TIMEOUT"


def run_py(script_args, timeout):
    """Run an analysis script; a failure is logged and noted in STATUS, never hidden (author, 2026-11-16)."""
    code, out = sh(f"{PY} {script_args}", timeout, rc=True)
    if code != 0:
        tail = out.strip().splitlines()[-1][:200] if out.strip() else "no output"
        log(f"ANALYSIS FAILED: {script_args} (exit {code}): {tail}")
        status_note(f"Analysis script failed: {script_args} (exit {code}): {tail}")
        FAILED_ANALYSES.add(script_args)
    return out


def log(msg):
    line = f"- {now():%m-%d %H:%M} [watcher] {msg}"
    print(line, flush=True)
    with open(QLOG, "a") as f:
        f.write(line + "\n")


def status_note(msg):
    """Append a dated line to a 'Kaggle notes' section near the top of STATUS."""
    st = ROOT / "_private/STATUS.md"
    t = st.read_text()
    head = "## Kaggle notes (watcher)"
    line = f"- {now():%Y-%m-%d %H:%M} {msg}"
    if head in t:
        t = t.replace(head, head + "\n" + line, 1)
    else:
        i = t.find("\n## ")
        t = t[:i + 1] + head + "\n" + line + "\n\n" + t[i + 1:]
    st.write_text(t)


def kstatus(slug):
    out = sh(f"{KG} kernels status {OWNER}/{slug}").lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in out:
            return s
    return "unknown"


def pushed_since(t0):
    for ln in QLOG.read_text().splitlines():
        m = re.match(r"- (\d\d)-(\d\d) (\d\d):(\d\d) pushed ", ln)
        if m:
            t = dt.datetime(2026, int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), tzinfo=WIB)
            if t >= t0.replace(second=0, microsecond=0):
                return True
    return False


def scheduler_alive():
    # full-command match: only the scheduler itself (python or its caffeinate wrapper), not shells that mention it
    return bool(sh("pgrep -fx '(.*[Pp]ython|caffeinate -i \\S+) kaggle/scheduler.py'").strip())


def our_queued():
    jobs = [ln.split()[0] for ln in (ROOT / "kaggle/jobs.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#") and ln.strip() != "END"]
    return [j for j in jobs if kstatus(j) == "queued"]


def smoke_fix():
    if now() > SMOKE_AT + dt.timedelta(hours=1):
        return
    while now() < SMOKE_AT:
        time.sleep(60)
    st = kstatus("cs-fs-smoke")
    if st != "queued":
        log(f"01:10 check: cs-fs-smoke status {st}; nothing deleted")
        return
    for attempt in (1, 2):
        targets = ["cs-fs-smoke"] if attempt == 1 else our_queued()
        t0 = now()
        for k in targets:
            out = sh(f"{KG} kernels delete {OWNER}/{k} -y")
            log(f"deleted queued kernel {k} (attempt {attempt}): {out[-120:]}")
        status_note(f"Deleted queued kernel(s) {targets} to free the GPU slots (attempt {attempt}).")
        deadline = t0 + dt.timedelta(minutes=30)
        while now() < deadline:
            if pushed_since(t0):
                status_note(f"GPU slots freed: the scheduler pushed a job within 30 min of attempt {attempt}.")
                log("slots freed")
                return
            time.sleep(120)
        status_note(f"GPU slots NOT freed 30 min after attempt {attempt}" + ("; trying once more." if attempt == 1 else
                    "; giving up on this fix. The scheduler keeps retrying pushes until 21 Nov 06:45."))
        log(f"slots not freed after attempt {attempt}")


def signature():
    sig = []
    for d in sorted((ROOT / "results/runs").glob("cs-fs-*")) + [ROOT / "results/runs/cs-gradcam", ROOT / "results/runs/cs-amadea-embed"]:
        if d.exists():
            sig.append((d.name, len(list(d.rglob("*.json"))), len(list(d.rglob("*.png"))), len(list(d.rglob("*.npz")))))
    return tuple(sig)


def analyses():
    out = []
    out.append(run_py("src/eval/fewshot_rule.py binary", 3600))
    out.append(run_py("src/eval/fewshot_rule.py fine", 3600))
    if (ROOT / "results/runs/cs-amadea-embed/emb/amadea_tiles.csv").exists():
        out.append(run_py("src/conformal/amadea_field.py", 3600))
    out.append(run_py("src/figures/make_figures.py", 1800))
    sh("find results paper -name '._*' -delete; git add results paper/figures")
    sh(f"git commit -q -m {json.dumps('Analyses updated with new Kaggle results')}")
    return out


def summary():
    import pandas as pd
    L = [f"## Week 2b queue summary: fine-grained few-shot Swin-T and ResNet-50 (watcher, {now():%Y-%m-%d %H:%M} WIB)"]
    q = sh(f"{KG} quota")
    m = re.search(r"GPU\s+([\d.]+)h\s+([\d.]+)h", q)
    L.append(f"- GPU hours used this week: {m.group(1) if m else '?'} of 30 (left {m.group(2) if m else '?'}).")
    text = QLOG.read_text()
    fails = sorted(set(re.findall(r"FAILED twice (\S+)", text)) | set(re.findall(r"push failed twice (\S+)", text)))
    L.append("- Kaggle jobs failed after one retry: " + (", ".join(fails) or "none") + ".")
    L.append("- Analysis scripts that failed: " + (", ".join(sorted(FAILED_ANALYSES)) or "none") + ".")
    if (ROOT / "results/fewshot/rq2_table.md").exists():
        L.append("- RQ2 table with bootstrap 95% CIs: results/fewshot/rq2_table.md")
    sk = re.findall(r"stopping: (\d+) job", text)
    if sk:
        L.append(f"- Not run (no time or quota): {sk[-1]} job(s); see _private/kaggle_queue.md.")
    try:
        for task in ("binary", "fine"):
            S = pd.read_csv(ROOT / f"results/fewshot/rule_{task}_summary.csv")
            C = pd.read_csv(ROOT / f"results/fewshot/curve_{task}.csv")
            parts = []
            for _, r in S.iterrows():
                cur = C[C.backbone == r.backbone].set_index("k").score
                parts.append(f"{r.backbone}: median k95 {r.median_k95}, reached in {100 * r.share_reached:.0f}% of pairs, "
                             f"score k0 {cur.get(0, float('nan')):.3f} -> k50 {cur.get(50, float('nan')):.3f} -> k200 {cur.get(200, float('nan')):.3f}")
            L.append(f"- RQ2 {task} (labelled beans per class to reach 95% of in-dataset; {'chance-corrected' if task == 'fine' else 'balanced accuracy'}): "
                     + "; ".join(parts) + ".")
    except Exception as e:
        L.append(f"- RQ2 summary failed: {e!r}")
    try:
        B = pd.read_csv(ROOT / "results/conformal/batch_grading_summary.csv")
        g = B.groupby(["setting", "k"])[["coverage", "grade_coverage", "grade_set_size"]].agg(["min", "max"]).round(2)
        L.append("- RQ4 simulated lots (coverage min-max over backbones): " + "; ".join(
            f"{s} k={k}: coverage {r[('coverage', 'min')]}-{r[('coverage', 'max')]}, grade covered {r[('grade_coverage', 'min')]}-{r[('grade_coverage', 'max')]}"
            for (s, k), r in g.iterrows()) + ".")
    except Exception as e:
        L.append(f"- RQ4 simulated summary failed: {e!r}")
    try:
        P = pd.read_csv(ROOT / "results/conformal/amadea_probe.csv")
        Cf = pd.read_csv(ROOT / "results/conformal/amadea_conformal.csv")
        L.append("- RQ4 Amadea field check: " + "; ".join(
            f"{r.backbone}: tile AUROC {r.tile_auroc:.3f}, Spearman share vs grade {r.spearman_share_vs_grade:.2f}"
            for _, r in P.dropna(subset=["tile_auroc"]).iterrows()) + "; grade sets: " + "; ".join(
            f"{r.predictor}: coverage {r.coverage_mean:.2f}, {r.set_size_mean:.2f} grades, point acc {r.point_acc_mean:.2f}"
            for _, r in Cf.iterrows()) + ".")
    except Exception as e:
        L.append(f"- RQ4 Amadea: not available ({e.__class__.__name__}).")
    figs = sorted(p.name for p in (ROOT / "paper/figures").glob("fig_*.png"))
    L.append("- Figures in paper/figures: " + ", ".join(figs) + ".")
    L.append("- Nothing pushed to GitHub. Logs: _private/kaggle_queue.md.")
    st = ROOT / "_private/STATUS.md"
    t = st.read_text()
    i = t.find("\n## ")
    st.write_text(t[:i + 1] + "\n".join(L) + "\n\n" + t[i + 1:])


def main():
    log("watcher start")
    smoke_fix()
    last = None
    while True:
        sig = signature()
        alive = scheduler_alive()
        if sig != last:
            log(f"new results ({len(sig)} result folders); running analyses")
            analyses()
            last = sig
        if not alive:
            log("scheduler finished; final analyses and summary")
            analyses()
            summary()
            sh("git add results paper/figures; git commit -q -m 'Final analyses for the week 2 queue'")
            log("watcher end")
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
