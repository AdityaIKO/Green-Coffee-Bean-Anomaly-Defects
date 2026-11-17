"""Standalone Kaggle scheduler (week of 2026-11-14). Runs detached from any interactive session.

Jobs come from kaggle/jobs.txt, re-read every loop, so jobs can be appended while it runs.
Line format: "<slug> <est_gpu_h> <expected_metrics>"  (expected 0 = require "ALL DONE" in the log).
A line "END" means: stop once everything above it is finished or cannot fit.
Rules (author): priority = file order; push only if now + 1.3 x est + 5 min <= DEADLINE and 1.3 x est fits in
quota left minus the remaining estimate of running jobs; retry a failed job once, then log it and move on;
download metrics, preds, emb, figures and the log; commit each finished job; never push to GitHub.
Progress goes to _private/kaggle_queue.md and a section at the top of _private/STATUS.md.
Run: nohup caffeinate -i .venv/bin/python kaggle/scheduler.py > _private/scheduler_stdout.txt 2>&1 &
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
DEADLINE = dt.datetime(2026, 11, 21, 6, 45, tzinfo=WIB)
SAFETY, SLOTS = 1.3, 2
JOBS = ROOT / "kaggle/jobs.txt"
LOG = ROOT / "_private/kaggle_queue.md"
KG = "source env/activate.sh >/dev/null 2>&1; kaggle"


def now():
    return dt.datetime.now(WIB)


def sh(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=ROOT, executable="/bin/bash")
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def log(msg):
    line = f"- {now():%m-%d %H:%M} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def read_jobs():
    jobs, end = [], False
    for ln in JOBS.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln == "END":
            end = True
            break
        p = ln.split()
        jobs.append((p[0], float(p[1]), int(p[2]) if len(p) > 2 else 0))
    return jobs, end


def quota():
    m = re.search(r"GPU\s+([\d.]+)h\s+([\d.]+)h", sh(f"{KG} quota"))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def status(slug):
    out = sh(f"{KG} kernels status {OWNER}/{slug}").lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in out:
            return s
    return "unknown"


def download(slug, expected):
    d = ROOT / "results/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    sh(f"{KG} kernels output {OWNER}/{slug} -p 'results/runs/{slug}' -o "
       f"--file-pattern '(metrics/|preds/|emb/|figures/|\\.log$)'", timeout=3600)
    sh(f"find 'results/runs/{slug}' -name '._*' -delete")
    got = len(list((d / "metrics").glob("*.json"))) if (d / "metrics").exists() else 0
    if expected:
        return got, got >= expected
    logs = list(d.glob("*.log"))
    ok = bool(logs) and "ALL DONE" in logs[0].read_text(errors="ignore")
    return got, ok


def commit(msg):
    sh("find results -name '._*' -delete; git add results")
    sh(f"git commit -q -m {json.dumps(msg)}")


def write_status(state, final=False):
    used, left = quota()
    lines = [f"## Kaggle queue (auto, updated {now():%Y-%m-%d %H:%M} WIB{' - FINISHED' if final else ''})",
             f"- Quota: {used} h used, {left} h left; deadline for pushes {DEADLINE:%a %d %b %H:%M} WIB.",
             f"- Done ({len(state['done'])}): " + (", ".join(state["done"]) or "-"),
             f"- Running: " + (", ".join(state["running"]) or "-"),
             f"- Waiting: " + (", ".join(state["waiting"]) or "-"),
             f"- Failed twice: " + (", ".join(state["failed"]) or "none"),
             f"- Not run (no time or quota): " + (", ".join(state["skipped"]) or "none"),
             "- Log: _private/kaggle_queue.md", ""]
    st = ROOT / "_private/STATUS.md"
    t = st.read_text()
    t = re.sub(r"## Kaggle queue \(auto.*?(?=\n## |\Z)", "", t, flags=re.S)
    i = t.find("\n## ")
    t = t[:i + 1] + "\n".join(lines) + "\n" + t[i + 1:] if i >= 0 else t + "\n" + "\n".join(lines)
    st.write_text(t)


def main():
    log(f"scheduler start, deadline {DEADLINE:%d %b %H:%M}, quota {quota()}")
    running, attempts, done, failed, skipped = {}, {}, [], [], []
    last_status = 0
    while True:
        jobs, end = read_jobs()
        for slug in list(running):
            st = status(slug)
            r = running[slug]
            if st == "unknown":
                r["unknown"] = r.get("unknown", 0) + 1
                if r["unknown"] < 15:
                    continue
            elif st in ("running", "queued"):
                r["unknown"] = 0
                continue
            running.pop(slug)
            got, ok = download(slug, r["expected"])
            hrs = (now() - r["start"]).total_seconds() / 3600
            if st == "complete" and ok:
                done.append(slug)
                log(f"done {slug} ({got} metrics, {hrs:.2f} h)")
                commit(f"Kaggle run: {slug}")
            elif attempts.get(slug, 1) == 1:
                attempts[slug] = 2
                log(f"FAILED {slug} (status {st}, {got} metrics); will retry once")
            else:
                failed.append(slug)
                log(f"FAILED twice {slug} (status {st}, {got} metrics); moving on")
                commit(f"Kaggle run (failed, partial): {slug}")
        finished = set(done) | set(failed) | set(skipped)
        pending = [j for j in jobs if j[0] not in finished and j[0] not in running]
        used, left = quota()
        if left is not None:
            committed = sum(max(0.05, r["est"] - (now() - r["start"]).total_seconds() / 3600) for r in running.values())
            h_left = (DEADLINE - now()).total_seconds() / 3600
            for slug, est, exp in pending:
                if len(running) >= SLOTS:
                    break
                need = SAFETY * est
                if need + 5 / 60 > h_left or need > left - committed:
                    continue
                out = sh(f"{KG} kernels push -p 'kaggle/runs/{slug}' --accelerator NvidiaTeslaT4")
                if "successfully" in out.lower():
                    running[slug] = {"est": est, "expected": exp, "start": now()}
                    committed += est
                    log(f"pushed {slug} (attempt {attempts.get(slug, 1)}, est {est} h, quota left {left} h)")
                elif "maximum batch gpu session" in out.lower():
                    break
                elif attempts.get(slug, 1) == 1:
                    attempts[slug] = 2
                    log(f"push error {slug}: {out[-200:]}; will retry once")
                else:
                    failed.append(slug)
                    log(f"push failed twice {slug}: {out[-200:]}")
            if not running and end:
                pending = [j for j in jobs if j[0] not in set(done) | set(failed) | set(skipped)]
                if not pending:
                    break
                if all(SAFETY * e + 5 / 60 > h_left or SAFETY * e > left for _, e, _ in pending):
                    skipped += [s for s, _, _ in pending]
                    log(f"stopping: {len(pending)} job(s) do not fit")
                    break
        if time.time() - last_status > 600:
            write_status({"done": done, "running": list(running), "failed": failed, "skipped": skipped,
                          "waiting": [s for s, _, _ in pending if s not in running]})
            last_status = time.time()
        time.sleep(90)
    write_status({"done": done, "running": [], "failed": failed, "skipped": skipped, "waiting": []}, final=True)
    log("scheduler end")


if __name__ == "__main__":
    main()
