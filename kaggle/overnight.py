"""Unattended Kaggle scheduler for the night of 2026-11-13 (author rules, _private/DECISIONS.md).

Two GPU slots. Jobs in priority order; a job is pushed only if
  now + SAFETY * est + 5 min <= 06:45 WIB  and  quota left - (remaining est of running jobs) >= SAFETY * est.
A job is done when its kernel completes and its metrics files are all downloaded. Failed jobs (error,
cancelled, or complete with missing metrics) are retried once, then logged as failed. Each finished job is
committed. At the end: analyses rerun, results committed, morning summary written to _private/STATUS.md.
Never pushes to GitHub. Run: caffeinate -i python kaggle/overnight.py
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
DEADLINE = dt.datetime(2026, 11, 14, 6, 45, tzinfo=WIB)
SAFETY = 1.3
SLOTS = 2
LOG = ROOT / "_private/overnight_log.md"

# (slug, estimated GPU hours from measured runtimes of the same job type)
ADOPT = [("cs-fac-border-s1", 0.55), ("cs-fac-border-s2", 0.55)]  # pushed at 19:37 and 19:43 by the old lanes
QUEUE = (
    # (a) factor tests, seeds 1-3, ResNet-50 and DINOv2-B
    [("cs-fac-border-s3", 0.55),
     ("cs-fac-bgonly-s2", 1.50), ("cs-fac-masked-s2", 1.66),
     ("cs-fac-bgonly-s3", 1.50), ("cs-fac-masked-s3", 1.66),
     ("cs-fac-degrade-train-s2", 0.66), ("cs-fac-degrade-train-s3", 0.66),
     ("cs-fac-degrade-test-s2", 0.52), ("cs-fac-degrade-test-s3", 0.52)]
    # (b) CNN binary retrains with fp32 validation
    + [(f"cs-bin-fp32-s{s}-{b}", e) for s in (1, 2, 3) for b, e in (("resnet50", 0.40), ("efficientnet-b0", 0.30))]
    # (c) fine-grained: seed 1 EffNet-B0 (never got a slot), then seed 2, then seed 3
    + [("cs-fine-s1-efficientnet-b0", 0.12)]
    + [(f"cs-fine-s{s}-{b}", e) for s in (2, 3)
       for b, e in (("dinov2-b14", 0.30), ("swin-t", 0.25), ("dinov2-s14", 0.15), ("resnet50", 0.15), ("efficientnet-b0", 0.12))]
)


def now():
    return dt.datetime.now(WIB)


def log(msg):
    line = f"- {now():%H:%M} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=ROOT,
                           executable="/bin/bash")
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


KG = "source env/activate.sh >/dev/null 2>&1; kaggle"


def quota_left():
    out = sh(f"{KG} quota")
    m = re.search(r"GPU\s+([\d.]+)h\s+([\d.]+)h", out)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def status(slug):
    out = sh(f"{KG} kernels status {OWNER}/{slug}").lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in out:
            return s
    return "unknown"


def expected(slug):
    if slug.startswith("cs-fac-degrade-test"):
        return 20
    return len(json.loads((ROOT / "kaggle/runs" / slug / "runs.json").read_text()))


def download(slug):
    d = ROOT / "results/runs" / slug
    d.mkdir(parents=True, exist_ok=True)
    sh(f"{KG} kernels output {OWNER}/{slug} -p 'results/runs/{slug}' -o --file-pattern '(metrics/|preds/|\\.log$)'",
       timeout=1800)
    sh(f"find 'results/runs/{slug}' -name '._*' -delete")
    return len(list((d / "metrics").glob("*.json"))) if (d / "metrics").exists() else 0


def commit(msg):
    sh("find results -name '._*' -delete; git add results")
    out = sh(f"git commit -q -m {json.dumps(msg)}")
    if out and "nothing to commit" not in out:
        log(f"git: {out[:200]}")


def push(slug):
    return sh(f"{KG} kernels push -p 'kaggle/runs/{slug}' --accelerator NvidiaTeslaT4", timeout=900)


def main():
    log(f"scheduler start; deadline {DEADLINE:%H:%M}; quota used/left {quota_left()}")
    running = {s: {"est": e, "start": now(), "attempt": 1} for s, e in ADOPT}
    pending = [{"slug": s, "est": e, "attempt": 1} for s, e in QUEUE]
    done, failed, skipped = [], [], []
    while running or pending:
        # 1. check running jobs
        for slug in list(running):
            st = status(slug)
            if st == "unknown":
                running[slug]["unknown"] = running[slug].get("unknown", 0) + 1
                if running[slug]["unknown"] < 15:
                    continue
                st = "unknown x15"
            elif st in ("running", "queued"):
                running[slug]["unknown"] = 0
                continue
            job = running.pop(slug)
            got = download(slug)
            exp = expected(slug)
            hrs = (now() - job["start"]).total_seconds() / 3600
            if st == "complete" and got >= exp:
                done.append((slug, hrs))
                log(f"done {slug} ({got}/{exp} metrics, ~{hrs:.2f} h wall)")
                commit(f"Overnight run: {slug}")
            elif job["attempt"] == 1:
                log(f"FAILED {slug} (status {st}, {got}/{exp} metrics); retrying once")
                pending.insert(0, {"slug": slug, "est": job["est"], "attempt": 2})
            else:
                failed.append((slug, st, got, exp))
                log(f"FAILED twice {slug} (status {st}, {got}/{exp} metrics); moving on")
                commit(f"Overnight run (failed, partial): {slug}")
        # 2. fill free slots
        used, left = quota_left()
        if left is None:
            time.sleep(60)
            continue
        committed = sum(max(0.05, j["est"] - (now() - j["start"]).total_seconds() / 3600) for j in running.values())
        hours_to_deadline = (DEADLINE - now()).total_seconds() / 3600
        for job in list(pending):
            if len(running) >= SLOTS:
                break
            need = SAFETY * job["est"]
            if need + 5 / 60 > hours_to_deadline or need > left - committed:
                continue  # does not fit now; a smaller later job may
            out = push(job["slug"])
            if "successfully" in out.lower():
                pending.remove(job)
                running[job["slug"]] = {"est": job["est"], "start": now(), "attempt": job["attempt"]}
                committed += job["est"]
                log(f"pushed {job['slug']} (attempt {job['attempt']}, est {job['est']:.2f} h; quota left {left:.2f} h, "
                    f"committed {committed:.2f} h)")
            elif "maximum batch gpu session" in out.lower():
                break  # a slot is still held; try next round
            else:
                pending.remove(job)
                if job["attempt"] == 1:
                    log(f"push error {job['slug']}: {out[-200:]}; retrying once")
                    pending.insert(0, {**job, "attempt": 2})
                else:
                    failed.append((job["slug"], "push error", 0, 0))
                    log(f"push failed twice {job['slug']}: {out[-200:]}")
        # 3. stop when nothing runs and nothing left can ever fit
        if not running and pending:
            min_need = min(SAFETY * j["est"] for j in pending)
            if min_need + 5 / 60 > hours_to_deadline or min_need > left:
                for j in pending:
                    skipped.append(j["slug"])
                log(f"stopping: {len(pending)} job(s) do not fit before the deadline or in the quota")
                pending = []
                break
        time.sleep(90)

    # 4. analyses, commit, morning summary
    log("running analyses")
    sh("source env/activate.sh; python src/eval/cross_analysis.py --boot 1000", timeout=7200)
    sh("source env/activate.sh; python src/eval/factor_summary.py", timeout=1800)
    sh("source env/activate.sh; python src/eval/summarize_cross.py fine > results/cross/fine_summary.md", timeout=1800)
    commit("Overnight: analyses rerun with all finished runs")
    used, left = quota_left()
    lines = [f"## Overnight run 2026-11-13/14 (unattended), written {now():%Y-%m-%d %H:%M} WIB",
             f"- Quota: {used} h used of 30 this week, {left} h left before the 07:00 WIB reset.",
             f"- Finished ({len(done)}): " + ", ".join(f"{s} ({h:.2f} h)" for s, h in done),
             f"- Failed after one retry ({len(failed)}): " + (", ".join(f"{s} [{st}, {g}/{e} metrics]" for s, st, g, e in failed) or "none"),
             f"- Not run, left for next week ({len(skipped)}): " + (", ".join(skipped) or "none"),
             "- Results: results/cross/ (binary tables, CNN rows from fp32 retrains where finished), "
             "results/factor/ (background_summary.csv, degrade_*_summary.csv), results/cross/fine_summary.md.",
             "- Log: _private/overnight_log.md. Nothing pushed to GitHub or published.", ""]
    st = ROOT / "_private/STATUS.md"
    text = st.read_text()
    i = text.find("\n## ")
    st.write_text(text[:i + 1] + "\n".join(lines) + "\n" + text[i + 1:] if i >= 0 else text + "\n" + "\n".join(lines))
    log("summary written to _private/STATUS.md; scheduler end")


if __name__ == "__main__":
    main()
