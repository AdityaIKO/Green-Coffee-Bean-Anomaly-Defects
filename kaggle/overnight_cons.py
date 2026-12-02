"""Detached pusher and watcher for the consistency supplement on the author's account (author, 2026-12-02).

Run: caffeinate -is .venv/bin/python kaggle/overnight_cons.py   (stop with: touch _private/overnight/STOP_CONS)
Order: smoke C and smoke D; then T2 (C, D seeds 1-3); then T5 (A); then T3 (B, AugMix) only if the quota left after it
stays above 2.5 h. At most 2 kernels queued or running. A kernel is never pushed twice, except once after an error.
Stop pushing on: a second error, a cancelled run, a failed check (NaN, counts, outputs that do not load). Kernel folders
come from the consistency-v2 worktree. Never pushes to GitHub. Log: results/final/consistency/RUN_LOG.md.
"""
import csv
import datetime as dt
import json
import pathlib
import re
import shutil
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
WT = ROOT / ".cache/consistency_wt"
OWNER, B_KEEP, SLOTS = "adityawahyuwijanarko", 2.5, 2
STATE, LOG = ROOT / "_private/overnight/cons_state.json", ROOT / "results/final/consistency/RUN_LOG.md"
PY, KG = str(ROOT / ".venv/bin/python"), str(ROOT / ".venv/bin/kaggle")


def sh(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 99, "timeout"


def status(slug):
    c, t = sh([KG, "kernels", "status", f"{OWNER}/{slug}"], 120)
    m = re.search(r"KernelWorkerStatus\.(\w+)", t)
    if m:
        return m.group(1).lower()
    return "not pushed" if "Cannot access kernel" in t and "denied" in t else "unknown"


def quota():
    c, t = sh([KG, "quota"], 120)
    m = re.search(r"^GPU\s+([\d.]+)h\s+([\d.]+)h", t, re.M)
    return float(m.group(2)) if m else None


def main():
    K = list(csv.DictReader(open(WT / "kaggle/runs/cs2_cons_kernels.csv")))
    st = json.load(open(STATE)) if STATE.exists() else {"k": {}, "events": [], "stop": ""}
    LOG.parent.mkdir(parents=True, exist_ok=True)

    def ev(m):
        st["events"].append(f"{dt.datetime.now():%m-%d %H:%M} {m}")

    def write(left):
        L = ["# Consistency supplement: run log", "", f"Rewritten {dt.datetime.now():%Y-%m-%d %H:%M} WIB by `kaggle/overnight_cons.py`. Account: author. Never pushed to GitHub.", "",
             f"GPU quota left: **{left} h**. B (AugMix) runs only if at least {B_KEEP} h stay after it.", "",
             "| Stage | Kernel | Condition | Seeds | Status | Check | Estimate (GPU h) |", "|---|---|---|---|---|---|---|"]
        for r in K:
            s = st["k"].get(r["slug"], {})
            L.append(f"| {r['stage']} | {r['slug']} | {r['condition']} | {r['seeds']} | {s.get('status', 'not pushed')} | {s.get('check', '')} | {r['est_gpu_h']} |")
        L += ["", f"**Pushing:** {'STOPPED: ' + st['stop'] if st['stop'] else 'on'}", "", "## Events", ""] + [f"- {e}" for e in st["events"]]
        LOG.write_text("\n".join(L) + "\n")
        STATE.write_text(json.dumps(st, indent=1))

    for r in K:  # read the server first; anything it knows was pushed
        x = status(r["slug"])
        s = st["k"].setdefault(r["slug"], {})
        if x not in ("not pushed", "unknown"):
            s["pushed"], s["status"] = True, x
    ev("watcher started")
    while not (ROOT / "_private/overnight/STOP_CONS").exists():
        for r in K:
            s = st["k"][r["slug"]]
            if not s.get("pushed") or s.get("check"):
                continue
            x = status(r["slug"])
            if x == "unknown":
                continue
            s["status"] = x
            if x == "complete":
                tmp = pathlib.Path(tempfile.mkdtemp())
                sh([KG, "kernels", "output", f"{OWNER}/{r['slug']}", "-p", str(tmp), "--file-pattern", r"^(metrics|preds)/"], 1800)
                dst = ROOT / "results/v2/runs" / r["slug"]
                for p in tmp.rglob("*"):
                    if p.is_file() and not p.name.startswith("._") and p.suffix != ".pt":
                        q = dst / p.relative_to(tmp)
                        q.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(p, q)
                shutil.rmtree(tmp)
                c, t = sh([PY, "src/eval/cons_check.py", r["slug"], str(len(r["seeds"].split()))], 900)
                s["check"] = "passed: " + " ".join(t.split())[3:120] if c == 0 else "FAILED: " + " ".join(t.split())[5:300]
                ev(f"{r['slug']} complete, check {s['check']}")
                if c:
                    st["stop"] = st["stop"] or f"{r['slug']} check failed"
                else:
                    sh([PY, "src/eval/consistency_panel.py"], 1800)
                    sh(["git", "add", "results/v2/runs/" + r["slug"], "results/final/consistency"])
                    sh(["git", "commit", "-q", "-m", f"Consistency supplement: {r['slug']} outputs"])
            elif x == "error" and not s.get("seen_error"):
                s["seen_error"], s["errors"] = True, s.get("errors", 0) + 1
                ev(f"{r['slug']} error number {s['errors']}")
                if s["errors"] >= 2:
                    st["stop"] = st["stop"] or f"{r['slug']} errored twice"
                else:
                    s["retry"] = True
            elif x.startswith("cancel"):
                st["stop"] = st["stop"] or f"{r['slug']} was cancelled"
        left = quota()
        active = [r for r in K if st["k"][r["slug"]].get("status") in ("queued", "running")]
        smoke_ok = all(str(st["k"][r["slug"]].get("check", "")).startswith("passed") for r in K if r["stage"] == "smoke")
        if not st["stop"] and left is not None and len(active) < SLOTS:
            for r in K:
                s = st["k"][r["slug"]]
                if s.get("pushed") and not s.get("retry"):
                    continue
                if r["stage"] != "smoke" and not smoke_ok:
                    break
                if r["stage"] == "T3":
                    after = left - 1.2 * (sum(float(a["est_gpu_h"]) for a in active) + float(r["est_gpu_h"]))
                    if any(st["k"][a["slug"]].get("status") in ("queued", "running") or not st["k"][a["slug"]].get("check") for a in K if a["stage"] in ("T2", "T5")):
                        break  # B waits until T2 and T5 are done, so the quota test uses real numbers
                    if after < B_KEEP:
                        if not s.get("skipped"):
                            s["skipped"], s["status"] = True, f"skipped: {left} h left, about {after:.1f} h after B"
                            ev(f"B skipped: quota {left} h, about {after:.1f} h would remain")
                        break
                d = pathlib.Path(tempfile.mkdtemp())
                for f in (f"{r['slug']}.py", "kernel-metadata.json"):
                    shutil.copyfile(WT / "kaggle/runs" / r["slug"] / f, d / f)
                c, t = sh([KG, "kernels", "push", "-p", str(d)], 300)
                if "successfully pushed" in t and "not valid" not in t:
                    s.update(pushed=True, status="queued", seen_error=False, retry=False)
                    ev(f"{r['slug']} pushed" + (" again after one error" if s.get("errors") else ""))
                elif "successfully pushed" in t:
                    s.update(pushed=True, status="queued")
                    st["stop"] = f"{r['slug']}: a data source is not valid"
                    ev(st["stop"])
                else:
                    ev(f"{r['slug']} push did not go through: {' '.join(t.split())[:160]}")
                break
        write(left)
        if all(st["k"][r["slug"]].get("check") or str(st["k"][r["slug"]].get("status", "")).startswith("skipped") for r in K) or st["stop"] and not active:
            ev("finished" if not st["stop"] else "stopped: " + st["stop"])
            write(left)
            break
        time.sleep(120)


if __name__ == "__main__":
    main()
