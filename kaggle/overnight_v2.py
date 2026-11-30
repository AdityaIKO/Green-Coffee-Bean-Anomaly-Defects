"""Detached pusher and watcher for the v2 rerun, account A (rules: author, 2026-12-01).

Run: caffeinate -is .venv/bin/python kaggle/overnight_v2.py   (started detached; stop with: touch _private/overnight/STOP)
- Pushes kernels that were never pushed, in wave order, at most 2 queued or running.
- A kernel that ends is downloaded (no checkpoints) and checked with src/eval/v2_check.py.
- No new push after: a kernel errors twice (one retry), a failed check, or if the quota left after all active kernels
  and the next one (estimate + 20%) would be below 3 h. Never pushes to GitHub.
- Every 30 minutes: git fetch, and a check of teammate branches (src/eval/team_branches.py).
- After each new result: src/eval/poster_v2.py rebuilds results/final/poster_v2/ and the result is committed locally.
Writes results/final/resplit/OVERNIGHT.md and _private/overnight/state.json, log.txt.
"""
import csv
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
OWNER, KEEP, SLOTS, MARGIN = "adityawahyuwijanarko", 3.0, 2, 1.2
W = ROOT / "_private/overnight"
STATE, LOG, OUT = W / "state.json", W / "log.txt", ROOT / "results/final/resplit/OVERNIGHT.md"
PY, KG = str(ROOT / ".venv/bin/python"), str(ROOT / ".venv/bin/kaggle")


def sh(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 99, "timeout"


def say(*a):
    with open(LOG, "a") as f:
        f.write(f"{dt.datetime.now():%m-%d %H:%M} {' '.join(map(str, a))}\n")


def kernels():
    L = [r for r in csv.DictReader(open(ROOT / "kaggle/runs/cs2_kernels.csv")) if r["account"].startswith("A") and r["slug"] != "cs2-smoke"]
    # author, 2026-12-01: the few-shot seed-1 kernels first (poster), then the remaining seeds, then waves 3 and 4
    order = ["cs2-bin-s1", "cs2-fine-s1", "cs2-bin-s2", "cs2-fine-s2", "cs2-bin-s3", "cs2-fine-s3", "cs2-fs-bin-s1", "cs2-fs-fine-s1", "cs2-fs-bin-s2", "cs2-fs-bin-s3",
             "cs2-fs-fine-s2", "cs2-fs-fine-s3", "cs2-fac-border", "cs2-fac-degrade-train", "cs2-fac-degrade-test", "cs2-sf-adabn"]
    L.sort(key=lambda r: order.index(r["slug"]))
    assert len(L) == 16, len(L)
    for r in L:
        r["est"] = float(r["est_gpu_h"]) + float(r["startup_h"])
        r["needs"] = [k for k in r["needs_outputs_of"].split() if k.startswith("cs2-")]
    return L


def status(slug):
    c, t = sh([KG, "kernels", "status", f"{OWNER}/{slug}"], 120)
    m = re.search(r"KernelWorkerStatus\.(\w+)", t)
    if m:
        return {"COMPLETE": "complete", "ERROR": "error", "QUEUED": "queued", "RUNNING": "running"}.get(m.group(1), m.group(1).lower())
    return "not pushed" if "Cannot access kernel" in t and "denied" in t else "unknown"


def quota():
    c, t = sh([KG, "quota"], 120)
    m = re.search(r"^GPU\s+([\d.]+)h\s+([\d.]+)h", t, re.M)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def push(slug):
    d = pathlib.Path(tempfile.mkdtemp())
    for f in (f"{slug}.py", "kernel-metadata.json"):
        shutil.copyfile(ROOT / "kaggle/runs" / slug / f, d / f)
    c, t = sh([KG, "kernels", "push", "-p", str(d)], 300)
    say("push", slug, "|", " ".join(t.split())[:300])
    if "successfully pushed" in t:
        return "bad sources" if "not valid" in t else "ok"
    return "failed"


def fetch(slug):
    d = ROOT / "results/v2/runs" / slug
    tmp = pathlib.Path(tempfile.mkdtemp())
    c, t = sh([KG, "kernels", "output", f"{OWNER}/{slug}", "-p", str(tmp), "--file-pattern", r"^(metrics|preds|train_normals)/"], 1800)
    if not list(tmp.glob("*.log")):
        return False
    for p in tmp.rglob("*"):
        if p.is_file() and not p.name.startswith("._") and p.suffix != ".pt":
            q = d / p.relative_to(tmp)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
    shutil.rmtree(tmp)
    return True


def commit(msg):
    sh(["git", "add", "results/v2", "results/final/poster_v2", "results/final/resplit/OVERNIGHT.md"])
    c, t = sh(["git", "diff", "--cached", "--quiet"])
    if c == 1:
        sh(["git", "commit", "-q", "-m", msg])


def rebuild():
    if (ROOT / "src/eval/poster_v2.py").exists():
        c, t = sh([PY, "src/eval/poster_v2.py"], 5400)
        say("poster_v2", c, " ".join(t.split())[-300:])


def report(L, st, q, branches):
    used, left = q
    lines = ["# Overnight log, v2 rerun", "", f"Status at {dt.datetime.now():%Y-%m-%d %H:%M} WIB (rewritten by `kaggle/overnight_v2.py`).", "",
             f"GPU quota, account A: {used} h used, **{left} h left** until 2026-12-05 00:00 UTC. At least {KEEP} h is kept.", "",
             "| Wave | Kernel | Status | Output check | GPU h (estimate) |", "|---|---|---|---|---|", f"| 0 | cs2-smoke | complete | passed (gate G-C) | 0.16 |"]
    for r in L:
        s = st["k"].get(r["slug"], {})
        lines.append(f"| {r['wave']} | {r['slug']} | {s.get('status', '?')} | {s.get('check', '')} | {r['est']:.2f} |")
    lines += ["", f"**Pusher:** running, process {os.getpid()}. **Pushing:** {'STOPPED: ' + st['stop'] if st.get('stop') else 'on'}",
              "", "**Order of the kernels not pushed yet:** " + (", ".join(r["slug"] for r in L if not st["k"].get(r["slug"], {}).get("pushed")) or "none"), ""]
    for f in (branches, W / "notes.md"):
        if f.exists():
            lines += [f.read_text().strip(), ""]
    if st.get("problems"):
        lines += ["## Problems", ""] + [f"- {p}" for p in st["problems"]] + [""]
    if st.get("events"):
        lines += ["## Events", ""] + [f"- {e}" for e in st["events"]] + [""]
    OUT.write_text("\n".join(lines))


def main():
    L = kernels()
    st = json.load(open(STATE)) if STATE.exists() else {"k": {}, "events": [], "problems": [], "stop": ""}
    save = lambda: STATE.write_text(json.dumps(st, indent=1))  # noqa: E731
    ev = lambda m: (st["events"].append(f"{dt.datetime.now():%m-%d %H:%M} {m}"), say(m))  # noqa: E731
    branches, last_fetch, fails = W / "branches.md", 0.0, {}
    s0 = {r["slug"]: status(r["slug"]) for r in L}  # read the server before anything else; seen kernels are marked as pushed
    for k, x in s0.items():
        if x in ("queued", "running", "complete", "error") or x.startswith("cancel"):
            st["k"].setdefault(k, {})["pushed"] = True
    ev("watcher started; Kaggle status read first: " + ", ".join(f"{sum(v == x for v in s0.values())} {x}" for x in sorted(set(s0.values()))))
    ev("order: " + ", ".join(r["slug"] for r in L if not st["k"].get(r["slug"], {}).get("pushed")))
    while not (W / "STOP").exists():
        changed = False
        for r in L:
            s = st["k"].setdefault(r["slug"], {})
            if s.get("status") == "complete" and s.get("check"):
                continue
            x = status(r["slug"])
            if x == "unknown" or (x == "not pushed" and s.get("pushed")):  # a network error or a fresh push never counts as not pushed
                x = s.get("status", "unknown") if x == "unknown" else "queued"
            if x in ("queued", "running", "complete", "error"):
                s["pushed"] = True
            if x != s.get("status"):
                s["status"] = x
            if x == "complete" and not s.get("check") and fetch(r["slug"]):
                c, t = sh([PY, "src/eval/v2_check.py", r["slug"]], 1800)
                s["check"] = "passed" if c == 0 else "FAILED: " + " ".join(t.split())[-200:]
                ev(f"{r['slug']} complete, check {s['check']}")
                changed = True
                if c:
                    st["stop"] = st["stop"] or f"{r['slug']}: {s['check']}"
                    st["problems"].append(f"{r['slug']}: {s['check']}")
            if x == "error" and not s.get("seen_error"):
                s["seen_error"], s["errors"] = True, s.get("errors", 0) + 1
                ev(f"{r['slug']} error number {s['errors']}")
                st["problems"].append(f"{r['slug']} error number {s['errors']}")
                if s["errors"] >= 2:
                    st["stop"] = st["stop"] or f"{r['slug']} errored twice"
            if x == "error" and s["errors"] < 2 and not st["stop"]:
                s["retry"] = True
            if x.startswith("cancel"):
                st["stop"] = st["stop"] or f"{r['slug']} was cancelled"
            save()
        q = quota()
        active = [r for r in L if st["k"][r["slug"]].get("status") in ("queued", "running")]
        if not st["stop"] and q[1] is not None and len(active) < SLOTS:
            todo = [r for r in L if st["k"][r["slug"]].get("status") == "not pushed" or st["k"][r["slug"]].get("retry")]
            for r in todo[:1]:
                s = st["k"][r["slug"]]
                ready = all(str(st["k"].get(n, {}).get("check", "")) == "passed" for n in r["needs"])
                after = q[1] - MARGIN * (sum(a["est"] for a in active) + r["est"])
                if not ready:
                    break
                if after < KEEP:
                    st["stop"] = f"quota: {q[1]} h left, {r['slug']} could leave {after:.1f} h"
                    ev(st["stop"])
                    break
                retry = s.pop("retry", False)
                res = push(r["slug"])
                if res == "failed":  # the slot limit or the network; look at the server before any new try
                    fails[r["slug"]] = fails.get(r["slug"], 0) + 1
                    if retry:
                        s["retry"] = True
                    if fails[r["slug"]] >= 30:
                        st["stop"] = f"{r['slug']}: push failed 30 times"
                else:
                    s.update(status="queued", pushed=True, seen_error=False)
                    ev(f"{r['slug']} pushed" + (" again after one error" if retry else ""))
                    if res == "bad sources":
                        st["stop"] = f"{r['slug']}: a data source is not valid"
                save()
        if time.time() - last_fetch > 1800:
            last_fetch = time.time()
            if (ROOT / "src/eval/team_branches.py").exists():
                c, t = sh([PY, "src/eval/team_branches.py"], 1700)
                say("branches", c, " ".join(t.split())[-200:])
                changed = changed or "MERGED" in t
        report(L, st, q, branches)
        save()
        if changed:
            rebuild()
            report(L, st, q, branches)
            commit("v2 rerun: new kernel outputs and rebuilt tables")
        time.sleep(120)
    ev("watcher stopped by STOP file")
    save()


if __name__ == "__main__":
    main()
