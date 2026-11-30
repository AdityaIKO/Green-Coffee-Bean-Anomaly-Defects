"""Check teammate branches (origin/exp/*) and merge the clean ones into the local branch integrate/team-runs. Never main.

Usage: .venv/bin/python src/eval/team_branches.py
Runs git fetch, then for each branch: files changed since it left origin/main, REPORT.md, the two datasets in every
kernel-metadata.json, the v2 lines and result files (src/eval/v2_check.py on a copy). Nothing from a branch is run.
Merges in a separate worktree (.cache/integrate_wt) only if every check passes. Writes _private/overnight/branches.md.
"""
import io
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import datetime as dt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
OUT, WT, LOCAL = ROOT / "_private/overnight/branches.md", ROOT / ".cache/integrate_wt", "integrate/team-runs"
DATA = {"coffee-shift-crops", "coffee-shift-splits-v2"}
OK = ("results/teamruns/", "kaggle/runs/")
EXPECTED = ("exp/b1-pooled-", "exp/b2-patchcore-", "exp/consistency-code")
BAD = re.compile(r"\.(jpe?g|png|bmp|tiff?|webp|pt|pth|ckpt|safetensors|env)$|kaggle\.json$|(^|/)\._", re.I)
SECRET = re.compile(r'KGAT_[0-9a-f]{8}|"key"\s*:\s*"[0-9a-f]{32}"|KAGGLE_KEY\s*=|ROBOFLOW_API_KEY\s*=', re.I)


def git(*a, cwd=ROOT, raw=False):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True)
    out = r.stdout if raw else r.stdout.decode(errors="replace").strip()
    return r.returncode, out, r.stderr.decode(errors="replace")


def check(ref):
    """(problems, notes) of one branch."""
    from v2_check import check as v2
    bad, note = [], []
    _, base, _ = git("merge-base", "origin/main", ref)
    _, t, _ = git("diff", "--name-status", "--no-renames", f"{base}..{ref}")
    ch = [x.split("\t", 1) for x in t.splitlines() if "\t" in x]
    files = [f for s, f in ch if s != "D"]
    outside = [f for _, f in ch if not f.startswith(OK)]
    if outside:
        bad.append(f"{len(outside)} files outside results/teamruns/ and kaggle/runs/, for example {', '.join(outside[:4])}")
    new = [f for s, f in ch if s != "A" and f.startswith("kaggle/runs/")]
    if new:
        bad.append(f"existing kernel files changed or deleted: {', '.join(new[:4])}")
    b = [f for f in files if BAD.search(f)]
    if b:
        bad.append(f"{len(b)} images, checkpoints or private files, for example {', '.join(b[:3])}")
    rep = [f for f in files if re.fullmatch(r"results/teamruns/[^/]+/REPORT\.md", f)]
    if not rep:
        bad.append("no results/teamruns/<task>/REPORT.md")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        keep = [f for f in files if f.startswith(OK) and not BAD.search(f)]
        for i in range(0, len(keep), 200):
            c, raw, _ = git("archive", ref, *keep[i:i + 200], raw=True)
            if c == 0:
                with tarfile.open(fileobj=io.BytesIO(raw)) as z:
                    z.extractall(tmp, filter="data")
        for f in keep:
            p = tmp / f
            if p.suffix in (".py", ".json", ".md", ".txt", ".yaml", ".log") and p.exists() and SECRET.search(p.read_text(errors="replace")):
                bad.append(f"possible key in {f}")
        metas = [f for f in keep if f.endswith("kernel-metadata.json")]
        for f in metas:
            m = json.loads((tmp / f).read_text())
            got = {x.split("/")[-1] for x in m.get("dataset_sources", [])}
            if not DATA <= got:
                bad.append(f"{f}: datasets are {sorted(got)}")
            if not m.get("is_private"):
                bad.append(f"{f}: kernel is not private")
        if not metas:
            note.append("no kernel-metadata.json in the branch; the log lines are the only dataset check")
        outs = {}
        for f in keep:
            m = re.match(r"(.*?)/(preds|metrics)/[^/]+$", f)
            if m:
                outs[m.group(1)] = True
        for d in outs:
            m = re.findall(r"cs2-(?:sf-lodo-s\d|sf-patchcore|sf-aug|fac-masked|fac-bgonly)", d)
            if not m:
                bad.append(f"{d}: folder name does not say which kernel")
                continue
            try:
                note.append(f"{m[-1]}: {v2(m[-1], tmp / d)}")
            except Exception as e:  # any failure is a finding
                bad.append(f"{m[-1]}: outputs do not pass ({type(e).__name__}: {str(e)[:200]})")
        if not outs:
            bad.append("no preds/ or metrics/ folder, so no output could be loaded")
        for f in rep:
            note.append(f"REPORT: {f} ({len((tmp / f).read_text().split())} words)")
    return bad, note, rep


def merge(ref):
    if git("rev-parse", "--verify", LOCAL)[0]:
        git("branch", LOCAL, "main")
    if not (WT / ".git").exists():
        c, _, e = git("worktree", "add", str(WT), LOCAL)
        if c:
            return "worktree failed: " + e[-200:]
    c, _, e = git("merge", "--no-ff", "-m", f"Merge {ref.replace('origin/', '')} into {LOCAL}", ref, cwd=WT)
    if c:
        git("merge", "--abort", cwd=WT)
        return "merge conflict, not merged"
    return "MERGED"


def main():
    c, _, e = git("fetch", "--prune", "origin")
    fetched = "ok" if c == 0 else "FAILED: " + e.strip()[-150:]
    _, t, _ = git("for-each-ref", "--format=%(refname:short) %(objectname:short)", "refs/remotes/origin/exp")
    L = ["## Teammate branches", "", f"Last fetch {dt.datetime.now():%m-%d %H:%M}: {fetched}. Merges go to `{LOCAL}` only.", ""]
    refs = [x.split() for x in t.splitlines() if x.strip()]
    if not refs:
        L.append("No `exp/*` branch on GitHub yet.")
    for ref, sha in refs:
        name = ref.replace("origin/", "")
        L.append(f"### {name} ({sha})")
        if git("rev-parse", "--verify", LOCAL)[0] == 0 and git("merge-base", "--is-ancestor", ref, LOCAL)[0] == 0:
            L += ["- already in the local branch", ""]
            continue
        bad, note, rep = check(ref)
        if not name.startswith(EXPECTED):
            bad.append("branch name is not one of the expected ones")
        L += [f"- PROBLEM: {x}" for x in bad] + [f"- {x}" for x in note]
        L += [f"- {'not merged' if bad else merge(ref)}", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
