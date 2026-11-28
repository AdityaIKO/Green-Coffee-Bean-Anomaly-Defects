"""Check that every number in the paper comes from a results file (or a cited paper, or a fixed method constant).

Usage: python src/figures/check_numbers.py [--verbose]
1. Tables: re-run make_tables.py into a temporary folder and diff each table against paper/tables/.
2. Prose (paper/main.tex abstract, paper/sections/*.tex, paper/supplement.tex, paper/highlights.txt): every number in the text of a
   paragraph must be traceable. A paragraph names its sources in LaTeX comments:
     % results/cross/binary_drop_all.csv ...        files whose numbers the paragraph may quote
     % fixed: 75 (reason)                           a constant of the method or a standard
     % lit: key 95.2 and 100; key2 99.0             numbers quoted from a cited paper
     % calc: 10.8 = 100*44/406                       a derived number; the expression is evaluated, and its
                                                     decimal inputs must appear in the named files
   A number is traced when it equals a value in one of the named files after rounding to the number of
   decimals shown (also as a percentage of a fraction), when it is listed as fixed, or when it is in the
   METHOD constants below. Paragraphs without named files are checked against all results files.
3. Literature: every number in a "% lit:" comment must appear in that paper's abstract (refs/abstracts) or
   extracted PDF text (refs/pdftext).
Exit code 1 if anything is untraced or a table differs.
"""
import difflib
import glob
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
# constants of the protocol, each with its source; numbers in prose equal to these need no file
METHOD = {
    "95": "k95 target (95% of in-dataset) and CI level", "90": "nominal conformal coverage (alpha = 0.1)",
    "0.1": "alpha", "30": "minimum test beans per RQ2 cell (author rule)", "224": "crop size",
    "7": "outer frame width in %", "10": "k value / padding %", "25": "k value", "50": "k value / photo splits",
    "100": "k value", "200": "k value", "0": "k value", "1,800": "beans per simulated lot",
    "1800": "beans per simulated lot", "300": "grams per lot", "120": "Amadea tile size (px)",
    "40": "Amadea fit share (%)", "1,000": "bootstrap draws / calibration lots", "36": "matched cells per test",
    "28": "backbone pairs", "27": "WS bean size p10 (px)", "39": "WS median bean size (px)",
    "56": "WS bean size p90 (px)", "3": "seeds", "16": "outer frame in px", "15": "max epochs",
    "2008": "SNI year", "01-2907-2008": "SNI number", "2907": "SNI number",
}
NUM = re.compile(r"(?<![\w.\-/])[-+]?\d[\d,]*(?:\.\d+)?(?![\w])")
FILE = re.compile(r"[\w./-]+\.(?:csv|json|md|txt|yaml)")


def clean(text):
    t = text.replace("{,}", ",").replace("\\,", " ").replace("$", " ")
    t = re.sub(r"\\(?:ref|label|cite[tp]?|input|includegraphics|eqref|url|href|graphicspath)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"SNI 01-2907-2008", " ", t)
    t = re.sub(r"\b(?:RQ|Fig\.~?S|Table~?S)\d+", " ", t)
    t = re.sub(r"\b[A-Za-z][A-Za-z]*[-/]?\d+[A-Za-z/\d-]*", " ", t)  # model names: ResNet-50, ViT-B/16, YOLOv8
    t = re.sub(r"_\{[^}]*\}", " ", t)  # subscripts such as k_{95}
    return t


def file_values(paths):
    vals = []
    for p in paths:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        for m in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", txt):
            try:
                vals.append(float(m))
            except ValueError:
                pass
    return vals


def resolve(name):
    name = name.strip().rstrip(".,;:")
    for base in (ROOT, ROOT / "results"):
        p = base / name
        if p.is_file():
            return [p]
    hits = [pathlib.Path(h) for h in glob.glob(str(ROOT / "results/**" / pathlib.Path(name).name), recursive=True)
            if "/._" not in h and "/runs/" not in h]
    hits += [pathlib.Path(h) for h in glob.glob(str(ROOT / "splits" / pathlib.Path(name).name))]
    return hits


ALL = None


def all_results():
    global ALL
    if ALL is None:
        files = [pathlib.Path(p) for p in glob.glob(str(ROOT / "results/**/*.*"), recursive=True)
                 if "/runs/" not in p and "/._" not in p and p.endswith((".csv", ".json", ".md", ".txt"))]
        ALL = file_values(files)
    return ALL


def traced(tok, vals):
    s = tok.replace(",", "").lstrip("+")
    x = float(s)
    d = len(s.split(".")[1]) if "." in s else 0
    tol = 0.5 * 10 ** -d + 1e-9
    for v in vals:
        for c in (v, 100 * v):
            if abs(abs(c) - abs(x)) <= tol:
                return True
    return False


def paragraphs(path):
    text = path.read_text()
    if path.name == "main.tex":  # only the abstract carries prose numbers in main.tex
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S)
        text = m.group(1) if m else ""
    if path.name == "supplement.tex":  # prose of the supplement sections (captions and front matter excluded)
        text = re.sub(r"\\begin\{(figure|frontmatter)\}.*?\\end\{\1\}", "", text.split("\\begin{document}")[1], flags=re.S)
        text = re.sub(r"\\(input|section\*|bibliography(style)?)\{[^}]*\}", "", text)
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def check_prose(verbose):
    bad, n = [], 0
    files = ([PAPER / "main.tex"] + sorted(p for p in PAPER.glob("sections/*.tex") if not p.name.startswith("._"))
             + [PAPER / "supplement.tex"])
    for f in files:
        for para in paragraphs(f):
            lines = para.splitlines()
            comments = " ".join(l.split("%", 1)[1] for l in lines if "%" in l and not l.strip().startswith("\\%"))
            body = " ".join(re.sub(r"(?<!\\)%.*", "", l) for l in lines)
            fixed = set()
            for m in re.findall(r"fixed:([^%]*)", comments):
                fixed |= {t.replace(",", "") for t in NUM.findall(m)}
            lit = set()
            for m in re.findall(r"lit:([^%]*)", comments):
                lit |= {t.replace(",", "") for t in NUM.findall(m)}
            srcs = [p for name in FILE.findall(comments) for p in resolve(name)]
            vals = file_values(srcs) if srcs else all_results()
            for m in re.findall(r"calc:\s*([-\d.,]+)\s*=\s*([\d.+\-*/() ]+)", comments):
                tok, expr = m[0].replace(",", ""), m[1]
                try:
                    v = eval(expr, {"__builtins__": {}})
                except Exception:
                    bad.append((f.name, tok, f"calc expression fails: {expr}", body[:90]))
                    continue
                ins = [x for x in re.findall(r"\d+\.\d+", expr)]
                missing = [x for x in ins if not traced(x, vals)]
                if missing:
                    bad.append((f.name, tok, f"calc inputs not in named files: {missing}", body[:90]))
                elif traced(tok, [v]):
                    fixed.add(tok)
                else:
                    bad.append((f.name, tok, f"calc gives {v:.4g}", body[:90]))
            for tok in NUM.findall(clean(body)):
                n += 1
                key = tok.replace(",", "").lstrip("+-")
                if key in fixed or key in lit or tok in METHOD or key in METHOD or traced(tok, vals):
                    continue
                if srcs and traced(tok, all_results()):
                    bad.append((f.name, tok, "found in results/ but not in the files this paragraph names", body[:90]))
                    continue
                bad.append((f.name, tok, "untraced", body[:90]))
    # highlights: checked against all results files
    hl = PAPER / "highlights.txt"
    for line in hl.read_text().splitlines():
        for tok in NUM.findall(clean(line)):
            n += 1
            if not (tok in METHOD or traced(tok, all_results())):
                bad.append(("highlights.txt", tok, "untraced", line))
    return n, bad


def check_lit():
    bad, n = [], 0
    files = ([PAPER / "main.tex"] + sorted(p for p in PAPER.glob("sections/*.tex") if not p.name.startswith("._"))
             + [PAPER / "supplement.tex"])
    for f in files:
        for m in re.findall(r"lit:([^\n]*)", f.read_text()):
            for seg in m.split(";"):
                parts = seg.split()
                if not parts:
                    continue
                key = parts[0]
                src = ""
                for d in ("abstracts", "pdftext"):
                    p = ROOT / "refs" / d / f"{key}.txt"
                    if p.exists():
                        src += p.read_text(errors="ignore")
                src = re.sub(r"(\d)[.,](\d{3})(?!\d)", r"\1\2", src)  # 8,000 and 8.000 -> 8000
                for tok in NUM.findall(" ".join(parts[1:])):
                    n += 1
                    t = tok.replace(",", "")
                    pat = re.escape(t) if "." in t else rf"(?<![\d.]){re.escape(t)}(?![\d])"
                    if not re.search(pat, src):
                        bad.append((f.name, key, t))
    return n, bad


def check_tables():
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(ROOT / "src/figures/make_tables.py"), tmp], capture_output=True, text=True)
        if r.returncode:
            return [("make_tables.py failed", r.stderr[-300:])]
        for new in sorted(p for p in pathlib.Path(tmp).glob("*.tex") if not p.name.startswith("._")):
            old = PAPER / "tables" / new.name
            if not old.exists():
                out.append((new.name, "missing in paper/tables"))
                continue
            d = list(difflib.unified_diff(old.read_text().splitlines(), new.read_text().splitlines(), lineterm="", n=0))
            if d:
                out.append((new.name, "\n".join(d[:12])))
    return out


def main():
    verbose = "--verbose" in sys.argv
    tables = check_tables()
    n_p, prose = check_prose(verbose)
    n_l, lit = check_lit()
    print(f"Tables: {len(tables)} differ" + ("" if tables else " (all regenerated tables match)"))
    for name, d in tables:
        print(f"  {name}: {d}")
    print(f"Prose numbers checked: {n_p}; untraced: {len(prose)}")
    for f, tok, why, ctx in prose:
        print(f"  {f}: {tok!r} {why} | {ctx.strip()}")
    print(f"Literature numbers checked: {n_l}; not found in the cited paper's abstract or PDF text: {len(lit)}")
    for f, key, t in lit:
        print(f"  {f}: {key} {t}")
    sys.exit(1 if (tables or prose or lit) else 0)


if __name__ == "__main__":
    main()
