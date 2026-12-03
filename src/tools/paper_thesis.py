"""Build the thesis-format report with the UGM MKA thesis template.

Usage: python src/tools/paper_thesis.py [--v1] [path/to/MKA--Template_Tesis_MKA]
Default (v2): the full report on the leak-free v2 splits. Chapters are written in paper/thesis/v2/chapters/; tables and
figures come from src/tools/thesis_v2_assets.py (run it first). Markers in the chapter files:
  %%V2{name}   inline paper/thesis/v2/tables/<name>.tex
  %%OLD{label} insert a table or figure of the journal paper (earlier, published splits) with its caption tagged as such
--v1: the earlier build, generated from the paper's own section files (earlier splits).
Writes paper/thesis/thesis.tex and the PDF (Tectonic), saved as paper/thesis/<PDF_NAME>.
The chapters are generated from the paper's own section files, so every number stays the one that
check_numbers.py traces to results/. Section levels move up one step (paper section -> chapter).
Every table and figure is placed in the section that first refers to it. Supplementary tables S1 and S2
go to Appendix A. No line numbers.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
OUT = PAPER / "thesis"
GEN = OUT / "generated"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
TEMPLATE = Path(ARGS[0]) if ARGS else Path.home() / "Downloads/MKA--Template_Tesis_MKA (1)"
V2 = OUT / "v2"
TECTONIC = ROOT / ".tools/bin/tectonic"
PDF_NAME = "Final Project PMML Coffee Bean.pdf"

NAME = "Aditya Wahyu Wijanarko"
NIM = "25/574566/PPA/07251"
LABEL = "Final Project Report"
YEAR = "2026"

# (chapter title, paper section files) in thesis order
CHAPTERS = [
    ("Introduction", ["introduction"]),
    ("Literature Review", ["related_work"]),
    ("Research Methodology", ["methods"]),
    ("Results", ["results_leakage_draft", "results_rq1_rq3_factors", "results_rq2_rq4"]),
    ("Discussion", ["discussion"]),
    ("Conclusion", ["conclusion"]),
]

# wording that pointed to the separate supplement or to fixed table numbers of the journal version
REWORD = [
    ("the per-cell values are in the supplement", "the per-cell values are in Appendix~\\ref{app:k95}"),
    ("(Fig.~S1 in the supplement)", "(Fig.~\\ref{fig:s1})"),
    ("(details in the supplement)", "(details in Table~\\ref{tab:s3})"),
    ("Columns as in Table S1.", "Columns as in Table~\\ref{tab:s1}."),
    ("enters the medians of Table 7.", "enters the medians of Table~\\ref{tab:rq2}."),
    ("Details behind Table 1:", "Details behind Table~\\ref{tab:prior}:"),
    ("the medians of Table 7 in the main text", "the medians of Table~\\ref{tab:rq2}"),
    ("Table 1 of the main text", "Table~\\ref{tab:prior}"),
    ("Tables S1 and S2 give", "Tables~\\ref{tab:s1} and~\\ref{tab:s2} give"),
    ("(see Data and code availability)", "(Section~\\ref{sec:data-availability})"),
    ("(Tables S4 and S5 in the supplement)", "(Tables~\\ref{tab:s4} and~\\ref{tab:s5})"),
]


def reword(t):
    for a, b in REWORD:
        t = t.replace(a, b)
    return t


def braced(t, i):
    """Return the end index (exclusive) of the brace group starting at t[i] == '{'."""
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "{" and t[j - 1] != "\\":
            depth += 1
        elif t[j] == "}" and t[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced braces")


def protect_titles(bib):
    """Wrap every title field in one more pair of braces so BibTeX keeps its case."""
    out, i = [], 0
    for m in re.finditer(r"(?<![A-Za-z])title\s*=\s*\{", bib):
        if m.start() < i:
            continue
        s = m.end() - 1
        e = braced(bib, s)
        out.append(bib[i:s] + "{" + bib[s:e] + "}")
        i = e
    out.append(bib[i:])
    # page ranges with a typed en dash read as one page ("page 103-110"); BibTeX needs "--"
    return re.sub(r"(pages\s*=\s*\{[0-9A-Za-z]+)\s*–\s*", r"\1--", "".join(out))


def short_captions(t):
    """Give long captions a first-sentence short form for the lists of tables and figures."""
    out, i = [], 0
    for m in re.finditer(r"\\caption\{", t):
        if m.start() < i:
            continue
        s = m.end() - 1
        e = braced(t, s)
        body = t[s + 1:e - 1]
        first = re.split(r"(?<=[a-z0-9)])\.\s", body, maxsplit=1)[0].rstrip(".")
        out.append(t[i:m.start()])
        if len(body) > len(first) + 2 and "\\label" not in first and "\\\\" not in first:
            out.append("\\caption[" + first + "]{" + body + "}")
        else:
            out.append(t[m.start():e])
        i = e
    out.append(t[i:])
    return "".join(out)


def shift(t):
    t = t.replace("\\subsubsection", "\\SUBSUB").replace("\\subsection", "\\section").replace("\\SUBSUB", "\\subsection")
    return t


def strip_top_section(t):
    """Drop the paper's own top-level \\section line (the chapter replaces it); keep its label."""
    return re.sub(r"^\\section\{[^}]*\}\s*\n", "", t, count=1, flags=re.M)


def env_blocks(t, env):
    return [m.group(0) for m in re.finditer(r"\\begin\{" + env + r"\}.*?\\end\{" + env + r"\}", t, re.S)]


def labels_in(t):
    return re.findall(r"\\label\{([^}]*)\}", t)


def floats():
    """label -> LaTeX block for every table and figure of the paper and the supplement."""
    fl = {}
    main = (PAPER / "main.tex").read_text()
    for m in re.finditer(r"\\input\{tables/([^}]*)\}", main):
        tx = (PAPER / "tables" / (m.group(1) + ".tex")).read_text()
        fl[labels_in(tx)[0]] = tx
    for b in env_blocks(main, "figure"):
        fl[labels_in(b)[0]] = b
    sup = (PAPER / "supplement.tex").read_text()
    for b in env_blocks(sup, "figure"):
        fl[labels_in(b)[0]] = b
    fl["tab:s3"] = (PAPER / "tables/tab_S3.tex").read_text()
    # the Grad-CAM panels are wide and dense: a landscape page of their own
    fl["fig:s1"] = re.sub(r"\\begin\{figure\}(\[[^]]*\])?", r"\\begin{sidewaysfigure}", fl["fig:s1"]).replace(
        "\\end{figure}", "\\end{sidewaysfigure}").replace("width=\\linewidth", "width=0.92\\textheight")
    # the thesis text block (14.3 cm) is narrower than the journal one: re-set the two widest tables
    p = fl["tab:prior"].replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
    p = p.replace("\\resizebox{\\textwidth}{!}{%\n", "{\\footnotesize\\setlength{\\tabcolsep}{2pt}%\n")
    p = p.replace("\\begin{tabular}{lccccccc}",
                  "\\begin{tabular}{p{3.0cm}*{7}{>{\\centering\\arraybackslash}p{1.45cm}}}")
    p = re.sub(r"^Study & .*\\\\$", lambda m: m.group(0).replace(" & ", " & \\scriptsize "), p, count=1, flags=re.M)
    fl["tab:prior"] = p
    s3 = re.sub(r"p\{([0-9.]+)cm\}", lambda m: "p{%.2fcm}" % (float(m.group(1)) * 0.85), fl["tab:s3"])
    s3 = s3.replace("\\begin{longtable}{p{1.78cm}", "\\begin{longtable}{p{2.70cm}", 1)
    s3 = re.sub(r"(?<=[A-Za-z0-9])/(?=[A-Za-z0-9])", "/\\\\allowbreak{}", s3)  # long model lists may break at /
    head = re.search(r"\\begin\{longtable\}\{[^\n]*\}\}", s3).group(0)  # left-aligned narrow columns
    s3 = s3.replace(head, re.sub(r"p\{", r">{\\raggedright\\arraybackslash}p{", head), 1)
    fl["tab:s3"] = s3.replace("{\\footnotesize\n", "{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n", 1)
    return {k: short_captions(reword(v)).replace("[t]", "[htbp]") for k, v in fl.items()}


def chapter_text(files):
    t = ""
    for f in files:
        s = (PAPER / "sections" / (f + ".tex")).read_text()
        t += strip_top_section(s) + "\n"
    return shift(reword(t))


def place_floats(chapters, fl):
    """Put each float at the end of the section (or chapter part) that first refers to it."""
    placed = set()
    result = []
    for title, text in chapters:
        parts = re.split(r"(?=\\section\{)", text)
        new = []
        for p in parts:
            add = []
            for lab in re.findall(r"\\ref\{([^}]*)\}", p):
                if lab in fl and lab not in placed:
                    placed.add(lab)
                    add.append(lab)
            # a float placed here may itself refer to another one (Table 1 -> Table S3)
            k = 0
            while k < len(add):
                for lab in re.findall(r"\\ref\{([^}]*)\}", fl[add[k]]):
                    if lab in fl and lab not in placed and not lab.startswith(("tab:s1", "tab:s2")):
                        placed.add(lab)
                        add.append(lab)
                k += 1
            new.append(p + "".join("\n" + fl[a] + "\n" for a in add) + ("\n\\FloatBarrier\n" if add else ""))
        result.append((title, "".join(new)))
    return result, placed


def appendix():
    sup = (PAPER / "supplement.tex").read_text()
    m = re.search(r"\\section\*\{S2\.[^}]*\}(.*?)\\input\{tables/tab_S1\}", sup, re.S)
    intro = reword(m.group(1).strip())
    s1 = short_captions(reword((PAPER / "tables/tab_S1.tex").read_text()))
    s2 = short_captions(reword((PAPER / "tables/tab_S2.tex").read_text()))
    return ("\\appendix\n\\renewcommand{\\thetable}{\\thechapter.\\arabic{table}}\n"
            "\\renewcommand{\\thefigure}{\\thechapter.\\arabic{figure}}\n"
            "\\chapter{Labelled Beans Needed per Cell}\n\\label{app:k95}\n" + intro + "\n\n" + s1 + "\n" + s2 + "\n"
            + error_appendix(sup))


def error_appendix(sup):
    """Appendix B: precision, recall and calibration tables (supplement S4 and S5)."""
    m = re.search(r"\\section\*\{S4\.[^}]*\}(.*?)\\input\{tables/tab_S4\}", sup, re.S)
    intro = reword(m.group(1).strip()).replace("Table S4 gives", "Table~\\ref{tab:s4} gives").replace(
        "and Table S5", "and Table~\\ref{tab:s5}")
    s4 = short_captions(reword((PAPER / "tables/tab_S4.tex").read_text()))
    s5 = short_captions(reword((PAPER / "tables/tab_S5.tex").read_text()))
    return ("\\chapter{Precision, Recall and Calibration}\n\\label{app:error}\n" + intro + "\n\n" + s4 + "\n" + s5 + "\n")


def data_availability():
    main = (PAPER / "main.tex").read_text()
    m = re.search(r"\\section\*\{Data and code availability\}\s*\n\\label\{[^}]*\}(.*?)(?=\\section\*)", main, re.S)
    text = m.group(1).strip()
    # undated sources by one author would merge into "Gope, n.d.a,b" in one \citep: cite them one by one
    text = re.sub(r"\\citep\{([^}]*)\}",
                  lambda c: "(" + "; ".join("\\citealp{%s}" % k.strip() for k in c.group(1).split(",")) + ")", text)
    return "\\section{Data and code availability}\n\\label{sec:data-availability}\n" + text + "\n"


def abstract():
    main = (PAPER / "main.tex").read_text()
    a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main, re.S).group(1).strip()
    kw = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", main, re.S).group(1)
    kw = ", ".join(x.strip() for x in " ".join(kw.split()).split("\\sep"))
    title = " ".join(re.search(r"\\title\{(.*?)\}\s*\n\s*\n", main, re.S).group(1).split())
    return title, a, kw


PREAMBLE = r"""%% Generated by src/tools/paper_thesis.py from the paper sources. Do not edit by hand.
\documentclass[inggris]{ugmtesis}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,longtable,float,placeins,url,etoolbox,array,rotating}
\usepackage[dvipsnames]{xcolor}
\usepackage[hidelinks]{hyperref}
\def\UrlBreaks{\do\/\do-\do\_}
\graphicspath{{../figures/}}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setlength{\emergencystretch}{3em}
\AtBeginEnvironment{longtable}{\footnotesize\setstretch{1.0}}
\AtBeginEnvironment{table}{\setstretch{1.0}}
\makeatletter
% English chapter headings ("CHAPTER I") in the text and "I Title" in the contents, as in the MKA proposal
\renewcommand{\@makechapterhead}[1]{{\parindent\z@\centering\normalfont
  \large\bfseries\MakeUppercase{\@chapapp}~\thechapter\par\nobreak\vskip 5\p@
  \interlinepenalty\@M\large\bfseries\MakeUppercase{#1}\par\nobreak\vskip 20\p@}}
\def\@chapter[#1]#2{\refstepcounter{chapter}%
  \addcontentsline{toc}{chapter}{\protect\numberline{\thechapter}#1}%
  \chaptermark{#1}\addtocontents{lof}{\protect\addvspace{10\p@}}\addtocontents{lot}{\protect\addvspace{10\p@}}%
  \@makechapterhead{#2}\@afterheading}
\renewcommand{\chaptermark}[1]{\markboth{}{}}
\renewcommand\appendix{\par\setcounter{chapter}{0}\setcounter{section}{0}%
  \gdef\@chapapp{\appendixname}\gdef\thechapter{\@Alph\c@chapter}%
  \renewcommand\thesection{\thechapter.\@arabic\c@section}}
\def\@chapapp{\chaptername}
\makeatother
"""

COVER = r"""\begin{titlepage}
\begin{center}
\begin{singlespace}
{\bfseries\MakeUppercase{%(label)s}}\\[1.5cm]
{\bfseries\MakeUppercase{%(title)s}}\par
\vfill
\includegraphics{logougm}
\vfill
{\MakeUppercase{%(name)s}\\ NIM %(nim)s}\\[1.5cm]
{\bfseries MASTER PROGRAM IN ARTIFICIAL INTELLIGENCE\\
DEPARTMENT OF COMPUTER SCIENCE AND ELECTRONICS\\
FACULTY OF MATHEMATICS AND NATURAL SCIENCES\\
UNIVERSITAS GADJAH MADA\\
YOGYAKARTA\\[0.5cm]
%(year)s}
\end{singlespace}
\end{center}
\end{titlepage}
"""


def build(v2=False):
    OUT.mkdir(exist_ok=True)
    GEN.mkdir(exist_ok=True)
    for f in ("logougm.png", "natbib.bst"):
        if TEMPLATE.exists() or not (OUT / f).exists():
            shutil.copy2(TEMPLATE / f, OUT / f)
    # the class fixes apalike, which drops URLs and DOIs; use the template's own natbib.bst (author-year with URL
    # and DOI) instead. One bibliography style only, or natbib stops.
    cls = (TEMPLATE / "ugmtesis.cls").read_text() if TEMPLATE.exists() else (OUT / "ugmtesis.cls").read_text()
    (OUT / "ugmtesis.cls").write_text(cls.replace("\\bibliographystyle{apalike}", "\\bibliographystyle{natbib}"))
    # dataset entries have no publication year: author-year citations need one
    bib = (PAPER / "extra.bib").read_text()
    entries = re.split(r"(?=^@)", bib, flags=re.M)
    bib = "".join(e if not e.startswith("@") or re.search(r"^\s*year\s*=", e, re.M)
                  else re.sub(r"\n\}\s*$", ",\n  year = {n.d.}\n}\n", e.rstrip() + "\n") for e in entries)
    # natbib.bst lowercases titles ("DINOv2" -> "Dinov2"): keep them exactly as written
    (GEN / "extra_thesis.bib").write_text(protect_titles(bib))
    (GEN / "references_thesis.bib").write_text(protect_titles((ROOT / "refs/references.bib").read_text()))
    if v2:
        (GEN / "v2_thesis.bib").write_text(protect_titles((V2 / "v2.bib").read_text()))
    if v2:
        title, abs_text, kw, chapters, app = v2_parts()
        placed, left = set(), []
    else:
        title, abs_text, kw = abstract()
        fl = floats()
        chapters = [(t, chapter_text(fs)) for t, fs in CHAPTERS]
        chapters[2] = (chapters[2][0], chapters[2][1] + "\n" + data_availability())
        chapters, placed = place_floats(chapters, fl)
        left = [k for k in fl if k not in placed]
        if left:  # floats never referred to: end of the results chapter
            i = [t for t, _ in chapters].index("Results")
            chapters[i] = (chapters[i][0], chapters[i][1] + "".join("\n" + fl[k] + "\n" for k in left) + "\\FloatBarrier\n")
        app = appendix()
    for f in GEN.glob("chapter*.tex"):
        f.unlink()
    body = ""
    for n, (t, text) in enumerate(chapters, 1):
        (GEN / f"chapter{n}.tex").write_text(f"\\chapter{{{t}}}\n{text}\n")
        body += f"\\input{{generated/chapter{n}}}\n"
    (GEN / "appendix.tex").write_text(app)
    if v2:
        bad = [f"{f.name}: {ln.strip()[:80]}" for f in GEN.glob("*.tex") if not f.name.startswith("._") for ln in f.read_text().splitlines()
               if ("\u2014" in ln or "---" in ln) and not ln.lstrip().startswith("%")]
        if bad:
            raise SystemExit("em-dash found:\n" + "\n".join(bad))
    tex = ((PREAMBLE.replace("\\graphicspath{{../figures/}}", "\\graphicspath{{../figures/}{v2/figures/}}") if v2 else PREAMBLE)
           + "\\begin{document}\n\\pagenumbering{roman}\n"
           + COVER % dict(label=LABEL, title=title, name=NAME, nim=NIM, year=YEAR)
           + "\\setcounter{page}{2}\\thispagestyle{chapterheading}\n"
           "\\phantomsection\\addcontentsline{toc}{chapter}{ABSTRACT}\n"
           "\\begin{center}{\\large\\bfseries ABSTRACT}\\\\[0.8cm]{\\large\\bfseries " + title + "}\\\\[0.5cm]"
           "By\\\\[0.3cm]" + NAME + "\\\\ NIM " + NIM + "\\end{center}\n\\vspace{0.5cm}\n"
           "\\begin{singlespace}\n" + abs_text + "\n\n\\vspace{0.5\\baselineskip}\\noindent\\textbf{Keywords}: " + kw
           + "\n\\end{singlespace}\n"
           "\\clearpage\\phantomsection\\addcontentsline{toc}{chapter}{\\contentsname}\\tableofcontents\n"
           "\\clearpage\\phantomsection\\addcontentsline{toc}{chapter}{\\listtablename}\\listoftables\n"
           "\\clearpage\\phantomsection\\addcontentsline{toc}{chapter}{\\listfigurename}\\listoffigures\n"
           "\\clearpage\\pagenumbering{arabic}\\setcounter{page}{1}\n"
           + body
           + "\\clearpage\\phantomsection\\addcontentsline{toc}{chapter}{\\bibname}\n"
           "\\bibliography{generated/references_thesis,generated/extra_thesis" + (",generated/v2_thesis" if v2 else "") + "}\n"
           "\\input{generated/appendix}\n\\end{document}\n")
    (OUT / "thesis.tex").write_text(tex)
    env = dict(os.environ, TECTONIC_CACHE_DIR=str(ROOT / ".cache/tectonic"), XDG_CACHE_HOME=str(ROOT / ".cache"))
    r = subprocess.run([str(TECTONIC), "-X", "compile", "--keep-logs", "thesis.tex"], cwd=OUT, env=env,
                       capture_output=True, text=True)
    errs = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith("error") or "Undefined" in x or "undefined" in x]
    print("\n".join(errs) or "no errors")
    if (OUT / "thesis.pdf").exists():
        (OUT / "thesis.pdf").replace(OUT / PDF_NAME)
    m = re.search(r"Output written on thesis\.\w+ \((\d+) pages", (OUT / "thesis.log").read_text(errors="ignore")) if (OUT / "thesis.log").exists() else None
    print("wrote", (OUT / PDF_NAME).relative_to(ROOT), "pages:", m.group(1) if m else "?", "floats placed:", len(placed), "unreferenced:", left)
    return r.returncode


EARLIER = "Earlier (published) splits. "


def tag_earlier(t):
    """Mark a float of the journal paper as a result on the earlier, published splits."""
    t = re.sub(r"\\caption\[", lambda m: "\\caption[" + EARLIER, t)
    return re.sub(r"(\\caption(?:\[[^\]]*\])?\{)", lambda m: m.group(1) + EARLIER, t, count=1)


def expand(t, old):
    def v2tab(m):
        return short_captions((V2 / "tables" / (m.group(1) + ".tex")).read_text()).replace("[t]", "[htbp]")
    t = re.sub(r"^%%V2\{([^}]*)\}\s*$", v2tab, t, flags=re.M)
    return re.sub(r"^%%OLD\{([^}]*)\}\s*$", lambda m: tag_earlier(old[m.group(1)]), t, flags=re.M)


def v2_parts():
    """Title, abstract, keywords, chapters and appendix of the v2 report."""
    old = floats()
    old["tab:s2"] = short_captions(reword((PAPER / "tables/tab_S2.tex").read_text()))
    old["tab:s2"] = re.sub(r"Columns as in Table[~ ]\\?(ref\{tab:s1\}|S1)\.",
                           lambda m: "Test: test beans in the cell. n.r.: not reached by $k=200$. Reached: share of bootstrap draws in which "
                           "the cell reached the mark (\\%). In median: the cell has at least 30 test beans.", old["tab:s2"])
    old["tab:s5"] = short_captions(reword((PAPER / "tables/tab_S5.tex").read_text()))
    a = (V2 / "abstract.tex").read_text()
    title = re.search(r"\\title\{(.*?)\}\s*$", a, re.M).group(1)
    abs_text = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", a, re.S).group(1).strip()
    kw = re.search(r"\\keywords\{(.*?)\}\s*$", a, re.M).group(1)
    lit = chapter_text(["related_work"])
    lit = lit.replace("We follow this line: we use no domain-generalisation method, keep model selection on the source, and\nmeasure the drop directly.",
                      "We follow this line for the benchmark: we keep model selection on the source and measure the drop directly.\n"
                      "Chapter~5 then tests a few simple fixes (pooled training, stronger augmentation and a consistency loss).")
    lit, _ = place_floats([("Literature Review", lit)], {k: old[k] for k in ("tab:prior", "tab:s3")})
    chapters = []
    for t, f in (("Introduction", "ch1_introduction"), ("Literature Review", None), ("Research Methodology", "ch3_methods"),
                 ("Results", "ch4_results"), ("Adaptation Options", "ch5_adaptation"), ("Discussion", "ch6_discussion"),
                 ("Conclusion", "ch7_conclusion")):
        text = lit[0][1] if f is None else expand((V2 / "chapters" / (f + ".tex")).read_text(), old)
        if f == "ch3_methods":
            text += "\n" + data_availability()
        chapters.append((t, text))
    app = expand((V2 / "chapters" / "appendix.tex").read_text(), old)
    return title, abs_text, kw, chapters, app


if __name__ == "__main__":
    sys.exit(build(v2="--v1" not in sys.argv))
