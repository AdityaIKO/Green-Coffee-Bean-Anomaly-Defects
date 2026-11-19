"""Editable Word version of the thesis-format report.

Usage: python src/tools/thesis_docx.py   (run src/tools/paper_thesis.py first)
Reads paper/thesis/thesis.tex and paper/thesis/generated/*.tex, the same sources as the PDF, and writes
paper/thesis/<PDF_NAME>.docx: cover, abstract, contents, lists of tables and figures, six chapters, references
(author-year) and Appendix A. Numbering follows the thesis: CHAPTER I, sections 1.1, tables and figures 2.1,
appendix tables A.1. The contents lists have no page numbers (a Word file has no fixed pages); Word or Google
Docs can insert a live table of contents from the headings.
Pipeline: pandoc (latex -> docx) with the paper's reference .docx, then the post-processing of paper_docx.py
(A4, 2.5 cm margins, page numbers, table widths) plus centring and page breaks set by marker paragraphs.
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/tools"))
import paper_docx as pdx  # noqa: E402
import paper_thesis as pth  # noqa: E402

TH = ROOT / "paper/thesis"
GEN = TH / "generated"
FIG = ROOT / "paper/figures"
OUT = TH / (Path(pth.PDF_NAME).stem + ".docx")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
BIBS = [ROOT / "refs/references.bib", ROOT / "paper/extra.bib"]


def strip_comments(tex):
    out = []
    for line in tex.splitlines():
        if line.lstrip().startswith("%"):
            continue
        out.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(out)


def number(body):
    """Thesis numbering: labels -> '2.1' for sections, tables and figures; appendix uses letters."""
    labels, chap, sec, sub, tab, fig, app = {}, 0, 0, 0, 0, 0, False
    last = None
    pat = (r"\\appendix\b|\\chapter\*?\{|\\(section|subsection)\*?\{|"
           r"\\begin\{(table|longtable|figure|sidewaysfigure)\}|\\label\{([^}]+)\}")
    for m in re.finditer(pat, body):
        t = m.group(0)
        if t == "\\appendix":
            app, chap = True, 0
        elif t.startswith("\\chapter"):
            chap, sec, sub, tab, fig = chap + 1, 0, 0, 0, 0
            last = chr(64 + chap) if app else str(chap)
        elif m.group(1) == "section":
            sec, sub = sec + 1, 0
            last = f"{cid(chap, app)}.{sec}"
        elif m.group(1) == "subsection":
            sub += 1
            last = f"{cid(chap, app)}.{sec}.{sub}"
        elif m.group(2):
            if m.group(2) in ("table", "longtable"):
                tab += 1
                last = f"{cid(chap, app)}.{tab}"
            else:
                fig += 1
                last = f"{cid(chap, app)}.{fig}"
        elif m.group(3):
            labels[m.group(3)] = last
    return labels


def cid(chap, app):
    return chr(64 + chap) if app else str(chap)


def convert(body, labels):
    """LaTeX of the chapters -> LaTeX pandoc reads well, with numbers written out."""
    body = re.sub(r"\\renewcommand\{\\the(table|figure)\}\{[^\n]*\n", "", body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), body)
    for a, b in (("Table~", "Table "), ("Tables~", "Tables "), ("Fig.~", "Fig. "), ("Figs.~", "Figs. "),
                 ("Section~", "Section "), ("Sections~", "Sections "), ("Appendix~", "Appendix "), ("and~", "and ")):
        body = body.replace(a, b)
    body = re.sub(r"\\resizebox\{[^}]*\}\{!\}\{%?\s*\n", "", body)
    body = body.replace("\\end{tabular}}", "\\end{tabular}")
    body = re.sub(r"\\end\{longtable\}\s*\n\}", r"\\end{longtable}", body)
    # column specs pandoc cannot parse: >{...}p{w} and *{n}{...} (before \\centering etc. are dropped)
    body = re.sub(r"\*\{(\d+)\}\{(>\{(\\[a-z]+)*\\arraybackslash\})?p\{[^}]*\}\}", lambda m: "l" * int(m.group(1)), body)
    body = re.sub(r">\{(\\[a-z]+)*\\arraybackslash\}p\{[^}]*\}", "l", body)
    body = re.sub(r"p\{[\d.]+cm\}", "l", body)
    # the closing brace of {\footnotesize ... \end{tabular}} goes with the resizebox rule below
    body = re.sub(r"\{\\footnotesize(\\setlength\{\\tabcolsep\}\{[^}]*\})?\s*(?=\\begin\{(?:longtable|tabular)\})", "", body)
    body = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", body)
    for cmd in ("\\FloatBarrier", "\\centering", "\\small", "\\footnotesize", "\\scriptsize", "\\clearpage",
                "\\allowbreak{}", "\\allowbreak", "\\raggedright"):
        body = body.replace(cmd, "")
    body = body.replace("sidewaysfigure", "figure")
    # longtable: keep the first header only
    body = re.sub(r"\\endfirsthead.*?\\endhead", "", body, flags=re.S)
    body = re.sub(r"\\caption\[[^\]]*\]\{", r"\\caption{", body)  # short caption brackets may hold ']' in math
    # figures: PNG renders of the vector figures
    body = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]+?)(\.pdf|\.png)?\}",
                  lambda m: f"\\includegraphics[width=\\textwidth]{{{FIG / (m.group(2) + '.png')}}}", body)
    # headings: CHAPTER I / TITLE as one centred level-1 heading; sections numbered by hand
    out, chap, sec, sub, tab, fig, app = [], 0, 0, 0, 0, 0, False
    tok = re.split(r"(\\appendix\b|\\chapter\{[^}]*\}|\\section\{[^}]*\}|\\subsection\{[^}]*\}|"
                   r"\\begin\{(?:table|longtable|figure)\}|\\caption\{)", body)
    env = []
    for t in tok:
        if t is None:
            continue
        if t == "\\appendix":
            app, chap = True, 0
            continue
        m = re.match(r"\\(chapter|section|subsection)\{([^}]*)\}$", t)
        if m:
            kind, title = m.groups()
            if kind == "chapter":
                chap, sec, sub, tab, fig = chap + 1, 0, 0, 0, 0
                head = f"APPENDIX {cid(chap, app)}" if app else f"CHAPTER {ROMAN[chap - 1]}"
                t = f"\\section*{{{head}\\\\{title.upper()}}}"
            elif kind == "section":
                sec, sub = sec + 1, 0
                t = f"\\subsection*{{{cid(chap, app)}.{sec} {title}}}"
            else:
                sub += 1
                t = f"\\subsubsection*{{{cid(chap, app)}.{sec}.{sub} {title}}}"
        elif t.startswith("\\begin{"):
            env.append(t[7:-1])
        elif t == "\\caption{":
            kind = env[-1] if env else "figure"
            if kind in ("table", "longtable"):
                tab += 1
                t += f"Table {cid(chap, app)}.{tab}. "
            else:
                fig += 1
                t += f"Figure {cid(chap, app)}.{fig}. "
        out.append(t)
    return "".join(out)


def captions(tex, kind):
    """(number, first sentence) for the lists of tables and figures."""
    rows = []
    for m in re.finditer(r"\\caption\{" + kind + r" ([A-Z\d]+\.\d+)\. (.*?)\.(?:\s|\})", tex, re.S):
        rows.append((m.group(1), " ".join(m.group(2).split())))
    return rows


def front(thesis):
    title = " ".join(re.search(r"\\MakeUppercase\{(Green.*?)\}\}", thesis, re.S).group(1).split())
    ab = re.search(r"\\begin\{singlespace\}\n(Published.*?)\\vspace\{0.5\\baselineskip\}\\noindent\\textbf\{Keywords\}: ([^\n]*)",
                   thesis, re.S)
    abstract, kw = strip_comments(ab.group(1)).strip(), ab.group(2).strip()
    return title, abstract, kw


def contents(body_tex):
    lines = []
    for m in re.finditer(r"\\(section|subsection)\*\{([^}]*)\}", body_tex):
        txt = m.group(2).replace("\\\\", " ")
        if txt.startswith("APPENDIX"):
            lines.append(("", "REFERENCES"))
        lines.append(("", txt) if m.group(1) == "section" else ("@@IND ", txt))
    if not any(t == "REFERENCES" for _, t in lines):
        lines.append(("", "REFERENCES"))
    return lines


def doc_tex(title, abstract, kw, body, toc, lot, lof):
    esc = lambda s: s.replace("%", "\\%").replace("&", "\\&")  # noqa: E731
    cover = (
        "@@CENTER\n\n"
        f"\\textbf{{{pth.LABEL.upper()}}}\n\n@@BLANK\n\n\\textbf{{{esc(title.upper())}}}\n\n@@BLANK\n\n"
        f"\\includegraphics[width=4cm]{{{TH / 'logougm.png'}}}\n\n@@BLANK\n\n"
        f"{pth.NAME.upper()}\n\nNIM {pth.NIM}\n\n@@BLANK\n\n"
        "\\textbf{MASTER PROGRAM IN ARTIFICIAL INTELLIGENCE}\n\n\\textbf{DEPARTMENT OF COMPUTER SCIENCE AND ELECTRONICS}\n\n"
        "\\textbf{FACULTY OF MATHEMATICS AND NATURAL SCIENCES}\n\n\\textbf{UNIVERSITAS GADJAH MADA}\n\n"
        f"\\textbf{{YOGYAKARTA}}\n\n\\textbf{{{pth.YEAR}}}\n\n@@ENDCENTER\n\n@@PAGEBREAK\n\n"
        "@@CENTER\n\n\\textbf{ABSTRACT}\n\n"
        f"\\textbf{{{esc(title)}}}\n\nBy\n\n{pth.NAME}\n\nNIM {pth.NIM}\n\n@@ENDCENTER\n\n"
        f"{abstract}\n\n\\textbf{{Keywords}}: {kw}\n\n@@PAGEBREAK\n\n"
        "@@CENTER\n\n\\textbf{CONTENTS}\n\n@@ENDCENTER\n\n"
        "ABSTRACT\n\nLIST OF TABLES\n\nLIST OF FIGURES\n\n"
        + "".join(f"{ind}{t}\n\n" for ind, t in toc) + "@@PAGEBREAK\n\n"
        "@@CENTER\n\n\\textbf{LIST OF TABLES}\n\n@@ENDCENTER\n\n"
        + "".join(f"Table {n}. {t}\n\n" for n, t in lot) + "@@PAGEBREAK\n\n"
        "@@CENTER\n\n\\textbf{LIST OF FIGURES}\n\n@@ENDCENTER\n\n"
        + "".join(f"Figure {n}. {t}\n\n" for n, t in lof))
    app = body.find("\\section*{APPENDIX")
    main, appendix = (body[:app], body[app:]) if app >= 0 else (body, "")
    return ("\\documentclass{report}\\usepackage{natbib}\n\\begin{document}\n" + cover + main
            + "\\section*{REFERENCES}\n\n@@REFS\n\n" + appendix + "\n\\end{document}\n")


def run_pandoc(tex):
    cmd = [pdx.PANDOC, "-f", "latex", "-t", "docx", "--reference-doc", str(pdx.BUILD / "reference.docx"),
           "--resource-path", str(ROOT / "paper"), "--citeproc", "-o", str(OUT)]
    cmd += sum([["--bibliography", str(b)] for b in BIBS], [])
    r = subprocess.run(cmd, input=tex, capture_output=True, text=True, cwd=TH)
    if r.returncode:
        sys.exit(r.stderr)
    for line in r.stderr.splitlines():
        if "Deprecated" not in line:
            print("  pandoc:", line[:200])


PARA = r"<w:p>(?:(?!</w:p>).)*?</w:p>|<w:p [^>]*>(?:(?!</w:p>).)*?</w:p>"


def ptext(p):
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))


def set_ppr(p, xml):
    if "<w:pPr>" in p:
        return p.replace("<w:pPr>", "<w:pPr>" + xml, 1)
    return re.sub(r"(<w:p(?: [^>]*)?>)", r"\1<w:pPr>" + xml + "</w:pPr>", p, count=1)


def finish():
    with zipfile.ZipFile(OUT) as z:
        files = {n: z.read(n) for n in z.namelist()}
    st = files["word/styles.xml"].decode()
    # chapter headings: centred, new page; section headings stay left
    m = re.search(r'<w:style [^>]*w:styleId="Heading1".*?</w:style>', st, re.S)
    st = st.replace(m.group(0), m.group(0).replace("<w:pPr>", '<w:pPr><w:pageBreakBefore/><w:jc w:val="center"/>', 1))
    files["word/styles.xml"] = st.encode()
    doc = files["word/document.xml"].decode()
    paras = list(re.finditer(PARA, doc, re.S))
    # bibliography paragraphs (pandoc puts them at the end) move under the REFERENCES heading
    bib = [p.group(0) for p in paras if 'w:val="Bibliography"' in p.group(0)]
    for b in bib:
        doc = doc.replace(b, "", 1)
    out, center, brk = [], False, False
    for pm in re.finditer(PARA + r"|(?s:.)", doc, re.S):
        p = pm.group(0)
        if not p.startswith("<w:p"):
            out.append(p)
            continue
        t = ptext(p).strip()
        if t == "@@CENTER":
            center = True
            continue
        if t == "@@ENDCENTER":
            center = False
            continue
        if t == "@@BLANK":
            out.append("<w:p/>")
            continue
        if t == "@@PAGEBREAK":
            brk = True
            continue
        if t == "@@REFS":
            out.extend(bib)
            continue
        if t.startswith("@@IND "):
            p = re.sub(r"@@IND ", "", p, count=1)
            p = set_ppr(p, '<w:ind w:left="567"/>')
        if center:
            p = set_ppr(p, '<w:jc w:val="center"/>')
        if brk:
            p, brk = set_ppr(p, "<w:pageBreakBefore/>"), False
        out.append(p)
    files["word/document.xml"] = "".join(out).encode()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
    pdx.postprocess(OUT)


def main():
    thesis = (TH / "thesis.tex").read_text()
    names = re.findall(r"\\input\{generated/(chapter\d|appendix)\}", thesis)
    body = "\n\n".join(strip_comments((GEN / f"{n}.tex").read_text()) for n in names)
    labels = number(body)
    body = convert(body, labels)
    title, abstract, kw = front(thesis)
    tex = doc_tex(title, abstract, kw, body, contents(body), captions(body, "Table"), captions(body, "Figure"))
    (pdx.BUILD / "thesis_docx_input.tex").write_text(tex)
    run_pandoc(tex)
    finish()
    print("wrote", OUT.relative_to(ROOT), f"({OUT.stat().st_size / 1e6:.1f} MB)",
          "unresolved refs:", body.count("?") and len(re.findall(r"(?:Table|Fig\.|Section|Appendix) \?", body)))


if __name__ == "__main__":
    main()
