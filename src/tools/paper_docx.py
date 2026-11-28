"""Build the Word submission files for Smart Agricultural Technology from the LaTeX sources.

Usage: python src/tools/paper_docx.py
Writes paper/submission/: manuscript.docx, supplement.docx, highlights.docx, cover_letter.docx, figures/.
Pipeline: the LaTeX preprocessing of paper_html.py (expand \\input, resolve \\ref to numbers, number captions),
a title page built from main.tex, pandoc (latex -> docx) with a reference .docx for the styles and the
Elsevier numbered CSL for references, then fixes in the .docx XML: A4 page, 2.5 cm margins,
page-number footer (no line numbers, at the author's request), page breaks, full-width tables, yellow highlight on [TO FILL ...] placeholders.
Styles: Times New Roman 12 pt, 1.5 line spacing, black numbered headings, no coloured text, tables with
horizontal rules only (no shading, no vertical rules).
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_html import clean, expand, number  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
SUB = PAPER / "submission"
BUILD = SUB / "build"
PANDOC = str(ROOT / ".tools/bin/pandoc")
CSL = BUILD / "elsevier-with-titles.csl"
BIBS = [ROOT / "refs/references.bib", PAPER / "extra.bib"]
FONT = "Times New Roman"
EMAIL = "wijanarko.adityawahyu@gmail.com"
AUTHOR = "Aditya Wahyu Wijanarko"
TODO_DEPT = "[TO FILL: department and full postal address]"
TODO_FUND = ("[TO FILL: funding statement, for example: This research did not receive any specific grant from "
             "funding agencies in the public, commercial, or not-for-profit sectors.]")
TODO_AI = "[TO FILL: declaration of generative AI use; draft in paper/ai_declaration_draft.md]"


# ---------------------------------------------------------------- reference document (styles)
def reference_docx():
    out = BUILD / "reference.docx"
    raw = subprocess.run([PANDOC, "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout
    out.write_bytes(raw)
    with zipfile.ZipFile(out) as z:
        files = {n: z.read(n) for n in z.namelist()}
    st = files["word/styles.xml"].decode()
    st = re.sub(r"<w:color [^>]*/>", "", st)  # black text everywhere
    st = re.sub(r"<w:rFonts [^>]*/>", f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>', st)
    st = re.sub(r"<w:sz w:val=\"\d+\"/>", "", st)
    st = re.sub(r"<w:szCs w:val=\"\d+\"/>", "", st)
    # defaults: 12 pt, 1.5 lines, Times New Roman
    st = re.sub(r"<w:rPrDefault>.*?</w:rPrDefault>",
                f'<w:rPrDefault><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>'
                '<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>', st, flags=re.S)
    st = re.sub(r"<w:pPrDefault>.*?</w:pPrDefault>",
                '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="360" w:lineRule="auto"/></w:pPr></w:pPrDefault>',
                st, flags=re.S)
    st = re.sub(r'(<w:spacing [^>]*?)w:line="\d+"', r"\1", st)  # styles inherit 1.5 lines

    def restyle(sid, rpr, ppr=""):
        nonlocal st
        m = re.search(rf'<w:style [^>]*w:styleId="{sid}".*?</w:style>', st, re.S)
        if not m:
            return
        block = m.group(0)
        block = re.sub(r"<w:rPr>.*?</w:rPr>", "", block, flags=re.S)
        if ppr:
            block = re.sub(r"<w:pPr>.*?</w:pPr>", "", block, flags=re.S)
            block = block.replace("</w:style>", f"<w:pPr>{ppr}</w:pPr></w:style>")
        block = block.replace("</w:style>", f"<w:rPr>{rpr}</w:rPr></w:style>")
        st = st.replace(m.group(0), block)

    keep = '<w:keepNext/><w:keepLines/>'
    restyle("Title", '<w:b/><w:sz w:val="32"/>', f'{keep}<w:spacing w:before="0" w:after="240"/><w:jc w:val="left"/>')
    restyle("Author", '<w:sz w:val="24"/>', '<w:spacing w:after="120"/><w:jc w:val="left"/>')
    restyle("Heading1", '<w:b/><w:sz w:val="28"/>', f'{keep}<w:spacing w:before="360" w:after="120"/><w:outlineLvl w:val="0"/>')
    restyle("Heading2", '<w:b/><w:sz w:val="24"/>', f'{keep}<w:spacing w:before="240" w:after="120"/><w:outlineLvl w:val="1"/>')
    restyle("Heading3", '<w:b/><w:i/><w:sz w:val="24"/>', f'{keep}<w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="2"/>')
    restyle("TableCaption", '<w:sz w:val="22"/>', f'{keep}<w:spacing w:before="240" w:after="120"/>')
    restyle("ImageCaption", '<w:sz w:val="22"/>', '<w:spacing w:before="60" w:after="240"/>')
    restyle("Compact", '<w:sz w:val="22"/>', '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>')
    restyle("Bibliography", '<w:sz w:val="22"/>', '<w:spacing w:after="80"/><w:ind w:left="567" w:hanging="567"/>')
    restyle("Hyperlink", '<w:u w:val="none"/>')
    # table style: horizontal rules above and below, rule under the header row, no shading or vertical rules
    tbl = ('<w:style w:type="table" w:default="1" w:styleId="Table"><w:name w:val="Table"/><w:basedOn w:val="TableNormal"/>'
           '<w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="20"/></w:rPr>'
           '<w:tblPr><w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/></w:tblBorders>'
           '<w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr>'
           '<w:tblStylePr w:type="firstRow"><w:rPr><w:b/></w:rPr><w:tcPr><w:tcBorders>'
           '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr></w:tblStylePr></w:style>')
    st = re.sub(r'<w:style w:type="table"[^>]*w:styleId="Table".*?</w:style>', tbl, st, flags=re.S)
    if 'w:styleId="Table"' not in st:
        st = st.replace("</w:styles>", tbl + "</w:styles>")
    files["word/styles.xml"] = st.encode()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
    return out


# ---------------------------------------------------------------- post-processing of a pandoc .docx
FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r>'
          '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
          '<w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')


TEXT_WIDTH = 11906 - 2 * 1418  # A4 minus 2.5 cm margins, in twentieths of a point


def fit_columns(m):
    tbl = m.group(0)
    rows = re.findall(r"<w:tr[ >].*?</w:tr>", tbl, re.S)
    grid = re.findall(r"<w:gridCol [^>]*/>", tbl)
    n = len(grid)
    if not n or not rows:
        return tbl
    weight = [7.0] * n
    for ri, row in enumerate(rows):
        cells = re.findall(r"<w:tc>.*?</w:tc>", row, re.S)
        if len(cells) != n:
            return tbl  # merged cells: leave pandoc's widths
        for j, c in enumerate(cells):
            t = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", c))
            words = max((len(x) for x in t.split()), default=0)
            need = len(t) if (ri and len(t) <= 14) else max(words, min(len(t), 34 if ri else 12))
            weight[j] = max(weight[j], need + 2)  # + cell padding
    total = sum(weight)
    widths = [int(TEXT_WIDTH * w / total) for w in weight]
    tbl = re.sub(r"<w:tblGrid>.*?</w:tblGrid>",
                 "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>", tbl, flags=re.S)

    def fix_row(rm):
        k = [0]

        def fix_cell(cm):
            c = cm.group(0)
            w = widths[min(k[0], n - 1)]
            k[0] += 1
            if "<w:tcW " in c:
                return re.sub(r"<w:tcW [^>]*/>", f'<w:tcW w:w="{w}" w:type="dxa"/>', c)
            if "<w:tcPr>" in c:
                return c.replace("<w:tcPr>", f'<w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>', 1)
            return c.replace("<w:tc>", f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>', 1)
        return re.sub(r"<w:tc>.*?</w:tc>", fix_cell, rm.group(0), flags=re.S)
    return re.sub(r"<w:tr[ >].*?</w:tr>", fix_row, tbl, flags=re.S)


def postprocess(path, line_numbers=False, breaks_before=(), single_spacing=False):
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    if single_spacing:  # letters: single line spacing so the letter fits one page
        st = files["word/styles.xml"].decode()
        st = st.replace('w:line="360" w:lineRule="auto"', 'w:line="252" w:lineRule="auto"')
        files["word/styles.xml"] = st.encode()
    doc = files["word/document.xml"].decode()
    # footer part with a PAGE field
    files["word/footer_pages.xml"] = FOOTER.encode()
    rels = files["word/_rels/document.xml.rels"].decode()
    if "footer_pages.xml" not in rels:
        rels = rels.replace("</Relationships>", '<Relationship Id="rIdFooterPages" Type="http://schemas.openxmlformats.org/'
                            'officeDocument/2006/relationships/footer" Target="footer_pages.xml"/></Relationships>')
    files["word/_rels/document.xml.rels"] = rels.encode()
    ct = files["[Content_Types].xml"].decode()
    if "footer_pages.xml" not in ct:
        ct = ct.replace("</Types>", '<Override PartName="/word/footer_pages.xml" ContentType="application/'
                        'vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
    files["[Content_Types].xml"] = ct.encode()
    # one section: A4, 2.5 cm margins, footer, continuous line numbers
    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooterPages"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1418" w:right="1418" w:bottom="1418" w:left="1418" w:header="709" w:footer="709" w:gutter="0"/>'
            + ('<w:lnNumType w:countBy="1" w:distance="284" w:restart="continuous"/>' if line_numbers else "")
            + '</w:sectPr>')
    doc = re.sub(r"<w:sectPr\b.*?</w:sectPr>", "", doc, flags=re.S)
    doc = doc.replace("</w:body>", sect + "</w:body>")
    if 'xmlns:r="' not in doc[:3000]:
        doc = doc.replace("<w:document ", '<w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" ', 1)
    # tables: full width; column widths in proportion to the longest entry of each column (headers may wrap)
    doc = re.sub(r"<w:tblW [^>]*/>", '<w:tblW w:w="5000" w:type="pct"/>', doc)
    doc = re.sub(r"<w:tbl>.*?</w:tbl>", fit_columns, doc, flags=re.S)
    # keep a table caption with its table
    # page breaks before chosen headings or paragraphs (matched on their text)
    for text in breaks_before:
        m = None
        for pm in re.finditer(r"<w:p>(?:(?!</w:p>).)*?</w:p>|<w:p [^>]*>(?:(?!</w:p>).)*?</w:p>", doc, re.S):
            t = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", pm.group(0)))
            if re.sub(r"^\d+(\.\d+)*", "", t.strip()).strip().startswith(text):
                m = pm
                break
        if m:
            p = m.group(0)
            if "<w:pPr>" in p:
                p2 = p.replace("<w:pPr>", "<w:pPr><w:pageBreakBefore/>", 1)
            else:
                p2 = re.sub(r"(<w:p(?: [^>]*)?>)", r"\1<w:pPr><w:pageBreakBefore/></w:pPr>", p, count=1)
            doc = doc.replace(p, p2, 1)
        else:
            print("page break anchor not found:", text)
    # yellow highlight on placeholders (each placeholder sits in one run)

    def hl(m):
        run = m.group(0)
        if "[TO FILL" not in run:
            return run
        if "<w:rPr>" in run:
            return run.replace("<w:rPr>", '<w:rPr><w:highlight w:val="yellow"/>', 1)
        return re.sub(r"(<w:r(?: [^>]*)?>)", r'\1<w:rPr><w:highlight w:val="yellow"/></w:rPr>', run, count=1)
    doc = re.sub(r"<w:r>(?:(?!</w:r>).)*?</w:r>|<w:r [^>]*>(?:(?!</w:r>).)*?</w:r>", hl, doc, flags=re.S)
    files["word/document.xml"] = doc.encode()
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
    tmp.replace(path)


def run_pandoc(tex, out, fmt="latex", extra=()):
    ref = BUILD / "reference.docx"
    cmd = [PANDOC, "-f", fmt, "-t", "docx", "--reference-doc", str(ref), "--resource-path", str(PAPER),
           "-o", str(out)] + list(extra)
    if fmt == "latex":
        cmd += ["--citeproc", "--csl", str(CSL)] + sum([["--bibliography", str(b)] for b in BIBS], [])
    r = subprocess.run(cmd, input=tex, capture_output=True, text=True, cwd=PAPER)
    if r.returncode:
        sys.exit(r.stderr)
    for line in r.stderr.splitlines():
        if "Deprecated" not in line:
            print("  pandoc:", line[:200])


def docx_tex(tex, labels, prefix=""):
    tex = clean(tex, labels)
    if prefix:  # supplement: S-numbered captions and references
        tex = re.sub(r"\\caption\{(Table|Figure) (\d+)\. ", lambda m: f"\\caption{{{m.group(1)} {prefix}{m.group(2)}. ", tex)
    # longtable: keep the first header only (pandoc would print the repeated-header block as a second row)
    tex = re.sub(r"\\endfirsthead.*?\\endhead", "", tex, flags=re.S)
    tex = re.sub(r"\\includegraphics(\[[^\]]*\])?\{(fig_[^}/]+\.png)\}", r"\\includegraphics{figures/\2}", tex)
    tex = re.sub(r"\\includegraphics\{(figures/[^}]+)\}", r"\\includegraphics[width=\\textwidth]{\1}", tex)
    tex = tex.replace("\\\\begin{center}", "").replace("\\end{center}", "")
    return tex


def tex_escape(t):
    return t.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("#", "\\#")


# ---------------------------------------------------------------- manuscript
def manuscript():
    raw = expand(PAPER / "main.tex")
    labels = number(raw)
    title = " ".join(re.search(r"\\title\{(.*?)\}\s*\n\s*\n", raw, re.S).group(1).split())
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, re.S).group(1).strip()
    kw = " ".join(re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", raw, re.S).group(1).replace("\\sep", ";").split()).replace(" ;", ";")
    body = raw[raw.index("\\end{frontmatter}") + len("\\end{frontmatter}"):raw.index("\\bibliographystyle")]
    # end matter in journal order; the AI declaration goes directly before the references (Guide for Authors)
    endm = {}
    for name in ("Data and code availability", "CRediT authorship contribution statement", "Declaration of competing interest",
                 "Funding", "Declaration of generative AI and AI-assisted technologies in the writing process"):
        m = re.search(r"\\section\*\{" + re.escape(name) + r"\}(.*?)(?=\\section\*\{|\Z)", body, re.S)
        endm[name] = m.group(1).replace("\\label{sec:data-availability}", "").strip() if m else ""
        if m:
            body = body.replace(m.group(0), "")
    endm["Funding"] = TODO_FUND
    endm["Declaration of generative AI and AI-assisted technologies in the writing process"] = TODO_AI
    hl = [x for x in (PAPER / "highlights.txt").read_text().splitlines() if x.strip()]
    front = (f"\\title{{{title}}}\n\\author{{{AUTHOR}\\textsuperscript{{a,*}}}}\n\\date{{}}\n\\begin{{document}}\\maketitle\n"
             f"\\textsuperscript{{a}}{TODO_DEPT}, Universitas Gadjah Mada, Yogyakarta, Indonesia\n\n"
             f"\\textsuperscript{{*}}Corresponding author: {AUTHOR}. E-mail: {EMAIL}\n\n"
             "\\section*{Highlights}\n\\begin{itemize}\n" + "".join(f"\\item {tex_escape(h)}\n" for h in hl) + "\\end{itemize}\n\n"
             f"\\section*{{Abstract}}\n{abstract}\n\n\\noindent\\textbf{{Keywords:}} {kw}\n\n")
    tail = ""
    for name in ("CRediT authorship contribution statement", "Declaration of competing interest", "Funding",
                 "Data and code availability", "Declaration of generative AI and AI-assisted technologies in the writing process"):
        tail += f"\\section*{{{name}}}\n{endm[name]}\n\n"
    tail += "\\section*{References}\n\n"
    tex = "\\documentclass{article}\\usepackage{natbib}\n" + front + docx_tex(body, labels) + tail + "\\end{document}\n"
    (BUILD / "manuscript_input.tex").write_text(tex)
    out = SUB / "manuscript.docx"
    run_pandoc(tex, out, extra=["--number-sections"])
    postprocess(out, breaks_before=("Highlights", "Introduction", "References"))
    return out, len(re.findall(r"[A-Za-z0-9]+(?:[-.,{}][A-Za-z0-9]+)*", abstract)), hl


def supplement():
    raw = expand(PAPER / "supplement.tex")
    labels = number(raw)
    labels = {k: "S" + v for k, v in labels.items() if v}
    title = " ".join(re.search(r"\\title\{(.*?)\}", raw, re.S).group(1).split())
    body = raw[raw.index("\\end{frontmatter}") + len("\\end{frontmatter}"):raw.index("\\bibliographystyle")]
    tex = (f"\\documentclass{{article}}\\usepackage{{natbib}}\n\\title{{{title}}}\n\\author{{{AUTHOR}}}\n\\date{{}}\n"
           "\\begin{document}\\maketitle\n" + docx_tex(body, labels, prefix="S") + "\\section*{References}\n\n\\end{document}\n")
    (BUILD / "supplement_input.tex").write_text(tex)
    out = SUB / "supplement.docx"
    run_pandoc(tex, out)
    postprocess(out, line_numbers=False)
    return out


def highlights(hl):
    md = "# Highlights\n\n" + "".join(f"- {h}\n" for h in hl)
    out = SUB / "highlights.docx"
    run_pandoc(md, out, fmt="markdown")
    postprocess(out, line_numbers=False)


def cover_letter(title):
    md = (SUB / "build/cover_letter.md").read_text().replace("{{TITLE}}", title)
    out = SUB / "cover_letter.docx"
    run_pandoc(md, out, fmt="markdown")
    postprocess(out, line_numbers=False, single_spacing=True)


def figures():
    fd = SUB / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    order = ["fig_drop_binary", "fig_matrix_binary", "fig_factor_background", "fig_factor_resolution",
             "fig_defect_recall", "fig_confusion_pair", "fig_fewshot", "fig_conformal", "fig_amadea"]
    for i, f in enumerate(order, 1):
        shutil.copy(PAPER / "figures" / f"{f}.pdf", fd / f"Figure_{i}.pdf")
        shutil.copy(PAPER / "figures" / f"{f}.tif", fd / f"Figure_{i}.tif")
    for j, f in enumerate(["fig_gradcam_resnet50", "fig_gradcam_dinov2_b14"]):
        from PIL import Image
        im = Image.open(PAPER / "figures" / f"{f}.png").convert("RGB")
        im.save(fd / f"Figure_S1{'ab'[j]}.tif", dpi=(300, 300), compression="tiff_lzw")
    return order


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    reference_docx()
    out, words, hl = manuscript()
    supplement()
    highlights(hl)
    raw = expand(PAPER / "main.tex")
    cover_letter(" ".join(re.search(r"\\title\{(.*?)\}\s*\n\s*\n", raw, re.S).group(1).split()))
    figures()
    print(f"abstract words: {words}; highlight lengths: {[len(h) for h in hl]}")
    for p in sorted(x for x in SUB.glob("*.docx") if not x.name.startswith("._")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
