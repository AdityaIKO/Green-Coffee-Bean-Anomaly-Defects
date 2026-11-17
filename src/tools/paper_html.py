"""Build a single self-contained HTML version of paper/main.tex (figures and tables included).

Usage: python src/tools/paper_html.py [pandoc_binary] [--fragment out.html]
Writes paper/main.html (a complete HTML document). With --fragment it also writes the same page without the
<!doctype>/<html>/<head>/<body> wrapper (for hosts that add their own).
Steps: expand \\input, drop comments, number sections, tables and figures as LaTeX does and resolve \\ref,
remove layout-only commands (resizebox, minipage, FloatBarrier), take title, author, abstract and keywords
from the front matter, then convert with pandoc (citeproc for references, MathML for maths) and embed the
figure PNGs as data URIs.
"""
import base64
import pathlib
import re
import subprocess
import sys
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"


def expand(path):
    out = []
    for line in path.read_text().splitlines():
        s = line.lstrip()
        if s.startswith("%"):
            continue
        line = re.sub(r"(?<!\\)%.*$", "", line)
        m = re.match(r"\s*\\input\{([^}]+)\}", line)
        if m:
            f = PAPER / (m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
            out.append(expand(f))
            continue
        out.append(line)
    return "\n".join(out)


def number(tex):
    labels, sec, sub = {}, 0, 0
    tab = fig = 0
    pos = []
    for m in re.finditer(r"\\(section|subsection)(\*?)\{|\\begin\{(table\*?|figure\*?|longtable)\}|\\label\{([^}]+)\}", tex):
        if m.group(1):
            if m.group(2):
                pos.append(("unnumbered", None))
                continue
            if m.group(1) == "section":
                sec, sub = sec + 1, 0
                pos.append(("sec", str(sec)))
            else:
                sub += 1
                pos.append(("sec", f"{sec}.{sub}"))
        elif m.group(3):
            if m.group(3).startswith("table"):
                tab += 1
                pos.append(("tab", str(tab)))
            else:
                fig += 1
                pos.append(("fig", str(fig)))
        elif m.group(4) and pos:
            labels[m.group(4)] = pos[-1][1]
    return labels


def clean(tex, labels):
    tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), tex)
    tex = tex.replace("Table~", "Table ").replace("Fig.~", "Fig. ").replace("Section~", "Section ")
    tex = re.sub(r"\\resizebox\{[^}]*\}\{!\}\{\s*\n", "", tex)
    tex = tex.replace("\\end{tabular}}", "\\end{tabular}")
    tex = re.sub(r"\\begin\{minipage\}\{[^}]*\}\\footnotesize\s*", "\n\n", tex).replace("\\end{minipage}", "\n\n")
    for cmd in ("\\FloatBarrier", "\\par\\smallskip", "\\centering", "\\small", "\\clearpage"):
        tex = tex.replace(cmd, "")
    tex = tex.replace("table*", "table").replace("figure*", "figure")
    # number captions the way LaTeX does
    t = f = 0

    def cap(m):
        nonlocal t, f
        env = m.group(1)
        if env == "table":
            t += 1
            return m.group(0) + f"Table {t}. "
        f += 1
        return m.group(0) + f"Figure {f}. "
    out, envs = [], []
    for tok in re.split(r"(\\begin\{(?:table|figure|longtable)\}|\\end\{(?:table|figure|longtable)\}|\\caption\{)", tex):
        if tok.startswith("\\begin{"):
            envs.append(tok[7:-1])
        elif tok.startswith("\\end{") and envs:
            envs.pop()
        elif tok == "\\caption{" and envs:
            env = envs[-1]
            if env in ("table", "longtable"):
                t += 1
                tok = tok + f"Table {t}. "
            else:
                f += 1
                tok = tok + f"Figure {f}. "
        out.append(tok)
    tex = "".join(out)
    tex = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]+)\.pdf\}", r"\\includegraphics{figures/\2.png}", tex)
    return tex


def front(tex):
    g = lambda pat: (re.search(pat, tex, re.S).group(1).strip() if re.search(pat, tex, re.S) else "")  # noqa: E731
    title = " ".join(g(r"\\title\{(.*?)\}\s*\n\s*\n").split()) or " ".join(g(r"\\title\{(.*?)\}\n\\author").split())
    author = g(r"\\author\{(.*?)\}")
    abstract = g(r"\\begin\{abstract\}(.*?)\\end\{abstract\}")
    kw = g(r"\\begin\{keyword\}(.*?)\\end\{keyword\}").replace("\\sep", ";")
    body = tex[tex.index("\\end{frontmatter}") + len("\\end{frontmatter}"):tex.index("\\bibliographystyle")]
    return title, author, abstract, " ".join(kw.split()), body


def pandoc(pd, tex):
    bibs = [str(ROOT / "refs/references.bib"), str(PAPER / "extra.bib")]
    doc = "\\documentclass{article}\\usepackage{natbib}\\begin{document}\n" + tex + "\n\\end{document}\n"
    cmd = [pd, "-f", "latex", "-t", "html5", "--math-method=mathml", "--shift-heading-level-by=1", "--citeproc", "--section-divs", "--number-sections",
           "--wrap=none", "--resource-path", str(PAPER)] + sum([["--bibliography", b] for b in bibs], [])
    r = subprocess.run(cmd, input=doc, capture_output=True, text=True, cwd=PAPER)
    if r.returncode:
        sys.exit(r.stderr)
    if r.stderr.strip():
        print(r.stderr.strip()[:2000])
    return r.stdout


def embed(html):
    def rep(m):
        p = PAPER / m.group(1)
        data = base64.b64encode(p.read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'
    return re.sub(r'src="(figures/[^"]+\.png)"', rep, html)


CSS = """
/* Layout: one reading column for a journal draft; tables and figures may scroll inside their own box. */
:root {
  --paper: #fbfbf9; --ink: #1d221f; --muted: #5d665f; --rule: #d9ddd6; --accent: #2f6b4f; --figbg: #ffffff;
  --tablehead: #eef2ec;
  --serif: "Source Serif 4", "Source Serif Pro", Georgia, serif;
  --sans: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --paper: #141815; --ink: #e4e8e3; --muted: #a3ada5; --rule: #343b36; --accent: #7cc4a0; --figbg: #f4f5f2;
  --tablehead: #1f2621; color-scheme: dark } }
:root[data-theme="dark"] {
  --paper: #141815; --ink: #e4e8e3; --muted: #a3ada5; --rule: #343b36; --accent: #7cc4a0; --figbg: #f4f5f2;
  --tablehead: #1f2621; color-scheme: dark }
body { background: var(--paper); color: var(--ink); font: 17px/1.6 var(--serif); margin: 0; }
.page { max-width: 46rem; margin: 0 auto; padding-block: 2.5rem 4rem;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
.status { font: 600 0.75rem/1.4 var(--sans); letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }
h1 { font: 600 1.85rem/1.25 var(--sans); text-wrap: balance; margin: 0.4rem 0 0.8rem; }
.byline { font: 0.95rem/1.5 var(--sans); color: var(--muted); margin: 0 0 1.8rem; }
h2, h3 { font-family: var(--sans); text-wrap: balance; line-height: 1.3; }
h2 { font-size: 1.35rem; margin: 2.6rem 0 0.8rem; padding-top: 1rem; border-top: 1px solid var(--rule); }
h3 { font-size: 1.08rem; margin: 2rem 0 0.6rem; }
.header-section-number { color: var(--accent); margin-right: 0.45em; font-variant-numeric: tabular-nums; }
.box { border: 1px solid var(--rule); border-radius: 6px; padding: 1rem 1.2rem; margin: 0 0 1.4rem; }
.box h2 { border: 0; margin: 0 0 0.5rem; padding: 0; font-size: 0.8rem; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--muted); }
.box p { margin: 0.4rem 0; }
.box ul { margin: 0.2rem 0; padding-left: 1.2rem; }
.kw { font: 0.9rem/1.5 var(--sans); color: var(--muted); }
nav.toc { font: 0.92rem/1.6 var(--sans); }
nav.toc ol { margin: 0; padding-left: 1.2rem; }
nav.toc a { color: var(--ink); text-decoration: none; border-bottom: 1px solid var(--rule); }
a { color: var(--accent); }
p { margin: 0 0 1rem; }
figure { margin: 2rem 0; }
figure img, .figure img { display: block; width: 100%; height: auto; background: var(--figbg); border-radius: 4px;
  padding: 0.5rem; box-sizing: border-box; }
figcaption, caption, .caption { font: 0.88rem/1.5 var(--sans); color: var(--muted); text-align: left; caption-side: top;
  padding: 0 0 0.6rem; }
.table-wrap { overflow-x: auto; margin: 1.8rem 0; }
table { border-collapse: collapse; font: 0.85rem/1.4 var(--sans); font-variant-numeric: tabular-nums; min-width: 100%; }
th, td { padding: 0.35rem 0.6rem; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; white-space: normal; min-width: 11rem; }
thead th { background: var(--tablehead); font-weight: 600; }
math { font-size: 1.02em; }
#refs, .references { font-size: 0.9rem; }
#refs > div, .csl-entry { margin: 0 0 0.6rem; padding-left: 1.4rem; text-indent: -1.4rem; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
"""


def main():
    args = sys.argv[1:]
    pd = args[0] if args and not args[0].startswith("--") else str(ROOT / ".tools/bin/pandoc")
    frag_out = args[args.index("--fragment") + 1] if "--fragment" in args else None
    raw = expand(PAPER / "main.tex")
    labels = number(raw)
    title, author, abstract, kw, body = front(raw)
    body = clean(body, labels)
    html = pandoc(pd, body)
    abstract_html = pandoc(pd, abstract)
    html = embed(html)
    # wrap generated tables so wide ones scroll inside their own box
    html = re.sub(r"(<table.*?</table>)", r'<div class="table-wrap">\1</div>', html, flags=re.S)
    hl = "".join(f"<li>{x}</li>" for x in (PAPER / "highlights.txt").read_text().splitlines() if x.strip())
    secs = re.findall(r'<section id="([^"]+)" class="level2[^>]*>\s*<h2[^>]*><span class="header-section-number">([^<]+)</span>\s*([^<]+)</h2>', html)
    toc = "".join(f'<li><a href="#{i}">{t.strip()}</a></li>' for i, n, t in secs)
    name = re.sub(r"\\[a-z]+\{([^}]*)\}", r"\1", author)
    content = f"""<title>Coffee Defects Under Shift</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap">
<style>{CSS}</style>
<div class="page">
<div class="status">Manuscript draft, {date.today():%d %B %Y}. Not for circulation.</div>
<h1>{title}</h1>
<p class="byline">{name}, Universitas Gadjah Mada, Yogyakarta</p>
<div class="box"><h2>Highlights</h2><ul>{hl}</ul></div>
<div class="box"><h2>Abstract</h2>{abstract_html}<p class="kw">Keywords: {kw}</p></div>
<div class="box"><h2>Contents</h2><nav class="toc"><ol>{toc}</ol></nav></div>
{html}
</div>
"""
    full = "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n</head>\n<body>\n" + content + "</body>\n</html>\n"
    (PAPER / "main.html").write_text(full)
    if frag_out:
        pathlib.Path(frag_out).write_text(content)
    print(f"wrote paper/main.html ({len(full) / 1e6:.1f} MB), {len(secs)} sections, {len(labels)} labels")


if __name__ == "__main__":
    main()
