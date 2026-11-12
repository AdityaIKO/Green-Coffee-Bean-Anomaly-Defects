"""Resolve references through Crossref (DOI or title query) and arXiv.

Input: refs/ref_list.yaml with entries {key, doi?, arxiv?, query?}.
Output: refs/ref_check.csv and refs/references.bib (BibTeX from Crossref / arXiv).
"""
import csv
import pathlib
import re
import time
import xml.etree.ElementTree as ET

import requests
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
REFS = ROOT / "refs"
UA = {"User-Agent": "coffee-shift-refcheck/0.1 (research script)"}


def crossref_doi(doi):
    r = requests.get(f"https://api.crossref.org/works/{doi}", headers=UA, timeout=60)
    return r.json()["message"] if r.status_code == 200 else None


def crossref_query(q):
    r = requests.get("https://api.crossref.org/works", headers=UA, timeout=60,
                     params={"query.bibliographic": q, "rows": 1})
    items = r.json()["message"]["items"] if r.status_code == 200 else []
    return items[0] if items else None


def bibtex_for_doi(doi):
    r = requests.get(f"https://doi.org/{doi}", headers={**UA, "Accept": "application/x-bibtex"}, timeout=60)
    return r.text.strip() if r.status_code == 200 else ""


def arxiv(aid):
    r = requests.get("https://export.arxiv.org/api/query", params={"id_list": aid}, headers=UA, timeout=60)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ET.fromstring(r.text).find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None
    title = re.sub(r"\s+", " ", e.find("a:title", ns).text).strip()
    authors = [a.find("a:name", ns).text for a in e.findall("a:author", ns)]
    year = e.find("a:published", ns).text[:4]
    return title, authors, year


def main():
    entries = yaml.safe_load((REFS / "ref_list.yaml").read_text())
    rows, bibs = [], []
    for e in entries:
        key = e["key"]
        row = {"key": key, "status": "", "doi": e.get("doi", ""), "arxiv": e.get("arxiv", ""),
               "title": "", "year": "", "venue": "", "first_author": "", "note": e.get("note", "")}
        if e.get("arxiv"):
            got = arxiv(e["arxiv"])
            if got:
                title, authors, year = got
                row.update(status="arxiv-ok", title=title, year=year, first_author=authors[0], venue="arXiv")
                bibs.append(f"@misc{{{key},\n  title = {{{title}}},\n  author = {{{' and '.join(authors)}}},\n"
                            f"  year = {{{year}}},\n  eprint = {{{e['arxiv']}}},\n  archivePrefix = {{arXiv}}\n}}")
            else:
                row["status"] = "arxiv-NOT-FOUND"
        else:
            msg = crossref_doi(e["doi"]) if e.get("doi") else crossref_query(e["query"])
            if msg:
                row.update(
                    status="doi-ok" if e.get("doi") else "query-match-CHECK",
                    doi=msg.get("DOI", ""), title=(msg.get("title") or [""])[0],
                    year=str((msg.get("issued", {}).get("date-parts") or [[""]])[0][0]),
                    venue=(msg.get("container-title") or [""])[0],
                    first_author=((msg.get("author") or [{}])[0]).get("family", ""))
                bib = bibtex_for_doi(row["doi"])
                if bib:
                    bibs.append(re.sub(r"^@(\w+)\{[^,]*,", lambda m: f"@{m.group(1)}{{{key},", bib, count=1))
            else:
                row["status"] = "NOT-FOUND"
        rows.append(row)
        print(f"{row['status']:18} {key:28} {row['year']:5} {row['title'][:70]}")
        time.sleep(0.3)
    with (REFS / "ref_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (REFS / "references.bib").write_text("\n\n".join(bibs) + "\n")


if __name__ == "__main__":
    main()
