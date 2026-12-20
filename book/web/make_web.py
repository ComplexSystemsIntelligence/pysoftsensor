# ruff: noqa: E501
"""Build the web edition of the book from the LaTeX source.

The chapters are converted with tex4ht exactly as for the EPUB edition (see
book/epub/make_epub.py: same staging, same e-book preamble, MathML formulas,
SVG algorithm boxes and TikZ figures, PNG figures of the example scripts).
The pages are then laid out as a reading site in the look of the pysoftsensor
documentation: one page per chapter, the table of contents on the left, the
sections of the chapter on the right, previous/next links, and next to every
figure of an example script a link that opens the script as a notebook in
Google Colab.

Requirements: as for the EPUB (book/figures, cover/cover.pdf, tex4ht, biber,
dvisvgm, poppler-utils) plus beautifulsoup4.

Usage: python book/web/make_web.py  ->  book/_build_web/site/ (served as /book/)
"""

from __future__ import annotations

import html
import pathlib
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup

HERE = pathlib.Path(__file__).resolve().parent
BOOK = HERE.parent
sys.path.insert(0, str(BOOK / "epub"))
import make_epub as ep  # noqa: E402

STAGE = BOOK / "_build_web"
SITE = STAGE / "site"
REPO = "ComplexSystemsIntelligence/pysoftsensor"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/gh-pages/notebooks/auto_examples"
TITLE = "Soft Sensors in Python"
SUBTITLE = "A lifecycle methodology with the pysoftsensor toolbox"


# --------------------------------------------------------------------------- build
def stage() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir()
    for name in ["chapters", "bib", "cover", "tables"]:
        if (BOOK / name).exists():
            shutil.copytree(BOOK / name, STAGE / name)
    shutil.copy(BOOK / "references.bib", STAGE)
    for tex in (STAGE / "chapters").glob("*.tex"):
        tex.write_text(ep.tex4ht_safe(tex.read_text()))
    (STAGE / "preamble_epub.tex").write_text(ep.make_preamble())
    main = ep.make_main().replace("This EPUB edition", "This web edition")
    (STAGE / "main_web.tex").write_text(main)
    (STAGE / "main_web.mk4").write_text((BOOK / "epub" / "main_epub.mk4").read_text())
    cfg = (BOOK / "epub" / "epub.cfg").read_text()
    cfg = "\n".join(line for line in cfg.splitlines() if "CoverMetadata" not in line and "AddCss" not in line)
    (STAGE / "web.cfg").write_text(cfg.replace(r"\Preamble{xhtml,mathml}", r"\Preamble{xhtml,mathml,html5,2}"))
    ep.STAGE = STAGE  # figure_png writes into the stage of the module
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(ep.figure_png, sorted((BOOK / "figures").rglob("*.pdf"))))
    subprocess.run(["pdftocairo", "-png", "-f", "1", "-l", "1", "-scale-to-x", "520", "-scale-to-y", "-1",
                    "-singlefile", str(BOOK / "cover" / "cover.pdf"), str(STAGE / "cover")], check=True)
    res = subprocess.run(["make4ht", "-c", "web.cfg", "-e", "main_web.mk4", "main_web.tex"], cwd=STAGE)
    if res.returncode != 0:  # undefined citations of the first pass count as "errors" for make4ht
        if not (STAGE / "main_web.html").exists():
            raise SystemExit(f"make4ht failed with exit status {res.returncode}")
        print(f"warning: make4ht exited with status {res.returncode}; using its output")


# --------------------------------------------------------------------------- layout
def slug(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return "-".join(text.split("-")[:5])


def page_list() -> list[dict]:
    """Pages in reading order with their new file names and titles."""
    n_ch = len(list(STAGE.glob("main_webch*.html")))
    n_ap = len(list(STAGE.glob("main_webap*.html")))
    n_li = len(list(STAGE.glob("main_webli*.html")))
    front = [f"main_webli{i}.html" for i in range(1, n_li)]      # unnumbered front matter
    order = front + [f"main_webch{i}.html" for i in range(1, n_ch + 1)] + \
        [f"main_webap{i}.html" for i in range(1, n_ap + 1)] + [f"main_webli{n_li}.html"]
    pages = []
    for old in order:
        soup = BeautifulSoup((STAGE / old).read_text(encoding="utf-8"), "lxml")
        head = soup.find(["h2"], class_=re.compile("chapterHead|likechapterHead|appendixHead"))
        mark = head.find("span", class_="titlemark") if head else None
        number = ""
        if mark:
            number = mark.get_text(" ", strip=True).replace("Chapter", "").replace("Appendix", "").strip()
            mark.extract()
        title = head.get_text(" ", strip=True) if head else old
        name = f"{number.lower()}-{slug(title)}.html" if number else f"{slug(title)}.html"
        if number.isdigit():
            name = f"{int(number):02d}-{slug(title)}.html"
        pages.append({"old": old, "new": name, "number": number, "title": title})
    return pages


def nav_html(pages: list[dict], current: str | None) -> str:
    items = []
    for p in pages:
        num = f"<span class='num'>{p['number']}</span>" if p["number"] else "<span class='num'></span>"
        cls = " class='current'" if p["new"] == current else ""
        items.append(f"<li{cls}><a href='{p['new']}'>{num}{html.escape(p['title'])}</a></li>")
    return "<nav class='toc' aria-label='Contents'><p class='toc-title'>Contents</p><ol>" + "".join(items) + \
        "</ol></nav>"


def header_html() -> str:
    return (
        "<header class='topbar'><a class='brand' href='index.html'><img src='logo.svg' alt='' width='34' "
        f"height='34' /><span><b>{TITLE}</b><small>{SUBTITLE}</small></span></a>"
        "<nav class='toplinks'><a href='../'>Documentation</a><a href='../auto_examples/index.html'>Examples</a>"
        "<a href='../pysoftsensor-book.pdf'>PDF</a><a href='../pysoftsensor-book.epub'>EPUB</a>"
        f"<a href='https://github.com/{REPO}'>GitHub</a>"
        "<a class='hub' href='https://complexsystemsintelligence.github.io/#textbooks'>All textbooks</a></nav></header>")


FOOTER = ("<footer class='foot'>© 2026 János Abonyi, Tibor Kulcsár, Pál Péter Hanzelik, Alex Kummer, University of Pannonia · "
          "licensed under "
          "<a href='https://creativecommons.org/licenses/by/4.0/'>CC BY 4.0</a> · "
          "web edition of the book, generated from the same LaTeX source as the "
          "<a href='../pysoftsensor-book.pdf'>PDF</a> · software: "
          f"<a href='https://github.com/{REPO}'>pysoftsensor</a> (MIT) · "
          "<code>pip install pysoftsensor</code> · DOI <a href='https://doi.org/10.5281/zenodo.25444307'>10.5281/zenodo.25444307</a></footer>")


BASE = "https://complexsystemsintelligence.github.io/pysoftsensor/book/"
DESCRIPTION = ("Open-access book on soft sensors (inferential sensors, virtual analysers) in Python with the "
               "pysoftsensor toolbox: process and laboratory data, input selection, data-driven, hybrid and recursively "
               "estimated models, validation and continuous validation, deployment at the edge, monitoring, adaptation, "
               "MLOps, energy monitoring and industrial cases, with runnable examples.")

# Bibliographic metadata of the book (Google Scholar inclusion guidelines: citation_* tags on the
# landing page, https://scholar.google.com/intl/en/scholar/inclusion.html; schema.org Book for search).
SCHOLAR_META = f"""<meta name="citation_title" content="{TITLE}: {SUBTITLE}" />
<meta name="citation_author" content="Abonyi, János" />
<meta name="citation_author_institution" content="University of Pannonia, Veszprém, Hungary" />
<meta name="citation_author_orcid" content="0000-0001-8593-1493" />
<meta name="citation_author" content="Kulcsár, Tibor" />
<meta name="citation_author_institution" content="University of Pannonia, Veszprém, Hungary" />
<meta name="citation_author" content="Hanzelik, Pál Péter" />
<meta name="citation_author_orcid" content="0000-0002-4518-2915" />
<meta name="citation_author" content="Kummer, Alex" />
<meta name="citation_author_institution" content="University of Pannonia, Veszprém, Hungary" />
<meta name="citation_author_orcid" content="0000-0002-6550-5101" />
<meta name="citation_publication_date" content="2026/12/18" />
<meta name="citation_publisher" content="University of Pannonia, Complex Systems Intelligence" />
<meta name="citation_language" content="en" />
<meta name="citation_pdf_url" content="https://complexsystemsintelligence.github.io/pysoftsensor/pysoftsensor-book.pdf" />
<meta name="citation_abstract_html_url" content="{BASE}" />
<meta name="citation_keywords" content="soft sensor; inferential sensor; virtual sensor; process analytics; MLOps; data-driven modelling; energy monitoring; Python" />
<meta name="citation_doi" content="10.5281/zenodo.25444307" />
<meta name="DC.identifier" content="https://doi.org/10.5281/zenodo.25444307" />
<meta name="DC.rights" content="CC BY 4.0" />
<script type="application/ld+json">
{{"@context": "https://schema.org", "@type": "Book", "name": "{TITLE}", "alternativeHeadline": "{SUBTITLE}",
 "author": [{{"@type": "Person", "name": "János Abonyi", "sameAs": "https://orcid.org/0000-0001-8593-1493",
   "affiliation": {{"@type": "CollegeOrUniversity", "name": "University of Pannonia"}}}},
   {{"@type": "Person", "name": "Tibor Kulcsár",
   "affiliation": {{"@type": "CollegeOrUniversity", "name": "University of Pannonia"}}}},
   {{"@type": "Person", "name": "Pál Péter Hanzelik", "sameAs": "https://orcid.org/0000-0002-4518-2915"}},
   {{"@type": "Person", "name": "Alex Kummer", "sameAs": "https://orcid.org/0000-0002-6550-5101",
   "affiliation": {{"@type": "CollegeOrUniversity", "name": "University of Pannonia"}}}}],
 "datePublished": "2026-12-18", "inLanguage": "en", "bookFormat": "https://schema.org/EBook", "numberOfPages": 288,
 "isAccessibleForFree": true, "license": "https://creativecommons.org/licenses/by/4.0/",
 "url": "{BASE}", "identifier": "https://doi.org/10.5281/zenodo.25444307", "sameAs": "https://doi.org/10.5281/zenodo.25444307",
 "publisher": {{"@type": "Organization", "name": "University of Pannonia, Complex Systems Intelligence"}},
 "description": "{DESCRIPTION}",
 "encoding": [{{"@type": "MediaObject", "encodingFormat": "application/pdf", "contentUrl": "https://complexsystemsintelligence.github.io/pysoftsensor/pysoftsensor-book.pdf"}},
   {{"@type": "MediaObject", "encodingFormat": "application/epub+zip", "contentUrl": "https://complexsystemsintelligence.github.io/pysoftsensor/pysoftsensor-book.epub"}}]}}
</script>
"""


def wrap(title: str, body: str, left: str, right: str, extra_class: str = "", page: str = "index.html",
         head_extra: str = "") -> str:
    canonical = BASE if page == "index.html" else BASE + page
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)} · {TITLE}</title>
<meta name="description" content="{html.escape(DESCRIPTION)}" />
<meta name="author" content="János Abonyi, Tibor Kulcsár, Pál Péter Hanzelik, Alex Kummer" />
<link rel="canonical" href="{canonical}" />
<meta property="og:title" content="{html.escape(title)} · {TITLE}" />
<meta property="og:type" content="book" />
<meta property="og:url" content="{canonical}" />
<meta property="og:image" content="{BASE}cover.png" />
<meta property="og:description" content="{html.escape(DESCRIPTION)}" />
{head_extra}<link rel="icon" href="../_static/favicon.png" />
<link rel="stylesheet" href="main_web.css" />
<link rel="stylesheet" href="web.css" />
<script data-goatcounter="https://complexsystemsintelligence.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>
</head>
<body class="{extra_class}">
{header_html()}
<div class="layout">
<aside class="left">{left}</aside>
<main class="content">
{body}
</main>
<aside class="right">{right}</aside>
</div>
{FOOTER}
</body>
</html>
"""


def colab_links(soup: BeautifulSoup) -> None:
    seen = set()
    for fig in soup.find_all("figure", class_="figure"):
        img = fig.find("img", src=re.compile(r"^figures/"))
        if not img:
            continue
        m = re.match(r"figures/([^/]+)/(.+)_\d+\.png$", img["src"])
        if not m or m.group(2) in seen:
            continue
        seen.add(m.group(2))
        folder, script = m.groups()
        box = soup.new_tag("p", attrs={"class": "runbox"})
        box.append(BeautifulSoup(
            f"<a class='colab' href='{COLAB}/{folder}/{script}.ipynb'>Open in Colab</a>"
            f"<a href='../auto_examples/{folder}/{script}.html'>Example <code>{script}.py</code> in the gallery</a>",
            "html.parser"))
        fig.append(box)


def tidy(soup: BeautifulSoup) -> None:
    for div in soup.find_all("div", class_="crosslinks"):
        div.decompose()
    for img in soup.find_all("img"):
        if img.get("src", "").startswith("figures/"):
            for attr in ("width", "height"):
                img.attrs.pop(attr, None)
            img["class"] = "exfig"
            fig = img.find_parent("figure")
            cap = fig.find("span", class_="id") if fig else None
            img["alt"] = cap.get_text(strip=True).rstrip(".") if cap else ""
        elif img.get("src", "").endswith(".svg") and "algobox" not in img.get("class", []):
            fig = img.find_parent("figure")
            cap = fig.find("span", class_="id") if fig else None
            img["alt"] = cap.get_text(strip=True).rstrip(".") if cap else "Diagram"


def build_site() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir()
    pages = page_list()
    rename = {p["old"]: p["new"] for p in pages}
    rename["main_web.html"] = "index.html"
    href_re = re.compile(r"\b(main_web(?:ch\d+|ap\d+|li\d+)?\.html)")

    for i, p in enumerate(pages):
        text = (STAGE / p["old"]).read_text(encoding="utf-8")
        text = href_re.sub(lambda m: rename.get(m.group(1), m.group(1)), text)
        soup = BeautifulSoup(text, "lxml")
        tidy(soup)
        ep.fix_mathml_soup(soup)
        colab_links(soup)
        body = soup.body
        sections = []
        for h in body.find_all("h3", class_=re.compile("sectionHead|likesectionHead")):
            anchor = h.find("a", id=True)
            mark = h.find("span", class_="titlemark")
            if mark and re.match(r"[\dA-Z]+\.\d+", mark.get_text(strip=True)):
                h["id"] = "sec-" + mark.get_text(strip=True).replace(".", "-")   # stable target for the gallery
            if anchor:
                sections.append(f"<li><a href='#{anchor['id']}'>{html.escape(h.get_text(' ', strip=True))}</a></li>")
        right = ("<nav class='onpage' aria-label='On this page'><p class='toc-title'>On this page</p><ul>"
                 + "".join(sections) + "</ul></nav>") if sections else ""
        prev_p = pages[i - 1] if i > 0 else None
        next_p = pages[i + 1] if i + 1 < len(pages) else None
        pager = "<nav class='pager'>"
        pager += (f"<a class='prev' href='{prev_p['new']}'><small>Previous</small>{html.escape(prev_p['title'])}</a>"
                  if prev_p else "<a class='prev' href='index.html'><small>Previous</small>Title page</a>")
        pager += (f"<a class='next' href='{next_p['new']}'><small>Next</small>{html.escape(next_p['title'])}</a>"
                  if next_p else "<span></span>")
        pager += "</nav>"
        content = body.decode_contents() + pager
        title = f"{p['number']} {p['title']}".strip()
        (SITE / p["new"]).write_text(wrap(title, content, nav_html(pages, p["new"]), right, page=p["new"]),
                                     encoding="utf-8")

    # title page with the cover, the links and the full table of contents
    front = BeautifulSoup((STAGE / "main_web.html").read_text(encoding="utf-8"), "lxml")
    imprint = ""
    for p in front.body.find_all("p"):
        t = p.get_text(" ", strip=True)
        if t.startswith(("©", "Software:", "The research", "This web edition")):
            imprint += str(p)
    toc_items = []
    for p in pages:
        num = f"<span class='num'>{p['number']}</span>" if p["number"] else "<span class='num'></span>"
        toc_items.append(f"<li><a href='{p['new']}'>{num}{html.escape(p['title'])}</a></li>")
    index = f"""<section class="hero">
<img class="cover" src="cover.png" alt="Cover of {TITLE}" width="260" />
<div>
<p class="kicker">Open book · version 1.0 · December 2026</p>
<h1>{TITLE}</h1>
<p class="sub">{SUBTITLE}</p>
<p class="author">János Abonyi · Tibor Kulcsár · Pál Péter Hanzelik · Alex Kummer · University of Pannonia, Veszprém</p>
<p class="lead">Product quality is measured rarely, late and at high cost; temperatures, pressures and flows every
second. A soft sensor turns the routine measurements into a continuous estimate of the quality. This book follows a soft
sensor through its whole life &mdash; process and laboratory data, input selection, data-driven, hybrid and recursively
estimated models, validation and continuous validation against analysers, deployment at the edge, monitoring, adaptation
and MLOps, energy targets and industrial cases &mdash; each with the <code>pysoftsensor</code> Python package.
Every figure of a computed result comes from an example script that runs as a Jupyter notebook.</p>
<p class="buttons"><a class="main" href="{pages[1]['new']}">Start reading</a><a href="../pysoftsensor-book.pdf">PDF</a>
<a href="../pysoftsensor-book.epub">EPUB</a><a href="../">Software documentation</a></p>
</div>
</section>
<h2 class="toc-head">Contents</h2>
<ol class="fulltoc">{''.join(toc_items)}</ol>
<div class="imprint">{imprint}</div>"""
    (SITE / "index.html").write_text(wrap("Title page", index, nav_html(pages, None), "", "home",
                                          head_extra=SCHOLAR_META), encoding="utf-8")
    urls = [BASE] + [BASE + p["new"] for p in pages]
    (SITE / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n", encoding="utf-8")

    for f in STAGE.glob("main_web*.svg"):
        shutil.copy(f, SITE)
    shutil.copytree(STAGE / "figures", SITE / "figures",
                    ignore=shutil.ignore_patterns("*.pdf", "*.bb", "*.xbb"))
    css = (STAGE / "main_web.css").read_text()
    css = css.replace("body{ margin:1em auto; max-width:80ch; padding:0 .62em; }", "")
    (SITE / "main_web.css").write_text(css)
    shutil.copy(STAGE / "cover.png", SITE)
    shutil.copy(HERE / "web.css", SITE)
    shutil.copy(HERE / "logo.svg", SITE)
    print(f"{SITE}: {len(pages) + 1} pages")


if __name__ == "__main__":
    if "--layout-only" not in sys.argv:
        stage()
    build_site()
    sys.path.insert(0, str(HERE))
    import new_tab  # noqa: E402  program links open in a new browser tab
    new_tab.process(SITE)
