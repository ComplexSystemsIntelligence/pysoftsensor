"""Search-engine and AI-assistant metadata for the ComplexSystemsIntelligence docs.

One file, shared by every toolbox of https://complexsystemsintelligence.github.io/,
with no dependency beyond Sphinx, PyYAML and the standard library. It works in
two places:

* as a Sphinx extension (``extensions += ["csi_seo"]``), it gives every page
  a canonical URL, a meta description (the page's own ``:description:`` field,
  otherwise its first paragraphs, so every API page is described by the
  definition in its docstring), Open Graph tags, schema.org JSON-LD
  (``SoftwareSourceCode`` / ``SoftwareApplication`` with ORCID, DOI and the
  method papers as ``ScholarlyArticle``; ``TechArticle`` for the other pages;
  ``FAQPage`` for definition lists marked ``.. rst-class:: csi-faq``), and a
  Markdown twin of the page (``page.html`` -> ``page.md``);

* as a command (``python docs/_ext/csi_seo.py docs/_build/html``), run after
  the published book has been copied into the site, it adds JSON-LD and
  Markdown twins to the book chapters and writes ``sitemap.xml``,
  ``llms.txt`` and ``llms-full.txt`` for the whole site.

Everything is read from ``CITATION.cff``, ``pyproject.toml`` and
``book/web/make_web.py``, so the metadata stays in step with the release.
"""

from __future__ import annotations

import datetime as _dt
import html as _html
import json
import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

try:  # Python >= 3.11
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover
    _toml = None

SITE_ROOT = "https://complexsystemsintelligence.github.io/"
GROUP = {
    "@type": "ResearchOrganization",
    "@id": SITE_ROOT + "#group",
    "name": "HUN-REN–PE Complex Systems Monitoring Research Group (AbonyiLab)",
    "url": "https://www.abonyilab.com/",
    "sameAs": [SITE_ROOT, "https://github.com/ComplexSystemsIntelligence"],
    "parentOrganization": {
        "@type": "CollegeOrUniversity",
        "name": "University of Pannonia",
        "url": "https://uni-pannon.hu/",
        "address": {"@type": "PostalAddress", "addressLocality": "Veszprém", "addressCountry": "HU"},
    },
}
SKIP_PAGES = {"genindex", "search", "py-modindex", "sg_execution_times"}
SKIP_PREFIXES = ("_modules/", "_sources/", "_static/", "_images/", "_downloads/")
LICENSES = {
    "MIT": "https://spdx.org/licenses/MIT.html",
    "BSD-3-Clause": "https://spdx.org/licenses/BSD-3-Clause.html",
    "Apache-2.0": "https://spdx.org/licenses/Apache-2.0.html",
    "GPL-3.0-or-later": "https://spdx.org/licenses/GPL-3.0-or-later.html",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-NC-SA-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
}


# --------------------------------------------------------------------------
# project metadata
# --------------------------------------------------------------------------
def load_meta(repo: Path, name: str | None = None) -> dict:
    """Collect the metadata of the toolbox from the files of its repository."""
    cff, project = {}, {}
    if (repo / "CITATION.cff").exists():
        src = (repo / "CITATION.cff").read_text(encoding="utf-8")
        try:
            import yaml

            cff = yaml.safe_load(src) or {}
        except ImportError:  # PyYAML is not installed: read the fields this module needs
            cff = _read_cff(src)
    if _toml and (repo / "pyproject.toml").exists():
        project = _toml.loads((repo / "pyproject.toml").read_text(encoding="utf-8")).get("project", {})
    name = name or project.get("name") or repo.name
    base = f"{SITE_ROOT}{name}/"
    book_title = book_subtitle = None
    mw = repo / "book" / "web" / "make_web.py"
    if mw.exists():
        src = mw.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'^TITLE\s*=\s*["\'](.+?)["\']', src, re.M)
        book_title = m.group(1) if m else None
        m = re.search(r'^SUBTITLE\s*=\s*["\'](.+?)["\']', src, re.M)
        book_subtitle = m.group(1) if m else None
    urls = project.get("urls") or {}
    repo_url = cff.get("repository-code") or urls.get("Repository") or urls.get("Source") or f"https://github.com/ComplexSystemsIntelligence/{name}"
    doi = cff.get("doi")
    keywords = list(dict.fromkeys((cff.get("keywords") or []) + (project.get("keywords") or [])))
    return {
        "name": name,
        "base": base,
        "title": cff.get("title") or name,
        "description": project.get("description") or cff.get("abstract") or "",
        "version": str(cff.get("version") or project.get("version") or ""),
        "license": cff.get("license") or (project.get("license") if isinstance(project.get("license"), str) else None),
        "doi": doi,
        "repo": repo_url,
        "pypi": f"https://pypi.org/project/{name}/",
        "requires_python": project.get("requires-python"),
        "keywords": keywords,
        "authors": cff.get("authors") or [],
        "references": cff.get("references") or [],
        "date": str(cff.get("date-released") or ""),
        "book_title": book_title,
        "book_subtitle": book_subtitle,
        "has_book": (repo / "book").is_dir(),
    }


def _read_cff(src: str) -> dict:
    """Minimal reader of CITATION.cff (top-level scalars, keywords and authors) without PyYAML."""
    def val(v):
        return v.strip().strip('"').strip("'")

    cff: dict = {}
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^([a-z][a-z-]*):\s*(.*)$", line)
        if m:
            key, rest = m.group(1), m.group(2)
            if rest:
                cff[key] = val(rest)
            elif key in ("keywords", "authors"):
                items, cur = [], None
                i += 1
                while i < len(lines) and (lines[i].startswith(" ") or not lines[i].strip()):
                    t = lines[i].strip()
                    if t.startswith("- "):
                        body = t[2:]
                        if key == "keywords":
                            items.append(val(body))
                        else:
                            cur = {}
                            items.append(cur)
                            if ":" in body:
                                k, v = body.split(":", 1)
                                cur[k.strip()] = val(v)
                    elif cur is not None and ":" in t:
                        k, v = t.split(":", 1)
                        cur[k.strip()] = val(v)
                    i += 1
                cff[key] = items
                continue
        i += 1
    return cff


def _person(a: dict) -> dict:
    if "family-names" not in a and a.get("name"):  # an entity
        return {"@type": "Organization", "name": a["name"]}
    name = f"{a.get('given-names', '')} {a.get('family-names', '')}".strip()
    p = {"@type": "Person", "name": name, "givenName": a.get("given-names"), "familyName": a.get("family-names")}
    if a.get("orcid"):
        p["@id"] = a["orcid"]
        p["identifier"] = a["orcid"]
        p["sameAs"] = a["orcid"]
    if a.get("affiliation"):
        p["affiliation"] = {"@type": "Organization", "name": a["affiliation"]}
    return {k: v for k, v in p.items() if v}


def _article(r: dict) -> dict | None:
    if not r.get("title"):
        return None
    t = r.get("type", "article")
    kind = {"article": "ScholarlyArticle", "book": "Book", "software": "SoftwareSourceCode",
            "report": "Report", "thesis": "Thesis", "conference-paper": "ScholarlyArticle"}.get(t, "CreativeWork")
    a = {"@type": kind, "name": r["title"]}
    if r.get("authors"):
        a["author"] = [_person(x) for x in r["authors"]]
    if r.get("doi"):
        a["identifier"] = f"https://doi.org/{r['doi']}"
        a["url"] = a["identifier"]
    elif r.get("url"):
        a["url"] = r["url"]
    if r.get("year"):
        a["datePublished"] = str(r["year"])
    venue = r.get("journal") or (r.get("collection-title") if t != "book" else None)
    if venue:
        a["isPartOf"] = {"@type": "Periodical", "name": venue}
    return a


def software_node(meta: dict, full: bool = True) -> dict:
    sid = meta["base"] + "#software"
    if not full:
        return {"@id": sid, "@type": ["SoftwareSourceCode", "SoftwareApplication"], "name": meta["name"], "url": meta["base"]}
    authors = [_person(a) for a in meta["authors"]] or [{"@type": "Person", "name": "János Abonyi"}]
    same = [u for u in (f"https://doi.org/{meta['doi']}" if meta["doi"] else None, meta["pypi"], meta["repo"]) if u]
    node = {
        "@id": sid,
        "@type": ["SoftwareSourceCode", "SoftwareApplication"],
        "name": meta["name"],
        "alternateName": meta["title"] if meta["title"] != meta["name"] else None,
        "description": meta["description"],
        "url": meta["base"],
        "codeRepository": meta["repo"],
        "downloadUrl": meta["pypi"],
        "sameAs": same,
        "identifier": f"https://doi.org/{meta['doi']}" if meta["doi"] else None,
        "programmingLanguage": {"@type": "ComputerLanguage", "name": "Python", "url": "https://www.python.org/"},
        "runtimePlatform": f"Python {meta['requires_python']}" if meta["requires_python"] else "Python 3",
        "operatingSystem": "Linux, macOS, Windows",
        "applicationCategory": "DeveloperApplication",
        "applicationSubCategory": "Scientific Python library",
        "softwareVersion": meta["version"] or None,
        "datePublished": meta["date"] or None,
        "license": LICENSES.get(meta["license"] or "", meta["license"]),
        "keywords": meta["keywords"] or None,
        "author": authors,
        "maintainer": authors[0],
        "publisher": {"@id": GROUP["@id"]},
        "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
        "softwareHelp": {"@type": "CreativeWork", "url": meta["base"]},
        "installUrl": meta["pypi"],
    }
    if meta["has_book"]:
        node["subjectOf"] = {
            "@type": "Book", "@id": meta["base"] + "book/#book", "url": meta["base"] + "book/",
            "name": meta["book_title"] or f"{meta['name']} book", "isAccessibleForFree": True,
        }
    cites = [c for c in (_article(r) for r in meta["references"]) if c]
    if cites:
        node["citation"] = cites[:20]
    return {k: v for k, v in node.items() if v not in (None, [], "")}


def website_node(meta: dict) -> dict:
    return {
        "@type": "WebSite", "@id": meta["base"] + "#website", "url": meta["base"],
        "name": f"{meta['name']} documentation", "inLanguage": "en",
        "publisher": {"@id": GROUP["@id"]}, "about": {"@id": meta["base"] + "#software"},
    }


# --------------------------------------------------------------------------
# HTML helpers
# --------------------------------------------------------------------------
_MATH_INLINE = re.compile(r'<span class="math[^"]*">\\\((.*?)\\\)</span>', re.S)
_MATH_DISPLAY = re.compile(r'<div class="math[^"]*">\s*\\\[(.*?)\\\]\s*</div>', re.S)
_TAG = re.compile(r"<[^>]+>")


_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "theta": "θ",
          "lambda": "λ", "mu": "μ", "nu": "ν", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ",
          "varphi": "φ", "psi": "ψ", "omega": "ω", "Sigma": "Σ", "Delta": "Δ", "Phi": "Φ", "Omega": "Ω",
          "in": "∈", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "times": "×", "infty": "∞", "cdot": "·",
          "ldots": "…", "dots": "…", "to": "→", "approx": "≈", "neq": "≠", "sum": "Σ"}


def simple_tex(tex: str) -> str:
    """A readable plain-text rendering of a short TeX formula."""
    t = tex.replace("\\{", "\u27e8").replace("\\}", "\u27e9")
    t = re.sub(r"\\(?:mathbf|mathrm|mathcal|boldsymbol|bm|text|operatorname|mathit|hat|tilde|bar)\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\([A-Za-z]+)", lambda m: _GREEK.get(m.group(1), m.group(1)), t)
    t = t.replace("{", "").replace("}", "").replace("\\", "").replace("\u27e8", "{").replace("\u27e9", "}")
    return re.sub(r"\s+", " ", t).strip()


def plain(fragment: str, keep_math: bool = False) -> str:
    """Text of an HTML fragment (math kept as TeX if keep_math, else simplified)."""
    fragment = _MATH_DISPLAY.sub(lambda m: f" $${m.group(1).strip()}$$ " if keep_math else " ", fragment)
    fragment = _MATH_INLINE.sub(lambda m: f"${m.group(1).strip()}$" if keep_math else simple_tex(m.group(1)), fragment)
    fragment = re.sub(r'<a class="headerlink".*?</a>', "", fragment, flags=re.S)
    text = _html.unescape(_TAG.sub(" ", fragment))
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text).replace("( ", "(")
    return text.strip()


def describe(body: str, limit: int = 230) -> str:
    """A meta description from the first paragraphs of a page body."""
    out = ""
    body = re.sub(r'<(nav|aside|header|footer)\b.*?</\1>', " ", body, flags=re.S)
    for p in re.findall(r'<p(?: class="(?!toc|caption|sphx|rubric|admonition-title)[^"]*")?>(.*?)</p>', body, re.S):
        t = plain(p)
        if len(t) < 25 or t.lower().startswith(("go to the end", "download", "note", "bases:", "alias of")):
            continue
        out = f"{out} {t}".strip()
        if len(out) >= 150:
            break
    if len(out) <= limit:
        return out
    cut = out[:limit]
    end = max(cut.rfind(". "), cut.rfind("; "))
    if end > 80:
        return cut[: end + 1]
    return cut[: cut.rfind(" ")].rstrip(",;:") + "…"


class _MD(HTMLParser):
    """Small HTML -> Markdown converter, good enough for documentation pages."""

    BLOCK = {"p", "div", "section", "article", "dl", "table", "ul", "ol", "blockquote", "figure", "aside"}

    def __init__(self, page_url: str):
        super().__init__(convert_charrefs=True)
        self.url = page_url
        self.out: list[str] = []
        self.skip = 0
        self.pre = 0
        self.lists: list[list] = []
        self.href: list[str | None] = []
        self.math = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.rows_done = 0
        self.lang = ""
        self.just_li = False

    # writing --------------------------------------------------------------
    def w(self, s: str):
        if self.cell is not None:
            self.cell.append(s)
        else:
            self.out.append(s)

    def nl(self, n: int = 2):
        if self.just_li:
            return
        if self.cell is not None:
            self.cell.append(" ")
            return
        self.out.append("\n" * n)

    # parser ---------------------------------------------------------------
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "") or ""
        if self.skip:
            if tag in ("a", "button", "script", "style", "div", "span", "form", "nav", "svg"):
                self.skip += 1
            return
        if tag in ("script", "style", "button", "form", "nav", "svg") or "headerlink" in cls or "sphx-glr-download" in cls \
                or "sphx-glr-footer" in cls or "toctree-wrapper" in cls and False:
            self.skip = 1
            return
        if tag == "span" and "math" in cls:
            self.math = []
            return
        if tag == "div" and "math" in cls:
            self.math = []
            self.nl()
            return
        if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit():
            self.nl()
            self.w("#" * int(tag[1]) + " ")
        elif tag == "pre":
            self.pre += 1
            self.nl()
            self.w(f"```{self.lang}\n")
        elif tag == "div" and cls.startswith("highlight-"):
            self.lang = cls.split()[0].replace("highlight-", "").replace("default", "python").replace("ipython3", "python")
        elif tag == "code" and not self.pre:
            self.w("`")
        elif tag in ("strong", "b"):
            self.w("**")
        elif tag in ("em", "i"):
            self.w("*")
        elif tag == "a":
            self.href.append(a.get("href"))
            self.w("[")
        elif tag == "img":
            src = a.get("src", "")
            if src and not src.startswith(("http", "data:")):
                src = _join(self.url, src)
            self.w(f"![{a.get('alt', '')}]({src})")
        elif tag == "ul":
            self.lists.append(["ul", 0])
            self.nl(1)
        elif tag == "ol":
            self.lists.append(["ol", 0])
            self.nl(1)
        elif tag == "li":
            depth = max(len(self.lists) - 1, 0)
            kind = self.lists[-1] if self.lists else ["ul", 0]
            kind[1] += 1
            self.nl(1)
            self.w("  " * depth + ("- " if kind[0] == "ul" else f"{kind[1]}. "))
            self.just_li = True
            return
        elif tag == "dt":
            self.nl()
        elif tag == "dd":
            self.nl(1)
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "br":
            self.nl(1)
        elif tag in self.BLOCK:
            self.nl()

    def handle_endtag(self, tag):
        if self.skip:
            if tag in ("a", "button", "script", "style", "div", "span", "form", "nav", "svg"):
                self.skip -= 1
            return
        if self.math is not None and tag in ("span", "div"):
            tex = "".join(self.math).strip()
            tex = re.sub(r"^\\\(|\\\)$", "", tex)
            if tag == "div" or tex.startswith("\\["):
                tex = re.sub(r"^\\\[|\\\]$", "", tex).strip()
                self.w(f"$$\n{tex}\n$$")
                self.nl()
            else:
                self.w(f"${tex}$")
            self.math = None
            return
        if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit():
            self.nl()
        elif tag == "pre":
            self.pre -= 1
            self.w("\n```")
            self.nl()
            self.lang = ""
        elif tag == "code" and not self.pre:
            self.w("`")
        elif tag in ("strong", "b"):
            self.w("**")
        elif tag in ("em", "i"):
            self.w("*")
        elif tag == "a":
            href = self.href.pop() if self.href else None
            if href and not href.startswith("#"):
                self.w(f"]({_join(self.url, href)})")
            else:
                self.w("]")
        elif tag in ("ul", "ol"):
            if self.lists:
                self.lists.pop()
            self.nl()
        elif tag in ("td", "th"):
            if self.row is not None and self.cell is not None:
                self.row.append(re.sub(r"\s+", " ", "".join(self.cell)).strip().replace("|", "\\|"))
            self.cell = None
        elif tag == "tr":
            if self.row:
                self.out.append("\n| " + " | ".join(self.row) + " |")
                if self.rows_done == 0:
                    self.out.append("\n|" + "---|" * len(self.row))
                self.rows_done += 1
            self.row = None
        elif tag == "table":
            self.rows_done = 0
            self.nl()
        elif tag in self.BLOCK:
            self.nl()

    def handle_data(self, data):
        if self.skip:
            return
        if self.math is not None:
            self.math.append(data)
            return
        if self.pre:
            self.w(data)
        elif data.strip():
            self.just_li = False
            self.w(re.sub(r"\s+", " ", data).lstrip() if self.out and self.out[-1].endswith((" ", "\n")) else re.sub(r"\s+", " ", data))

    def markdown(self) -> str:
        text = "".join(self.out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"\[\s*\]\([^)]*\)", "", text)  # empty links
        text = text.replace("[]", "")
        return text.strip() + "\n"


def _join(base: str, href: str) -> str:
    from urllib.parse import urljoin

    return urljoin(base, href)


def to_markdown(fragment: str, page_url: str) -> str:
    p = _MD(page_url)
    p.feed(fragment)
    p.close()
    return p.markdown()


def faq_entities(body: str) -> list[dict]:
    """Questions and answers of the definition lists marked csi-faq."""
    out = []
    for dl in re.findall(r'<dl class="[^"]*csi-faq[^"]*">(.*?)</dl>', body, re.S):
        for q, a in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", dl, re.S):
            out.append({"@type": "Question", "name": plain(q),
                        "acceptedAnswer": {"@type": "Answer", "text": plain(a, keep_math=True)}})
    return out


def jsonld(obj) -> str:
    return '<script type="application/ld+json">' + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") + "</script>"


def _clean(d):
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items() if v not in (None, "", [], {})}
    if isinstance(d, list):
        return [_clean(x) for x in d]
    return d


# --------------------------------------------------------------------------
# Sphinx extension
# --------------------------------------------------------------------------
def _config_inited(app, config):
    repo = Path(app.confdir).resolve().parent
    meta = load_meta(repo, config.project)
    app._csi_meta = meta
    if not config.html_baseurl:
        config.html_baseurl = meta["base"]


def _page_context(app, pagename, templatename, context, doctree):
    if pagename in SKIP_PAGES or pagename.startswith(SKIP_PREFIXES) or "body" not in context:
        return
    meta = app._csi_meta
    url = meta["base"] + ("" if pagename == "index" else pagename + ".html")
    body = context.get("body", "")
    title = plain(context.get("title", "")) or meta["name"]
    page_meta = context.get("meta") or {}
    special = {"index": meta["description"],
               "changelog": f"Release history of {meta['name']}: new methods, changes and fixes in every version.",
               "citing": f"How to cite {meta['name']} (DOI {meta['doi']}) and the original publications of its methods." if meta["doi"] else None}
    desc = page_meta.get("description") or special.get(pagename) or describe(body) or meta["description"]
    if pagename == "index":
        context["pageurl"] = meta["base"]
    is_api = pagename.startswith("api/")
    full_title = title if pagename == "index" else f"{title} — {meta['name']}"

    tags = [
        f'<meta name="description" content="{_html.escape(desc, quote=True)}">',
        f'<meta property="og:type" content="{"website" if pagename == "index" else "article"}">',
        f'<meta property="og:site_name" content="{_html.escape(meta["name"])} · Complex Systems Intelligence">',
        f'<meta property="og:title" content="{_html.escape(full_title, quote=True)}">',
        f'<meta property="og:description" content="{_html.escape(desc, quote=True)}">',
        f'<meta property="og:url" content="{url}">',
        '<meta name="twitter:card" content="summary_large_image">',
        f'<meta name="citation_title" content="{_html.escape(meta["title"], quote=True)}">' if pagename == "index" else "",
        f'<link rel="alternate" type="text/markdown" href="{url[:-5] if url.endswith(".html") else url + "index"}.md">',
    ]
    banner = Path(app.confdir) / "_static" / "banner.png"
    if banner.exists():
        tags.append(f'<meta property="og:image" content="{meta["base"]}_static/banner.png">')
    if pagename == "index":
        for a in meta["authors"][:6]:
            n = _person(a).get("name")
            if n:
                tags.append(f'<meta name="citation_author" content="{_html.escape(n)}">')
        if meta["doi"]:
            tags.append(f'<meta name="citation_doi" content="{meta["doi"]}">')

    if pagename == "index":
        graph = [website_node(meta), software_node(meta), GROUP]
    else:
        page = {
            "@type": "TechArticle", "@id": url + "#page", "url": url, "headline": title[:110],
            "description": desc, "inLanguage": "en", "isPartOf": {"@id": meta["base"] + "#website"},
            "about": {"@id": meta["base"] + "#software"},
            "author": _person(meta["authors"][0]) if meta["authors"] else None,
            "isAccessibleForFree": True,
        }
        if is_api:
            page["proficiencyLevel"] = "Expert"
        graph = [page, software_node(meta, full=False)]
        faqs = faq_entities(body)
        if faqs:
            graph.append({"@type": "FAQPage", "@id": url + "#faq", "url": url, "mainEntity": faqs})
    tags.append(jsonld({"@context": "https://schema.org", "@graph": _clean(graph)}))
    context["metatags"] = context.get("metatags", "") + "\n" + "\n".join(t for t in tags if t)

    # Markdown twin and the page record for llms.txt
    out = Path(app.outdir)
    md = out / (pagename + ".md")
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(f"> {desc}\n\nSource: {url}\n\n" + to_markdown(body, url), encoding="utf-8")
    rec = out / "_csi" / (re.sub(r"[^A-Za-z0-9_.-]", "_", pagename) + ".json")
    rec.parent.mkdir(exist_ok=True)
    rec.write_text(json.dumps({"page": pagename, "title": title, "description": desc, "url": url,
                               "md": md.relative_to(out).as_posix()}), encoding="utf-8")


def _build_finished(app, exc):
    if exc is None and app.builder.format == "html":
        finish_site(Path(app.outdir), app._csi_meta)


def setup(app):
    app.connect("config-inited", _config_inited)
    app.connect("html-page-context", _page_context)
    app.connect("build-finished", _build_finished)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}


# --------------------------------------------------------------------------
# site-level files (also run as a command after the book has been copied in)
# --------------------------------------------------------------------------
def _book_pages(site: Path, meta: dict) -> list[dict]:
    book = site / "book"
    if not book.is_dir():
        return []
    recs = []
    book_url = meta["base"] + "book/"
    book_id = book_url + "#book"
    chapters = sorted(p for p in book.glob("*.html"))
    for f in chapters:
        src = f.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"<title>(.*?)</title>", src, re.S)
        title = plain(m.group(1)).split(" · ")[0] if m else f.stem
        m = re.search(r'<meta name="description" content="([^"]*)"', src)
        url = book_url + ("" if f.name == "index.html" else f.name)
        main = re.search(r"<main[^>]*>(.*?)</main>", src, re.S) or re.search(r"<article[^>]*>(.*?)</article>", src, re.S) \
            or re.search(r"<body[^>]*>(.*?)</body>", src, re.S)
        body = main.group(1) if main else src
        desc = describe(body) or (_html.unescape(m.group(1)) if m else meta["description"])
        changed = False
        if f.name == "index.html" and "application/ld+json" not in src:
            node = {"@context": "https://schema.org", "@type": "Book", "@id": book_id, "name": meta["book_title"] or title,
                    "alternativeHeadline": meta["book_subtitle"], "url": book_url, "inLanguage": "en",
                    "author": [_person(a) for a in meta["authors"]], "isAccessibleForFree": True,
                    "about": {"@id": meta["base"] + "#software"}, "publisher": {"@id": GROUP["@id"]},
                    "identifier": f"https://doi.org/{meta['doi']}" if meta["doi"] else None}
            src = src.replace("</head>", jsonld(_clean(node)) + "\n</head>", 1)
            changed = True
        if f.name != "index.html" and 'data-csi="chapter"' not in src:
            node = {"@context": "https://schema.org", "@type": "Chapter", "@id": url + "#chapter", "name": title,
                    "url": url, "description": desc, "inLanguage": "en", "isAccessibleForFree": True,
                    "isPartOf": {"@type": "Book", "@id": book_id, "name": meta["book_title"], "url": book_url},
                    "about": {"@id": meta["base"] + "#software"},
                    "author": _person(meta["authors"][0]) if meta["authors"] else None}
            tag = jsonld(_clean(node)).replace("<script ", '<script data-csi="chapter" ', 1)
            md_link = f'<link rel="alternate" type="text/markdown" href="{url[:-5]}.md">'
            src = src.replace("</head>", tag + "\n" + md_link + "\n</head>", 1)
            changed = True
        if f.name != "index.html" and desc:
            esc = _html.escape(desc, quote=True)
            new = re.sub(r'(<meta name="description" content=")[^"]*(")', lambda m: m.group(1) + esc + m.group(2), src, count=1)
            new = re.sub(r'(<meta property="og:description" content=")[^"]*(")', lambda m: m.group(1) + esc + m.group(2), new, count=1)
            if new != src:
                src, changed = new, True
        if changed:
            f.write_text(src, encoding="utf-8")
        md = f.with_suffix(".md")
        md.write_text(f"# {title}\n\n> {desc}\n\nSource: {url}\n\n" + to_markdown(body, url), encoding="utf-8")
        recs.append({"page": "book/" + f.stem, "title": title, "description": desc, "url": url,
                     "md": md.relative_to(site).as_posix()})
    return recs


def _order(rec):
    p = rec["page"]
    rank = 0 if p == "index" else 1 if "/" not in p and not p.startswith("api") else 2 if p.startswith("book/") \
        else 3 if p.startswith("auto_examples") else 4 if p.startswith("api/") and "generated" not in p else 5
    return (rank, p)


def finish_site(site: Path, meta: dict) -> None:
    """Write sitemap.xml, llms.txt and llms-full.txt for the built site."""
    recs = []
    if (site / "_csi").is_dir():
        for f in sorted((site / "_csi").glob("*.json")):
            recs.append(json.loads(f.read_text(encoding="utf-8")))
    book = _book_pages(site, meta)
    recs = sorted([r for r in recs if not r["page"].startswith("book/")], key=_order)
    today = _dt.date.today().isoformat()

    # sitemap of the documentation (the book keeps its own sitemap)
    urls = [r["url"] for r in recs]
    if (site / "book" / "index.html").exists() and not (site / "book" / "sitemap.xml").exists():
        urls += [r["url"] for r in book]
    xml = ['<?xml version="1.0" encoding="UTF-8"?>', '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for u in urls:
        xml.append(f"<url><loc>{_html.escape(u)}</loc><lastmod>{today}</lastmod></url>")
    xml.append("</urlset>")
    (site / "sitemap.xml").write_text("\n".join(xml) + "\n", encoding="utf-8")

    # llms.txt (https://llmstxt.org/) and its full-text companion
    def line(r):
        return f"- [{r['title']}]({meta['base']}{r['md']}): {r['description']}"

    groups = [
        ("Documentation", [r for r in recs if _order(r)[0] <= 1]),
        ("Book (open access)", book),
        ("Examples", [r for r in recs if _order(r)[0] == 3]),
        ("API reference", [r for r in recs if _order(r)[0] >= 4]),
    ]
    head = [f"# {meta['name']}", "", f"> {meta['description']}", ""]
    facts = [f"- Install: `pip install {meta['name']}`", f"- Documentation: {meta['base']}", f"- Source code: {meta['repo']}",
             f"- PyPI: {meta['pypi']}"]
    if meta["has_book"]:
        facts.append(f"- Open-access book: {meta['base']}book/" + (f" ({meta['book_title']})" if meta["book_title"] else ""))
    if meta["doi"]:
        facts.append(f"- Cite: https://doi.org/{meta['doi']} (see {meta['base']}citing.html)")
    if meta["license"]:
        facts.append(f"- Licence: {meta['license']}")
    facts.append("- Part of the toolboxes of the HUN-REN–PE Complex Systems Monitoring Research Group, University of Pannonia: " + SITE_ROOT)
    txt = head + facts + [""]
    for name, rs in groups:
        if rs:
            txt += [f"## {name}", ""] + [line(r) for r in rs] + [""]
    (site / "llms.txt").write_text("\n".join(txt), encoding="utf-8")

    full = ["\n".join(head + facts), ""]
    for _, rs in groups:
        for r in rs:
            p = site / r["md"]
            if p.exists():
                full.append(p.read_text(encoding="utf-8"))
                full.append("\n---\n")
    (site / "llms-full.txt").write_text("\n".join(full), encoding="utf-8")

    # keep the page records next to the site for a later run (book copied in afterwards)


if __name__ == "__main__":  # python docs/_ext/csi_seo.py docs/_build/html
    site = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/_build/html").resolve()
    repo = Path(__file__).resolve().parents[2]
    finish_site(site, load_meta(repo))
    import shutil

    shutil.rmtree(site / "_csi", ignore_errors=True)
    print(f"csi_seo: sitemap.xml, llms.txt and llms-full.txt written in {site}")
