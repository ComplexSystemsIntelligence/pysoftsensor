"""Open program links in a new browser tab.

Every link that starts a program (Google Colab, Binder, a Jupyter notebook, a
Python source file, an interactive app or a source file on GitHub) and every
link to another website gets ``target="_blank" rel="noopener"``, so the reader
can try the code and keep reading the book in the original tab. Links inside
the book and to the other books of the series stay in the same tab.

Usage:  python new_tab.py FILE_OR_DIR [...]   (rewrites the HTML files in place)
"""
from __future__ import annotations

import pathlib
import re
import sys
from urllib.parse import urlparse

SERIES_HOST = "complexsystemsintelligence.github.io"

PROGRAM = re.compile(
    r"colab\.research\.google\.com|mybinder\.org|jupyterlite|"
    r"\.ipynb(?:$|[?#])|\.py(?:$|[?#])|/_downloads/|"
    r"(?:^|/)(?:apps|alkalmazasok|notebooks|notebookok|auto_examples)/|"
    r"github\.com/[^/]+/[^/]+/(?:blob|tree|raw)/",
    re.I,
)

A_TAG = re.compile(r"<a\b[^>]*>", re.I | re.S)
HREF = re.compile(r"""\bhref\s*=\s*(["'])(.*?)\1""", re.I | re.S)
TARGET = re.compile(r"\btarget\s*=", re.I)
REL = re.compile(r"""\brel\s*=\s*(["'])(.*?)\1""", re.I | re.S)


def opens_new_tab(href: str) -> bool:
    href = href.strip()
    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
        return False
    if PROGRAM.search(href):
        return True
    url = urlparse(href)
    return url.scheme in ("http", "https") and url.netloc.lower() != SERIES_HOST


def fix_tag(tag: str) -> str:
    m = HREF.search(tag)
    if not m or TARGET.search(tag) or not opens_new_tab(m.group(2)):
        return tag
    rel = REL.search(tag)
    if rel:
        values = rel.group(2).split()
        if "noopener" not in values:
            values.append("noopener")
        q = rel.group(1)
        tag = tag[:rel.start()] + f"rel={q}{' '.join(values)}{q}" + tag[rel.end():]
        extra = ' target="_blank"'
    else:
        extra = ' target="_blank" rel="noopener"'
    end = -2 if tag.endswith("/>") else -1
    return tag[:end].rstrip() + extra + tag[end:]


def fix_html(text: str) -> str:
    return A_TAG.sub(lambda m: fix_tag(m.group(0)), text)


def process(path: pathlib.Path) -> int:
    files = [path] if path.is_file() else sorted(path.rglob("*.html"))
    changed = 0
    for f in files:
        old = f.read_text(encoding="utf-8")
        new = fix_html(old)
        if new != old:
            f.write_text(new, encoding="utf-8")
            changed += 1
    return changed


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(f"{arg}: {process(pathlib.Path(arg))} HTML files updated")
