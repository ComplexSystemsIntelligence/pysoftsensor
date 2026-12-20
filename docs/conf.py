"""Sphinx configuration of the pysoftsensor documentation."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../src"))

import pysoftsensor  # noqa: E402

project = "pysoftsensor"
author = "János Abonyi, Tibor Kulcsár, Pál Péter Hanzelik, Alex Kummer"
copyright = f"{date.today().year}, {author}"
release = pysoftsensor.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "_gallery_src", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": False, "show-inheritance": True}
autodoc_typehints = "none"
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
numpydoc_validation_checks = set()

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

# --- sphinx-gallery ---------------------------------------------------------
# The example scripts carry "# [snippet:name]" / "# [/snippet:name]" markers from
# which the book extracts its code listings. The gallery is built from a copy
# without these lines.
import re  # noqa: E402
import shutil  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "examples")
_GAL = os.path.join(_HERE, "_gallery_src")
_MARK = re.compile(r"^\s*# \[/?snippet:[^\]]*\]\s*\n", re.M)
shutil.rmtree(_GAL, ignore_errors=True)
shutil.copytree(_SRC, _GAL)
for _root, _dirs, _files in os.walk(_GAL):
    for _f in _files:
        if _f.endswith(".py"):
            _p = os.path.join(_root, _f)
            with open(_p, encoding="utf-8") as _fh:
                _text = _fh.read()
            with open(_p, "w", encoding="utf-8") as _fh:
                _fh.write(_MARK.sub("", _text))

from sphinx_gallery.sorting import ExplicitOrder  # noqa: E402

_ORDER = sorted(d for d in os.listdir(_SRC) if os.path.isdir(os.path.join(_SRC, d)) and d[:1].isalnum()
                and not d.startswith("_"))
sphinx_gallery_conf = {
    "examples_dirs": "_gallery_src",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "within_subsection_order": "FileNameSortKey",
    "subsection_order": ExplicitOrder([f"_gallery_src/{d}" for d in _ORDER]),
    "download_all_examples": True,
    "remove_config_comments": True,
    "image_scrapers": ("matplotlib",),
    "capture_repr": ("_repr_html_", "__repr__"),
    "reference_url": {"pysoftsensor": None},
    "backreferences_dir": os.path.join("api", "generated"),
    "default_thumb_file": os.path.join(os.path.dirname(__file__), "_static", "logo.png"),
    "doc_module": ("pysoftsensor",),
    "inspect_global_variables": False,
    "promote_jupyter_magic": True,
    "first_notebook_cell": "%pip install -q pysoftsensor",
}
# the interactive browser apps are served as static pages under /apps/
html_extra_path = ["_extra"]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["new-tab.js",
                 ("https://gc.zgo.at/count.js", {"async": "async", "data-goatcounter":
                  "https://complexsystemsintelligence.goatcounter.com/count"})]
html_logo = "_static/logo.svg"
html_favicon = "_static/favicon.png"
html_title = "pysoftsensor"
html_theme_options = {
    "github_url": "https://github.com/ComplexSystemsIntelligence/pysoftsensor",
    "logo": {"text": "pysoftsensor"},
    # common links of the ComplexSystemsIntelligence open-textbook series
    "external_links": [
        {"name": "All textbooks", "url": "https://complexsystemsintelligence.github.io/#textbooks"},
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_context = {"github_user": "ComplexSystemsIntelligence", "github_repo": "pysoftsensor",
                "github_version": "main", "doc_path": "docs"}

# --- search and AI-assistant metadata (docs/_ext/csi_seo.py) -----------------
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402

_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_ext"))
extensions = list(extensions) + ["csi_seo"]
