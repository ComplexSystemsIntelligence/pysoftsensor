"""Sphinx configuration of the pysoftsensor documentation."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../src"))

import pysoftsensor  # noqa: E402

project = "pysoftsensor"
author = "János Abonyi, Alex Kummer, Pál Péter Hanzelik"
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
    "myst_parser",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": False, "show-inheritance": False}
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
        {"name": "The book", "url": "https://complexsystemsintelligence.github.io/soft-sensors/"},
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
