#!/usr/bin/env bash
# Build the book from scratch: cover artwork, example figures, generated
# appendices and the PDF (book/_build/main.pdf).
# Requires a TeX Live with the raleway, plex, libertinus and biblatex packages.
set -euo pipefail
cd "$(dirname "$0")"
python cover/make_cover_art.py
(cd cover && latexmk -pdf -interaction=nonstopmode -silent cover.tex logo.tex >/dev/null)
bash build_concepts.sh
MPLBACKEND=Agg python build_figures.py
python build_appendices.py
TEXINPUTS=".:_build:" latexmk -pdf -outdir=_build -interaction=nonstopmode -silent main.tex
echo "book/_build/main.pdf: $(pdfinfo _build/main.pdf | awk '/Pages/{print $2}') pages"
