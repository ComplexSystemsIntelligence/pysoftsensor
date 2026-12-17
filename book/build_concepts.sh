#!/usr/bin/env bash
# Compile the TikZ concept figures (book/concepts/*.tex) into book/figures/concepts/*.pdf
set -euo pipefail
cd "$(dirname "$0")/concepts"
mkdir -p ../figures/concepts
for f in [0-9]*.tex; do
  n="${f%.tex}"
  if [ ! -f "../figures/concepts/$n.pdf" ] || [ "$f" -nt "../figures/concepts/$n.pdf" ] || [ pe-tikz.sty -nt "../figures/concepts/$n.pdf" ]; then
    pdflatex -interaction=nonstopmode -halt-on-error "$f" >/dev/null || { echo "FAILED $f"; exit 1; }
    mv "$n.pdf" "../figures/concepts/$n.pdf"
  fi
done
rm -f ./*.aux ./*.log
echo "concept figures: $(ls ../figures/concepts | wc -l)"
