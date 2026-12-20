"""Run every example script and save its figures as PDF for the book.

Usage:  python book/build_figures.py [examples/<section>/plot_xx.py ...]

Figures are written to book/figures/<section>/<script>_<n>.pdf where n is
the 1-based figure number in the script, so that the LaTeX macro
``\\exfig{<section>/<script>_<n>}{caption}{label}`` can include them.
"""

from __future__ import annotations

import os
import pathlib
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3
matplotlib.rcParams["pdf.use14corefonts"] = True  # Helvetica, not one embedded DejaVu subset per figure
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
OUT = ROOT / "book" / "figures"
os.environ.setdefault("PSS_BOOK_TABLES", str(ROOT / "book" / "tables"))  # tables of show_table


def _rasterize_dense(fig, limit: int = 4000) -> None:
    """Rasterize data-heavy artists (long lines, large scatters) at 300 dpi; text and axes stay vector."""
    for ax in fig.axes:
        for line in ax.get_lines():
            if len(line.get_xdata()) > limit:
                line.set_rasterized(True)
        for coll in ax.collections:
            try:
                n = len(coll.get_offsets())
            except Exception:  # noqa: BLE001
                n = 0
            paths = getattr(coll, "get_paths", lambda: [])()
            if n > limit or sum(len(q.vertices) for q in paths) > limit:
                coll.set_rasterized(True)


def build(script: pathlib.Path) -> list[pathlib.Path]:
    section = script.parent.name
    out_dir = OUT / section
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    runpy.run_path(str(script), run_name="__main__")
    written = []
    for n, num in enumerate(plt.get_fignums(), start=1):
        target = out_dir / f"{script.stem}_{n}.pdf"
        fig = plt.figure(num)
        _rasterize_dense(fig)
        fig.savefig(target, bbox_inches="tight", dpi=300)
        written.append(target)
    plt.close("all")
    return written


def main(argv: list[str]) -> int:
    scripts = [pathlib.Path(a).resolve() for a in argv] if argv else sorted(EXAMPLES.glob("*/plot_*.py"))
    for script in scripts:
        try:
            files = build(script)
            print(f"{script.relative_to(ROOT)}: {len(files)} figure(s)")
        except Exception as exc:  # keep going, report at the end
            print(f"FAILED {script}: {exc!r}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
