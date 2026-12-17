"""Figures in the style of the Pannon textbook series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["set_style", "PALETTE", "PE_BLUE", "plot_estimate", "plot_parity", "plot_chart",
           "shade_events"]

#: Colour-blind-safe categorical palette of the series.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#6B7785"]
PE_BLUE = "#285780"


def set_style() -> None:
    """Apply the matplotlib style of the book."""
    import matplotlib.pyplot as plt
    plt.style.use(str(Path(__file__).parent / "pe.mplstyle"))


def shade_events(ax, events: pd.DataFrame, kinds=None, color="#E6EAEE", label=True):
    """Shade planted events (``start``–``end``) on a time axis."""
    ev = events if kinds is None else events[events["kind"].isin(kinds)]
    for _, e in ev.iterrows():
        ax.axvspan(e["start"], e["end"], color=color, alpha=0.6, lw=0, zorder=0)
        if label:
            ax.annotate(e["kind"], (e["start"], 1), xycoords=("data", "axes fraction"),
                        fontsize=7, color="#6B7785", va="top", rotation=90)
    return ax


def plot_estimate(timeline: pd.DataFrame, lab: pd.DataFrame | None = None, truth=None,
                  ax=None, interval: bool = True, ylabel: str = ""):
    """Soft sensor estimate with interval, laboratory results and (optionally) the true signal."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(9, 3.4))[1]
    if truth is not None:
        ax.plot(truth.index, truth, color="#6B7785", lw=0.8, label="true value")
    ax.plot(timeline.index, timeline["yhat"], color=PALETTE[0], lw=1.0, label="soft sensor")
    if interval and "lo" in timeline:
        ax.fill_between(timeline.index, timeline["lo"], timeline["hi"], color=PALETTE[0],
                        alpha=0.15, lw=0, label="prediction interval")
    if lab is not None:
        ax.plot(lab["sample_time"], lab["value"], "o", ms=3, color=PALETTE[1], label="laboratory")
    ax.set_ylabel(ylabel)
    ax.legend(ncol=4, loc="upper left")
    return ax


def plot_parity(y, yhat, ax=None, label: str = ""):
    """Estimated against measured values with the identity line."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(3.8, 3.6))[1]
    y, yhat = np.asarray(y), np.asarray(yhat)
    lo, hi = np.nanmin([y.min(), yhat.min()]), np.nanmax([y.max(), yhat.max()])
    ax.plot([lo, hi], [lo, hi], color="#6B7785", lw=0.8)
    ax.plot(y, yhat, "o", ms=3, alpha=0.6, color=PALETTE[0], label=label)
    ax.set_xlabel("laboratory")
    ax.set_ylabel("estimate")
    return ax


def plot_chart(df: pd.DataFrame, x=None, ax=None, stat: str = "stat", title: str = ""):
    """Control chart from the output of :meth:`EWMA.run` or :meth:`Shewhart.run`."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(9, 2.8))[1]
    x = df.index if x is None else x
    ax.plot(x, df[stat], color=PALETTE[0], lw=1.0)
    ax.plot(x, df["ucl"], color=PALETTE[4], lw=0.8, ls="--")
    ax.plot(x, df["lcl"], color=PALETTE[4], lw=0.8, ls="--")
    al = df["alarm"].to_numpy(bool)
    ax.plot(np.asarray(x)[al], df[stat].to_numpy()[al], "o", ms=3, color=PALETTE[4])
    ax.set_title(title)
    return ax


def show_table(df, name: str | None = None, floatfmt: str = "{:.3g}", index: bool = True):
    """Print a result table and, when building the book, also save it as a LaTeX table.

    The example scripts of the gallery call this function for every table they produce.  When
    the environment variable ``PSS_BOOK_TABLES`` names a directory, the table is also written to
    ``<dir>/<name>.tex`` as a booktabs tabular, which the book includes; otherwise only the
    printed table appears.
    """
    import os

    import pandas as pd

    out = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
    print(out.to_string(float_format=lambda v: floatfmt.format(v)))
    target = os.environ.get("PSS_BOOK_TABLES")
    if target and name:
        path = os.path.join(target, f"{name}.tex")
        os.makedirs(os.path.dirname(path), exist_ok=True)

        def fmt(v):
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    return "--"
                return floatfmt.format(v)
            if isinstance(v, (bool, np.bool_)):
                return "yes" if v else "no"
            return str(v)

        def tex(s):
            s = str(s)
            for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"),
                         ("#", "\\#"), ("$", "\\$"), ("~", "\\textasciitilde{}"),
                         ("²", "$^2$"), ("σ", "$\\sigma$"), ("λ", "$\\lambda$"), ("γ", "$\\gamma$"),
                         ("η", "$\\eta$"), ("≈", "$\\approx$"), ("→", "$\\to$"), ("±", "$\\pm$"),
                         ("−", "$-$"), ("×", "$\\times$"), ("≤", "$\\le$"), ("≥", "$\\ge$"), ("μ", "$\\mu$"),
                         ("°", "$^\\circ$"), ("Δ", "$\\Delta$"), ("θ", "$\\theta$")]:
                s = s.replace(a, b)
            return s

        cols = list(out.columns)
        idx = out.index
        nlev = idx.nlevels if index else 0
        head = ([tex(n or "") for n in idx.names] if index else []) + [tex(c) for c in cols]
        align = "l" * nlev + "".join("r" if pd.api.types.is_numeric_dtype(out[c]) else "l" for c in cols)
        lines = ["\\begin{tabular}{" + align + "}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
        for key, row in out.iterrows():
            keys = (key if isinstance(key, tuple) else (key,)) if index else ()
            cells = [tex(fmt(k)) for k in keys] + [tex(fmt(v)) for v in row.to_numpy()]
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return out
