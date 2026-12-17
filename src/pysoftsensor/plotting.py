"""Figures in the style of the Pannon textbook series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["set_style", "PALETTE", "PE_BLUE", "plot_estimate", "plot_parity", "plot_chart",
           "shade_events"]

#: Colour-blind-safe categorical palette of the series.
PALETTE = ["#2E6DB4", "#C8711E", "#7A4EAB", "#1F9077", "#B23A48", "#6B7785"]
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
