"""Draw the banner of the documentation (docs/_static/banner.png) and its logo bitmap.

Dark band of the house style with the package name, the subtitle and, on the right, the
process signals of the simulated debutanizer with the soft sensor estimate running through
its laboratory results. Usage: python tools/make_banner.py
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import pysoftsensor as pss  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "_static"
BG = "#1B3A5C"


def font(weight):
    for name in ["Inter", "DejaVu Sans"]:
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            return {"family": name, "weight": weight}
        except ValueError:
            continue
    return {"weight": weight}


def main():
    col = pss.datasets.make_column()
    w0, w1 = "2026-02-01", "2026-03-10"
    P = col.process.loc[w0:w1].resample("1h").mean()
    fig = plt.figure(figsize=(16, 4), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 4)
    ax.axis("off")
    x = np.linspace(8.6, 15.8, len(P))
    for k, c in enumerate(P.columns):
        v = P[c].interpolate().bfill().ffill().to_numpy()
        v = (v - v.mean()) / (v.std() or 1)
        y0 = 3.6 - k * 0.27
        ax.plot(x, y0 + 0.09 * v, color="#56B4E9", lw=0.8, alpha=0.35 + 0.03 * k)
    t = col.truth.C4_bottom.loc[w0:w1].resample("1h").mean().interpolate().rolling(6, min_periods=1).mean().to_numpy()
    tn = (t - t.mean()) / t.std()
    ax.plot(x, 0.65 + 0.22 * tn, color="#D55E00", lw=2.2)
    lab = col.lab.set_index("sample_time").value.loc[w0:w1].resample("8h").first().dropna()
    lx = 8.6 + 7.2 * (lab.index - P.index[0]) / (P.index[-1] - P.index[0])
    ln = (lab.to_numpy() - t.mean()) / t.std()
    keep = (lx >= 8.6) & (lx <= 15.8) & (np.abs(ln) < 3)
    ax.plot(lx[keep], 0.65 + 0.22 * ln[keep], "o", ms=4, color="white", alpha=0.9)
    ax.text(0.64, 2.35, "pysoftsensor", color="white", fontsize=58, **font("bold"), va="center")
    ax.text(0.66, 1.3, "Soft sensor development and operation in Python", color="white",
            fontsize=22, **font("normal"), va="center")
    fig.savefig(OUT / "banner.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
