"""Generate the cover artwork of the book from the simulators of pysoftsensor.

The process signals of the three running cases and the furnace are drawn as a ridgeline:
every line is one standardised measurement (twelve weeks, hourly means), stacked from top to
bottom, coloured by the plant it comes from. Near the bottom, the estimate of the column soft
sensor runs in vermilion through its laboratory results. Output: ``cover_art.png``
(transparent background).

Usage: python book/cover/make_cover_art.py
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import pysoftsensor as pss  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
COLORS = {"column": "#56B4E9", "polymer": "#2BC08E", "furnace": "#9CC3E6"}


def main(out=HERE / "cover_art.png", W=21.0, H=19.0):
    col = pss.datasets.make_column(days=90)
    pol = pss.datasets.make_polymer(days=90)
    fur = pss.datasets.make_furnace(days=90)
    rows = []
    for name, data in [("column", col.process), ("polymer", pol.process.drop(columns="grade")),
                       ("furnace", fur.process)]:
        hourly = data.resample("2h").mean()
        for c in hourly.columns:
            v = hourly[c].interpolate().bfill().ffill().to_numpy()
            if np.nanstd(v) > 0:
                rows.append((name, (v - np.nanmean(v)) / np.nanstd(v)))
    rng = np.random.default_rng(3)
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order][:30]
    fig = plt.figure(figsize=(W / 2.54, H / 2.54), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    n = min(len(r[1]) for r in rows)
    x = np.linspace(0, 1, n)
    for k, (name, v) in enumerate(rows):
        y0 = -k * 1.0
        ax.plot(x, y0 + 0.32 * np.clip(v[:n], -3, 3), color=COLORS[name], lw=0.9, alpha=0.85)
    # the soft sensor estimate and the laboratory results of the column
    est = np.log(col.truth.C4_bottom.resample("2h").mean().interpolate().to_numpy()[:n])
    est = (est - est.mean()) / est.std()
    y0 = -len(rows) - 0.8
    ax.plot(x, y0 + 0.55 * est, color="#D55E00", lw=2.2)
    lab = col.lab.set_index("sample_time").value
    lt = (lab.index - col.process.index[0]) / (col.process.index[-1] - col.process.index[0])
    lv = (np.log(lab.to_numpy()) - np.log(col.truth.C4_bottom.resample("2h").mean()).mean()) \
        / np.log(col.truth.C4_bottom.resample("2h").mean()).std()
    m = (lt >= 0) & (lt <= 1)
    ax.scatter(np.asarray(lt)[m][::2], y0 + 0.55 * lv[m][::2], s=9, color="#FFFFFF", zorder=3, lw=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(y0 - 2.0, 1.2)
    ax.axis("off")
    fig.savefig(out, transparent=True)
    print("wrote", out, len(rows), "signals")


if __name__ == "__main__":
    main()
