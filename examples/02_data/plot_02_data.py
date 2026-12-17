"""
The Nature of Industrial Process Data
=====================================

The computations and figures of the chapter *The Nature of Industrial Process Data* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import pandas as pd

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()

# %%
# Table ``tbl-lab-times``
lab = column.lab.copy()
lab["delay [h]"] = (lab.result_time - lab.sample_time) / pd.Timedelta(hours=1)
pss.plotting.show_table(lab[["sample_time", "result_time", "delay [h]", "value", "true"]].head(6).round(3), '02_data/tbl-lab-times')

# %%
# [snippet:s2]
d = (column.lab.result_time - column.lab.sample_time) / pd.Timedelta(hours=1)
n_lab, n_proc = len(column.lab), len(column.process)
# [/snippet:s2]

# %%
# Figure ``fig-control``
P, T = column.process.loc["2026-02-01":"2026-02-21"], column.truth.loc["2026-02-01":"2026-02-21"]
fig, ax = plt.subplots(3, 1, figsize=(6.4, 3.7), sharex=True)
ax[0].plot(P.index, P.T_tray6, lw=0.7); ax[0].plot(P.index, P.SP_tray6, "--", color="#D55E00", lw=1)
ax[0].set_ylabel("T_tray6 [°C]")
ax[1].plot(P.index, P.Q_reb, lw=0.7, color="#C8711E"); ax[1].set_ylabel("Q_reb [MW]")
ax[2].plot(T.index, T.C4_bottom, lw=0.9, color="#6B7785"); ax[2].set_ylabel("C4 [mol %]")
plt.tight_layout()

# %%
# Figure ``fig-correlation``
dev, _ = column.split("2026-05-01")
D = dev.process.drop(columns="SP_tray6")[dev.truth.running].copy()
D["C4_bottom"] = dev.truth.C4_bottom
C = D.resample("1h").mean().corr()
fig, ax = plt.subplots(figsize=(6.4, 5))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(C)), C.columns, fontsize=8)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()

# %%
# Figure ``fig-pca-time``
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

cols = ["T_tray6", "T_tray12", "T_bottom", "P_top", "T_top"]
H = column.process[cols][column.truth.running].resample("1h").mean().dropna()
Z = PCA(2).fit(StandardScaler().fit_transform(H.loc[:"2026-04-30"])).transform(
    StandardScaler().fit(H.loc[:"2026-04-30"]).transform(H))
fig, ax = plt.subplots(figsize=(6.4, 3.7))
sc = ax.scatter(Z[:, 0], Z[:, 1], c=H.index.month, cmap="viridis", s=3)
ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
cb = fig.colorbar(sc, ax=ax); cb.set_label("month")
plt.tight_layout()

# %%
# Table ``tbl-quality``
pss.plotting.show_table(pss.prep.quality_report(dev.process.drop(columns="SP_tray6")).round(2), '02_data/tbl-quality')
