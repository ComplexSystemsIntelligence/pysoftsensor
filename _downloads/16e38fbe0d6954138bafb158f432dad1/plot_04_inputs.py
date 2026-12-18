"""
Choosing Inputs and Placing Sensors
===================================

The computations and figures of the chapter *Choosing Inputs and Placing Sensors* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]

def compensate(df):
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = pss.prep.pressure_compensate(df[tag], df.P_top, slope, 10.5)
    return df

P = compensate(dev.process)
CAND = ["F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12", "T_bottom",
        "Q_reb", "F_bottom", "L_sump", "T_tray6_pc", "T_tray12_pc", "T_bottom_pc"]
table = pss.prep.align_lab(P, lab, inputs=CAND)
y_log = np.log(table.y)

# %%
# Table ``tbl-ranking``
rank = pd.concat([pss.select.rank_inputs(table[CAND], y_log, m) for m in ["corr", "mi", "vip", "lasso"]],
                 axis=1).round(3)
pss.plotting.show_table(rank, '04_inputs/tbl-ranking')

# %%
# Figure ``fig-forward``
sel, path = pss.select.forward_selection(table[CAND], y_log,
                                         estimator=pss.models.PLSRegressor(n_components=3),
                                         max_features=8, tol=-1.0)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(range(1, len(path) + 1), path.cv_error, "o-")
ax.set_xticks(range(1, len(path) + 1), path.added, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("CV RMSE [ln mol %]")
plt.tight_layout()

# %%
# Table ``tbl-stability``
rows = []
n = len(table)
for name, (a, b) in {"first half": (0, 0.5), "middle half": (0.25, 0.75), "second half": (0.5, 1.0)}.items():
    t = table.iloc[int(a * n):int(b * n)]
    s, _ = pss.select.forward_selection(t[CAND], np.log(t.y),
                                        estimator=pss.models.PLSRegressor(n_components=3), max_features=4)
    rows.append((name, ", ".join(s)))
pss.plotting.show_table(pd.DataFrame(rows, columns=["period", "selected inputs (in order)"]).set_index("period"), '04_inputs/tbl-stability')

# %%
# Table ``tbl-placement``
H = P[CAND][dev.truth.running].resample("1h").mean()
H["lnC4"] = np.log(dev.truth.C4_bottom[dev.truth.running].resample("1h").mean())
H = H.dropna()
noise = {c: (0.1 ** 2 if c.startswith("T") else 0.3 ** 2) for c in CAND}
place = pss.select.greedy_sensor_placement(H.cov(), "lnC4", 5, noise=noise)
pss.plotting.show_table(place.round(4), '04_inputs/tbl-placement')
