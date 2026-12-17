"""
Interpretable Soft Sensors
==========================

The computations and figures of the chapter *Interpretable Soft Sensors* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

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

INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
table = pss.prep.align_lab(dev.process, lab, inputs=INPUTS)
X, ylog = table[INPUTS], np.log(table.y)

# %%
# Figure ``fig-contributions``
pls = pss.models.PLSRegressor().fit(X, ylog)
sensor = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS).fit(table=table.assign(y=ylog))
F = sensor.features_frame(dev.process).loc["2026-02-12":"2026-02-15"].resample("30min").mean()
C = pss.explain.linear_contributions(pls, F, reference=X)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
pos = C.clip(lower=0); neg = C.clip(upper=0)
bottom_p = np.zeros(len(C)); bottom_n = np.zeros(len(C))
for c, col in zip(INPUTS, pss.plotting.PALETTE):
    ax.bar(C.index, pos[c], bottom=bottom_p, width=0.02, color=col, label=c)
    ax.bar(C.index, neg[c], bottom=bottom_n, width=0.02, color=col)
    bottom_p += pos[c].to_numpy(); bottom_n += neg[c].to_numpy()
ax.plot(C.index, C.sum(axis=1), color="#1F2933", lw=1.4, label="sum = Δ ln C4")
ax.set_ylabel("contribution to ln C4"); ax.legend(ncol=5, fontsize=8, loc="upper left")
plt.tight_layout()

# %%
# Figure ``fig-gam-shapes``
gam = pss.models.SplineGAM().fit(X, ylog)
shapes = gam.shape_functions()
fig, ax = plt.subplots(1, 4, figsize=(6.4, 2), sharey=True)
for a, (name, s) in zip(ax, shapes.items()):
    a.plot(s.index, s.values); a.set_xlabel(name)
ax[0].set_ylabel("effect on ln C4")
plt.tight_layout()

# %%
# Table ``tbl-importance``
n = len(X)
tr, te = slice(0, 2 * n // 3), slice(2 * n // 3, n)
rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=0).fit(X.iloc[tr], ylog.iloc[tr])
pl = pss.models.PLSRegressor().fit(X.iloc[tr], ylog.iloc[tr])
imp = pd.DataFrame({"PLS": pss.explain.importance(pl, X.iloc[te], ylog.iloc[te]).importance,
                    "random forest": pss.explain.importance(rf, X.iloc[te], ylog.iloc[te]).importance})
pss.plotting.show_table(imp.round(3), '11_interpretability/tbl-importance')

# %%
# Table ``tbl-sign-check``
expected = {"T_tray6": "−", "T_tray12": "−", "T_bottom": "−", "P_top": "+"}
coef = pd.Series(pls.coef_, index=INPUTS)
pss.plotting.show_table(pd.DataFrame({"expected": pd.Series(expected),
              "model": np.where(coef < 0, "−", "+"),
              "sensitivity [ln C4 per unit]": coef.round(3)}), '11_interpretability/tbl-sign-check')
