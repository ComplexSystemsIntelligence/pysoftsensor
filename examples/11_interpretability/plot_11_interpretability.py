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
# Example 11.1 -- contributions of the inputs to a linear soft sensor
# [snippet:contrib]
pls = pss.models.PLSRegressor().fit(X, ylog)
sensor = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS).fit(
    table=table.assign(y=ylog)
)
F = (
    sensor.features_frame(dev.process)
    .loc["2026-02-12":"2026-02-15"]
    .resample("30min")
    .mean()
)
C = pss.explain.linear_contributions(pls, F, reference=X)  # exact, in units of ln C4
# [/snippet:contrib]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
pos = C.clip(lower=0)
neg = C.clip(upper=0)
bottom_p = np.zeros(len(C))
bottom_n = np.zeros(len(C))
for c, col in zip(INPUTS, pss.plotting.PALETTE):
    ax.bar(C.index, pos[c], bottom=bottom_p, width=0.02, color=col, label=c)
    ax.bar(C.index, neg[c], bottom=bottom_n, width=0.02, color=col)
    bottom_p += pos[c].to_numpy()
    bottom_n += neg[c].to_numpy()
ax.plot(C.index, C.sum(axis=1), color="#1F2933", lw=1.4, label="sum = Δ ln C4")
ax.set_ylabel("contribution to ln C4")
ax.legend(ncol=5, fontsize=8, loc="upper left")
plt.tight_layout()

# %%
# Example 11.2 -- shape functions of an additive model
# [snippet:gam]
gam = pss.models.SplineGAM().fit(X, ylog)
shapes = gam.shape_functions()  # one curve per input
# [/snippet:gam]
fig, ax = plt.subplots(1, 4, figsize=(6.4, 2), sharey=True)
for a, (name, s) in zip(ax, shapes.items()):
    a.plot(s.index, s.values)
    a.set_xlabel(name)
ax[0].set_ylabel("effect on ln C4")
plt.tight_layout()

# %%
# Example 11.3 -- permutation importance of two models
# [snippet:importance]
n = len(X)
tr, te = slice(0, 2 * n // 3), slice(2 * n // 3, n)
rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=0).fit(
    X.iloc[tr], ylog.iloc[tr]
)
pl = pss.models.PLSRegressor().fit(X.iloc[tr], ylog.iloc[tr])
imp = pd.DataFrame(
    {
        "PLS": pss.explain.importance(pl, X.iloc[te], ylog.iloc[te]).importance,
        "random forest": pss.explain.importance(
            rf, X.iloc[te], ylog.iloc[te]
        ).importance,
    }
)
# [/snippet:importance]
pss.plotting.show_table(imp.round(3), "11_interpretability/tbl-importance")

# %%
# Example 11.5 -- checking the signs against physics
# [snippet:signs]
expected = {"T_tray6": "−", "T_tray12": "−", "T_bottom": "−", "P_top": "+"}
coef = pd.Series(pls.coef_, index=INPUTS)
# [/snippet:signs]
pss.plotting.show_table(
    pd.DataFrame(
        {
            "expected": pd.Series(expected),
            "model": np.where(coef < 0, "−", "+"),
            "sensitivity [ln C4 per unit]": coef.round(3),
        }
    ),
    "11_interpretability/tbl-sign-check",
)

# %%
# Example 11.4 -- Shapley values of single estimates
# [snippet:shapley]
rows = X.iloc[te].iloc[[20, 90]]  # two estimates to explain
background = X.iloc[tr]  # the reference: training data
phi_rf = pss.explain.shapley_values(rf, rows, background, max_background=100)
phi_pls = pss.explain.shapley_values(pl, rows, background, max_background=100)
# [/snippet:shapley]
tabs = {}
for lab_, phi in [("random forest", phi_rf), ("PLS", phi_pls)]:
    for k, (idx, r) in enumerate(phi.iterrows()):
        tabs[(lab_, f"estimate {k + 1}")] = r
shap_tab = pd.DataFrame(tabs).T
shap_tab["estimate"] = [
    rf.predict(rows.iloc[[k]])[0]
    if m == "random forest"
    else pl.predict(rows.iloc[[k]])[0]
    for (m, e), k in zip(shap_tab.index, [0, 1, 0, 1])
]
shap_tab.index = [f"{a}, {b}" for a, b in shap_tab.index]
pss.plotting.show_table(shap_tab.round(3), "11_interpretability/tbl-shapley")

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
for a, (lab_, phi) in zip(ax, [("random forest", phi_rf), ("PLS", phi_pls)]):
    r = phi.iloc[0]
    level = r["base"]
    for k, c in enumerate(INPUTS):
        v = r[c]
        a.barh(k, v, left=level, color="#D55E00" if v > 0 else "#0072B2", height=0.6)
        a.text(
            level + v + (0.004 if v >= 0 else -0.004),
            k,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=7,
        )
        level += v
    a.axvline(r["base"], color="#6B7785", lw=0.8, ls="--")
    a.axvline(level, color="#14304A", lw=1.0)
    lo, hi = a.get_xlim()
    a.set_xlim(lo - 0.15, hi + 0.12)
    a.set_yticks(range(len(INPUTS)), INPUTS)
    a.set_title(lab_, fontsize=9)
    a.set_xlabel("ln C4")
ax[0].invert_yaxis()
plt.tight_layout()
