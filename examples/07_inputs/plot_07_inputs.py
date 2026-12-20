"""
Selecting Inputs
================

Why a soft sensor should have few inputs, and how to choose them: candidates from process
knowledge, filter rankings, wrapper and embedded selection, the stability of the selection, and a
test of the selected sets on later operation of the simulated debutanizer column.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, lasso_path
from sklearn.preprocessing import StandardScaler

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
CAND = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump", "T_tray6_pc", "T_tray12_pc",
    "T_bottom_pc"
]
table = pss.prep.align_lab(P, lab, inputs=CAND)
truth = pss.prep.align_lab(P, lab, inputs=CAND, value_col="true").y
y_log = np.log(table.y)
PLS3 = pss.models.PLSRegressor(n_components=3)

# %%
# Example 7.1 -- irrelevant inputs cost accuracy
# Four informative inputs plus an increasing number of pure-noise inputs.
# [snippet:noise]
rng = np.random.default_rng(1)
GOOD = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
rows = []
for k in [0, 5, 10, 20, 40, 80]:
    Xk = table[GOOD].copy()
    for i in range(k):
        Xk[f"noise_{i}"] = rng.normal(size=len(Xk))  # tags unrelated to the target
    for name, model in [
        ("least squares", LinearRegression()),
        ("PLS", pss.models.PLSRegressor()),
    ]:
        pred = pss.validate.cross_val_predictions(pss.models.logged(model), Xk, table.y)
        rows.append((k, name, pss.validate.metrics(truth, pred)["RMSE"]))
noise = pd.DataFrame(rows, columns=["noise inputs", "model", "RMSE"]).pivot(
    index="noise inputs", columns="model", values="RMSE"
)
print(noise.round(4))
# [/snippet:noise]
fig, ax = plt.subplots(figsize=(5.6, 2.8))
for col, c in zip(noise.columns, ["#D55E00", "#0072B2"]):
    ax.plot(noise.index, noise[col], "o-", color=c, label=col)
ax.set_xlabel("number of irrelevant inputs added to the four informative ones")
ax.set_ylabel("RMSE [mol %]")
ax.legend()
plt.tight_layout()

# %%
# Example 7.2 -- filter rankings
# [snippet:ranking]
rank = pd.concat(
    [
        pss.select.rank_inputs(table[CAND], y_log, m)
        for m in ["corr", "mi", "vip", "lasso"]
    ],
    axis=1,
).round(3)
# [/snippet:ranking]
pss.plotting.show_table(rank, "07_inputs/tbl-ranking")

# %%
# Example 7.3 -- wrapper selection: forward selection and orthogonal least squares
# [snippet:forward]
sel, path = pss.select.forward_selection(
    table[CAND], y_log, estimator=PLS3, max_features=8, tol=-1.0
)
chosen, _ = pss.select.forward_selection(
    table[CAND], y_log, estimator=PLS3
)  # stops itself
ols = pss.select.ols_ranking(table[CAND], y_log, max_terms=6)
print(path.round(4), "\nchosen with the stopping rule:", chosen)
print(ols.round(4))
# [/snippet:forward]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(range(1, len(path) + 1), path.cv_error, "o-")
ax.set_xticks(range(1, len(path) + 1), path.added, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("CV RMSE [ln mol %]")
plt.tight_layout()
pss.plotting.show_table(ols.round(4), "07_inputs/tbl-ols")

# %%
# Example 7.4 -- an embedded method: the Lasso path
# [snippet:lasso]
Z = StandardScaler().fit_transform(table[CAND])
alphas, coefs, _ = lasso_path(Z, y_log - y_log.mean(), n_alphas=80, eps=1e-4)
entry = {
    c: alphas[np.argmax(np.abs(coefs[j]) > 1e-8)]
    if np.any(np.abs(coefs[j]) > 1e-8)
    else 0
    for j, c in enumerate(CAND)
}
print("order of entry:", sorted(entry, key=entry.get, reverse=True)[:6])
# [/snippet:lasso]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
show = sorted(entry, key=entry.get, reverse=True)[:6]
palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#1F2933"]
for j, c in enumerate(CAND):
    if c in show:
        ax.plot(alphas, coefs[j], lw=1.6, color=palette[show.index(c)], label=c)
    else:
        ax.plot(alphas, coefs[j], lw=0.7, color="#C9D1D9")
ax.set_xscale("log")
ax.invert_xaxis()
ax.axhline(0, color="#6B7785", lw=0.6)
ax.set_xlabel("penalty λ (decreasing →)")
ax.set_ylabel("standardised coefficient")
ax.legend(fontsize=7.5, ncol=2)
plt.tight_layout()

# %%
# Example 7.5 -- how stable is the selection?
# [snippet:stability]
rows = []
n = len(table)
for name, (a, b) in {
    "first half": (0, 0.5),
    "middle half": (0.25, 0.75),
    "second half": (0.5, 1.0),
}.items():
    t = table.iloc[int(a * n) : int(b * n)]
    s, _ = pss.select.forward_selection(
        t[CAND], np.log(t.y), estimator=PLS3, max_features=4
    )
    rows.append((name, ", ".join(s)))
freq = pss.select.stability_selection(table[CAND], y_log, n_resamples=200)
print(freq.round(2))
# [/snippet:stability]
pss.plotting.show_table(
    pd.DataFrame(rows, columns=["period", "selected inputs (in order)"]).set_index(
        "period"
    ),
    "07_inputs/tbl-stability",
)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
f = freq[::-1]
ax.barh(
    f.index, f.values, color=["#0072B2" if v >= 0.6 else "#C9D1D9" for v in f.values]
)
ax.axvline(0.6, color="#D55E00", ls="--", lw=1)
ax.set_xlabel("selection frequency in 200 Lasso fits on half-samples")
ax.tick_params(axis="y", labelsize=7.5)
plt.tight_layout()

# %%
# Example 7.6 -- do the selected sets survive later operation?
# [snippet:sets]
Pops = compensate(ops.process)
sets = {
    "all 14 candidates": CAND,
    "top 4 by correlation": rank["corr"]
    .sort_values(ascending=False)
    .index[:4]
    .tolist(),
    "forward selection (stopping rule)": chosen,
    "Lasso (non-zero)": rank.index[rank["lasso"] > 0].tolist(),
    "stability selection (freq. >= 0.6)": freq.index[freq >= 0.6].tolist(),
    "knowledge: 3 compensated temperatures": [
        "T_tray6_pc",
        "T_tray12_pc",
        "T_bottom_pc",
    ],
}
rows = []
for name, inp in sets.items():
    cv = pss.validate.cross_val_predictions(
        pss.models.logged(pss.models.PLSRegressor()), table[inp], table.y
    )
    model = pss.models.logged(pss.models.PLSRegressor()).fit(table[inp], table.y)
    to = pss.prep.align_lab(Pops, ops.lab, inputs=inp, value_col="true")
    rows.append(
        (
            name,
            len(inp),
            pss.validate.metrics(truth, cv)["RMSE"],
            pss.validate.metrics(to.y, model.predict(to[inp]))["RMSE"],
        )
    )
sets_tab = pd.DataFrame(
    rows, columns=["input set", "inputs", "RMSE development (CV)", "RMSE operation"]
).set_index("input set")
# [/snippet:sets]
pss.plotting.show_table(sets_tab.round(3), "07_inputs/tbl-sets")
