"""
Data-Driven Model Families
==========================

The computations and figures of the chapter *Data-Driven Model Families* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)

def logged(model):
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)

column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
table = pss.prep.align_lab(dev.process, lab, inputs=INPUTS)
truth_c = pss.prep.align_lab(dev.process, lab, inputs=INPUTS, value_col="true").y

# %%
# Figure ``fig-pls-cv``
pls = pss.models.PLSRegressor(max_components=4).fit(table[INPUTS], np.log(table.y))
cc = pls.cv_curve_
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.errorbar(cc.index, cc.rmse, yerr=cc.se, fmt="o-", capsize=3)
ax.axhline(cc.rmse.min() + cc.se[cc.rmse.idxmin()], ls="--", color="#D55E00", lw=1)
ax.axvline(pls.n_components_, color="#6B7785", lw=0.8)
ax.set_xlabel("latent variables"); ax.set_ylabel("CV RMSE [ln mol %]")
plt.tight_layout()

# %%
# Table ``tbl-polymer-fir``
polymer = pss.datasets.make_polymer()
pdev, pops = polymer.split("2026-03-20")
LAGS = [1, 2, 3, 4, 6, 8]

def recipe(df):
    df = df.copy()
    df["lnH2"] = np.log(df.H2_C2)
    hourly = df[["lnH2", "C4_C2", "T_reactor"]].rolling("1h").mean()
    for L in LAGS:
        lagged = hourly.shift(freq=f"{L}h").reindex(df.index, method="pad")
        for c in ["lnH2", "C4_C2", "T_reactor"]:
            df[f"{c}_lag{L}h"] = lagged[c]
    return df

PR = recipe(pdev.process)
static = ["lnH2", "C4_C2", "T_reactor"]
dynamic = static + [f"{c}_lag{L}h" for L in LAGS for c in static]
rows = []
for name, inp in [("static, 30-min window", static), ("FIR, lags up to 8 h", dynamic)]:
    t = pss.prep.align_lab(PR, pdev.lab, inputs=inp)
    tt = pss.prep.align_lab(PR, pdev.lab, inputs=inp, value_col="true")
    p = pss.validate.cross_val_predictions(logged(pss.models.PLSRegressor()), t[inp], t.y)
    r = pss.validate.metrics(tt.y, p)
    rows.append((name, len(inp), r["RMSE"], r["R2"]))
pss.plotting.show_table(pd.DataFrame(rows, columns=["model", "inputs", "RMSE [g/10 min]", "R2"]).set_index("model").round(3), '05_models/tbl-polymer-fir')

# %%
# Table ``tbl-model-comparison``
models = {
    "PLS": pss.models.PLSRegressor(),
    "ridge": make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13))),
    "additive (GAM)": pss.models.SplineGAM(),
    "Gaussian process": make_pipeline(StandardScaler(), GaussianProcessRegressor(
        ConstantKernel() * RBF(np.ones(1)) + WhiteKernel(), normalize_y=True)),
    "random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
    "gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
    "neural network (MLP)": make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=3000, random_state=0)),
    "LW-PLS": pss.models.LWPLS(3, 0.5),
    "just-in-time (k = 40)": pss.models.JITRegressor(40),
}
pt = pss.prep.align_lab(PR, pdev.lab, inputs=static + ["P_C2", "prod_rate"])
pt_true = pss.prep.align_lab(PR, pdev.lab, inputs=static + ["P_C2", "prod_rate"], value_col="true").y
cases = {"column": (table, INPUTS, truth_c), "polymer": (pt, static + ["P_C2", "prod_rate"], pt_true)}
schemes = {"random K-fold": KFold(5, shuffle=True, random_state=0),
           "forward-chaining": pss.validate.BlockedTimeSplit(5)}
res = {}
for case, (t, inp, tr) in cases.items():
    for sname, cv in schemes.items():
        res[(case, sname)] = {name: pss.validate.metrics(
            tr, pss.validate.cross_val_predictions(logged(m), t[inp], t.y, cv))["RMSE"]
            for name, m in models.items()}
comparison = pd.DataFrame(res).round(3)
pss.plotting.show_table(comparison, '05_models/tbl-model-comparison')

# %%
# Figure ``fig-extrapolation``
lab_m = dev.truth["mode"].reindex(pd.DatetimeIndex(table.sample_time), method="pad").to_numpy()
win = lab_m == "winter"
X1 = table[["T_bottom"]]
grid = pd.DataFrame({"T_bottom": np.linspace(X1.T_bottom.min() - 0.5, X1.T_bottom.max() + 0.5, 200)})
fig, ax = plt.subplots(figsize=(6.4, 3.1))
ax.plot(X1.T_bottom[win], table.y[win], "o", ms=3, color="#2E6DB4", alpha=0.6, label="training (winter)")
ax.plot(X1.T_bottom[~win], table.y[~win], "o", ms=3, color="#C8711E", alpha=0.6, label="summer")
for name, m, col in [("linear (ln C4)", pss.models.PLSRegressor(1), "#1F2933"),
                     ("random forest", RandomForestRegressor(300, min_samples_leaf=3, random_state=0), "#D55E00"),
                     ("additive", pss.models.SplineGAM(), "#7A4EAB")]:
    f = logged(m).fit(X1[win], table.y[win])
    ax.plot(grid.T_bottom, f.predict(grid), lw=1.6, color=col, label=name)
ax.set_xlabel("T_bottom [°C]"); ax.set_ylabel("C4 [mol %]"); ax.legend(fontsize=8)
plt.tight_layout()
