"""
Data-Driven Models
==================

From linear regression and its trouble with correlated inputs, through PLS and dynamic
models, to nonlinear, local and additive models, compared on simulated plants with
interpolating and extrapolating validation.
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
# Example 4.1 -- correlated inputs make least squares unstable
# Two thermocouples in the bottom of the column measure almost the same temperature.
# [snippet:collinear]
from sklearn.linear_model import LinearRegression, Ridge

rng = np.random.default_rng(3)
X2 = table[["T_tray12", "T_bottom"]].copy()
X2["T_bottom_2"] = X2.T_bottom + rng.normal(
    0, 0.05, len(X2)
)  # a second, redundant sensor
ylog = np.log(table.y)
coefs = {"least squares": [], "ridge": [], "PLS (1 latent variable)": []}
for b in range(200):  # bootstrap resamples
    i = rng.integers(0, len(X2), len(X2))
    coefs["least squares"].append(
        LinearRegression().fit(X2.iloc[i], ylog.iloc[i]).coef_
    )
    coefs["ridge"].append(
        make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        .fit(X2.iloc[i], ylog.iloc[i])[-1]
        .coef_
        / X2.std().to_numpy()
    )
    coefs["PLS (1 latent variable)"].append(
        pss.models.PLSRegressor(1).fit(X2.iloc[i], ylog.iloc[i]).coef_
    )
# [/snippet:collinear]
fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True)
for a, (name, c) in zip(ax, coefs.items()):
    c = np.array(c)
    a.boxplot([c[:, 1], c[:, 2]], widths=0.5)
    a.set_xticks([1, 2], ["T_bottom", "T_bottom_2"], fontsize=7.5)
    a.set_title(name, fontsize=8.5)
    a.axhline(0, color="#6B7785", lw=0.6)
ax[0].set_ylabel("coefficient [1/K]")
plt.tight_layout()
spread = {k: np.array(v)[:, 1].std() for k, v in coefs.items()}
print(
    "bootstrap standard deviation of the T_bottom coefficient:",
    {k: round(v, 3) for k, v in spread.items()},
)

# %%
# Example 4.2 -- choosing the number of PLS latent variables
# [snippet:plscv]
pls = pss.models.PLSRegressor(max_components=4).fit(table[INPUTS], np.log(table.y))
cc = pls.cv_curve_  # time-ordered CV error for 1..4 latent variables
print(cc.round(4), "\nchosen:", pls.n_components_)
# [/snippet:plscv]
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.errorbar(cc.index, cc.rmse, yerr=cc.se, fmt="o-", capsize=3)
ax.axhline(cc.rmse.min() + cc.se[cc.rmse.idxmin()], ls="--", color="#D55E00", lw=1)
ax.axvline(pls.n_components_, color="#6B7785", lw=0.8)
ax.set_xlabel("latent variables")
ax.set_ylabel("CV RMSE [ln mol %]")
plt.tight_layout()

# %%
# Example 4.3 -- a dynamic (FIR) soft sensor for a mixing reactor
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


# [snippet:fir]
PR = recipe(pdev.process)
static = ["lnH2", "C4_C2", "T_reactor"]
dynamic = static + [f"{c}_lag{L}h" for L in LAGS for c in static]
rows = []
for name, inp in [("static, 30-min window", static), ("FIR, lags up to 8 h", dynamic)]:
    t = pss.prep.align_lab(PR, pdev.lab, inputs=inp)
    tt = pss.prep.align_lab(PR, pdev.lab, inputs=inp, value_col="true")
    p = pss.validate.cross_val_predictions(
        logged(pss.models.PLSRegressor()), t[inp], t.y
    )
    r = pss.validate.metrics(tt.y, p)
    rows.append((name, len(inp), r["RMSE"], r["R2"]))
# [/snippet:fir]
pss.plotting.show_table(
    pd.DataFrame(rows, columns=["model", "inputs", "RMSE [g/10 min]", "R2"])
    .set_index("model")
    .round(3),
    "04_models/tbl-polymer-fir",
)

# %%
# Example 4.4 -- how nonlinear models behave inside and outside the data
# A smooth curve observed with noise between 0 and 6, predicted up to 9.
# [snippet:toy]
xs = np.sort(rng.uniform(0, 6, 60))[:, None]
f_true = lambda x: 1.5 * np.log1p(x)  # noqa: E731
ys = f_true(xs).ravel() + rng.normal(0, 0.08, 60)
xg = np.linspace(0, 9, 300)[:, None]
toy = {
    "linear": LinearRegression(),
    "Gaussian process": GaussianProcessRegressor(
        ConstantKernel() * RBF(1.0) + WhiteKernel(0.01), normalize_y=True
    ),
    "random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
    "neural network": make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=5000, random_state=0
        ),
    ),
}
fits = {name: m.fit(xs, ys).predict(xg) for name, m in toy.items()}
# [/snippet:toy]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.axvspan(6, 9, color="#C9D1D9", alpha=0.35, lw=0)
ax.plot(xs, ys, "o", ms=3, color="#6B7785", label="data")
ax.plot(xg, f_true(xg), "--", color="#14304A", lw=1, label="true relation")
for (name, yy), col in zip(fits.items(), ["#009E73", "#0072B2", "#D55E00", "#CC79A7"]):
    ax.plot(xg, yy, lw=1.3, color=col, label=name)
ax.text(7.5, 0.35, "outside the data", ha="center", fontsize=8, color="#6B7785")
ax.set_xlabel("input")
ax.set_ylabel("output")
ax.legend(fontsize=7, ncol=3, loc="upper left")
plt.tight_layout()
inside, outside = xg.ravel() <= 6, xg.ravel() > 6
toy_tab = pd.DataFrame(
    {
        name: {
            "RMSE inside": np.sqrt(
                np.mean((yy[inside] - f_true(xg).ravel()[inside]) ** 2)
            ),
            "RMSE outside": np.sqrt(
                np.mean((yy[outside] - f_true(xg).ravel()[outside]) ** 2)
            ),
        }
        for name, yy in fits.items()
    }
).T.round(3)
pss.plotting.show_table(toy_tab, "04_models/tbl-toy")

# %%
# Example 4.5 -- comparing the families on the simulated plants
models = {
    "PLS": pss.models.PLSRegressor(),
    "ridge": make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13))),
    "additive (GAM)": pss.models.SplineGAM(),
    "Gaussian process": make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            ConstantKernel() * RBF(np.ones(1)) + WhiteKernel(), normalize_y=True
        ),
    ),
    "random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
    "gradient boosting": HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, random_state=0
    ),
    "neural network (MLP)": make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=3000, random_state=0
        ),
    ),
    "LW-PLS": pss.models.LWPLS(3, 0.5),
    "just-in-time (k = 40)": pss.models.JITRegressor(40),
}
pt = pss.prep.align_lab(PR, pdev.lab, inputs=static + ["P_C2", "prod_rate"])
pt_true = pss.prep.align_lab(
    PR, pdev.lab, inputs=static + ["P_C2", "prod_rate"], value_col="true"
).y
cases = {
    "column": (table, INPUTS, truth_c),
    "polymer": (pt, static + ["P_C2", "prod_rate"], pt_true),
}
schemes = {
    "random K-fold": KFold(5, shuffle=True, random_state=0),
    "forward-chaining": pss.validate.BlockedTimeSplit(5),
}
# [snippet:compare]
res = {}
for case, (t, inp, tr) in cases.items():
    for sname, cv in schemes.items():
        res[(case, sname)] = {
            name: pss.validate.metrics(
                tr, pss.validate.cross_val_predictions(logged(m), t[inp], t.y, cv)
            )["RMSE"]
            for name, m in models.items()
        }
comparison = pd.DataFrame(res).round(3)
# [/snippet:compare]
pss.plotting.show_table(comparison, "04_models/tbl-model-comparison")

# %%
# Example 4.6 -- extrapolation from winter to summer
lab_m = (
    dev.truth["mode"]
    .reindex(pd.DatetimeIndex(table.sample_time), method="pad")
    .to_numpy()
)
win = lab_m == "winter"
X1 = table[["T_bottom"]]
grid = pd.DataFrame(
    {"T_bottom": np.linspace(X1.T_bottom.min() - 0.5, X1.T_bottom.max() + 0.5, 200)}
)
fig, ax = plt.subplots(figsize=(6.4, 3.1))
ax.plot(
    X1.T_bottom[win],
    table.y[win],
    "o",
    ms=3,
    color="#0072B2",
    alpha=0.6,
    label="training (winter)",
)
ax.plot(
    X1.T_bottom[~win],
    table.y[~win],
    "o",
    ms=3,
    color="#E69F00",
    alpha=0.6,
    label="summer",
)
for name, m, col in [
    ("linear (ln C4)", pss.models.PLSRegressor(1), "#1F2933"),
    (
        "random forest",
        RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
        "#D55E00",
    ),
    ("additive", pss.models.SplineGAM(), "#CC79A7"),
]:
    f = logged(m).fit(X1[win], table.y[win])
    ax.plot(grid.T_bottom, f.predict(grid), lw=1.6, color=col, label=name)
ax.set_xlabel("T_bottom [°C]")
ax.set_ylabel("C4 [mol %]")
ax.legend(fontsize=8)
plt.tight_layout()
