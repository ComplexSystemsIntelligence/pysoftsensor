"""
Case Study: Spectroscopic Soft Sensors
======================================

The computations and figures of the chapter *Case Study: Spectroscopic Soft Sensors* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
spectra = pss.datasets.make_spectra()
X = spectra.meta["spectra"]
wl = spectra.meta["wavelengths"]
y = spectra.lab.value.to_numpy()
y_true = spectra.truth.conc.to_numpy()
n = len(y)
half = n // 2
cal, val, post = (
    np.arange(0, int(0.6 * half)),
    np.arange(int(0.6 * half), half),
    np.arange(half, n),
)
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

# %%
# Figure ``fig-spectra``
pp = make_pipeline(pss.prep.SavGol(15, 2, 1), pss.prep.SNV())
Z = pp.fit_transform(X.to_numpy())
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
cmap = plt.get_cmap("viridis")
c = (y_true - y_true.min()) / np.ptp(y_true)
for i in range(0, n, 8):
    ax[0].plot(wl, X.iloc[i], color=cmap(c[i]), lw=0.5)
    ax[1].plot(wl, Z[i], color=cmap(c[i]), lw=0.5)
ax[0].set_title("raw absorbance", fontsize=9, loc="left")
ax[1].set_title("SG first derivative + SNV", fontsize=9, loc="left")
for a in ax:
    a.set_xlabel("wavelength [nm]")
plt.tight_layout()

# %%
# Example 17.1 -- which pre-processing?
# [snippet:preprocessing]
PRE = {
    "none": [],
    "SNV": [pss.prep.SNV()],
    "MSC": [pss.prep.MSC()],
    "SG 1st derivative": [pss.prep.SavGol(15, 2, 1)],
    "SG 2nd derivative": [pss.prep.SavGol(21, 2, 2)],
    "SG 1st derivative + SNV": [pss.prep.SavGol(15, 2, 1), pss.prep.SNV()],
}
models, rows = {}, {}
for k, steps in PRE.items():
    m = make_pipeline(*steps, pss.models.PLSRegressor(max_components=15)).fit(
        X.iloc[cal], y[cal]
    )
    models[k] = m
    p_val, p_post = m.predict(X.iloc[val]), m.predict(X.iloc[post])
    rows[k] = {
        "components": m[-1].n_components_,
        "RMSE validation": rmse(p_val, y_true[val]),
        "RMSE after lamp change": rmse(p_post, y_true[post]),
        "bias after lamp change": float(np.mean(p_post - y_true[post])),
    }
# [/snippet:preprocessing]
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "17_spectra/tbl-preprocessing")

# %%
# Figure ``fig-regression-vector``
m = models["SG 1st derivative + SNV"]
coef = m[-1].coef_.ravel()


def bands(centres, widths, heights):
    return sum(
        h * np.exp(-0.5 * ((wl - c) / w) ** 2)
        for c, w, h in zip(centres, widths, heights)
    )


pure = {
    "analyte": bands([1720, 2310, 1210], [35, 30, 25], [0.9, 0.7, 0.25]),
    "second component": bands([1680, 2270], [45, 40], [0.7, 0.8]),
    "solvent": bands([1450, 1940], [60, 70], [1.0, 1.4]),
}
fig, ax = plt.subplots(2, 1, figsize=(6.4, 2.7), sharex=True)
ax[0].plot(wl, coef, color="#0072B2", lw=1)
ax[0].axhline(0, color="#6B7785", lw=0.6)
ax[0].set_ylabel("regression\ncoefficient")
for (k, s), col in zip(pure.items(), ["#D55E00", "#6B7785", "#A9B8C6"]):
    ax[1].plot(wl, np.gradient(s, wl), color=col, lw=1.1, label=k)
ax[1].set_ylabel("d(absorbance)/dλ")
ax[1].set_xlabel("wavelength [nm]")
ax[1].legend(fontsize=8, ncol=3, loc="lower left")
plt.tight_layout()

# %%
# Example 17.2 -- fusing the spectra with the sample temperature
from sklearn.linear_model import LinearRegression

# [snippet:fusion]
proc = spectra.process
Zs = (Z - Z[cal].mean(0)) / Z[cal].std(0)
Tz = ((proc["T"] - proc["T"].iloc[cal].mean()) / proc["T"].iloc[cal].std()).to_numpy()[
    :, None
]
inputs = {
    "process data (density, T)": proc[["density", "T"]].to_numpy(),
    "spectra": Zs,
    "spectra + T": np.hstack([Zs, Tz]),
    "spectra + T + T × spectra": np.hstack([Zs, Tz, Tz * Zs[:, ::10]]),
}
rows = {}
for k, F in inputs.items():
    mdl = (
        LinearRegression()
        if F.shape[1] < 5
        else pss.models.PLSRegressor(max_components=20)
    )
    mdl.fit(F[cal], y[cal])
    rows[k] = {
        "RMSE validation": rmse(mdl.predict(F[val]), y_true[val]),
        "RMSE after lamp change": rmse(mdl.predict(F[post]), y_true[post]),
    }
# [/snippet:fusion]
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "17_spectra/tbl-fusion")
