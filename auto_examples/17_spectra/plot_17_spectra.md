> The computations and figures of the chapter Case Study: Spectroscopic Soft Sensors of the book, in the order in which they appear there. Example 17.1 – which pre-processing?

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html

# Case Study: Spectroscopic Soft Sensors

The computations and figures of the chapter *Case Study: Spectroscopic Soft Sensors* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
spectra = [pss.datasets.make_spectra](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_spectra.html#pysoftsensor.datasets.make_spectra)()
X = spectra.meta["spectra"]
wl = spectra.meta["wavelengths"]
y = spectra.lab.value.to_numpy()
y_true = spectra.truth.conc.to_numpy()
n = len(y)
half = n // 2
cal, val, post = (
    [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(0, int(0.6 * half)),
    [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(int(0.6 * half), half),
    [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(half, n),
)
rmse = lambda a, b: float([np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(([np.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html#numpy.asarray)(a) - [np.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html#numpy.asarray)(b)) ** 2)))

```

Figure `fig-spectra`

```Python
pp = [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)([pss.prep.SavGol](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SavGol.html#pysoftsensor.prep.SavGol)(15, 2, 1), [pss.prep.SNV](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)())
Z = pp.fit_transform(X.to_numpy())
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
cmap = plt.get_cmap("viridis")
c = (y_true - y_true.min()) / [np.ptp](https://numpy.org/doc/stable/reference/generated/numpy.ptp.html#numpy.ptp)(y_true)
for i in range(0, n, 8):
    ax[0].plot(wl, X.iloc[i], color=cmap(c[i]), lw=0.5)
    ax[1].plot(wl, Z[i], color=cmap(c[i]), lw=0.5)
ax[0].set_title("raw absorbance", fontsize=9, loc="left")
ax[1].set_title("SG first derivative + SNV", fontsize=9, loc="left")
for a in ax:
    a.set_xlabel("wavelength [nm]")
plt.tight_layout()

```

![raw absorbance, SG first derivative + SNV](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_17_spectra_001.png)

Example 17.1 – which pre-processing?

```Python
PRE = {
    "none": ,
    "SNV": [[pss.prep.SNV](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)()],
    "MSC": [[pss.prep.MSC](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.MSC.html#pysoftsensor.prep.MSC)()],
    "SG 1st derivative": [[pss.prep.SavGol](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SavGol.html#pysoftsensor.prep.SavGol)(15, 2, 1)],
    "SG 2nd derivative": [[pss.prep.SavGol](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SavGol.html#pysoftsensor.prep.SavGol)(21, 2, 2)],
    "SG 1st derivative + SNV": [[pss.prep.SavGol](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SavGol.html#pysoftsensor.prep.SavGol)(15, 2, 1), [pss.prep.SNV](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)()],
}
models, rows = {}, {}
for k, steps in PRE.items():
    m = [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(*steps, [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(max_components=15)).fit(
        X.iloc[cal], y[cal]
    )
    models[k] = m
    p_val, p_post = m.predict(X.iloc[val]), m.predict(X.iloc[post])
    rows[k] = {
        "components": m[-1].n_components_,
        "RMSE validation": rmse(p_val, y_true[val]),
        "RMSE after lamp change": rmse(p_post, y_true[post]),
        "bias after lamp change": float([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(p_post - y_true[post])),
    }
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "17_spectra/tbl-preprocessing")

```

```
                         components  RMSE validation  RMSE after lamp change  bias after lamp change
none                              6            0.468                   0.498                  -0.139
SNV                               5            0.453                   0.355                  -0.063
MSC                               4            0.478                   0.345                   0.021
SG 1st derivative                 5            0.452                   0.498                  -0.104
SG 2nd derivative                 5            0.478                   0.495                  -0.113
SG 1st derivative + SNV           8             0.35                   0.276                  -0.094

```

|  | components | RMSE validation | RMSE after lamp change | bias after lamp change |
|---|---|---|---|---|
| none | 6.0 | 0.468 | 0.498 | -0.139 |
| SNV | 5.0 | 0.453 | 0.355 | -0.063 |
| MSC | 4.0 | 0.478 | 0.345 | 0.021 |
| SG 1st derivative | 5.0 | 0.452 | 0.498 | -0.104 |
| SG 2nd derivative | 5.0 | 0.478 | 0.495 | -0.113 |
| SG 1st derivative + SNV | 8.0 | 0.350 | 0.276 | -0.094 |

Figure `fig-regression-vector`

```Python
m = models["SG 1st derivative + SNV"]
coef = m[-1].coef_.ravel()

def bands(centres, widths, heights):
    return sum(
        h * [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)(-0.5 * ((wl - c) / w) ** 2)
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
    ax[1].plot(wl, [np.gradient](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html#numpy.gradient)(s, wl), color=col, lw=1.1, label=k)
ax[1].set_ylabel("d(absorbance)/dλ")
ax[1].set_xlabel("wavelength [nm]")
ax[1].legend(fontsize=8, ncol=3, loc="lower left")
plt.tight_layout()

```

![plot 17 spectra](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_17_spectra_002.png)

Example 17.2 – fusing the spectra with the sample temperature

```Python
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)
proc = spectra.process
Zs = (Z - Z[cal].mean(0)) / Z[cal].std(0)
Tz = ((proc["T"] - proc["T"].iloc[cal].mean()) / proc["T"].iloc[cal].std()).to_numpy()[
    :, None
]
inputs = {
    "process data (density, T)": proc[["density", "T"]].to_numpy(),
    "spectra": Zs,
    "spectra + T": [np.hstack](https://numpy.org/doc/stable/reference/generated/numpy.hstack.html#numpy.hstack)([Zs, Tz]),
    "spectra + T + T × spectra": [np.hstack](https://numpy.org/doc/stable/reference/generated/numpy.hstack.html#numpy.hstack)([Zs, Tz, Tz * Zs[:, ::10]]),
}
rows = {}
for k, F in inputs.items():
    mdl = (
        [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)()
        if F.shape[1] < 5
        else [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(max_components=20)
    )
    mdl.fit(F[cal], y[cal])
    rows[k] = {
        "RMSE validation": rmse(mdl.predict(F[val]), y_true[val]),
        "RMSE after lamp change": rmse(mdl.predict(F[post]), y_true[post]),
    }
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "17_spectra/tbl-fusion")

```

```
                           RMSE validation  RMSE after lamp change
process data (density, T)             1.32                    1.31
spectra                               0.35                   0.276
spectra + T                          0.349                   0.275
spectra + T + T × spectra            0.237                   0.211

```

|  | RMSE validation | RMSE after lamp change |
|---|---|---|
| process data (density, T) | 1.317 | 1.307 |
| spectra | 0.350 | 0.276 |
| spectra + T | 0.349 | 0.275 |
| spectra + T + T × spectra | 0.237 | 0.211 |

**Total running time of the script:** (0 minutes 2.884 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
