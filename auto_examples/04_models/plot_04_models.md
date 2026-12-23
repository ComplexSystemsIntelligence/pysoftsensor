> From linear regression and its trouble with correlated inputs, through PLS and dynamic models, to nonlinear, local and additive models, compared on simulated plants with interpolating and extrapolating validation.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html

# Data-Driven Models

From linear regression and its trouble with correlated inputs, through PLS and dynamic models, to nonlinear, local and additive models, compared on simulated plants with interpolating and extrapolating validation.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)
from sklearn.ensemble import [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html#sklearn.ensemble.HistGradientBoostingRegressor), [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)
from sklearn.gaussian_process import [GaussianProcessRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html#sklearn.gaussian_process.GaussianProcessRegressor)
from sklearn.gaussian_process.kernels import [RBF](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.RBF.html#sklearn.gaussian_process.kernels.RBF), [ConstantKernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.ConstantKernel.html#sklearn.gaussian_process.kernels.ConstantKernel), [WhiteKernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.WhiteKernel.html#sklearn.gaussian_process.kernels.WhiteKernel)
from sklearn.linear_model import [RidgeCV](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html#sklearn.linear_model.RidgeCV)
from sklearn.model_selection import [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)
from sklearn.neural_network import [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor)
from sklearn.pipeline import [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)
from sklearn.preprocessing import [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)

def logged(model):
    return [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(model, func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp))

column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
table = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(dev.process, lab, inputs=INPUTS)
truth_c = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(dev.process, lab, inputs=INPUTS, value_col="true").y

```

Example 4.1 – correlated inputs make least squares unstable Two thermocouples in the bottom of the column measure almost the same temperature.

```Python
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression), [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html#sklearn.linear_model.Ridge)

rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(3)
X2 = table[["T_tray12", "T_bottom"]].copy()
X2["T_bottom_2"] = X2.T_bottom + rng.normal(
    0, 0.05, len(X2)
)  # a second, redundant sensor
ylog = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(table.y)
coefs = {"least squares": , "ridge": , "PLS (1 latent variable)": }
for b in range(200):  # bootstrap resamples
    i = rng.integers(0, len(X2), len(X2))
    coefs["least squares"].append(
        [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)().fit(X2.iloc[i], ylog.iloc[i]).coef_
    )
    coefs["ridge"].append(
        [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)([StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(), [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html#sklearn.linear_model.Ridge)(alpha=5.0))
        .fit(X2.iloc[i], ylog.iloc[i])[-1]
        .coef_
        / X2.std().to_numpy()
    )
    coefs["PLS (1 latent variable)"].append(
        [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(1).fit(X2.iloc[i], ylog.iloc[i]).coef_
    )
fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True)
for a, (name, c) in zip(ax, coefs.items()):
    c = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(c)
    a.boxplot([c[:, 1], c[:, 2]], widths=0.5)
    a.set_xticks([1, 2], ["T_bottom", "T_bottom_2"], fontsize=7.5)
    a.set_title(name, fontsize=8.5)
    a.axhline(0, color="#6B7785", lw=0.6)
ax[0].set_ylabel("coefficient [1/K]")
plt.tight_layout()
spread = {k: [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(v)[:, 1].std() for k, v in coefs.items()}
print(
    "bootstrap standard deviation of the T_bottom coefficient:",
    {k: round(v, 3) for k, v in spread.items()},
)

```

![least squares, ridge, PLS (1 latent variable)](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_04_models_001.png)

```
bootstrap standard deviation of the T_bottom coefficient: {'least squares': np.float64(0.146), 'ridge': np.float64(0.004), 'PLS (1 latent variable)': np.float64(0.001)}

```

Example 4.2 – choosing the number of PLS latent variables

```Python
pls = [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(max_components=4).fit(table[INPUTS], [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(table.y))
cc = pls.cv_curve_  # time-ordered CV error for 1..4 latent variables
print(cc.round(4), "\nchosen:", pls.n_components_)
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.errorbar(cc.index, cc.rmse, yerr=cc.se, fmt="o-", capsize=3)
ax.axhline(cc.rmse.min() + cc.se[cc.rmse.idxmin()], ls="--", color="#D55E00", lw=1)
ax.axvline(pls.n_components_, color="#6B7785", lw=0.8)
ax.set_xlabel("latent variables")
ax.set_ylabel("CV RMSE [ln mol %]")
plt.tight_layout()

```

![plot 04 models](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_04_models_002.png)

```
                rmse      se
n_components
1             0.2564  0.0517
2             0.0702  0.0062
3             0.0579  0.0049
4             0.0581  0.0048
chosen: 3

```

Example 4.3 – a dynamic (FIR) soft sensor for a mixing reactor

```Python
polymer = [pss.datasets.make_polymer](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer)()
pdev, pops = polymer.split("2026-03-20")
LAGS = [1, 2, 3, 4, 6, 8]

def recipe(df):
    df = df.copy()
    df["lnH2"] = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(df.H2_C2)
    hourly = df[["lnH2", "C4_C2", "T_reactor"]].rolling("1h").mean()
    for L in LAGS:
        lagged = hourly.shift(freq=f"{L}h").reindex(df.index, method="pad")
        for c in ["lnH2", "C4_C2", "T_reactor"]:
            df[f"{c}_lag{L}h"] = lagged[c]
    return df
PR = recipe(pdev.process)
static = ["lnH2", "C4_C2", "T_reactor"]
dynamic = static + [f"{c}_lag{L}h" for L in LAGS for c in static]
rows = 
for name, inp in [("static, 30-min window", static), ("FIR, lags up to 8 h", dynamic)]:
    t = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(PR, pdev.lab, inputs=inp)
    tt = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(PR, pdev.lab, inputs=inp, value_col="true")
    p = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(
        logged([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()), t[inp], t.y
    )
    r = [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(tt.y, p)
    rows.append((name, len(inp), r["RMSE"], r["R2"]))
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, columns=["model", "inputs", "RMSE [g/10 min]", "R2"])
    .set_index("model")
    .round(3),
    "04_models/tbl-polymer-fir",
)

```

```
                       inputs  RMSE [g/10 min]    R2
model
static, 30-min window       3            0.443 0.944
FIR, lags up to 8 h        21            0.346 0.966

```

|  | inputs | RMSE [g/10 min] | R2 |
|---|---|---|---|
| model |  |  |  |
| static, 30-min window | 3 | 0.443 | 0.944 |
| FIR, lags up to 8 h | 21 | 0.346 | 0.966 |

Example 4.4 – how nonlinear models behave inside and outside the data A smooth curve observed with noise between 0 and 6, predicted up to 9.

```Python
xs = [np.sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html#numpy.sort)(rng.uniform(0, 6, 60))[:, None]
f_true = lambda x: 1.5 * [np.log1p](https://numpy.org/doc/stable/reference/generated/numpy.log1p.html#numpy.log1p)(x)  # noqa: E731
ys = f_true(xs).ravel() + rng.normal(0, 0.08, 60)
xg = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0, 9, 300)[:, None]
toy = {
    "linear": [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)(),
    "Gaussian process": [GaussianProcessRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html#sklearn.gaussian_process.GaussianProcessRegressor)(
        [ConstantKernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.ConstantKernel.html#sklearn.gaussian_process.kernels.ConstantKernel)() * [RBF](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.RBF.html#sklearn.gaussian_process.kernels.RBF)(1.0) + [WhiteKernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.WhiteKernel.html#sklearn.gaussian_process.kernels.WhiteKernel)(0.01), normalize_y=True
    ),
    "random forest": [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(300, min_samples_leaf=3, random_state=0),
    "neural network": [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(
        [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(),
        [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor)(
            hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=5000, random_state=0
        ),
    ),
}
fits = {name: m.fit(xs, ys).predict(xg) for name, m in toy.items()}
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
toy_tab = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        name: {
            "RMSE inside": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(
                [np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)((yy[inside] - f_true(xg).ravel()[inside]) ** 2)
            ),
            "RMSE outside": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(
                [np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)((yy[outside] - f_true(xg).ravel()[outside]) ** 2)
            ),
        }
        for name, yy in fits.items()
    }
).T.round(3)
pss.plotting.show_table(toy_tab, "04_models/tbl-toy")

```

![plot 04 models](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_04_models_003.png)

```
                  RMSE inside  RMSE outside
linear                  0.202         0.514
Gaussian process        0.049         0.069
random forest           0.147         0.391
neural network          0.117         0.879

```

|  | RMSE inside | RMSE outside |
|---|---|---|
| linear | 0.202 | 0.514 |
| Gaussian process | 0.049 | 0.069 |
| random forest | 0.147 | 0.391 |
| neural network | 0.117 | 0.879 |

Example 4.5 – comparing the families on the simulated plants

```Python
models = {
    "PLS": [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(),
    "ridge": [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)([StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(), [RidgeCV](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html#sklearn.linear_model.RidgeCV)([np.logspace](https://numpy.org/doc/stable/reference/generated/numpy.logspace.html#numpy.logspace)(-3, 3, 13))),
    "additive (GAM)": [pss.models.SplineGAM](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.SplineGAM.html#pysoftsensor.models.SplineGAM)(),
    "Gaussian process": [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(
        [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(),
        [GaussianProcessRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html#sklearn.gaussian_process.GaussianProcessRegressor)(
            [ConstantKernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.ConstantKernel.html#sklearn.gaussian_process.kernels.ConstantKernel)() * [RBF](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.RBF.html#sklearn.gaussian_process.kernels.RBF)([np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(1)) + [WhiteKernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.WhiteKernel.html#sklearn.gaussian_process.kernels.WhiteKernel)(), normalize_y=True
        ),
    ),
    "random forest": [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(300, min_samples_leaf=3, random_state=0),
    "gradient boosting": [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html#sklearn.ensemble.HistGradientBoostingRegressor)(
        max_iter=300, learning_rate=0.05, random_state=0
    ),
    "neural network (MLP)": [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(
        [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(),
        [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor)(
            hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=3000, random_state=0
        ),
    ),
    "LW-PLS": [pss.models.LWPLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.LWPLS.html#pysoftsensor.models.LWPLS)(3, 0.5),
    "just-in-time (k = 40)": [pss.models.JITRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.JITRegressor.html#pysoftsensor.models.JITRegressor)(40),
}
pt = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(PR, pdev.lab, inputs=static + ["P_C2", "prod_rate"])
pt_true = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(
    PR, pdev.lab, inputs=static + ["P_C2", "prod_rate"], value_col="true"
).y
cases = {
    "column": (table, INPUTS, truth_c),
    "polymer": (pt, static + ["P_C2", "prod_rate"], pt_true),
}
schemes = {
    "random K-fold": [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)(5, shuffle=True, random_state=0),
    "forward-chaining": [pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(5),
}
res = {}
for case, (t, inp, tr) in cases.items():
    for sname, cv in schemes.items():
        res[(case, sname)] = {
            name: [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(
                tr, [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(logged(m), t[inp], t.y, cv)
            )["RMSE"]
            for name, m in models.items()
        }
comparison = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(res).round(3)
pss.plotting.show_table(comparison, "04_models/tbl-model-comparison")

```

```
                             column                        polymer
                      random K-fold forward-chaining random K-fold forward-chaining
PLS                           0.025            0.027         0.329            0.462
ridge                         0.026            0.026         0.307            0.419
additive (GAM)                0.029            0.083         0.317             1.84
Gaussian process              0.026            0.042           0.3            0.478
random forest                 0.061            0.166         0.309             1.01
gradient boosting             0.067            0.157         0.322            0.934
neural network (MLP)          0.071            0.345         0.412            0.997
LW-PLS                        0.024            0.048         0.306             0.49
just-in-time (k = 40)          0.03            0.041         0.299            0.519

```

|  | column | polymer |
|---|---|---|
|  | random K-fold | forward-chaining | random K-fold | forward-chaining |
| PLS | 0.025 | 0.027 | 0.329 | 0.462 |
| ridge | 0.026 | 0.026 | 0.307 | 0.419 |
| additive (GAM) | 0.029 | 0.083 | 0.317 | 1.839 |
| Gaussian process | 0.026 | 0.042 | 0.300 | 0.478 |
| random forest | 0.061 | 0.166 | 0.309 | 1.012 |
| gradient boosting | 0.067 | 0.157 | 0.322 | 0.934 |
| neural network (MLP) | 0.071 | 0.345 | 0.412 | 0.997 |
| LW-PLS | 0.024 | 0.048 | 0.306 | 0.490 |
| just-in-time (k = 40) | 0.030 | 0.041 | 0.299 | 0.519 |

Example 4.6 – extrapolation from winter to summer

```Python
lab_m = (
    dev.truth["mode"]
    .reindex([pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(table.sample_time), method="pad")
    .to_numpy()
)
win = lab_m == "winter"
X1 = table[["T_bottom"]]
grid = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {"T_bottom": [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(X1.T_bottom.min() - 0.5, X1.T_bottom.max() + 0.5, 200)}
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
    ("linear (ln C4)", [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(1), "#1F2933"),
    (
        "random forest",
        [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(300, min_samples_leaf=3, random_state=0),
        "#D55E00",
    ),
    ("additive", [pss.models.SplineGAM](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.SplineGAM.html#pysoftsensor.models.SplineGAM)(), "#CC79A7"),
]:
    f = logged(m).fit(X1[win], table.y[win])
    ax.plot(grid.T_bottom, f.predict(grid), lw=1.6, color=col, label=name)
ax.set_xlabel("T_bottom [°C]")
ax.set_ylabel("C4 [mol %]")
ax.legend(fontsize=8)
plt.tight_layout()

```

![plot 04 models](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_04_models_004.png)

**Total running time of the script:** (0 minutes 25.953 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
