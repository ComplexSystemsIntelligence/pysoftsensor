> The computations and figures of the chapter Validation and Uncertainty of the book, in the order in which they appear there. Example 10.1 – the same sensor under four validation schemes

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html

# Validation and Uncertainty

The computations and figures of the chapter *Validation and Uncertainty* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)
from sklearn.model_selection import [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

```

Example 10.1 – the same sensor under four validation schemes

```Python
model = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
table = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(dev.process, lab, inputs=INPUTS)
truth_t = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(dev.process, lab, inputs=INPUTS, value_col="true").y
schemes = {
    "random 5-fold": [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)(5, shuffle=True, random_state=0),
    "blocked 5-fold, gap 9 samples": [pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(
        5, gap=9, mode="blocked"
    ),
    "forward chaining, 5 folds": [pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(5),
    "forward chaining, gap 9 samples": [pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(5, gap=9),
}
rows = {}
for name, cv in schemes.items():
    p = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(model, table[INPUTS], table.y, cv)
    rows[name] = {
        "RMSE vs lab": [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(table.y, p)["RMSE"],
        "RMSE vs truth": [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth_t, p)["RMSE"],
        "bias vs truth": [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth_t, p)["bias"],
    }
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "10_validation/tbl-schemes")

```

```
                                 RMSE vs lab  RMSE vs truth  bias vs truth
random 5-fold                           0.05          0.025         -0.001
blocked 5-fold, gap 9 samples          0.059          0.038          0.005
forward chaining, 5 folds              0.051          0.027          0.002
forward chaining, gap 9 samples        0.072          0.059          0.006

```

|  | RMSE vs lab | RMSE vs truth | bias vs truth |
|---|---|---|---|
| random 5-fold | 0.050 | 0.025 | -0.001 |
| blocked 5-fold, gap 9 samples | 0.059 | 0.038 | 0.005 |
| forward chaining, 5 folds | 0.051 | 0.027 | 0.002 |
| forward chaining, gap 9 samples | 0.072 | 0.059 | 0.006 |

Example 10.2 – separating the model’s error from the laboratory’s

```Python
ok = ~column.lab.gross_error
lab_sd = float((column.lab.value - column.lab.true)[ok].std())
p_fc = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(model, table[INPUTS], table.y)
r_sd = float([np.nanstd](https://numpy.org/doc/stable/reference/generated/numpy.nanstd.html#numpy.nanstd)(table.y - p_fc))
m_sd = float([np.nanstd](https://numpy.org/doc/stable/reference/generated/numpy.nanstd.html#numpy.nanstd)(truth_t - p_fc))
model_sd = float([np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(max(r_sd**2 - lab_sd**2, 0)))  # eq. (error decomposition)
print(
    f"laboratory {lab_sd:.3f}, residual vs lab {r_sd:.3f}, "
    f"model (decomposed) {model_sd:.3f}, model vs truth {m_sd:.3f} mol %"
)

```

```
laboratory 0.049, residual vs lab 0.051, model (decomposed) 0.017, model vs truth 0.027 mol %

```

Example 10.3 – industrial accuracy indicators

```Python
sensor = pss.SoftSensor(
    model, INPUTS, alpha=0.1, name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
L = run.labs[~run.labs.gross_error]
true_at = ops.truth.C4_bottom.reindex(
    [pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(L.sample_time), method="pad"
).to_numpy()
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            "vs truth": [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(true_at, L.yhat_at_sample, tol=0.1),
            "vs laboratory": [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(L.value, L.yhat_at_sample, tol=0.1),
        }
    ).round(3),
    "10_validation/tbl-indicators",
)

```

```
            vs truth  vs laboratory
n                327            327
RMSE           0.059          0.072
MAE            0.033          0.048
bias          -0.007         -0.001
R2             0.988          0.982
corr           0.994          0.991
max_abs        0.567          0.494
within_tol     0.951          0.899
trend          0.996          0.949

```

|  | vs truth | vs laboratory |
|---|---|---|
| n | 327.000 | 327.000 |
| RMSE | 0.059 | 0.072 |
| MAE | 0.033 | 0.048 |
| bias | -0.007 | -0.001 |
| R2 | 0.988 | 0.982 |
| corr | 0.994 | 0.991 |
| max_abs | 0.567 | 0.494 |
| within_tol | 0.951 | 0.899 |
| trend | 0.996 | 0.949 |

Example 10.4 – coverage of prediction intervals under drift

```Python
lin = pss.SoftSensor([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), INPUTS, alpha=0.1).fit(dev.process, lab)
truth = ops.truth.C4_bottom.where(ops.truth.running)
cov = {}
for adapt in ["none", "bias"]:
    tl = pss.simulate_operation(lin, ops.process, ops.lab, adapt=adapt).timeline
    ok = truth.notna()
    if adapt == "none":
        cov["fixed split-conformal"] = (
            (truth >= tl.yhat_raw - lin.q_) & (truth <= tl.yhat_raw + lin.q_)
        )[ok]
    cov[f"rolling conformal, {adapt} adaptation"] = (
        (truth >= tl.lo) & (truth <= tl.hi)
    )[ok]
cov = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)({k: v.resample("15D").mean() for k, v in cov.items()})
print(cov.round(2))
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for c in cov:
    ax.plot(cov.index, cov[c], "o-", ms=3, label=c)
ax.axhline(0.9, color="#D55E00", ls="--", lw=1)
ax.set_ylabel("coverage (15-day)")
ax.set_ylim(0.4, 1.02)
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()

```

![plot 10 validation](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_10_validation_001.png)

```
            fixed split-conformal  rolling conformal, none adaptation  rolling conformal, bias adaptation
time
2026-05-01                   1.00                                0.86                                0.92
2026-05-16                   0.99                                0.96                                0.91
2026-05-31                   1.00                                1.00                                0.99
2026-06-15                   1.00                                0.86                                0.94
2026-06-30                   1.00                                0.99                                0.98
2026-07-15                   0.74                                0.76                                0.92
2026-07-30                   0.34                                0.78                                0.96
2026-08-14                   0.87                                0.90                                0.92

```

Example 10.5 – SPC evaluation of the gas chromatograph

```Python
rep = [pss.validate.analyser_check](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.analyser_check.html#pysoftsensor.validate.analyser_check)(
    column.analyser.value, column.lab[~column.lab.gross_error]
)
pr = rep.pairs
fig, ax = plt.subplots(figsize=(6.4, 2.3))
ev = column.events[column.events.kind == "analyser drift"].iloc[0]
ax.axvspan(ev.start, ev.end, color="#E8ECF0")
ax.plot(pr.time, pr.d, ".", ms=3, color="#6B7785", label="difference")
ax.plot(pr.time, pr.ewma, lw=1.2, color="#0072B2", label="EWMA")
w = 3.0 * (rep.limits[1] - rep.bias) / 3.0 * [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(0.2 / 1.8)
ax.axhline(rep.bias + w, color="#0072B2", ls="--", lw=0.8)
ax.axhline(rep.bias - w, color="#0072B2", ls="--", lw=0.8)
ax.axhline(rep.limits[1], color="#D55E00", ls=":", lw=0.8)
ax.axhline(rep.limits[0], color="#D55E00", ls=":", lw=0.8)
al = pr[pr.alarm_ewma]
ax.plot(al.time, al.ewma, "o", ms=3, color="#D55E00", label="EWMA alarm")
ax.set_ylabel("analyser − lab [mol %]")
ax.legend(ncol=3, fontsize=8, loc="upper left")
plt.tight_layout()

```

![plot 10 validation](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_10_validation_002.png)

Table `tbl-analyser`

```Python
pss.plotting.show_table(rep.summary().to_frame("value"), "10_validation/tbl-analyser")

```

```
         value
pairs      647
bias    0.0061
sd      0.0797
t        0.482
p_value  0.632
LCL     -0.293
UCL      0.305
alarms      50

```

|  | value |
|---|---|
| pairs | 647.0000 |
| bias | 0.0061 |
| sd | 0.0797 |
| t | 0.4820 |
| p_value | 0.6325 |
| LCL | -0.2930 |
| UCL | 0.3052 |
| alarms | 50.0000 |

**Total running time of the script:** (0 minutes 3.879 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
