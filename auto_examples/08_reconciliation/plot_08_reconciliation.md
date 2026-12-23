> The computations and figures of the chapter Data Reconciliation and Data Fusion of the book, in the order in which they appear there. Example 8.1 – reconciling a mixer-splitter network with a biased meter

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html

# Data Reconciliation and Data Fusion

The computations and figures of the chapter *Data Reconciliation and Data Fusion* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)
from sklearn.pipeline import [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
print([pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110))

```

```
None

```

Example 8.1 – reconciling a mixer-splitter network with a biased meter

```Python
streams = ["F1", "F2", "F3", "F4", "F5"]
A = [pss.reconcile.unit_balance_matrix](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.unit_balance_matrix.html#pysoftsensor.reconcile.unit_balance_matrix)(
    streams, {"mixer": (["F1", "F2"], ["F3"]), "splitter": (["F3"], ["F4", "F5"])}
)
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(1)
hours = [pd.date_range](https://pandas.pydata.org/docs/reference/api/pandas.date_range.html#pandas.date_range)("2026-01-01", periods=200, freq="h")
F1 = 40 + 2 * [np.sin](https://numpy.org/doc/stable/reference/generated/numpy.sin.html#numpy.sin)([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(200) / 15) + rng.normal(0, 0.3, 200)
F2 = 25 + rng.normal(0, 0.3, 200)
F3 = F1 + F2
F4 = 0.55 * F3
true = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {"F1": F1, "F2": F2, "F3": F3, "F4": F4, "F5": F3 - F4}, index=hours
)
sigma = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)({"F1": 0.4, "F2": 0.3, "F3": 0.6, "F4": 0.4, "F5": 0.4})
meas = true + rng.normal(0, 1, true.shape) * sigma.to_numpy()
meas.loc[hours[100] :, "F3"] *= 1.04
dr = [pss.reconcile.DataReconciler](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.DataReconciler.html#pysoftsensor.reconcile.DataReconciler)(A, sigma)
rec, tests = dr.transform(meas), dr.tests(meas)
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.1), sharex=True)
ax[0].plot(hours, meas.F3, lw=0.8, color="#6B7785", label="measured F3")
ax[0].plot(hours, rec.F3, lw=1.0, color="#0072B2", label="reconciled F3")
ax[0].plot(hours, true.F3, lw=1.0, color="#1F2933", ls="--", label="true F3")
ax[0].set_ylabel("flow [t/h]")
ax[0].legend(ncol=3, fontsize=8, loc="upper left")
ax[1].semilogy(hours, tests.p_value, lw=0.8)
ax[1].axhline(0.05, color="#D55E00", ls="--", lw=1)
ax[1].set_ylabel("global test p")
plt.tight_layout()

```

![plot 08 reconciliation](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_08_reconciliation_001.png)

Table `tbl-gross-error`

```Python
before, after = tests.iloc[:100], tests.iloc[100:]
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            "global test rejects": [
                before.gross_error.mean(),
                after.gross_error.mean(),
            ],
            "most frequent suspect": [
                before.suspect[before.gross_error].mode().iat[0]
                if before.gross_error.any()
                else "–",
                after.suspect[after.gross_error].mode().iat[0],
            ],
        },
        index=["hours 0–99 (no bias)", "hours 100–199 (F3 biased)"],
    ).round(2),
    "08_reconciliation/tbl-gross-error",
)

```

```
                           global test rejects most frequent suspect
hours 0–99 (no bias)                      0.05                    F3
hours 100–199 (F3 biased)                 0.92                    F3

```

|  | global test rejects | most frequent suspect |
|---|---|---|
| hours 0–99 (no bias) | 0.05 | F3 |
| hours 100–199 (F3 biased) | 0.92 | F3 |

Example 8.2 – fusing the analyser and the soft sensor of the column

```Python
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
model = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
sensor = pss.SoftSensor(model, ["T_tray6", "T_tray12", "T_bottom", "P_top"]).fit(
    dev.process, lab
)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
idx = run.timeline.index
truth = ops.truth.C4_bottom.where(ops.truth.running)
ss = run.timeline.yhat
gc = ops.analyser.value.reindex(idx, method="pad", limit=6)
L = ops.lab.dropna(subset=["value"]).set_index("sample_time")
def lab_var(est):
    return [np.nanvar](https://numpy.org/doc/stable/reference/generated/numpy.nanvar.html#numpy.nanvar)(est.reindex(L.index, method="pad") - L.value)

def fuse(a, b):
    va, vb = lab_var(a), lab_var(b)
    return [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)([np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)(a.notna(), (vb * a + va * b) / (va + vb), b), index=idx)
# analyser with its own bias update from the laboratory
bias, steps = 0.0, [(idx[0], 0.0)]
for _, r in ops.lab.dropna(subset=["value"]).sort_values("result_time").iterrows():
    g = gc.asof(r.sample_time)
    if [np.isnan](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html#numpy.isnan)(g) or abs(r.value - (g + bias)) > 0.5:
        continue
    bias += 0.3 * (r.value - (g + bias))
    steps.append((r.result_time, bias))
bs = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(dict(steps)).sort_index()
gc_corr = gc + bs[~bs.index.duplicated(keep="last")].reindex(idx, method="pad").fillna(
    0.0
)
rows = {}
for name, est in [
    ("analyser (raw)", gc),
    ("analyser (bias-corrected)", gc_corr),
    ("soft sensor", ss),
    ("fused: raw analyser + soft sensor", fuse(gc, ss)),
    ("fused: corrected analyser + soft sensor", fuse(gc_corr, ss)),
]:
    m = [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth, est)
    rows[name] = {"RMSE": m["RMSE"], "bias": m["bias"], "available": est.notna().mean()}
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "08_reconciliation/tbl-fusion")

```

```
                                         RMSE   bias  available
analyser (raw)                          0.091  0.031      0.983
analyser (bias-corrected)               0.058 -0.004      0.983
soft sensor                             0.062 -0.008      0.998
fused: raw analyser + soft sensor       0.065  0.011      0.998
fused: corrected analyser + soft sensor  0.06 -0.003      0.998

```

|  | RMSE | bias | available |
|---|---|---|---|
| analyser (raw) | 0.091 | 0.031 | 0.983 |
| analyser (bias-corrected) | 0.058 | -0.004 | 0.983 |
| soft sensor | 0.062 | -0.008 | 0.998 |
| fused: raw analyser + soft sensor | 0.065 | 0.011 | 0.998 |
| fused: corrected analyser + soft sensor | 0.060 | -0.003 | 0.998 |

Example 8.3 – fusing spectra and process variables

```Python
sp = [pss.datasets.make_spectra](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_spectra.html#pysoftsensor.datasets.make_spectra)()
X, Pp = sp.meta["spectra"], sp.process
y, tr = sp.lab.value.to_numpy(), sp.lab.true.to_numpy()
n = len(y) // 2

def test(model, data):
    model.fit(data.iloc[:n], y[:n])
    return [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(tr[n:], model.predict(data.iloc[n:]))["RMSE"]

Xs = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)([pss.prep.SNV](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)().transform(X), index=X.index, columns=X.columns)
scale = (
    (Pp - Pp.iloc[:n].mean())
    / Pp.iloc[:n].std()
    * 0.05
    * [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(X.shape[1] / Pp.shape[1])
)
low = [pd.concat](https://pandas.pydata.org/docs/reference/api/pandas.concat.html#pandas.concat)([Xs, scale], axis=1)
spec_model = [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(
    [pss.prep.SNV](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)(), [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(max_components=12)
).fit(X.iloc[:n], y[:n])
scores = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    spec_model[-1].transform(spec_model[0].transform(X)), index=X.index
)
scores.columns = [f"t{i + 1}" for i in scores.columns]
mid = [pd.concat](https://pandas.pydata.org/docs/reference/api/pandas.concat.html#pandas.concat)([scores, Pp], axis=1)
pss.plotting.show_table(
    [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
        {
            "spectra (SNV + PLS)": test(
                [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)(
                    [pss.prep.SNV](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)(), [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(max_components=12)
                ),
                X,
            ),
            "process variables (PLS)": test([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), Pp),
            "low-level fusion (concatenated, block-scaled)": test(
                [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(max_components=12), low
            ),
            "mid-level fusion (spectral scores + process)": test(
                [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), mid
            ),
        },
        name="RMSE",
    )
    .round(3)
    .to_frame(),
    "08_reconciliation/tbl-spectral-fusion",
)

```

```
                                               RMSE
spectra (SNV + PLS)                             0.3
process variables (PLS)                        1.25
low-level fusion (concatenated, block-scaled)  0.29
mid-level fusion (spectral scores + process)  0.294

```

|  | RMSE |
|---|---|
| spectra (SNV + PLS) | 0.300 |
| process variables (PLS) | 1.246 |
| low-level fusion (concatenated, block-scaled) | 0.290 |
| mid-level fusion (spectral scores + process) | 0.294 |

**Total running time of the script:** (0 minutes 2.855 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
