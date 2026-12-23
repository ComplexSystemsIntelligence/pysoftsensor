> Two open questions of soft sensing made concrete on the simulated debutanizer column: how many laboratory results a soft sensor needs (the small-data problem), and how the laboratory sampling frequency limits an adaptive soft…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html

# Outlook

Two open questions of soft sensing made concrete on the simulated debutanizer column: how many laboratory results a soft sensor needs (the small-data problem), and how the laboratory sampling frequency limits an adaptive soft sensor in operation (the sampling-design problem).

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]

def compensate(df):
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = [pss.prep.pressure_compensate](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.pressure_compensate.html#pysoftsensor.prep.pressure_compensate)(df[tag], df.P_top, slope, 10.5)
    return df

```

Example 20.1 – how many laboratory results does a soft sensor need?

```Python
P = compensate(dev.process)
KNOW = ["T_tray6_pc", "T_tray12_pc", "T_bottom_pc"]
ALL = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump"
] + KNOW
table = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(P, lab, inputs=ALL)
truth = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(P, lab, inputs=ALL, value_col="true").y
split = int(0.7 * len(table))  # last 30 % of the period is the test set
test, true_test = table.iloc[split:], truth.iloc[split:]
candidates = {
    "PLS, 3 compensated temperatures": ([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(n_components=2), KNOW),
    "PLS, all 14 candidates": ([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), ALL),
    "random forest, all 14 candidates": (
        [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(300, min_samples_leaf=3, random_state=0),
        ALL,
    ),
}
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
rows = 
for n in [10, 20, 40, 80, 160]:
    for rep in range(20):  # 20 random contiguous training blocks of n results
        start = rng.integers(0, split - n + 1)
        train = table.iloc[start : start + n]
        for name, (est, inp) in candidates.items():
            m = [pss.models.logged](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html#pysoftsensor.models.logged)(est).fit(train[inp], train.y)
            rows.append(
                (n, name, [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(true_test, m.predict(test[inp]))["RMSE"])
            )
curve = (
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, columns=["n", "model", "RMSE"])
    .groupby(["n", "model"])
    .RMSE.median()
    .unstack()
)
print(curve.round(3))
fig, ax = plt.subplots(figsize=(5.8, 2.9))
for col, c, mk in zip(
    curve.columns, ["#0072B2", "#E69F00", "#D55E00"], ["o", "s", "^"]
):
    ax.plot(curve.index, curve[col], marker=mk, color=c, label=col)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(curve.index, [str(i) for i in curve.index])
ax.set_xlabel("laboratory results used for training (contiguous block)")
ax.set_ylabel("RMSE on later data [mol %]")
ax.legend(fontsize=7.5)
plt.tight_layout()

```

![plot 20 outlook](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_20_outlook_001.png)

```
model  PLS, 3 compensated temperatures  PLS, all 14 candidates  random forest, all 14 candidates
n
10                               0.056                   0.134                             0.702
20                               0.048                   0.096                             0.607
40                               0.026                   0.067                             0.505
80                               0.019                   0.040                             0.355
160                              0.020                   0.030                             0.220

```

Example 20.2 – how often should the laboratory sample?

```Python
sensor = pss.SoftSensor(
    [pss.models.logged](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html#pysoftsensor.models.logged)([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()),
    ["T_tray6", "T_tray12", "T_bottom", "P_top"],
    window="30min",
).fit(dev.process, lab)
mask = ops.truth.running
rows = 
for every, label in [
    (1, "3 per day"),
    (2, "1.5 per day"),
    (3, "1 per day"),
    (6, "1 per 2 days"),
    (12, "1 per 4 days"),
]:
    sub = ops.lab.iloc[::every]
    for adapt in ["none", "bias"]:
        run = pss.simulate_operation(sensor, ops.process, sub, adapt=adapt)
        rows.append(
            (label, len(sub), adapt, run.score(ops.truth.C4_bottom, mask=mask)["RMSE"])
        )
sampling = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    rows, columns=["laboratory sampling", "results", "adaptation", "RMSE"]
).pivot_table(
    index=["laboratory sampling", "results"],
    columns="adaptation",
    values="RMSE",
    sort=False,
)
sampling = sampling.rename(
    columns={"none": "RMSE, no adaptation", "bias": "RMSE, bias update"}
)
sampling = sampling[["RMSE, no adaptation", "RMSE, bias update"]]
print(sampling.round(3))
pss.plotting.show_table(sampling.round(3), "20_outlook/tbl-sampling")

```

```
adaptation                   RMSE, no adaptation  RMSE, bias update
laboratory sampling results
3 per day           335                    0.156              0.062
1.5 per day         168                    0.156              0.077
1 per day           112                    0.156              0.098
1 per 2 days        56                     0.156              0.113
1 per 4 days        28                     0.156              0.119
adaptation                   RMSE, no adaptation  RMSE, bias update
laboratory sampling results
3 per day           335                    0.156              0.062
1.5 per day         168                    0.156              0.077
1 per day           112                    0.156              0.098
1 per 2 days        56                     0.156              0.113
1 per 4 days        28                     0.156              0.119

```

|  | adaptation | RMSE, no adaptation | RMSE, bias update |
|---|---|---|---|
| laboratory sampling | results |  |  |
| 3 per day | 335 | 0.156 | 0.062 |
| 1.5 per day | 168 | 0.156 | 0.077 |
| 1 per day | 112 | 0.156 | 0.098 |
| 1 per 2 days | 56 | 0.156 | 0.113 |
| 1 per 4 days | 28 | 0.156 | 0.119 |

**Total running time of the script:** (0 minutes 43.415 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
