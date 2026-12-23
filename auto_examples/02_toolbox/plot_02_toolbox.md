> A soft sensor from data to operation in a dozen lines, what the sensor object keeps, how its model is exchanged like any scikit-learn estimator, and how it runs sample by sample as it would on an edge device connected to a plant.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html

# The pysoftsensor Toolbox and the Lifecycle

A soft sensor from data to operation in a dozen lines, what the sensor object keeps, how its model is exchanged like any scikit-learn estimator, and how it runs sample by sample as it would on an edge device connected to a plant.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)
from sklearn.ensemble import [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)

import pysoftsensor as pss

pss.set_style()

```

Example 2.1 – from data to a running sensor

```Python
data = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()  # simulated debutanizer
dev, ops = data.split("2026-05-01")  # develop | operate
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]  # drop gross lab errors
model = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
sensor = pss.SoftSensor(
    model,
    inputs=["T_tray6", "T_tray12", "T_bottom", "P_top"],
    window="30min",
    name="DC-C4",
    target="C4_bottom",
    unit="mol %",
)
sensor.fit(dev.process, lab)  # align, fit, calibrate
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
print(run.summary(ops.truth["C4_bottom"], ops.truth["running"]).round(3))

```

```
n                   34020.000
RMSE                    0.062
MAE                     0.035
bias                   -0.008
R2                      0.988
corr                    0.994
max_abs                 0.582
trend                   0.765
alarms                 47.000
retrains                0.000
outside_domain_%       26.146
dtype: float64

```

Example 2.2 – what the sensor object keeps

```Python
print(
    f"trained on {sensor.n_train_} laboratory results, {sensor.period_[0]:%Y-%m-%d} "
    f"to {sensor.period_[1]:%Y-%m-%d}"
)
print(f"90 % interval half-width q = {sensor.q_:.3f} mol %")
print(
    "input ranges:",
    {k: tuple(round(v, 1) for v in r) for k, r in sensor.ranges_.items()},
)
estimate = sensor.predict(ops.process.loc["2026-05-03 06:00":"2026-05-03 06:20"])
print(estimate.round(3))
kept = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
    {
        "laboratory results used": sensor.n_train_,
        "training period": f"{sensor.period_[0]:%Y-%m-%d} to {sensor.period_[1]:%Y-%m-%d}",
        "interval half-width q [mol %]": round(sensor.q_, 3),
        "inputs": ", ".join(sensor.inputs),
        "averaging window": sensor.window,
        "applicability domain": "PCA model of the training inputs (T², SPE)",
    }
)
pss.plotting.show_table(kept.to_frame("value"), "02_toolbox/tbl-kept")

```

```
trained on 332 laboratory results, 2026-01-01 to 2026-04-30
90 % interval half-width q = 0.066 mol %
input ranges: {'T_tray6': (96.9, 103.8), 'T_tray12': (108.4, 118.2), 'T_bottom': (119.5, 131.4), 'P_top': (10.0, 11.0)}
                      yhat     lo     hi  T2_ratio  SPE_ratio  inside
time
2026-05-03 06:00:00  0.504  0.438  0.570     0.217      0.004    True
2026-05-03 06:05:00  0.505  0.439  0.571     0.209      0.006    True
2026-05-03 06:10:00  0.504  0.439  0.570     0.208      0.017    True
2026-05-03 06:15:00  0.508  0.442  0.573     0.204      0.009    True
2026-05-03 06:20:00  0.507  0.442  0.573     0.203      0.007    True
                                                                    value
laboratory results used                                               332
training period                                  2026-01-01 to 2026-04-30
interval half-width q [mol %]                                       0.066
inputs                                 T_tray6, T_tray12, T_bottom, P_top
averaging window                                                    30min
applicability domain           PCA model of the training inputs (T², SPE)

```

|  | value |
|---|---|
| laboratory results used | 332 |
| training period | 2026-01-01 to 2026-04-30 |
| interval half-width q [mol %] | 0.066 |
| inputs | T_tray6, T_tray12, T_bottom, P_top |
| averaging window | 30min |
| applicability domain | PCA model of the training inputs (T², SPE) |

Example 2.3 – the model is a replaceable part

```Python
candidates = {
    "PLS on ln C4": model,
    "random forest": [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(200, min_samples_leaf=5, random_state=0),
}
rows = {}
for name, m in candidates.items():
    s = pss.SoftSensor(m, sensor.inputs, window="30min").fit(dev.process, lab)
    r = pss.simulate_operation(s, ops.process, ops.lab, adapt="bias")
    rows[name] = r.summary(ops.truth["C4_bottom"], ops.truth["running"])[
        ["RMSE", "bias", "R2"]
    ]
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.astype(float).round(3), "02_toolbox/tbl-swap"
)

```

```
               RMSE   bias    R2
PLS on ln C4  0.062 -0.008 0.988
random forest 0.128 -0.017 0.948

```

|  | RMSE | bias | R2 |
|---|---|---|---|
| PLS on ln C4 | 0.062 | -0.008 | 0.988 |
| random forest | 0.128 | -0.017 | 0.948 |

Example 2.4 – one sample at a time, as on an edge device A stand-in for the plant interface: it yields the input tags minute by minute and the laboratory results when they are reported. A real deployment reads the same values from OPC UA or the historian and writes the returned estimate back as a tag.

```Python
runner = [pss.deploy.OnlineRunner](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.OnlineRunner.html#pysoftsensor.deploy.OnlineRunner)(sensor, gain=0.3)
day = ops.process.loc["2026-05-10":"2026-05-11", sensor.inputs]
reports = ops.lab[
    (ops.lab.result_time >= day.index[0]) & (ops.lab.result_time <= day.index[-1])
]
pending = reports.sort_values("result_time").itertuples()
nxt = next(pending, None)
for t, row in day.iterrows():
    out = runner.step(t, row.to_dict())  # estimate written back as a tag
    while nxt is not None and nxt.result_time <= t:  # a laboratory result is reported
        runner.lab(nxt.sample_time, nxt.value)
        nxt = next(pending, None)
history = runner.history()
fig, ax = plt.subplots(figsize=(6.4, 2.6))
truth = ops.truth.C4_bottom.loc[history.index]
ax.fill_between(
    history.index,
    history.lo,
    history.hi,
    color="#0072B2",
    alpha=0.15,
    lw=0,
    label="90 % interval",
)
ax.plot(history.index, truth, color="#14304A", lw=1.0, label="true value (simulation)")
ax.plot(history.index, history.yhat, color="#0072B2", lw=1.1, label="online estimate")
ax.plot(
    reports.sample_time,
    reports.value,
    "o",
    ms=4,
    color="#E69F00",
    label="laboratory (at sampling time)",
)
for r in reports.itertuples():
    ax.annotate(
        "",
        xy=(r.result_time, r.value),
        xytext=(r.sample_time, r.value),
        arrowprops=dict(arrowstyle="->", color="#E69F00", lw=0.8),
    )
ax.set_ylabel("C4 [mol %]")
ax.legend(fontsize=7.5, ncol=2, loc="upper left")
ax.set_xlim(history.index[0] - [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("3h"), history.index[-1])
ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
plt.tight_layout()
print(
    f"{len(history)} online estimates, {len(reports)} laboratory results fed back, "
    f"final bias {runner.bias.bias:+.3f} mol %"
)

```

![plot 02 toolbox](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_02_toolbox_001.png)

```
576 online estimates, 5 laboratory results fed back, final bias -0.024 mol %

```

**Total running time of the script:** (0 minutes 4.781 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
