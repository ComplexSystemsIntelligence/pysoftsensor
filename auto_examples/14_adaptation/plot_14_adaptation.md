> The computations and figures of the chapter Adaptation and Maintenance of the book, in the order in which they appear there. Example 14.1 – four adaptation strategies in four months of operation

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/14_adaptation/plot_14_adaptation.html

# Adaptation and Maintenance

The computations and figures of the chapter *Adaptation and Maintenance* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
model = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
sensor = pss.SoftSensor(model, INPUTS, window="30min").fit(dev.process, lab)
truth, running = ops.truth.C4_bottom, ops.truth.running

```

Example 14.1 – four adaptation strategies in four months of operation

```Python
runs = {
    a: pss.simulate_operation(sensor, ops.process, ops.lab, adapt=a)
    for a in ["none", "bias", "window", "retrain"]
}
summary = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)({a: r.summary(truth, running) for a, r in runs.items()}).T
fault = ops.events[ops.events.kind == "sensor fault"].iloc[0]

```

Table `tbl-adapt`

```Python
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            a: r.summary(truth, running)[
                ["RMSE", "bias", "R2", "max_abs", "alarms", "retrains"]
            ]
            for a, r in runs.items()
        }
    ).T.round(3),
    "14_adaptation/tbl-adapt",
)

```

```
         RMSE   bias    R2  max_abs  alarms  retrains
none    0.156  -0.08 0.923    0.821     160         0
bias    0.062 -0.008 0.988    0.582      47         0
window  0.074 -0.032 0.982    0.436      74         0
retrain 0.064 -0.014 0.987    0.475      37         3

```

|  | RMSE | bias | R2 | max_abs | alarms | retrains |
|---|---|---|---|---|---|---|
| none | 0.156 | -0.080 | 0.923 | 0.821 | 160.0 | 0.0 |
| bias | 0.062 | -0.008 | 0.988 | 0.582 | 47.0 | 0.0 |
| window | 0.074 | -0.032 | 0.982 | 0.436 | 74.0 | 0.0 |
| retrain | 0.064 | -0.014 | 0.987 | 0.475 | 37.0 | 3.0 |

Table `tbl-adapt-month`

```Python
def monthly(r):
    e = (r.timeline.yhat - truth).where(running)
    return e.groupby(e.index.to_period("M")).apply(lambda x: [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.nanmean](https://numpy.org/doc/stable/reference/generated/numpy.nanmean.html#numpy.nanmean)(x**2)))

pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)({a: monthly(r) for a, r in runs.items()}).round(3),
    "14_adaptation/tbl-adapt-month",
)

```

```
         none  bias  window  retrain
time
2026-05 0.029 0.021   0.031    0.021
2026-06 0.036 0.021   0.021    0.021
2026-07 0.061 0.043   0.061    0.043
2026-08 0.309 0.116   0.133    0.119

```

|  | none | bias | window | retrain |
|---|---|---|---|---|
| time |  |  |  |  |
| 2026-05 | 0.029 | 0.021 | 0.031 | 0.021 |
| 2026-06 | 0.036 | 0.021 | 0.021 | 0.021 |
| 2026-07 | 0.061 | 0.043 | 0.061 | 0.043 |
| 2026-08 | 0.309 | 0.116 | 0.133 | 0.119 |

Figure `fig-adapt`

```Python
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.3), sharex=True, sharey=True)
for a, key in zip(ax, ["none", "bias"]):
    [pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(
        a,
        ops.events[ops.events.kind.isin(["feed change", "shutdown", "sensor fault"])],
        label=key == "none",
    )
    a.plot(
        truth.where(running).resample("1D").mean(),
        color="#14304A",
        lw=1.2,
        label="true",
    )
    a.plot(
        runs[key].timeline.yhat.where(running).resample("1D").mean(),
        color="#D55E00",
        lw=1.2,
        label="soft sensor",
    )
    a.plot(
        ops.lab.sample_time,
        ops.lab.value,
        ".",
        ms=2,
        color="#6B7785",
        label="laboratory",
    )
    a.set_ylabel("C4 [mol %]")
    a.set_title(
        {"none": "no adaptation", "bias": "bias update"}[key], fontsize=9, loc="left"
    )
ax[1].legend(fontsize=8, ncol=3, loc="lower right")
plt.tight_layout()

```

![no adaptation, bias update](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_14_adaptation_001.png)

Example 14.2 – the gain of the bias update

```Python
gains = [0, 0.1, 0.3, 0.5, 0.8, 1.0]
rmse = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
    {
        g: pss.simulate_operation(
            sensor, ops.process, ops.lab, adapt="bias", gain=g
        ).score(truth, mask=running)["RMSE"]
        for g in gains
    },
    name="RMSE",
)
pss.plotting.show_table(rmse.to_frame().T.round(4), "14_adaptation/tbl-gain")

```

```
       0.0    0.1    0.3    0.5    0.8    1.0
RMSE 0.156 0.0884 0.0622 0.0574 0.0605 0.0666

```

|  | 0.0 | 0.1 | 0.3 | 0.5 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| RMSE | 0.1556 | 0.0884 | 0.0622 | 0.0574 | 0.0605 | 0.0666 |

Example 14.3 – adaptation and a drifting thermocouple

```Python
rows = {}
for a in ["none", "bias", "retrain"]:
    e = (runs[a].timeline.yhat - truth).where(running)
    tl = runs[a].timeline.loc[fault.start : fault.end]
    rows[a] = {
        "mean error during fault": e.loc[fault.start : fault.end].mean(),
        "mean error after replacement": e.loc[fault.end :].mean(),
        "bias at end of fault": tl.bias.iloc[-1],
        "outside domain during fault": 1 - tl.inside.mean(),
    }
print(
    "retraining times:", [t.strftime("%d %b %H:%M") for t in runs["retrain"].retrains]
)
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "14_adaptation/tbl-masking")

```

```
retraining times: ['01 Aug 23:50', '07 Aug 16:51', '13 Aug 17:32']
         mean error during fault  mean error after replacement  bias at end of fault  outside domain during fault
none                      -0.416                        -0.086                     0                        0.579
bias                      -0.071                         0.033                  0.62                        0.579
retrain                   -0.097                          0.01                 0.385                        0.536

```

|  | mean error during fault | mean error after replacement | bias at end of fault | outside domain during fault |
|---|---|---|---|---|
| none | -0.416 | -0.086 | 0.000 | 0.579 |
| bias | -0.071 | 0.033 | 0.620 | 0.579 |
| retrain | -0.097 | 0.010 | 0.385 | 0.536 |

**Total running time of the script:** (0 minutes 19.575 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
