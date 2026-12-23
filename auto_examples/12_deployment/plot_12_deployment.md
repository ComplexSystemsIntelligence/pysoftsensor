> The computations and figures of the chapter Deployment: From Notebook to Plant of the book, in the order in which they appear there. Example 12.1 – one object from the notebook to the edge

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html

# Deployment: From Notebook to Plant

The computations and figures of the chapter *Deployment: From Notebook to Plant* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import tempfile
from pathlib import [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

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

```

Example 12.1 – one object from the notebook to the edge

```Python
model = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
sensor = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
folder = [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)([tempfile.mkdtemp](https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp)())
path = [pss.deploy.save](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.save.html#pysoftsensor.deploy.save)(sensor, folder / "dc-c4.joblib")
print(sorted(p.name for p in folder.iterdir()))
runner = [pss.deploy.OnlineRunner](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.OnlineRunner.html#pysoftsensor.deploy.OnlineRunner)([pss.deploy.load](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.load.html#pysoftsensor.deploy.load)(path))  # on the edge device
day = ops.process.loc["2026-05-03", INPUTS]
online = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    [runner.step(t, row.to_dict()) for t, row in day.iterrows()]
).set_index("time")
batch = sensor.predict(ops.process.loc[:"2026-05-03 23:59", INPUTS]).loc["2026-05-03"]
diff = (online.yhat - batch.yhat).abs()  # identical after the warm-up
pss.plotting.show_table(
    [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
        {
            "samples": len(online),
            "max |online − batch| [mol %]": diff.iloc[6:].max(),
            "estimates inside domain": online.inside.mean(),
        }
    ).to_frame("value"),
    "12_deployment/tbl-online-batch",
)

```

```
['dc-c4.card.json', 'dc-c4.joblib']
                                value
samples                           288
max |online − batch| [mol %] 4.77e-15
estimates inside domain             1

```

|  | value |
|---|---|
| samples | 2.880000e+02 |
| max \|online − batch\| [mol %] | 4.773959e-15 |
| estimates inside domain | 1.000000e+00 |

A board of deployed models judged against the reproducibility of the laboratory

```Python
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from sklearn.ensemble import [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)

lab_ok = ops.lab[~ops.lab.gross_error]
s_R = 1.3 * float((column.lab.value - column.lab.true)[~column.lab.gross_error].std())
candidates = {
    "PLS, bias update": pss.simulate_operation(
        sensor, ops.process, ops.lab, adapt="bias"
    ).timeline.yhat,
    "PLS, no update": pss.simulate_operation(
        sensor, ops.process, ops.lab, adapt="none"
    ).timeline.yhat,
    "random forest": pss.SoftSensor(
        [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(200, min_samples_leaf=5, random_state=0),
        INPUTS,
        window="30min",
    )
    .fit(dev.process, lab)
    .predict(ops.process)
    .yhat,
    "online analyser": ops.analyser.value,
}
# Example 12.2 -- ranking deployed models by the reproducibility of the laboratory
board = [pss.validate.ModelBoard](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.ModelBoard.html#pysoftsensor.validate.ModelBoard)(n_request=10, window=60)
R = [pss.validate.reproducibility_limit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.reproducibility_limit.html#pysoftsensor.validate.reproducibility_limit)(s_R)  # R = 2.8 s_R of the laboratory
for name in candidates:
    board.register(name, R)
for t, ref in lab_ok.set_index("sample_time").value.items():
    for name, est in candidates.items():
        e = est.asof(t)
        if [np.isfinite](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html#numpy.isfinite)(e):
            board.add(name, t, e, ref)
print(board.ranking())
rank = board.ranking()
pss.plotting.show_table(rank.astype(float).round(2), "12_deployment/tbl-board")

fig, ax = plt.subplots(figsize=(6.4, 2.6))
log = board.log
for (name, g), col in zip(
    log.groupby("model", sort=False), ["#0072B2", "#6B7785", "#009E73", "#D55E00"]
):
    g = g.set_index("time")
    ax.plot(g.index, g.indication.cumsum(), color=col, lw=1.2, label=name)
    req = g[g.request]
    ax.plot(
        req.index, g.indication.cumsum()[req.index], "o", ms=4, mfc="white", mec=col
    )
ax.set_ylabel("cumulative indications")
ax.legend(fontsize=8, loc="upper left")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
plt.tight_layout()
print(f"reproducibility limit R = {R:.3f} mol %")

```

![plot 12 deployment](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_12_deployment_001.png)

```
                         R  results  overshoot [%]  mean |deviation| / R  pending indications  \
random forest     0.176789     60.0      28.333333              1.124296                  7.0
PLS, no update    0.176789     60.0      21.666667              0.984937                  7.0
PLS, bias update  0.176789     60.0      10.000000              0.517595                  5.0
online analyser   0.176789     60.0       8.333333              0.400100                  9.0

                  validation requests
random forest                     6.0
PLS, no update                    3.0
PLS, bias update                  1.0
online analyser                   3.0
                    R  results  overshoot [%]  mean |deviation| / R  pending indications  validation requests
random forest    0.18       60           28.3                  1.12                    7                    6
PLS, no update   0.18       60           21.7                  0.98                    7                    3
PLS, bias update 0.18       60             10                  0.52                    5                    1
online analyser  0.18       60           8.33                   0.4                    9                    3
reproducibility limit R = 0.177 mol %

```

**Total running time of the script:** (0 minutes 3.465 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
