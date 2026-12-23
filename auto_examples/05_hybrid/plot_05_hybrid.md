> The computations and figures of the chapter Hybrid and Semi-Mechanistic Models of the book, in the order in which they appear there. Example 5.1 – a semi-mechanistic melt index sensor

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html

# Hybrid and Semi-Mechanistic Models

The computations and figures of the chapter *Hybrid and Semi-Mechanistic Models* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)
from sklearn.ensemble import [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)

def logged(model):
    return [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(model, func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp))

polymer = [pss.datasets.make_polymer](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer)()
pdev, pops = polymer.split("2026-03-20")

```

Example 5.1 – a semi-mechanistic melt index sensor

```Python
def mixed_inputs(df):
    df = df.copy()
    df["lnH2"] = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(df.H2_C2)
    tau = (
        (df.bed_mass / df.prod_rate.clip(lower=1)).rolling("1h").mean()
    )  # residence time [h]
    for c in ["lnH2", "C4_C2", "T_reactor"]:
        df[c + "_mix"] = [pss.prep.mixing_filter](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.mixing_filter.html#pysoftsensor.prep.mixing_filter)(df[c], tau)
    return df

MIXED = ["lnH2_mix", "C4_C2_mix", "T_reactor_mix"]
STATIC = ["lnH2", "C4_C2", "T_reactor"]
PR = mixed_inputs(pdev.process)
table = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(PR, pdev.lab, inputs=MIXED + STATIC, window="10min")
truth = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(
    PR, pdev.lab, inputs=MIXED + STATIC, window="10min", value_col="true"
).y
hyb = [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)().fit(table[MIXED], [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(table.y))

```

Table `tbl-kinetic`

```Python
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {"estimated": hyb.coef_, "simulator": [1.05, 3.5, 0.045]},
        index=["a1: ln(H2/C2)", "a2: C4/C2", "a3: T"],
    ).round(3),
    "05_hybrid/tbl-kinetic",
)

```

```
               estimated  simulator
a1: ln(H2/C2)       1.08       1.05
a2: C4/C2           2.74        3.5
a3: T              0.037      0.045

```

|  | estimated | simulator |
|---|---|---|
| a1: ln(H2/C2) | 1.076 | 1.050 |
| a2: C4/C2 | 2.740 | 3.500 |
| a3: T | 0.037 | 0.045 |

Example 5.2 – forward chaining and an unseen grade

```Python
grade = pdev.process.grade.reindex(
    [pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(table.sample_time), method="pad"
).to_numpy()
seen, unseen = grade != "D", grade == "D"
candidates = {
    "static PLS (recipe)": (STATIC, logged([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)())),
    "random forest (recipe)": (
        STATIC,
        logged([RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(300, min_samples_leaf=3, random_state=0)),
    ),
    "semi-mechanistic (mixed inputs)": (MIXED, logged([LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)())),
}
rows = 
for name, (inp, m) in candidates.items():
    p = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(m, table[inp], table.y)
    fc = [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth, p)["RMSE"]
    f = m.fit(table[inp][seen], table.y[seen])
    ex = [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth[unseen], f.predict(table[inp][unseen]))["RMSE"]
    rows.append((name, fc, ex))
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, columns=["model", "forward-chaining", "unseen grade D"])
    .set_index("model")
    .round(3),
    "05_hybrid/tbl-hybrid-cv",
)

```

```
                                 forward-chaining  unseen grade D
model
static PLS (recipe)                         0.448           0.623
random forest (recipe)                          1           0.796
semi-mechanistic (mixed inputs)             0.303            0.46

```

|  | forward-chaining | unseen grade D |
|---|---|---|
| model |  |  |
| static PLS (recipe) | 0.448 | 0.623 |
| random forest (recipe) | 1.004 | 0.796 |
| semi-mechanistic (mixed inputs) | 0.303 | 0.460 |

Example 5.3 – two months of operation with grade transitions and a catalyst change

```Python
sensors = {
    "static PLS": pss.SoftSensor(
        logged([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()), STATIC, window="30min", features=mixed_inputs
    ).fit(pdev.process, pdev.lab),
    "semi-mechanistic": pss.SoftSensor(
        logged([LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)()), MIXED, window="10min", features=mixed_inputs
    ).fit(pdev.process, pdev.lab),
}
runs = {
    k: pss.simulate_operation(s, pops.process, pops.lab, adapt="bias")
    for k, s in sensors.items()
}
w0, w1 = "2026-04-10", "2026-04-24"
fig, ax = plt.subplots(figsize=(6.4, 2.6))
T = pops.truth.MI.loc[w0:w1]
ax.plot(T.index, T, color="#6B7785", lw=1.2, label="true MI")
for (k, r), col in zip(runs.items(), ["#E69F00", "#0072B2"]):
    tl = r.timeline.loc[w0:w1]
    ax.plot(tl.index, tl.yhat, lw=1.0, color=col, label=k)
lw = pops.lab[(pops.lab.sample_time >= w0) & (pops.lab.sample_time < w1)]
ax.plot(lw.sample_time, lw.value, "o", ms=3, color="#1F2933", label="laboratory")
ax.set_ylabel("MI [g/10 min]")
ax.legend(ncol=4, loc="upper left", fontsize=8)
plt.tight_layout()

```

![plot 05 hybrid](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_05_hybrid_001.png)

Table `tbl-hybrid-operation`

```Python
rows = {}
for k, s in sensors.items():
    for adapt in ["none", "bias"]:
        r = pss.simulate_operation(s, pops.process, pops.lab, adapt=adapt)
        rows[(k, adapt)] = r.summary(pops.truth.MI)[["RMSE", "bias", "R2"]]
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "05_hybrid/tbl-hybrid-operation")

```

```
                       RMSE   bias    R2
static PLS       none 0.387 -0.143 0.964
                 bias 0.272  0.005 0.982
semi-mechanistic none 0.292 -0.152 0.979
                 bias 0.102  0.007 0.997

```

|  |  | RMSE | bias | R2 |
|---|---|---|---|---|
| static PLS | none | 0.387 | -0.143 | 0.964 |
| bias | 0.272 | 0.005 | 0.982 |
| semi-mechanistic | none | 0.292 | -0.152 | 0.979 |
| bias | 0.102 | 0.007 | 0.997 |

**Total running time of the script:** (0 minutes 6.758 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
