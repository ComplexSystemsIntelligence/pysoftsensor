> The computations and figures of the chapter MLOps for Soft Sensors of the book, in the order in which they appear there. Example 15.1 – the soft sensor card

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html

# MLOps for Soft Sensors

The computations and figures of the chapter *MLOps for Soft Sensors* of the book, in the order in which they appear there.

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

[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

```

Example 15.1 – the soft sensor card

```Python
model = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
sensor = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
card = sensor.card(
    purpose="C4 in the bottom product of the debutaniser, for operators and the APC",
    owner="process control engineer, area 2",
)
print(card.check())

```

```
['monitoring', 'approved_by']

```

```Python
cv = [pss.validate.cross_validate](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_validate.html#pysoftsensor.validate.cross_validate)(
    sensor.model,
    sensor.table_[INPUTS],
    sensor.table_["y"],
    cv=[pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(5, gap=6),
)
card.validation["forward-chaining CV (5 folds)"] = {
    k: round(float(v), 4) for k, v in cv[["RMSE", "bias", "R2"]].mean().items()
}
card.monitoring = {
    "applicability domain": "T² and SPE at 99 %, every cycle",
    "residual chart": "EWMA λ = 0.2, L = 2.7 on laboratory residuals",
    "adaptation": "bias update, gain 0.3, isolated residuals > 5σ rejected",
    "review": "monthly by the owner",
}
card.limitations = [
    "not validated for feeds heavier than in Jan–Apr 2026",
    "estimate invalid during start-up and shutdown",
]
card.approved_by = "process engineer, unit owner"
print(card.check())
print(print(card.to_markdown()))

```

```

# Soft sensor card – DC-C4 (v0.1.0)

**Target:** C4_bottom [mol %]
**Purpose:** C4 in the bottom product of the debutaniser, for operators and the APC
**Owner:** process control engineer, area 2
**Model:** TransformedTargetRegressor(func=<ufunc 'log'>, inverse_func=<ufunc 'exp'>,
                           regressor=PLSRegressor())
**Inputs:** T_tray6, T_tray12, T_bottom, P_top (window 30min)
**Training period:** 2026-01-01 06:03:06 – 2026-04-30 22:00:34 (332 laboratory samples)

## Validation

- calibration (newest data): RMSE 0.0397, MAE 0.0322, bias 0.0035, R2 0.9044, corr 0.9528, max_abs 0.1058, trend 0.9322
- forward-chaining CV (5 folds): RMSE 0.0691, bias 0.0066, R2 0.8184

## Valid input ranges

- T_tray6: 96.88 … 103.8
- T_tray12: 108.4 … 118.2
- T_bottom: 119.5 … 131.4
- P_top: 10.02 … 10.97

## Monitoring

- applicability domain: T² and SPE at 99 %, every cycle
- residual chart: EWMA λ = 0.2, L = 2.7 on laboratory residuals
- adaptation: bias update, gain 0.3, isolated residuals > 5σ rejected
- review: monthly by the owner

## Limitations

- not validated for feeds heavier than in Jan–Apr 2026
- estimate invalid during start-up and shutdown

Approved by: process engineer, unit owner · created 2026-12-23T12:01:04+00:00
None

```

Example 15.2 – two versions in a model registry

```Python
registry = pss.ModelRegistry([Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path)([tempfile.mkdtemp](https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp)()) / "registry")
v1 = registry.register(sensor, card, stage="staging", note="first release, shadow mode")
registry.promote("DC-C4", v1, "production")
retrained = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(
    [pd.concat](https://pandas.pydata.org/docs/reference/api/pandas.concat.html#pandas.concat)([dev.process, ops.process.loc[:"2026-06-30"]]),
    [pd.concat](https://pandas.pydata.org/docs/reference/api/pandas.concat.html#pandas.concat)([lab, ops.lab[ops.lab.sample_time < "2026-06-30"]]),
)
v2 = registry.register(
    retrained, stage="staging", note="retrained after new crude and cleaning"
)
registry.promote("DC-C4", v2, "production")
print(registry.list()[["name", "version", "stage", "note"]])

```

```
    name version       stage                                    note
0  DC-C4      v1    archived              first release, shadow mode
1  DC-C4      v2  production  retrained after new crude and cleaning

```

—————————————————————- (from 21_practice) %% Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)

import pysoftsensor as pss

[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
sensor = pss.SoftSensor(
    [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
        [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
    ),
    INPUTS,
    window="30min",
).fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")

```

Example 15.3 – what is the soft sensor worth?

```Python
truth = ops.truth.C4_bottom.where(ops.truth.running)
held_lab = (
    ops.lab.drop_duplicates("result_time")
    .set_index("result_time")
    .value.sort_index()
)
sources = {
    "last laboratory result": held_lab.reindex(truth.index, method="pad"),
    "last chromatograph reading": ops.analyser.value.reindex(truth.index, method="pad"),
    "soft sensor": run.timeline.yhat,
}
mask = truth.notna()
for v in sources.values():
    mask &= v.notna()
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            k: {
                "RMSE": float([np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(((v - truth)[mask] ** 2).mean())),
                "bias": float((v - truth)[mask].mean()),
            }
            for k, v in sources.items()
        }
    ).T.round(3),
    "15_mlops/tbl-information",
)

```

```
                            RMSE   bias
last laboratory result     0.207 -0.015
last chromatograph reading 0.098  0.035
soft sensor                0.062 -0.008

```

|  | RMSE | bias |
|---|---|---|
| last laboratory result | 0.207 | -0.015 |
| last chromatograph reading | 0.098 | 0.035 |
| soft sensor | 0.062 | -0.008 |

```Python
z = stats.norm.ppf(0.99)
assume = {
    "bottom product flow [t/h]": 40,
    "operating hours per year": 8400,
    "value of 0.1 mol % C4 moved to the bottoms [€/t]": 0.6,
}
rows = {}
for s0, s1 in [(0.20, 0.10), (0.20, 0.06), (0.10, 0.06)]:
    shift = z * (s0 - s1)
    value = (
        shift
        / 0.1
        * assume["value of 0.1 mol % C4 moved to the bottoms [€/t]"]
        * assume["bottom product flow [t/h]"]
        * assume["operating hours per year"]
    )
    rows[f"σ {s0:.2f} → {s1:.2f}"] = {
        "shift of average [mol %]": shift,
        "value [k€/year]": value / 1e3,
    }
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(2), "15_mlops/tbl-economics")

```

```
               shift of average [mol %]  value [k€/year]
σ 0.20 → 0.10                      0.23              469
σ 0.20 → 0.06                      0.33              657
σ 0.10 → 0.06                      0.09              188

```

|  | shift of average [mol %] | value [k€/year] |
|---|---|---|
| σ 0.20 → 0.10 | 0.23 | 468.99 |
| σ 0.20 → 0.06 | 0.33 | 656.59 |
| σ 0.10 → 0.06 | 0.09 | 187.60 |

**Total running time of the script:** (0 minutes 3.256 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
