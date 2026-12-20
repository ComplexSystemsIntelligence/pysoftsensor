"""
MLOps for Soft Sensors
======================

The computations and figures of the chapter *MLOps for Soft Sensors* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

import pysoftsensor as pss

pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

# %%
# Example 15.1 -- the soft sensor card
# [snippet:os1]
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
card = sensor.card(
    purpose="C4 in the bottom product of the debutaniser, for operators and the APC",
    owner="process control engineer, area 2",
)
print(card.check())
# [/snippet:os1]

# %%
# [snippet:os2]
cv = pss.validate.cross_validate(
    sensor.model,
    sensor.table_[INPUTS],
    sensor.table_["y"],
    cv=pss.validate.BlockedTimeSplit(5, gap=6),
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
# [/snippet:os2]

# %%
# Example 15.2 -- two versions in a model registry
# [snippet:os3]
registry = pss.ModelRegistry(Path(tempfile.mkdtemp()) / "registry")
v1 = registry.register(sensor, card, stage="staging", note="first release, shadow mode")
registry.promote("DC-C4", v1, "production")
retrained = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(
    pd.concat([dev.process, ops.process.loc[:"2026-06-30"]]),
    pd.concat([lab, ops.lab[ops.lab.sample_time < "2026-06-30"]]),
)
v2 = registry.register(
    retrained, stage="staging", note="retrained after new crude and cleaning"
)
registry.promote("DC-C4", v2, "production")
print(registry.list()[["name", "version", "stage", "note"]])
# [/snippet:os3]


# %%
# ---------------------------------------------------------------- (from 21_practice)
# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import TransformedTargetRegressor

import pysoftsensor as pss

pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
sensor = pss.SoftSensor(
    TransformedTargetRegressor(
        pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
    ),
    INPUTS,
    window="30min",
).fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")

# %%
# Example 15.3 -- what is the soft sensor worth?
# [snippet:information]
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
# [/snippet:information]
pss.plotting.show_table(
    pd.DataFrame(
        {
            k: {
                "RMSE": float(np.sqrt(((v - truth)[mask] ** 2).mean())),
                "bias": float((v - truth)[mask].mean()),
            }
            for k, v in sources.items()
        }
    ).T.round(3),
    "15_mlops/tbl-information",
)

# %%
# [snippet:economics]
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
# [/snippet:economics]
pss.plotting.show_table(pd.DataFrame(rows).T.round(2), "15_mlops/tbl-economics")
