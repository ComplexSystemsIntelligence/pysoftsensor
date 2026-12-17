"""
Soft Sensors in Industrial Practice
===================================

The computations and figures of the chapter *Soft Sensors in Industrial Practice* of the book, in the order
in which they appear there.
"""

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
sensor = pss.SoftSensor(TransformedTargetRegressor(pss.models.PLSRegressor(), func=np.log,
                                                   inverse_func=np.exp),
                        INPUTS, window="30min").fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")

# %%
# Table ``tbl-information``
truth = ops.truth.C4_bottom.where(ops.truth.running)
held_lab = ops.lab.drop_duplicates("result_time").set_index("result_time").value.sort_index()
sources = {"last laboratory result": held_lab.reindex(truth.index, method="pad"),
           "last chromatograph reading": ops.analyser.value.reindex(truth.index, method="pad"),
           "soft sensor": run.timeline.yhat}
mask = truth.notna()
for v in sources.values():
    mask &= v.notna()
pss.plotting.show_table(pd.DataFrame({k: {"RMSE": float(np.sqrt(((v - truth)[mask] ** 2).mean())),
                  "bias": float((v - truth)[mask].mean())} for k, v in sources.items()}).T.round(3), '21_practice/tbl-information')

# %%
# Table ``tbl-economics``
z = stats.norm.ppf(0.99)
assume = {"bottom product flow [t/h]": 40, "operating hours per year": 8400,
          "value of 0.1 mol % C4 moved to the bottoms [€/t]": 0.6}
rows = {}
for s0, s1 in [(0.20, 0.10), (0.20, 0.06), (0.10, 0.06)]:
    shift = z * (s0 - s1)
    value = shift / 0.1 * assume["value of 0.1 mol % C4 moved to the bottoms [€/t]"] \
        * assume["bottom product flow [t/h]"] * assume["operating hours per year"]
    rows[f"σ {s0:.2f} → {s1:.2f}"] = {"shift of average [mol %]": shift, "value [k€/year]": value / 1e3}
pss.plotting.show_table(pd.DataFrame(rows).T.round(2), '21_practice/tbl-economics')
