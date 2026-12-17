"""
What a Soft Sensor Does
=======================

The computations and figures of the chapter *What a Soft Sensor Does* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import pandas as pd

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
print(pd.set_option("display.width", 110))

# %%
# [snippet:s1]
column = pss.datasets.make_column()
print(column)
# [/snippet:s1]

# %%
# [snippet:s2]
print(column.tags())
# [/snippet:s2]

# %%
# Figure ``fig-column-two-weeks``
t0, t1 = "2026-02-05", "2026-02-19"
P, T = column.process.loc[t0:t1], column.truth.loc[t0:t1]
lab = column.lab[(column.lab.sample_time >= t0) & (column.lab.sample_time < t1)]
an = column.analyser.loc[t0:t1]
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.3), sharex=True)
ax[0].plot(T.index, T.C4_bottom, color="#6B7785", lw=1, label="true value")
ax[0].plot(an.index, an.value, ".", ms=2, color="#7A4EAB", label="analyser")
ax[0].plot(lab.sample_time, lab.value, "o", ms=4, color="#C8711E", label="laboratory")
ax[0].set_ylabel("C4 [mol %]"); ax[0].legend(ncol=3, loc="upper left")
ax[1].plot(P.index, P.T_bottom, lw=0.8, label="T_bottom")
ax[1].plot(P.index, P.T_tray6 + 22, lw=0.8, label="T_tray6 + 22 °C")
ax[1].set_ylabel("temperature [°C]"); ax[1].legend(ncol=2, loc="upper left")
plt.tight_layout()

# %%
# [snippet:s4]
dev, ops = column.split("2026-05-01")
inputs = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
table = pss.prep.align_lab(dev.process, dev.lab, window="30min", inputs=inputs)
model = pss.models.PLSRegressor().fit(table[inputs], table.y)
print(print(f"{len(table)} laboratory samples, {model.n_components_} latent variables"))
# [/snippet:s4]

# %%
# Table ``tbl-first-sensor``
from sklearn.model_selection import KFold, cross_val_predict

X, y = table[inputs], table.y.to_numpy()
rows = {}
rows["random K-fold (lab)"] = pss.validate.metrics(
    y, cross_val_predict(pss.models.PLSRegressor(), X, y, cv=KFold(5, shuffle=True, random_state=0)))
rows["time-ordered (lab)"] = pss.validate.metrics(
    y, pss.validate.cross_val_predictions(pss.models.PLSRegressor(), X, y))
sensor = pss.SoftSensor(pss.models.PLSRegressor(), inputs, window="30min").fit(table=table)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="none")
truth = ops.truth.C4_bottom.where(ops.truth.running)
for i, (start, part) in enumerate(run.timeline.groupby(pd.Grouper(freq="30D")), start=1):
    rows[f"operation, month {i} (truth)"] = pss.validate.metrics(truth.loc[part.index], part.yhat)
first = pd.DataFrame(rows).T[["RMSE", "bias", "R2"]].round(3)
pss.plotting.show_table(first, '01_introduction/tbl-first-sensor')
