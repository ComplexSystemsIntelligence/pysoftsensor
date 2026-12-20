"""
Adaptation and Maintenance
==========================

The computations and figures of the chapter *Adaptation and Maintenance* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(model, INPUTS, window="30min").fit(dev.process, lab)
truth, running = ops.truth.C4_bottom, ops.truth.running
# %%
# Example 14.1 -- four adaptation strategies in four months of operation
# [snippet:adapt]
runs = {
    a: pss.simulate_operation(sensor, ops.process, ops.lab, adapt=a)
    for a in ["none", "bias", "window", "retrain"]
}
summary = pd.DataFrame({a: r.summary(truth, running) for a, r in runs.items()}).T
# [/snippet:adapt]
fault = ops.events[ops.events.kind == "sensor fault"].iloc[0]

# %%
# Table ``tbl-adapt``
pss.plotting.show_table(
    pd.DataFrame(
        {
            a: r.summary(truth, running)[
                ["RMSE", "bias", "R2", "max_abs", "alarms", "retrains"]
            ]
            for a, r in runs.items()
        }
    ).T.round(3),
    "14_adaptation/tbl-adapt",
)


# %%
# Table ``tbl-adapt-month``
def monthly(r):
    e = (r.timeline.yhat - truth).where(running)
    return e.groupby(e.index.to_period("M")).apply(lambda x: np.sqrt(np.nanmean(x**2)))


pss.plotting.show_table(
    pd.DataFrame({a: monthly(r) for a, r in runs.items()}).round(3),
    "14_adaptation/tbl-adapt-month",
)

# %%
# Figure ``fig-adapt``
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.3), sharex=True, sharey=True)
for a, key in zip(ax, ["none", "bias"]):
    pss.plotting.shade_events(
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

# %%
# Example 14.2 -- the gain of the bias update
# [snippet:gain]
gains = [0, 0.1, 0.3, 0.5, 0.8, 1.0]
rmse = pd.Series(
    {
        g: pss.simulate_operation(
            sensor, ops.process, ops.lab, adapt="bias", gain=g
        ).score(truth, mask=running)["RMSE"]
        for g in gains
    },
    name="RMSE",
)
# [/snippet:gain]
pss.plotting.show_table(rmse.to_frame().T.round(4), "14_adaptation/tbl-gain")

# %%
# Example 14.3 -- adaptation and a drifting thermocouple
# [snippet:masking]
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
# [/snippet:masking]
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "14_adaptation/tbl-masking")
