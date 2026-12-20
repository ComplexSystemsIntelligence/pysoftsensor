"""
Soft Sensors: Closing the Measurement Gap
=========================================

The examples of the first chapter: a soft sensor everybody knows (the range display of a
car), the age of the information about product quality in a plant, and a first, deliberately
naive soft sensor for a (simulated) distillation column.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

import pysoftsensor as pss

pss.set_style()

# %%
# Example 1.1 -- the range display of a car is a soft sensor
# ----------------------------------------------------------
# A 50-litre tank, a fuel-level sensor that is noisy and reads in 1-litre steps, and a
# consumption that changes with the road.  The display estimates the remaining range as the
# measured fuel divided by the average consumption over the last stretch of road.
# [snippet:range]
rng = np.random.default_rng(1)
km = np.arange(0, 600, 1.0)  # one reading per kilometre
road = np.where(km < 200, 5.5, np.where(km < 380, 8.5, 6.5))  # motorway, city, country
consumption = road * rng.lognormal(0, 0.15, km.size) / 100  # true litres per km
fuel = 50 - np.cumsum(consumption)  # true fuel in the tank
gauge = np.round(fuel + rng.normal(0, 0.4, km.size), 1)  # what the sensor reports


def range_display(gauge, window_km):
    """Remaining range = smoothed fuel / consumption, both fitted over the last window."""
    g, d = pd.Series(gauge), pd.Series(km)
    slope = (
        g.rolling(window_km).cov(d) / d.rolling(window_km).var()
    )  # litres per km (< 0)
    level = (
        g.rolling(window_km).mean() + slope * (window_km - 1) / 2
    )  # fuel now, smoothed
    return (level / -slope).where(slope < 0)


true_range = fuel / pd.Series(road / 100)  # at the current road type
short, long_ = range_display(gauge, 20), range_display(gauge, 100)
# [/snippet:range]
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.4), sharex=True)
ax[0].plot(km, fuel, color="#14304A", lw=1.2, label="fuel in the tank (true)")
ax[0].plot(km, gauge, ".", ms=1.5, color="#6B7785", label="fuel gauge")
ax[0].set_ylabel("litres")
ax[0].legend(fontsize=8)
ax[1].plot(km, true_range, color="#14304A", lw=1.2, label="true remaining range")
ax[1].plot(km, short, color="#E69F00", lw=0.7, label="estimate, last 20 km")
ax[1].plot(km, long_, color="#D55E00", lw=1.2, label="estimate, last 100 km")
ax[1].set_ylim(0, 1300)
ax[1].set_ylabel("km")
ax[1].set_xlabel("distance driven [km]")
ax[1].legend(fontsize=7.5, ncol=3, loc="upper center")
for a in ax:
    for b in (200, 380):
        a.axvline(b, color="#C9D1D9", lw=0.8)
plt.tight_layout()
ok = km > 120
err = {
    "last 20 km": np.nanmean(np.abs(short - true_range)[ok]),
    "last 100 km": np.nanmean(np.abs(long_ - true_range)[ok]),
}
print(
    "mean absolute error of the range estimate [km]:",
    {k: round(v) for k, v in err.items()},
)

# %%
# A simulated distillation column
# -------------------------------
# [snippet:column]
column = pss.datasets.make_column()  # eight months of a simulated debutanizer
print(column)
print(column.tags())
# [/snippet:column]

# %%
# Two weeks of the column
t0, t1 = "2026-02-05", "2026-02-19"
P, T = column.process.loc[t0:t1], column.truth.loc[t0:t1]
lab = column.lab[(column.lab.sample_time >= t0) & (column.lab.sample_time < t1)]
an = column.analyser.loc[t0:t1]
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.3), sharex=True)
ax[0].plot(T.index, T.C4_bottom, color="#6B7785", lw=1, label="true value (simulation)")
ax[0].plot(an.index, an.value, ".", ms=2, color="#CC79A7", label="analyser")
ax[0].plot(lab.sample_time, lab.value, "o", ms=4, color="#E69F00", label="laboratory")
ax[0].set_ylabel("C4 [mol %]")
ax[0].legend(ncol=3, loc="upper left", fontsize=8)
ax[1].plot(P.index, P.T_bottom, lw=0.8, label="T_bottom")
ax[1].plot(P.index, P.T_tray6 + 22, lw=0.8, label="T_tray6 + 22 °C")
ax[1].set_ylabel("temperature [°C]")
ax[1].legend(ncol=2, loc="upper left", fontsize=8)
plt.tight_layout()

# %%
# Example 1.2 -- how old is the information about quality?
# ---------------------------------------------------------
# Between two results the operator knows only the last one.  How wrong is it, and how fast
# does it age?
# [snippet:age]
truth = column.truth.C4_bottom.where(column.truth.running)
reported = (
    column.lab.drop_duplicates("result_time")
    .set_index("result_time")
    .sort_index()
)
last_value = reported.value.reindex(truth.index, method="pad")
sampled_at = pd.Series(reported.sample_time.to_numpy(), index=reported.index).reindex(
    truth.index, method="pad"
)
age_h = (truth.index - pd.DatetimeIndex(sampled_at)) / pd.Timedelta("1h")
error = (last_value - truth).abs()
by_age = error.groupby(pd.cut(age_h, [0, 4, 8, 12, 16, 24])).mean()
gc_error = (column.analyser.value.reindex(truth.index, method="pad") - truth).abs()
# [/snippet:age]
print(by_age.round(3))
print(
    f"mean |error| of the last laboratory result {error.mean():.3f}, "
    f"of the last analyser reading {gc_error.mean():.3f} mol %"
)
fig, ax = plt.subplots(figsize=(6.4, 2.4))
mids = [2, 6, 10, 14, 20]
ax.bar(
    mids,
    by_age.to_numpy(),
    width=[3.6, 3.6, 3.6, 3.6, 7.2],
    color="#E69F00",
    label="last laboratory result",
)
ax.axhline(
    gc_error.mean(),
    color="#CC79A7",
    lw=1.4,
    ls="--",
    label="last analyser reading (mean)",
)
ax.set_xlabel("age of the last laboratory result: hours since sampling")
ax.set_ylabel("mean |error| [mol %]")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()

# %%
# Example 1.3 -- a first soft sensor, and why it is not enough
# -------------------------------------------------------------
# [snippet:first]
dev, ops = column.split("2026-05-01")  # develop on four months, operate four
inputs = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
table = pss.prep.align_lab(dev.process, dev.lab, window="30min", inputs=inputs)
model = pss.models.PLSRegressor().fit(table[inputs], table.y)
print(f"{len(table)} laboratory samples, {model.n_components_} latent variables")
# [/snippet:first]

X, y = table[inputs], table.y.to_numpy()
rows = {}
rows["random 5-fold cross-validation (lab)"] = pss.validate.metrics(
    y,
    cross_val_predict(
        pss.models.PLSRegressor(), X, y, cv=KFold(5, shuffle=True, random_state=0)
    ),
)
rows["time-ordered cross-validation (lab)"] = pss.validate.metrics(
    y, pss.validate.cross_val_predictions(pss.models.PLSRegressor(), X, y)
)
sensor = pss.SoftSensor(pss.models.PLSRegressor(), inputs, window="30min").fit(
    table=table
)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="none")
truth_ops = ops.truth.C4_bottom.where(ops.truth.running)
for i, (start, part) in enumerate(
    run.timeline.groupby(pd.Grouper(freq="30D")), start=1
):
    rows[f"operation, month {i} (truth)"] = pss.validate.metrics(
        truth_ops.loc[part.index], part.yhat
    )
first = pd.DataFrame(rows).T[["RMSE", "bias", "R2"]].round(3)
pss.plotting.show_table(first, "01_introduction/tbl-first-sensor")
