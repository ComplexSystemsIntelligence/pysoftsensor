"""
The pysoftsensor Toolbox and the Lifecycle
==========================================

A soft sensor from data to operation in a dozen lines, what the sensor object keeps, how its
model is exchanged like any scikit-learn estimator, and how it runs sample by sample as it
would on an edge device connected to a plant.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor

import pysoftsensor as pss

pss.set_style()

# %%
# Example 2.1 -- from data to a running sensor
# [snippet:quick]
data = pss.datasets.make_column()  # simulated debutanizer
dev, ops = data.split("2026-05-01")  # develop | operate
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]  # drop gross lab errors
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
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
# [/snippet:quick]

# %%
# Example 2.2 -- what the sensor object keeps
# [snippet:inside]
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
# [/snippet:inside]
kept = pd.Series(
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

# %%
# Example 2.3 -- the model is a replaceable part
# [snippet:swap]
candidates = {
    "PLS on ln C4": model,
    "random forest": RandomForestRegressor(200, min_samples_leaf=5, random_state=0),
}
rows = {}
for name, m in candidates.items():
    s = pss.SoftSensor(m, sensor.inputs, window="30min").fit(dev.process, lab)
    r = pss.simulate_operation(s, ops.process, ops.lab, adapt="bias")
    rows[name] = r.summary(ops.truth["C4_bottom"], ops.truth["running"])[
        ["RMSE", "bias", "R2"]
    ]
# [/snippet:swap]
pss.plotting.show_table(
    pd.DataFrame(rows).T.astype(float).round(3), "02_toolbox/tbl-swap"
)

# %%
# Example 2.4 -- one sample at a time, as on an edge device
# A stand-in for the plant interface: it yields the input tags minute by minute and the
# laboratory results when they are reported.  A real deployment reads the same values from
# OPC UA or the historian and writes the returned estimate back as a tag.
# [snippet:online]
runner = pss.deploy.OnlineRunner(sensor, gain=0.3)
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
# [/snippet:online]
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
ax.set_xlim(history.index[0] - pd.Timedelta("3h"), history.index[-1])
ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
plt.tight_layout()
print(
    f"{len(history)} online estimates, {len(reports)} laboratory results fed back, "
    f"final bias {runner.bias.bias:+.3f} mol %"
)
