"""
Monitoring a Soft Sensor in Operation
=====================================

The computations and figures of the chapter *Monitoring a Soft Sensor in Operation* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
sensor = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS, window="30min").fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="none")
truth = ops.truth.C4_bottom.where(ops.truth.running)

# %%
# Figure ``fig-domain``
tl = run.timeline[ops.truth.running].resample("1h").mean()
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3), sharex=True)
for a, c in zip(ax, ["T2_ratio", "SPE_ratio"]):
    pss.plotting.shade_events(a, ops.events[ops.events.kind.isin(["feed change", "sensor fault", "shutdown"])],
                              label=False)
    a.semilogy(tl.index, tl[c], lw=0.8)
    a.axhline(1, color="#D55E00", ls="--", lw=1)
    a.set_ylabel(c.replace("_ratio", " / limit"))
plt.tight_layout()

# %%
# Table ``tbl-domain-month``
tl = run.timeline.copy()
tl["error"] = (tl.yhat - truth).abs()
g = tl[truth.notna()].groupby(tl[truth.notna()].index.to_period("M"))
pss.plotting.show_table(pd.DataFrame({"outside domain": g.inside.apply(lambda s: 1 - s.mean()),
              "mean |error| inside": g.apply(lambda d: d.error[d.inside].mean()),
              "mean |error| outside": g.apply(lambda d: d.error[~d.inside].mean())}).round(3), '13_monitoring/tbl-domain-month')

# %%
# Table ``tbl-psi``
F_dev = sensor.features_frame(dev.process)[dev.truth.running]
F_ops = sensor.features_frame(ops.process)[ops.truth.running]
pss.plotting.show_table(pd.DataFrame({str(m): pss.monitor.drift_table(F_dev, g).PSI
              for m, g in F_ops.groupby(F_ops.index.to_period("M"))}).round(2), '13_monitoring/tbl-psi')

# %%
# Figure ``fig-residual-charts``
L = run.labs[~run.labs.gross_error].reset_index(drop=True)
res = L.residual.to_numpy()
calib = sensor.calib_residuals_
charts = {"Shewhart": pss.monitor.Shewhart(3, target=0).fit(calib).run(res),
          "EWMA (λ = 0.2)": pss.monitor.EWMA(0.2, 2.7, target=0).fit(calib).run(res),
          "CUSUM": pss.monitor.CUSUM(0.5, 5, target=0).fit(calib).run(res)}
t = pd.DatetimeIndex(L.result_time)
fig, ax = plt.subplots(3, 1, figsize=(6.4, 3.8), sharex=True)
for a, (name, ch) in zip(ax, charts.items()):
    if name == "CUSUM":
        a.plot(t, ch.C_plus, lw=0.9, label="C+"); a.plot(t, ch.C_minus, lw=0.9, label="C−")
        a.axhline(ch.h.iloc[0], color="#D55E00", ls="--", lw=1); a.legend(fontsize=8, loc="upper left")
    else:
        a.plot(t, ch.stat, lw=0.8)
        a.plot(t, ch.ucl, color="#D55E00", ls="--", lw=0.8); a.plot(t, ch.lcl, color="#D55E00", ls="--", lw=0.8)
    a.plot(t[ch.alarm.to_numpy()], np.zeros(ch.alarm.sum()) + a.get_ylim()[1] * 0.9, "|", color="#D55E00")
    a.set_ylabel(name, fontsize=9)
plt.tight_layout()

# %%
# Table ``tbl-first-alarm``
pss.plotting.show_table(pd.DataFrame({name: {"alarm share": ch.alarm.mean(),
                     "first alarm": t[ch.alarm.to_numpy()].min().date() if ch.alarm.any() else None}
              for name, ch in charts.items()}).T, '13_monitoring/tbl-first-alarm')
