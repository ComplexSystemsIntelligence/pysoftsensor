"""
Continuous Validation
=====================

The laboratory, the online analyser and the soft sensor are validated against each other
continuously: control charts of quality-control samples and of paired differences, the
validation triangle and the modified Harris index.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss

pss.set_style()


def months(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab_dev = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
sensor = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS, window="30min").fit(dev.process, lab_dev)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")   # as deployed
yhat = run.timeline.yhat.where(ops.truth.running)
gc = ops.analyser.value
events = ops.events

# %%
# Level 1: the laboratory itself – quality-control samples (ASTM D6299)
# ----------------------------------------------------------------------
# A reference material of known butane content is analysed once a day.  The simulation uses
# the repeatability of the laboratory of the data set; from 1 July a new calibration gas
# shifts the laboratory results by +0.04 mol %.
rng = np.random.default_rng(4)
qc_days = pd.date_range("2026-05-01", "2026-08-28", freq="1D")
lab_sd = float((column.lab.value - column.lab.true)[~column.lab.gross_error].std())
qc = 2.0 + rng.normal(0, lab_sd, len(qc_days)) + np.where(qc_days >= "2026-07-01", 0.04, 0)
# [snippet:imr]
chart = pss.validate.imr_chart(pd.Series(qc, index=qc_days), ref=qc[:30])
first = chart.index[chart.I_out | chart.MR_out]
# [/snippet:imr]
ewma = pss.monitor.EWMA(0.2, 2.7, target=chart.center.iloc[0]).fit(qc[:30]).run(qc)
print(f"laboratory repeatability sd {lab_sd:.3f} mol %; first I/MR signal: "
      f"{first.min().date() if len(first) else 'none'}; "
      f"first EWMA signal: {qc_days[np.argmax(ewma.alarm.to_numpy())].date()}")

fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.2), sharex=True)
ax[0].plot(chart.index, chart.value, "o-", ms=2, lw=0.6, color="#0072B2")
for c in ["LCL", "UCL"]:
    ax[0].plot(chart.index, chart[c], color="#D55E00", ls="--", lw=0.9)
ax[0].plot(chart.index, chart.center, color="#6B7785", lw=0.8)
ax[0].plot(qc_days, ewma.stat, color="#009E73", lw=1.2, label="EWMA")
ax[0].plot(qc_days, ewma.ucl, color="#009E73", lw=0.8, ls=":")
ax[0].plot(qc_days, ewma.lcl, color="#009E73", lw=0.8, ls=":")
ax[0].set_ylabel("QC result [mol %]")
ax[0].legend(fontsize=8, loc="upper left")
ax[1].plot(chart.index, chart.MR, "o-", ms=2, lw=0.6, color="#0072B2")
ax[1].plot(chart.index, chart.MR_UCL, color="#D55E00", ls="--", lw=0.9)
ax[1].set_ylabel("moving range")
for a in ax:
    a.axvline(pd.Timestamp("2026-07-01"), color="#14304A", lw=0.8, ls=":")
months(ax[1])
plt.tight_layout()

# %%
# Level 2: analyser and soft sensor against the laboratory (ASTM D6122)
# ---------------------------------------------------------------------
# Every laboratory result is paired with the analyser reading and the soft sensor estimate
# at its sampling time; the differences are charted.
lab = ops.lab.copy()
t = pd.DatetimeIndex(lab.sample_time)
lab["gc"] = gc.reindex(t, method="nearest", tolerance=pd.Timedelta("15min")).to_numpy()
lab["sensor"] = yhat.reindex(t, method="nearest", tolerance=pd.Timedelta("10min")).to_numpy()
lab["d_gc"] = lab.gc - lab.value
lab["d_sensor"] = lab.sensor - lab.value
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.4), sharex=True)
for a, col, name in zip(ax, ["d_gc", "d_sensor"], ["analyser − lab", "soft sensor − lab"]):
    d = lab.set_index(t)[col].dropna()
    ch = pss.validate.imr_chart(d, ref=d.iloc[:60])
    pss.plotting.shade_events(a, events[events.kind.isin(["analyser drift", "sensor fault", "feed change"])], label=False)
    a.plot(d.index, d, ".", ms=2.5, color="#6B7785")
    a.plot(d.index, d.rolling(9, center=True).median(), color="#0072B2", lw=1.2)
    a.axhline(ch.UCL.iloc[0], color="#D55E00", ls="--", lw=0.9)
    a.axhline(ch.LCL.iloc[0], color="#D55E00", ls="--", lw=0.9)
    a.set_ylabel(name)
    a.set_ylim(-0.6, 0.6)
months(ax[1])
plt.tight_layout()

# %%
# Level 3: the validation triangle
# --------------------------------
# [snippet:triangle]
tri = pss.validate.validation_triangle(gc, yhat, ops.lab[~ops.lab.gross_error], freq="1D",
                                      k=3.0, ref=slice("2026-05-01", "2026-05-31"))
suspects = tri["suspect"].replace("", np.nan).dropna()
# [/snippet:triangle]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
pss.plotting.shade_events(ax, events[events.kind.isin(["analyser drift", "sensor fault", "feed change"])], label=True)
for c, col in zip(["analyser-sensor", "lab-analyser", "lab-sensor"], ["#0072B2", "#009E73", "#D55E00"]):
    ax.plot(tri.index, tri[c], lw=1.1, color=col, label=c.replace("-", " − "))
marks = {"analyser": ("#0072B2", 0.46), "soft sensor": ("#D55E00", 0.40), "laboratory": ("#009E73", 0.34)}
for who, (col, yy) in marks.items():
    d = suspects.index[suspects == who]
    ax.plot(d, np.full(len(d), yy), "|", ms=7, mew=1.5, color=col)
ax.set_ylabel("daily mean difference")
ax.set_ylim(-0.6, 0.5)
ax.legend(fontsize=7, ncol=3, loc="lower left")
months(ax)
plt.tight_layout()
counts = tri.groupby(tri.index.to_period("M"))["suspect"].value_counts().unstack(fill_value=0)
counts = counts.drop(columns=[""], errors="ignore").reindex(columns=list(marks), fill_value=0)
counts.index = counts.index.astype(str)
counts.columns.name = None
pss.plotting.show_table(counts, "10_continuous/tbl-suspects")

# %%
# Level 4: the modified Harris index
# ----------------------------------
# The index measures how much of the variance of a residual sequence is predictable – and
# therefore removable by recalibration or adaptation.
# [snippet:harris]
L = lab.set_index(t)[~lab.gross_error.to_numpy()]
res_sensor = (L.value - L.sensor).dropna()          # I_t = PTM − soft sensor
res_gc = (L.value - L.gc).dropna()                  # I_t = PTM − analyser
eta_sensor = pss.validate.rolling_harris_index(res_sensor, window=45, order=2)
eta_gc = pss.validate.rolling_harris_index(res_gc, window=45, order=2)
# [/snippet:harris]
rows = {}
for name, r in [("analyser", res_gc), ("soft sensor", res_sensor)]:
    for m, g in r.groupby(r.index.to_period("M")):
        h = pss.validate.harris_index(g, order=2)
        rows.setdefault(str(m), {})[f"RMS {name}"] = np.sqrt(h["var_I"])
        rows[str(m)][f"η {name}"] = h["eta"]
pss.plotting.show_table(pd.DataFrame(rows).T.round(2), "10_continuous/tbl-harris")

fig, ax = plt.subplots(figsize=(6.4, 2.4))
pss.plotting.shade_events(ax, events[events.kind.isin(["analyser drift", "sensor fault", "feed change"])], label=False)
ax.plot(eta_gc.index, eta_gc, color="#0072B2", lw=1.2, label="laboratory − analyser")
ax.plot(eta_sensor.index, eta_sensor, color="#D55E00", lw=1.2, label="laboratory − soft sensor")
ax.axhline(0.5, color="#6B7785", ls="--", lw=0.8)
ax.set_ylim(0, 1)
ax.set_ylabel("modified Harris index η")
ax.legend(fontsize=8, loc="upper left")
months(ax)
plt.tight_layout()
