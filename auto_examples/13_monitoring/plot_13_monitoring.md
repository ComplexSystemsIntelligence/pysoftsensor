> The computations and figures of the chapter Monitoring a Soft Sensor in Operation of the book, in the order in which they appear there. Example 13.1 – the applicability domain in four months of operation

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html

# Monitoring a Soft Sensor in Operation

The computations and figures of the chapter *Monitoring a Soft Sensor in Operation* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
sensor = pss.SoftSensor([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), INPUTS, window="30min").fit(
    dev.process, lab
)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="none")
truth = ops.truth.C4_bottom.where(ops.truth.running)

```

Example 13.1 – the applicability domain in four months of operation

```Python
dom = sensor.domain_  # PCA model of the training inputs
tl = (
    run.timeline[ops.truth.running].resample("1h").mean()
)  # T2_ratio, SPE_ratio: statistic / 99 % limit
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3), sharex=True)
for a, c in zip(ax, ["T2_ratio", "SPE_ratio"]):
    [pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(
        a,
        ops.events[ops.events.kind.isin(["feed change", "sensor fault", "shutdown"])],
        label=False,
    )
    a.semilogy(tl.index, tl[c], lw=0.8)
    a.axhline(1, color="#D55E00", ls="--", lw=1)
    a.set_ylabel(c.replace("_ratio", " / limit"))
plt.tight_layout()

```

![plot 13 monitoring](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_13_monitoring_001.png)

Table `tbl-domain-month`

```Python
tl = run.timeline.copy()
tl["error"] = (tl.yhat - truth).abs()
g = tl[truth.notna()].groupby(tl[truth.notna()].index.to_period("M"))
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            "outside domain": g.inside.apply(lambda s: 1 - s.mean()),
            "mean |error| inside": g.apply(lambda d: d.error[d.inside].mean()),
            "mean |error| outside": g.apply(lambda d: d.error[~d.inside].mean()),
        }
    ).round(3),
    "13_monitoring/tbl-domain-month",
)

```

```
         outside domain  mean |error| inside  mean |error| outside
time
2026-05           0.192                0.069                 0.131
2026-06           0.309                0.047                 0.126
2026-07           0.206                0.097                 0.277
2026-08           0.305                0.149                 0.501

```

|  | outside domain | mean \|error\| inside | mean \|error\| outside |
|---|---|---|---|
| time |  |  |  |
| 2026-05 | 0.192 | 0.069 | 0.131 |
| 2026-06 | 0.309 | 0.047 | 0.126 |
| 2026-07 | 0.206 | 0.097 | 0.277 |
| 2026-08 | 0.305 | 0.149 | 0.501 |

Example 13.2 – input drift by month

```Python
F_dev = sensor.features_frame(dev.process)[dev.truth.running]
F_ops = sensor.features_frame(ops.process)[ops.truth.running]
psi = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        str(m): [pss.monitor.drift_table](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.drift_table.html#pysoftsensor.monitor.drift_table)(F_dev, g).PSI
        for m, g in F_ops.groupby(F_ops.index.to_period("M"))
    }
)
pss.plotting.show_table(psi.round(2), "13_monitoring/tbl-psi")

```

```
          2026-05  2026-06  2026-07  2026-08
input
P_top        0.63     1.21     1.18     3.84
T_bottom     1.72     3.42     1.15     2.56
T_tray12     2.29     3.72     1.19     4.51
T_tray6      3.44     4.22     0.82     4.26

```

|  | 2026-05 | 2026-06 | 2026-07 | 2026-08 |
|---|---|---|---|---|
| input |  |  |  |  |
| P_top | 0.63 | 1.21 | 1.18 | 3.84 |
| T_bottom | 1.72 | 3.42 | 1.15 | 2.56 |
| T_tray12 | 2.29 | 3.72 | 1.19 | 4.51 |
| T_tray6 | 3.44 | 4.22 | 0.82 | 4.26 |

Example 13.3 – residual control charts

```Python
L = run.labs[~run.labs.gross_error].reset_index(drop=True)
res = L.residual.to_numpy()
calib = sensor.calib_residuals_
charts = {
    "Shewhart": [pss.monitor.Shewhart](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.Shewhart.html#pysoftsensor.monitor.Shewhart)(3, target=0).fit(calib).run(res),
    "EWMA (λ = 0.2)": [pss.monitor.EWMA](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.EWMA.html#pysoftsensor.monitor.EWMA)(0.2, 2.7, target=0).fit(calib).run(res),
    "CUSUM": [pss.monitor.CUSUM](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.CUSUM.html#pysoftsensor.monitor.CUSUM)(0.5, 5, target=0).fit(calib).run(res),
}
t = [pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(L.result_time)
fig, ax = plt.subplots(3, 1, figsize=(6.4, 3.8), sharex=True)
for a, (name, ch) in zip(ax, charts.items()):
    if name == "CUSUM":
        a.plot(t, ch.C_plus, lw=0.9, label="C+")
        a.plot(t, ch.C_minus, lw=0.9, label="C−")
        a.axhline(ch.h.iloc[0], color="#D55E00", ls="--", lw=1)
        a.legend(fontsize=8, loc="upper left")
    else:
        a.plot(t, ch.stat, lw=0.8)
        a.plot(t, ch.ucl, color="#D55E00", ls="--", lw=0.8)
        a.plot(t, ch.lcl, color="#D55E00", ls="--", lw=0.8)
    a.plot(
        t[ch.alarm.to_numpy()],
        [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(ch.alarm.sum()) + a.get_ylim()[1] * 0.9,
        "|",
        color="#D55E00",
    )
    a.set_ylabel(name, fontsize=9)
plt.tight_layout()

```

![plot 13 monitoring](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_13_monitoring_002.png)

Table `tbl-first-alarm`

```Python
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            name: {
                "alarm share": ch.alarm.mean(),
                "first alarm": t[ch.alarm.to_numpy()].min().date()
                if ch.alarm.any()
                else None,
            }
            for name, ch in charts.items()
        }
    ).T,
    "13_monitoring/tbl-first-alarm",
)

```

```
               alarm share first alarm
Shewhart             0.125  2026-07-16
EWMA (λ = 0.2)       0.573  2026-05-09
CUSUM                0.863  2026-05-09

```

|  | alarm share | first alarm |
|---|---|---|
| Shewhart | 0.125373 | 2026-07-16 |
| EWMA (λ = 0.2) | 0.573134 | 2026-05-09 |
| CUSUM | 0.862687 | 2026-05-09 |

—————————————————————- (from 10_continuous) %% Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss

pss.set_style()

def months(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab_dev = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
sensor = pss.SoftSensor([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), INPUTS, window="30min").fit(
    dev.process, lab_dev
)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")  # as deployed
yhat = run.timeline.yhat.where(ops.truth.running)
gc = ops.analyser.value
events = ops.events

```

## Level 1: the laboratory itself – quality-control samples (ASTM D6299)

A reference material of known butane content is analysed once a day. The simulation uses the repeatability of the laboratory of the data set; from 1 July a new calibration gas shifts the laboratory results by +0.04 mol %.

```Python
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(4)
qc_days = [pd.date_range](https://pandas.pydata.org/docs/reference/api/pandas.date_range.html#pandas.date_range)("2026-05-01", "2026-08-28", freq="1D")
lab_sd = float((column.lab.value - column.lab.true)[~column.lab.gross_error].std())
qc = (
    2.0
    + rng.normal(0, lab_sd, len(qc_days))
    + [np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)(qc_days >= "2026-07-01", 0.04, 0)
)
chart = [pss.validate.imr_chart](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.imr_chart.html#pysoftsensor.validate.imr_chart)([pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(qc, index=qc_days), ref=qc[:30])
first = chart.index[chart.I_out | chart.MR_out]
ewma = [pss.monitor.EWMA](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.EWMA.html#pysoftsensor.monitor.EWMA)(0.2, 2.7, target=chart.center.iloc[0]).fit(qc[:30]).run(qc)
print(
    f"laboratory repeatability sd {lab_sd:.3f} mol %; first I/MR signal: "
    f"{first.min().date() if len(first) else 'none'}; "
    f"first EWMA signal: {qc_days[[np.argmax](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html#numpy.argmax)(ewma.alarm.to_numpy())].date()}"
)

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
    a.axvline([pd.Timestamp](https://pandas.pydata.org/docs/reference/api/pandas.Timestamp.html#pandas.Timestamp)("2026-07-01"), color="#14304A", lw=0.8, ls=":")
months(ax[1])
plt.tight_layout()

```

![plot 13 monitoring](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_13_monitoring_003.png)

```
laboratory repeatability sd 0.049 mol %; first I/MR signal: none; first EWMA signal: 2026-07-13

```

## Level 2: analyser and soft sensor against the laboratory (ASTM D6122)

Every laboratory result is paired with the analyser reading and the soft sensor estimate at its sampling time; the differences are charted.

```Python
lab = ops.lab.copy()
t = [pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(lab.sample_time)
lab["gc"] = gc.reindex(t, method="nearest", tolerance=[pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("15min")).to_numpy()
lab["sensor"] = yhat.reindex(
    t, method="nearest", tolerance=[pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("10min")
).to_numpy()
lab["d_gc"] = lab.gc - lab.value
lab["d_sensor"] = lab.sensor - lab.value
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.4), sharex=True)
for a, col, name in zip(
    ax, ["d_gc", "d_sensor"], ["analyser − lab", "soft sensor − lab"]
):
    d = lab.set_index(t)[col].dropna()
    ch = [pss.validate.imr_chart](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.imr_chart.html#pysoftsensor.validate.imr_chart)(d, ref=d.iloc[:60])
    [pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(
        a,
        events[events.kind.isin(["analyser drift", "sensor fault", "feed change"])],
        label=False,
    )
    a.plot(d.index, d, ".", ms=2.5, color="#6B7785")
    a.plot(d.index, d.rolling(9, center=True).median(), color="#0072B2", lw=1.2)
    a.axhline(ch.UCL.iloc[0], color="#D55E00", ls="--", lw=0.9)
    a.axhline(ch.LCL.iloc[0], color="#D55E00", ls="--", lw=0.9)
    a.set_ylabel(name)
    a.set_ylim(-0.6, 0.6)
months(ax[1])
plt.tight_layout()

```

![plot 13 monitoring](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_13_monitoring_004.png)

## Level 3: the validation triangle

```Python
tri = [pss.validate.validation_triangle](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.validation_triangle.html#pysoftsensor.validate.validation_triangle)(
    gc,
    yhat,
    ops.lab[~ops.lab.gross_error],
    freq="1D",
    k=3.0,
    ref=slice("2026-05-01", "2026-05-31"),
)
suspects = tri["suspect"].replace("", [np.nan](https://numpy.org/doc/stable/reference/constants.html#numpy.nan)).dropna()
fig, ax = plt.subplots(figsize=(6.4, 2.6))
[pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(
    ax,
    events[events.kind.isin(["analyser drift", "sensor fault", "feed change"])],
    label=True,
)
for c, col in zip(
    ["analyser-sensor", "lab-analyser", "lab-sensor"], ["#0072B2", "#009E73", "#D55E00"]
):
    ax.plot(tri.index, tri[c], lw=1.1, color=col, label=c.replace("-", " − "))
marks = {
    "analyser": ("#0072B2", 0.46),
    "soft sensor": ("#D55E00", 0.40),
    "laboratory": ("#009E73", 0.34),
}
for who, (col, yy) in marks.items():
    d = suspects.index[suspects == who]
    ax.plot(d, [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(len(d), yy), "|", ms=7, mew=1.5, color=col)
ax.set_ylabel("daily mean difference")
ax.set_ylim(-0.6, 0.5)
ax.legend(fontsize=7, ncol=3, loc="lower left")
months(ax)
plt.tight_layout()
counts = (
    tri.groupby(tri.index.to_period("M"))["suspect"]
    .value_counts()
    .unstack(fill_value=0)
)
counts = counts.drop(columns=[""], errors="ignore").reindex(
    columns=list(marks), fill_value=0
)
counts.index = counts.index.astype(str)
counts.columns.name = None
pss.plotting.show_table(counts, "13_monitoring/tbl-suspects")

```

![plot 13 monitoring](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_13_monitoring_005.png)

```
         analyser  soft sensor  laboratory
2026-05         0            0           0
2026-06         4            0           0
2026-07        12            1           0
2026-08         0            2           1

```

|  | analyser | soft sensor | laboratory |
|---|---|---|---|
| 2026-05 | 0 | 0 | 0 |
| 2026-06 | 4 | 0 | 0 |
| 2026-07 | 12 | 1 | 0 |
| 2026-08 | 0 | 2 | 1 |

## Level 4: the modified Harris index

The index measures how much of the variance of a residual sequence is predictable – and therefore removable by recalibration or adaptation.

```Python
L = lab.set_index(t)[~lab.gross_error.to_numpy()]
res_sensor = (L.value - L.sensor).dropna()  # I_t = PTM − soft sensor
res_gc = (L.value - L.gc).dropna()  # I_t = PTM − analyser
eta_sensor = [pss.validate.rolling_harris_index](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.rolling_harris_index.html#pysoftsensor.validate.rolling_harris_index)(res_sensor, window=45, order=2)
eta_gc = [pss.validate.rolling_harris_index](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.rolling_harris_index.html#pysoftsensor.validate.rolling_harris_index)(res_gc, window=45, order=2)
rows = {}
for name, r in [("analyser", res_gc), ("soft sensor", res_sensor)]:
    for m, g in r.groupby(r.index.to_period("M")):
        h = [pss.validate.harris_index](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.harris_index.html#pysoftsensor.validate.harris_index)(g, order=2)
        rows.setdefault(str(m), {})[f"RMS {name}"] = [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)(h["var_I"])
        rows[str(m)][f"η {name}"] = h["eta"]
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(2), "13_monitoring/tbl-harris")

fig, ax = plt.subplots(figsize=(6.4, 2.4))
[pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(
    ax,
    events[events.kind.isin(["analyser drift", "sensor fault", "feed change"])],
    label=False,
)
ax.plot(eta_gc.index, eta_gc, color="#0072B2", lw=1.2, label="laboratory − analyser")
ax.plot(
    eta_sensor.index,
    eta_sensor,
    color="#D55E00",
    lw=1.2,
    label="laboratory − soft sensor",
)
ax.axhline(0.5, color="#6B7785", ls="--", lw=0.8)
ax.set_ylim(0, 1)
ax.set_ylabel("modified Harris index η")
ax.legend(fontsize=8, loc="upper left")
months(ax)
plt.tight_layout()

```

![plot 13 monitoring](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_13_monitoring_006.png)

```
         RMS analyser  η analyser  RMS soft sensor  η soft sensor
2026-05          0.06        0.04             0.07           0.11
2026-06          0.09         0.4             0.07           0.01
2026-07          0.17        0.73             0.13           0.07
2026-08          0.07        0.07             0.14           0.05

```

**Total running time of the script:** (0 minutes 4.597 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
