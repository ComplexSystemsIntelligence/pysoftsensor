> The computations and figures of the chapter Case Study: The Pannon Column from Start to Finish of the book, in the order in which they appear there. Example 16.1 – choosing the column sensor among three candidates

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html

# Case Study: The Pannon Column from Start to Finish

The computations and figures of the chapter *Case Study: The Pannon Column from Start to Finish* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)

def logged(model):
    return [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(model, func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp))

column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
truth, running = ops.truth.C4_bottom, ops.truth.running

```

Table `tbl-column-quality`

```Python
q = [pss.prep.quality_report](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.quality_report.html#pysoftsensor.prep.quality_report)(dev.process)
pss.plotting.show_table(
    q.loc[
        ["T_tray6", "T_tray12", "T_bottom", "P_top", "T_top", "Q_reb", "F_feed"],
        ["missing %", "spikes %", "frozen %"],
    ].round(2),
    "16_quality/tbl-column-quality",
)

```

```
          missing %  spikes %  frozen %
T_tray6           0      0.95         0
T_tray12          0      0.94         0
T_bottom          0       0.9         0
P_top             0      0.86      0.61
T_top             0      0.95         0
Q_reb             0      0.97         0
F_feed            0      1.15         0

```

|  | missing % | spikes % | frozen % |
|---|---|---|---|
| T_tray6 | 0.0 | 0.95 | 0.00 |
| T_tray12 | 0.0 | 0.94 | 0.00 |
| T_bottom | 0.0 | 0.90 | 0.00 |
| P_top | 0.0 | 0.86 | 0.61 |
| T_top | 0.0 | 0.95 | 0.00 |
| Q_reb | 0.0 | 0.97 | 0.00 |
| F_feed | 0.0 | 1.15 | 0.00 |

```Python
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
print(f"{len(dev.lab) - len(lab)} laboratory gross errors removed; {len(lab)} results used")

```

```
17 laboratory gross errors removed; 332 results used

```

Example 16.1 – choosing the column sensor among three candidates

```Python
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
cands = {
    "PLS, 4 inputs": ([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), INPUTS),
    "log-PLS, 4 inputs": (logged([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()), INPUTS),
    "log-PLS, 6 inputs": (
        logged([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()),
        INPUTS + ["T_top", "Q_reb"],
    ),
}
rows = {}
for k, (m, inp) in cands.items():
    s = pss.SoftSensor(m, inp, window="30min").fit(dev.process, lab)
    p = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(
        s.model, s.table_[inp], s.table_.y, cv=[pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(5, gap=6)
    )
    ok = ~[np.isnan](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html#numpy.isnan)(p)
    rows[k] = [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(s.table_.y[ok], p[ok])
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T[["n", "RMSE", "bias", "R2", "max_abs"]].round(3),
    "16_quality/tbl-column-candidates",
)

```

```
                    n  RMSE   bias    R2  max_abs
PLS, 4 inputs     277 0.176 -0.001  0.84    0.498
log-PLS, 4 inputs 277 0.076  0.007  0.97    0.215
log-PLS, 6 inputs 277 0.074  0.015 0.972    0.264

```

|  | n | RMSE | bias | R2 | max_abs |
|---|---|---|---|---|---|
| PLS, 4 inputs | 277.0 | 0.176 | -0.001 | 0.840 | 0.498 |
| log-PLS, 4 inputs | 277.0 | 0.076 | 0.007 | 0.970 | 0.215 |
| log-PLS, 6 inputs | 277.0 | 0.074 | 0.015 | 0.972 | 0.264 |

```Python
sensor = pss.SoftSensor(
    logged([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()),
    INPUTS,
    window="30min",
    name="DC-C4",
    target="C4_bottom",
    unit="mol %",
    output_limits=(0.01, 10),
).fit(dev.process, lab)
card = sensor.card(
    purpose="C4 in the debutaniser bottoms: analyser back-up and plausibility check",
    owner="process control engineer, area 2",
    approved_by="unit owner",
    monitoring={
        "domain": "T², SPE 99 %",
        "residuals": "EWMA λ 0.2",
        "adaptation": "bias update, gain 0.3",
    },
)
print("release check – missing fields:", card.check() or "none")

```

```
release check – missing fields: none

```

Table `tbl-column-acceptance`

```Python
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
tl = run.timeline.where(running)
e = tl.yhat - truth
g = e.index.to_period("M")
L = run.labs
lo = run.timeline.lo.reindex(L.sample_time, method="pad").to_numpy()
hi = run.timeline.hi.reindex(L.sample_time, method="pad").to_numpy()
cover = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
    (L.value.to_numpy() >= lo) & (L.value.to_numpy() <= hi),
    index=[pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(L.sample_time),
)
acc = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        "RMSE": e.groupby(g).apply(lambda x: [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.nanmean](https://numpy.org/doc/stable/reference/generated/numpy.nanmean.html#numpy.nanmean)(x**2))),
        "bias": e.groupby(g).mean(),
        "laboratory coverage": cover.groupby(cover.index.to_period("M")).mean(),
        "outside domain": (~run.timeline.inside)
        .where(running)
        .astype(float)
        .groupby(g)
        .mean(),
    }
)
acc["meets criteria"] = [np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)(
    (acc.RMSE < 0.10) & (acc.bias.abs() < 0.05) & (acc["laboratory coverage"] >= 0.85),
    "yes",
    "no",
)
pss.plotting.show_table(acc.round(3), "16_quality/tbl-column-acceptance")

```

```
         RMSE   bias  laboratory coverage  outside domain meets criteria
2026-05 0.021 -0.008                0.897           0.192            yes
2026-06 0.021  0.002                0.951           0.309            yes
2026-07 0.043 -0.017                0.826           0.206             no
2026-08 0.116 -0.009                0.827           0.305             no

```

|  | RMSE | bias | laboratory coverage | outside domain | meets criteria |
|---|---|---|---|---|---|
| 2026-05 | 0.021 | -0.008 | 0.897 | 0.192 | yes |
| 2026-06 | 0.021 | 0.002 | 0.951 | 0.309 | yes |
| 2026-07 | 0.043 | -0.017 | 0.826 | 0.206 | no |
| 2026-08 | 0.116 | -0.009 | 0.827 | 0.305 | no |

Table `tbl-column-events`

```Python
rows = 
for _, ev in (
    ops.events[ops.events.start >= ops.process.index[0]].sort_values("start").iterrows()
):
    L = run.labs[
        (run.labs.result_time >= ev.start)
        & (run.labs.result_time <= ev.end + [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("7D"))
    ]
    al = L.result_time[L.alarm]
    rows.append(
        {
            "event": ev.kind,
            "start": ev.start.strftime("%d %b"),
            "days": round((ev.end - ev.start) / [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("1D"), 1),
            "outside domain": round(
                float((~run.timeline.inside.loc[ev.start : ev.end]).mean()), 2
            ),
            "EWMA alarm [h]": round((al.min() - ev.start) / [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("1h"), 1)
            if len(al)
            else "–",
        }
    )
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).set_index("event"), "16_quality/tbl-column-events"
)

```

```
                  start  days  outside domain EWMA alarm [h]
event
data gap         08 May   0.2            0.92              –
feed change      14 May    12            0.41              –
frozen value     01 Jun   0.2            0.65              –
shutdown         06 Jun   1.5               1              –
analyser drift   18 Jun    25            0.26            688
sensor fault     31 Jul    12            0.58           28.7
analyser outage  12 Aug     2            0.01           10.8

```

|  | start | days | outside domain | EWMA alarm [h] |
|---|---|---|---|---|
| event |  |  |  |  |
| data gap | 08 May | 0.2 | 0.92 | – |
| feed change | 14 May | 12.0 | 0.41 | – |
| frozen value | 01 Jun | 0.2 | 0.65 | – |
| shutdown | 06 Jun | 1.5 | 1.00 | – |
| analyser drift | 18 Jun | 25.0 | 0.26 | 688.1 |
| sensor fault | 31 Jul | 12.0 | 0.58 | 28.7 |
| analyser outage | 12 Aug | 2.0 | 0.01 | 10.8 |

Figure `fig-column-triangle`

```Python
A = ops.analyser["value"].dropna()
est = run.timeline.yhat.reindex(A.index, method="nearest")
ok = running.reindex(A.index, method="nearest")
d_gc = (A - est)[ok].resample("1D").mean()
d_lab = run.labs.set_index("sample_time").residual.resample("1D").mean()
fig, ax = plt.subplots(figsize=(6.4, 2.4))
[pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(
    ax, ops.events[ops.events.kind.isin(["analyser drift", "sensor fault"])]
)
ax.plot(d_gc.index, d_gc, color="#0072B2", lw=1.2, label="chromatograph − soft sensor")
ax.plot(
    d_lab.index,
    d_lab,
    "o-",
    ms=2.5,
    lw=0.8,
    color="#D55E00",
    label="laboratory − soft sensor",
)
ax.axhline(0, color="#6B7785", lw=0.6)
ax.set_ylabel("difference [mol %]")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()

```

![plot 16 quality](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_16_quality_001.png)

—————————————————————- (from 17_polymer) %% Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)

def logged(model):
    return [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(model, func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp))

polymer = [pss.datasets.make_polymer](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer)()
pdev, pops = polymer.split("2026-03-20")

```

```Python
def mixed_inputs(df):
    df = df.copy()
    df["lnH2"] = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(df.H2_C2)
    tau = (
        (df.bed_mass / df.prod_rate.clip(lower=1)).rolling("1h").mean()
    )  # residence time [h]
    for c in ["lnH2", "C4_C2", "T_reactor"]:
        df[c + "_mix"] = [pss.prep.mixing_filter](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.mixing_filter.html#pysoftsensor.prep.mixing_filter)(df[c], tau)
    return df

MIXED = ["lnH2_mix", "C4_C2_mix", "T_reactor_mix"]
sensor = pss.SoftSensor(
    logged([LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)()),
    MIXED,
    window="10min",
    features=mixed_inputs,
    name="PE-MI",
    target="MI",
    unit="g/10 min",
).fit(pdev.process, pdev.lab)
print(sensor)

```

```
SoftSensor('PE-MI', 3 inputs, window=10min, fitted on 544 samples)

```

Table `tbl-polymer-grades`

```Python
T = sensor.table_.copy()
T["grade"] = pdev.process.grade.reindex(T.sample_time, method="pad").to_numpy()
fc = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(
    sensor.model, T[MIXED], T.y, cv=[pss.validate.BlockedTimeSplit](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)(5, gap=6)
)
rows = {}
for g in sorted(T.grade.unique()):
    m = (T.grade == g).to_numpy()
    held = (
        logged([LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)())
        .fit(T.loc[~m, MIXED], T.y[~m])
        .predict(T.loc[m, MIXED])
    )
    ok = ~[np.isnan](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html#numpy.isnan)(fc[m])
    rows[g] = {
        "samples": int(m.sum()),
        "forward chaining": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(fc[m][ok] / T.y[m][ok]) ** 2)),
        "grade left out": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(held / T.y[m]) ** 2)),
    }
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "16_quality/tbl-polymer-grades")

```

```
   samples  forward chaining  grade left out
A      120             0.054           0.051
B      188             0.054           0.053
C      168             0.094           0.075
D       68              0.11           0.085

```

|  | samples | forward chaining | grade left out |
|---|---|---|---|
| A | 120.0 | 0.054 | 0.051 |
| B | 188.0 | 0.054 | 0.053 |
| C | 168.0 | 0.094 | 0.075 |
| D | 68.0 | 0.110 | 0.085 |

Table `tbl-polymer-operation`

```Python
truth = pops.truth.MI
runs = {
    a: pss.simulate_operation(sensor, pops.process, pops.lab, adapt=a)
    for a in ["none", "bias"]
}
rows = {}
for a, r in runs.items():
    tl = r.timeline
    s = r.summary(truth)[["RMSE", "bias", "R2", "alarms"]]
    s["interval coverage"] = ((truth >= tl.lo) & (truth <= tl.hi)).mean()
    rows[a] = s
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(3), "16_quality/tbl-polymer-operation"
)

```

```
      RMSE   bias    R2  alarms  interval coverage
none 0.292 -0.152 0.979     313              0.912
bias 0.102  0.007 0.997      76              0.993

```

|  | RMSE | bias | R2 | alarms | interval coverage |
|---|---|---|---|---|---|
| none | 0.292 | -0.152 | 0.979 | 313.0 | 0.912 |
| bias | 0.102 | 0.007 | 0.997 | 76.0 | 0.993 |

Example 16.2 – when is the product on specification?

```Python
grade = pops.process.grade
target = truth.groupby(grade).apply(lambda x: x.iloc[len(x) // 2 :].median())
TOL = 0.08

def entry(series, t0, tgt, hold="1h"):
    x = series.loc[t0 : t0 + [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("3D")]
    ok = ((x / tgt - 1).abs() <= TOL).astype(float).rolling(hold).min() == 1
    return ok.idxmax() - [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)(hold) if ok.any() else [pd.NaT](https://pandas.pydata.org/docs/reference/api/pandas.NaT.html#pandas.NaT)

def lab_entry(t0, tgt):
    L = pops.lab[
        (pops.lab.sample_time >= t0) & (pops.lab.sample_time < t0 + [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("3D"))
    ]
    inb = (L.value / tgt - 1).abs() <= TOL
    two = inb & inb.shift(1, fill_value=False)
    return L.result_time[two].iloc[0] if two.any() else [pd.NaT](https://pandas.pydata.org/docs/reference/api/pandas.NaT.html#pandas.NaT)

starts = grade.index[grade.ne(grade.shift())][1:]
hours = lambda t, t0: (t - t0) / [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("1h")
rows = 
for t0 in starts:
    g, tgt = grade.loc[t0], target[grade.loc[t0]]
    rows.append(
        {
            "start": t0.strftime("%d %b %H:%M"),
            "to grade": g,
            "true": hours(entry(truth, t0, tgt), t0),
            "soft sensor": hours(entry(runs["bias"].timeline.yhat, t0, tgt), t0),
            "laboratory": hours(lab_entry(t0, tgt), t0),
        }
    )
sw = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).set_index("start")
sw["lead over laboratory"] = sw["laboratory"] - sw["soft sensor"]
pss.plotting.show_table(sw.round(1), "16_quality/tbl-polymer-switching")

```

```
             to grade  true  soft sensor  laboratory  lead over laboratory
start
24 Mar 12:00        C   5.2          6.3         8.2                   1.9
30 Mar 01:40        D   7.2          8.2        12.5                   4.4
06 Apr 04:40        C   9.5         10.2        33.4                  23.2
11 Apr 10:20        B  15.3         18.2        18.2                   0.1
16 Apr 02:50        A  12.2         32.7        17.4                 -15.3
20 Apr 12:10        B   7.8            8        10.4                   2.4
24 Apr 15:10        C   5.8          6.7         9.4                   2.7
30 Apr 06:10        D   9.2         11.3        13.8                   2.5
05 May 09:50        C  11.8         13.2        18.5                   5.3
11 May 17:20        B   9.3         10.5          13                   2.5
14 May 18:50        A    12         11.3        25.8                  14.5
20 May 00:30        B  16.8         16.8        25.6                   8.7
24 May 20:10        C  11.2         10.5        38.2                  27.7
28 May 19:30        D    12            9        30.7                  21.7

```

|  | to grade | true | soft sensor | laboratory | lead over laboratory |
|---|---|---|---|---|---|
| start |  |  |  |  |  |
| 24 Mar 12:00 | C | 5.2 | 6.3 | 8.2 | 1.9 |
| 30 Mar 01:40 | D | 7.2 | 8.2 | 12.5 | 4.4 |
| 06 Apr 04:40 | C | 9.5 | 10.2 | 33.4 | 23.2 |
| 11 Apr 10:20 | B | 15.3 | 18.2 | 18.2 | 0.1 |
| 16 Apr 02:50 | A | 12.2 | 32.7 | 17.4 | -15.3 |
| 20 Apr 12:10 | B | 7.8 | 8.0 | 10.4 | 2.4 |
| 24 Apr 15:10 | C | 5.8 | 6.7 | 9.4 | 2.7 |
| 30 Apr 06:10 | D | 9.2 | 11.3 | 13.8 | 2.5 |
| 05 May 09:50 | C | 11.8 | 13.2 | 18.5 | 5.3 |
| 11 May 17:20 | B | 9.3 | 10.5 | 13.0 | 2.5 |
| 14 May 18:50 | A | 12.0 | 11.3 | 25.8 | 14.5 |
| 20 May 00:30 | B | 16.8 | 16.8 | 25.6 | 8.7 |
| 24 May 20:10 | C | 11.2 | 10.5 | 38.2 | 27.7 |
| 28 May 19:30 | D | 12.0 | 9.0 | 30.7 | 21.7 |

Setup

```Python
early = (sw["soft sensor"] < sw["true"]).sum()
lag_soft = (sw["soft sensor"] - sw["true"]).median()
lag_lab = (sw["laboratory"] - sw["true"]).median()
lead = sw["lead over laboratory"].sum()

```

Figure `fig-polymer-transition`

```Python
t0 = starts[6]
w = slice(t0 - [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("6h"), t0 + [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("30h"))
tl = runs["bias"].timeline.loc[w]
tgt = target[grade.loc[t0]]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.axhspan(tgt * (1 - TOL), tgt * (1 + TOL), color="#E8ECF0", lw=0)
ax.fill_between(tl.index, tl.lo, tl.hi, color="#D55E00", alpha=0.18, lw=0)
ax.plot(truth.loc[w], color="#14304A", lw=1.3, label="true MI")
ax.plot(tl.yhat, color="#D55E00", lw=1.2, label="soft sensor")
L = pops.lab[(pops.lab.sample_time >= w.start) & (pops.lab.sample_time <= w.stop)]
ax.plot(L.sample_time, L.value, "o", ms=4, color="#6B7785", label="laboratory")
row = sw.iloc[6]
for col, c in [
    ("true", "#14304A"),
    ("soft sensor", "#D55E00"),
    ("laboratory", "#6B7785"),
]:
    ax.axvline(t0 + [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)(hours=row[col]), color=c, ls="--", lw=1)
ax.set_ylabel("MI [g/10 min]")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()

```

![plot 16 quality](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_16_quality_002.png)

```Python
card = sensor.card(
    purpose="melt index between laboratory results; "
    "switching support in grade transitions",
    owner="production engineer, PE line",
)
card.limitations = [
    "validated for grades A–D; a new grade outside MI 0.8–7 g/10 min "
    "needs revalidation",
    "a new catalyst batch shifts the level: bias update required, "
    "review after each batch",
    "on-specification decisions are confirmed by a laboratory result",
]
print(print(card.to_markdown().split("## Valid")[0]))

```

```
# Soft sensor card – PE-MI (v0.1.0)

**Target:** MI [g/10 min]
**Purpose:** melt index between laboratory results; switching support in grade transitions
**Owner:** production engineer, PE line
**Model:** TransformedTargetRegressor(func=<ufunc 'log'>, inverse_func=<ufunc 'exp'>,
                           regressor=LinearRegression())
**Inputs:** lnH2_mix, C4_C2_mix, T_reactor_mix (window 10min)
**Training period:** 2026-01-01 00:52:13 – 2026-03-19 22:57:12 (544 laboratory samples)

None

```

**Total running time of the script:** (0 minutes 5.127 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
