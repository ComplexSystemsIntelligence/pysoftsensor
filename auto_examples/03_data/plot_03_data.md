> How the historian and the laboratory record a (simulated) debutanizer, what makes the data difficult, and how they are cleaned and aligned into the training table of a soft sensor.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html

# Data for Soft Sensors

How the historian and the laboratory record a (simulated) debutanizer, what makes the data difficult, and how they are cleaned and aligned into the training table of a soft sensor.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)
from sklearn.decomposition import [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#sklearn.decomposition.PCA)
from sklearn.preprocessing import [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

```

Example 3.1 – the three time stamps of a laboratory result

```Python
lab = column.lab.copy()
lab["delay [h]"] = (lab.result_time - lab.sample_time) / [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)(hours=1)
print(
    lab[["sample_time", "result_time", "delay [h]", "value", "true"]].head(6).round(3)
)
print(
    f"{len(column.lab)} results for {len(column.process)} historian time stamps; delay "
    f"{lab['delay [h]'].min():.1f}-{lab['delay [h]'].max():.1f} h, "
    f"median {lab['delay [h]'].median():.1f} h"
)
pss.plotting.show_table(
    lab[["sample_time", "result_time", "delay [h]", "value", "true"]].head(6).round(3),
    "03_data/tbl-lab-times",
)

```

```
          sample_time         result_time  delay [h]  value   true
0 2026-01-01 06:03:06 2026-01-01 08:39:42      2.610  1.469  1.378
1 2026-01-01 14:05:28 2026-01-01 17:16:31      3.184  1.239  1.252
2 2026-01-01 21:58:42 2026-01-01 23:47:58      1.821  1.230  1.222
3 2026-01-02 06:05:50 2026-01-02 07:46:33      1.679  1.497  1.466
4 2026-01-02 14:08:50 2026-01-02 17:30:28      3.361  1.315  1.343
5 2026-01-02 22:14:46 2026-01-03 01:46:30      3.529  1.473  1.485
684 results for 69120 historian time stamps; delay 1.5-4.0 h, median 2.8 h
          sample_time         result_time  delay [h]  value  true
0 2026-01-01 06:03:06 2026-01-01 08:39:42       2.61   1.47  1.38
1 2026-01-01 14:05:28 2026-01-01 17:16:31       3.18   1.24  1.25
2 2026-01-01 21:58:42 2026-01-01 23:47:58       1.82   1.23  1.22
3 2026-01-02 06:05:50 2026-01-02 07:46:33       1.68    1.5  1.47
4 2026-01-02 14:08:50 2026-01-02 17:30:28       3.36   1.31  1.34
5 2026-01-02 22:14:46 2026-01-03 01:46:30       3.53   1.47  1.49

```

|  | sample_time | result_time | delay [h] | value | true |
|---|---|---|---|---|---|
| 0 | 2026-01-01 06:03:06 | 2026-01-01 08:39:42 | 2.610 | 1.469 | 1.378 |
| 1 | 2026-01-01 14:05:28 | 2026-01-01 17:16:31 | 3.184 | 1.239 | 1.252 |
| 2 | 2026-01-01 21:58:42 | 2026-01-01 23:47:58 | 1.821 | 1.230 | 1.222 |
| 3 | 2026-01-02 06:05:50 | 2026-01-02 07:46:33 | 1.679 | 1.497 | 1.466 |
| 4 | 2026-01-02 14:08:50 | 2026-01-02 17:30:28 | 3.361 | 1.315 | 1.343 |
| 5 | 2026-01-02 22:14:46 | 2026-01-03 01:46:30 | 3.529 | 1.473 | 1.485 |

Example 3.2 – feedback control hides the disturbance

```Python
P, T = (
    column.process.loc["2026-02-01":"2026-02-21"],
    column.truth.loc["2026-02-01":"2026-02-21"],
)
fig, ax = plt.subplots(3, 1, figsize=(6.4, 3.7), sharex=True)
ax[0].plot(P.index, P.T_tray6, lw=0.7, color="#0072B2")
ax[0].plot(P.index, P.SP_tray6, "--", color="#D55E00", lw=1)
ax[0].set_ylabel("T_tray6 [°C]")
ax[1].plot(P.index, P.Q_reb, lw=0.7, color="#E69F00")
ax[1].set_ylabel("Q_reb [MW]")
ax[2].plot(T.index, T.C4_bottom, lw=0.9, color="#6B7785")
ax[2].set_ylabel("C4 [mol %]")
plt.tight_layout()

```

![plot 03 data](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_03_data_001.png)

Example 3.3 – collinearity: the correlation matrix of the tags

```Python
D = dev.process.drop(columns="SP_tray6")[dev.truth.running].copy()
D["C4_bottom"] = dev.truth.C4_bottom
C = D.resample("1h").mean().corr()
fig, ax = plt.subplots(figsize=(6.4, 5))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(C)), C.columns, fontsize=8)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()

```

![plot 03 data](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_03_data_002.png)

Example 3.4 – the operating point moves over the year

```Python
cols = ["T_tray6", "T_tray12", "T_bottom", "P_top", "T_top"]
H = column.process[cols][column.truth.running].resample("1h").mean().dropna()
scaler = [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)().fit(H.loc[:"2026-04-30"])
Z = [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#sklearn.decomposition.PCA)(2).fit(scaler.transform(H.loc[:"2026-04-30"])).transform(scaler.transform(H))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
sc = ax.scatter(Z[:, 0], Z[:, 1], c=H.index.month, cmap="viridis", s=3)
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("month")
plt.tight_layout()

```

![plot 03 data](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_03_data_003.png)

A quality report of the historian

```Python
pss.plotting.show_table(
    [pss.prep.quality_report](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.quality_report.html#pysoftsensor.prep.quality_report)(dev.process.drop(columns="SP_tray6")).round(2),
    "03_data/tbl-quality",
)

```

```
          missing %  spikes %  frozen %  min  median  max
F_feed            0      1.15         0    0      49  135
T_feed            0      0.91         0 57.8    64.3 69.1
P_top             0      0.86      0.61 9.95    10.4 11.1
T_top             0      0.95         0    0    52.8  134
F_reflux          0      1.06         0    0    36.5 95.7
T_tray6           0      0.95         0 96.6    98.8  105
T_tray12          0      0.94         0  107     111  119
T_bottom          0       0.9         0  118     123  133
Q_reb             0      0.97         0 6.47    9.98 14.1
F_bottom          0      1.12         0    0    37.3  108
L_sump            0         1         0 36.2    49.5 61.8

```

|  | missing % | spikes % | frozen % | min | median | max |
|---|---|---|---|---|---|---|
| F_feed | 0.0 | 1.15 | 0.00 | 0.00 | 49.02 | 135.45 |
| T_feed | 0.0 | 0.91 | 0.00 | 57.76 | 64.29 | 69.08 |
| P_top | 0.0 | 0.86 | 0.61 | 9.95 | 10.44 | 11.07 |
| T_top | 0.0 | 0.95 | 0.00 | 0.00 | 52.77 | 134.38 |
| F_reflux | 0.0 | 1.06 | 0.00 | 0.00 | 36.46 | 95.73 |
| T_tray6 | 0.0 | 0.95 | 0.00 | 96.58 | 98.75 | 104.61 |
| T_tray12 | 0.0 | 0.94 | 0.00 | 107.49 | 111.12 | 119.28 |
| T_bottom | 0.0 | 0.90 | 0.00 | 118.04 | 123.07 | 132.64 |
| Q_reb | 0.0 | 0.97 | 0.00 | 6.47 | 9.98 | 14.13 |
| F_bottom | 0.0 | 1.12 | 0.00 | 0.00 | 37.34 | 107.84 |
| L_sump | 0.0 | 1.00 | 0.00 | 36.25 | 49.47 | 61.77 |

Example 3.5 – spikes and the Hampel identifier

```Python
x = dev.process.F_reflux.loc["2026-03-10":"2026-03-12"]
cleaned, flagged = [pss.prep.hampel](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.hampel.html#pysoftsensor.prep.hampel)(x, window="1h", n_sigmas=4)  # median ± 4·1.4826·MAD
print(f"{flagged.sum()} of {len(x)} samples flagged and replaced by the running median")
fig, ax = plt.subplots(figsize=(6.4, 2.1))
ax.plot(x.index, x, lw=0.6, color="#6B7785", label="raw")
ax.plot(cleaned.index, cleaned, lw=0.9, color="#0072B2", label="cleaned")
ax.plot(x.index[flagged], x[flagged], "o", ms=4, color="#D55E00", label="flagged")
ax.set_ylabel("F_reflux [t/h]")
ax.legend(ncol=3, loc="upper left", fontsize=8)
plt.tight_layout()

```

![plot 03 data](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_03_data_004.png)

```
7 of 864 samples flagged and replaced by the running median

```

Example 3.6 – frozen values

```Python
frozen = [pss.prep.flatline](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.flatline.html#pysoftsensor.prep.flatline)(dev.process.drop(columns="SP_tray6"), "2h")
found = frozen.any(axis=1)
runs = (found != found.shift()).cumsum()[found]
episodes = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        "start": runs.index.to_series().groupby(runs).first(),
        "end": runs.index.to_series().groupby(runs).last(),
    }
)
episodes["tag"] = [
    frozen.loc[s:e].sum().idxmax() for s, e in zip(episodes.start, episodes.end)
]
print(episodes.reset_index(drop=True))

```

```
                start                 end    tag
0 2026-03-29 11:10:00 2026-03-29 19:25:00  P_top
1 2026-04-22 10:45:00 2026-04-22 19:55:00  P_top

```

Example 3.7 – estimating a delay, and how feedback misleads

```Python
lag_t, c_t = [pss.prep.estimate_delay](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.estimate_delay.html#pysoftsensor.prep.estimate_delay)(dev.process.Q_reb, dev.process.T_bottom, "2h")
gc = dev.analyser.value.resample("15min").mean()
lag_a, c_a = [pss.prep.estimate_delay](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.estimate_delay.html#pysoftsensor.prep.estimate_delay)(
    dev.process.Q_reb.resample("15min").mean(), gc, "3h"
)
print(f"delay estimate Q_reb -> T_bottom: {lag_t}; Q_reb -> analyser: {lag_a}")
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.1))
ax[0].stem(c_t.index, c_t.values, basefmt=" ")
ax[0].set_xlabel("lag [min]")
ax[0].set_title("Q_reb → T_bottom", fontsize=9)
ax[1].stem(c_a.index, c_a.values, basefmt=" ")
ax[1].set_xlabel("lag [min]")
ax[1].set_title("Q_reb → analyser", fontsize=9)
plt.tight_layout()

```

![Q_reb → T_bottom, Q_reb → analyser](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_03_data_005.png)

```
delay estimate Q_reb -> T_bottom: 0 days 00:00:00; Q_reb -> analyser: 0 days 00:45:00

```

Example 3.8 – aligning laboratory results: the length of the window

```Python
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]
table = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(
    dev.process, lab, window="30min", inputs=INPUTS
)  # sampling time!
print(table.head(3).round(2))
res = 
for w in ["5min", "15min", "30min", "1h", "2h", "4h", "8h"]:
    t = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(dev.process, lab, window=w, inputs=INPUTS)
    truth_t = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(
        dev.process, lab, window=w, inputs=INPUTS, value_col="true"
    )
    p = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), t[INPUTS], t.y)
    wrong = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(
        dev.process, lab, window=w, inputs=INPUTS, time_col="result_time"
    )
    pw = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(
        [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), wrong[INPUTS], wrong.y
    )
    truth_w = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(
        dev.process,
        lab,
        window=w,
        inputs=INPUTS,
        value_col="true",
        time_col="result_time",
    )
    res.append(
        (
            w,
            [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth_t.y, p)["RMSE"],
            [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth_w.y, pw)["RMSE"],
        )
    )
res = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(res, columns=["window", "sampling time", "result time"])
fig, ax = plt.subplots(figsize=(6.0, 2.8))
ax.plot(
    res.window,
    res["sampling time"],
    "o-",
    color="#0072B2",
    label="window ends at the sampling time",
)
ax.plot(
    res.window,
    res["result time"],
    "s--",
    color="#D55E00",
    label="window ends at the result time (wrong)",
)
ax.set_xlabel("averaging window")
ax.set_ylabel("RMSE vs truth [mol %]")
ax.legend(fontsize=8)
plt.tight_layout()
print(res.round(3))

```

![plot 03 data](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_03_data_006.png)

```
   T_tray6  T_tray12  T_bottom  P_top     y         sample_time         result_time
0    97.61    109.64    121.27  10.21  1.47 2026-01-01 06:03:06 2026-01-01 08:39:42
1    97.42    109.55    121.26  10.08  1.24 2026-01-01 14:05:28 2026-01-01 17:16:31
2    97.70    109.92    121.83  10.22  1.23 2026-01-01 21:58:42 2026-01-01 23:47:58
  window  sampling time  result time
0   5min          0.146        0.202
1  15min          0.145        0.209
2  30min          0.142        0.142
3     1h          0.141        0.143
4     2h          0.160        0.143
5     4h          0.250        0.162
6     8h          0.261        0.248

```

Example 3.9 – laboratory gross errors

```Python
flag = [pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)  # Hampel on the sequence of results
print(
    f"{flag.sum()} results flagged, {int((flag & dev.lab.gross_error).sum())} of "
    f"{int(dev.lab.gross_error.sum())} gross errors among them"
)
rows = 
g = dev.lab.gross_error
for ns in [3, 4, 5, 6]:
    m = [pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=ns)
    rows.append(
        (ns, int(m.sum()), int((m & g).sum()), int(g.sum()), int((m & ~g).sum()))
    )
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        rows,
        columns=[
            "threshold [σ]", "flagged", "true gross errors found",
            "gross errors present", "false flags"
        ],
    ).set_index("threshold [σ]"),
    "03_data/tbl-lab-outliers",
)

```

```
17 results flagged, 8 of 8 gross errors among them
               flagged  true gross errors found  gross errors present  false flags
threshold [σ]
3                   28                        8                     8           20
4                   19                        8                     8           11
5                   17                        8                     8            9
6                   15                        7                     8            8

```

|  | flagged | true gross errors found | gross errors present | false flags |
|---|---|---|---|---|
| threshold [σ] |  |  |  |  |
| 3 | 28 | 8 | 8 | 20 |
| 4 | 19 | 8 | 8 | 11 |
| 5 | 17 | 8 | 8 | 9 |
| 6 | 15 | 7 | 8 | 8 |

Example 3.10 – steady states and operating regimes

```Python
steady = [pss.prep.steady_state](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.steady_state.html#pysoftsensor.prep.steady_state)(dev.process.T_bottom.resample("10min").mean(), "2h")
H = (
    dev.process[["T_tray6", "T_tray12", "T_bottom"]][dev.truth.running]
    .resample("1h")
    .mean()
    .dropna()
)
regimes = [pss.prep.OperatingRegimes](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.OperatingRegimes.html#pysoftsensor.prep.OperatingRegimes)(2).fit(H)  # Gaussian mixture on scaled inputs
print(f"steady 10-minute intervals: {steady.mean():.0%}")
mode = dev.truth["mode"].resample("1h").first().loc[H.index]
pss.plotting.show_table(
    [pd.crosstab](https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html#pandas.crosstab)([pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(regimes.predict(H), index=H.index, name="regime"), mode),
    "03_data/tbl-regimes",
)

```

```
steady 10-minute intervals: 15%
mode    summer  winter
regime
0            4    1700
1         1148      28

```

| mode | summer | winter |
|---|---|---|
| regime |  |  |
| 0 | 4 | 1700 |
| 1 | 1148 | 28 |

Example 3.11 – features from process knowledge

```Python
def compensate(df):
    """Pressure-compensated temperatures: T_pc = T - dTb/dP * (P - P0)."""
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = [pss.prep.pressure_compensate](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.pressure_compensate.html#pysoftsensor.prep.pressure_compensate)(df[tag], df.P_top, slope, 10.5)
    return df

log_pls = [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html#sklearn.compose.TransformedTargetRegressor)(
    [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(), func=[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log), inverse_func=[np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)
)
Pc = compensate(dev.process)
PC = ["T_tray6_pc", "T_tray12_pc", "T_bottom_pc"]
ALL = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump"
]
variants = [
    ("all eleven tags", ALL, False),
    ("temperatures + pressure", INPUTS, False),
    ("pressure-compensated temperatures", PC, False),
    ("temperatures + pressure, log target", INPUTS, True),
    ("pressure-compensated, log target", PC, True),
]
rows = 
for name, inp, log in variants:
    t = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(Pc, lab, inputs=inp)
    tt = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(Pc, lab, inputs=inp, value_col="true")
    m = log_pls if log else [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()
    p = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(m, t[inp], t.y)
    r = [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(tt.y, p)
    rows.append((name, r["RMSE"], r["bias"], r["R2"]))
feat = (
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, columns=["inputs", "RMSE", "bias", "R2"])
    .set_index("inputs")
    .round(3)
)
pss.plotting.show_table(feat, "03_data/tbl-features")

```

```
                                     RMSE   bias    R2
inputs
all eleven tags                     0.158 -0.034  0.87
temperatures + pressure             0.142 -0.031 0.895
pressure-compensated temperatures   0.123 -0.035 0.921
temperatures + pressure, log target 0.027  0.002 0.996
pressure-compensated, log target    0.024 -0.002 0.997

```

|  | RMSE | bias | R2 |
|---|---|---|---|
| inputs |  |  |  |
| all eleven tags | 0.158 | -0.034 | 0.870 |
| temperatures + pressure | 0.142 | -0.031 | 0.895 |
| pressure-compensated temperatures | 0.123 | -0.035 | 0.921 |
| temperatures + pressure, log target | 0.027 | 0.002 | 0.996 |
| pressure-compensated, log target | 0.024 | -0.002 | 0.997 |

**Total running time of the script:** (0 minutes 9.491 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
