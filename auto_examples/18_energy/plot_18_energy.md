> The energy target of a furnace – the fired duty a well-run furnace would need in the current operating conditions – is a soft sensor.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html

# Energy Monitoring with Soft Sensors

The energy target of a furnace – the fired duty a well-run furnace would need in the current operating conditions – is a soft sensor. Time-series segmentation selects best-practice operation, local models give the target, control charts watch the deviation and feature ranking points to the root cause.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)
from sklearn.ensemble import [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)
from sklearn.inspection import [permutation_importance](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html#sklearn.inspection.permutation_importance)
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)

import pysoftsensor as pss

pss.set_style()
furnace = [pss.datasets.make_furnace](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_furnace.html#pysoftsensor.datasets.make_furnace)()
P, T, events = furnace.process, furnace.truth, furnace.events
X = ["F_feed", "rho_feed", "COT", "T_amb"]  # what the operating conditions demand

def months(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, 2)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

```

Operating regimes from time-series segmentation

```Python
seg = [pss.prep.segment_timeseries](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.segment_timeseries.html#pysoftsensor.prep.segment_timeseries)(
    P[["F_feed", "rho_feed", "COT"]], n_segments=60, min_length=24
)
profile = P[["F_feed", "rho_feed", "COT"]].groupby(seg).mean()
km = [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)(3, n_init=10, random_state=0).fit(
    (profile - profile.mean()) / profile.std()
)
regime = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(km.labels_[seg], index=P.index)
names = {r: T.campaign[regime == r].mode()[0] for r in range(3)}
regime_name = regime.map(names)
agreement = (regime_name == T.campaign).mean()
print(
    f"segments: {seg.max() + 1}; hours assigned to the true campaign: {agreement:.1%}"
)

fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.4), sharex=True)
colors = {"light": "#56B4E9", "medium": "#E69F00", "heavy": "#14304A"}
for a, tag, unit in [(ax[0], "F_feed", "t/h"), (ax[1], "COT", "°C")]:
    a.plot(P.index, P[tag], color="#C9D1D9", lw=0.4)
    for c, col in colors.items():
        a.plot(P.index, P[tag].where(regime_name == c), color=col, lw=0.9, label=c)
    a.set_ylabel(f"{tag} [{unit}]")
for b in [np.flatnonzero](https://numpy.org/doc/stable/reference/generated/numpy.flatnonzero.html#numpy.flatnonzero)([np.diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html#numpy.diff)(seg)):
    ax[0].axvline(P.index[b + 1], color="#6B7785", lw=0.3, alpha=0.25)
ax[1].legend(ncol=3, fontsize=8, loc="lower right")
months(ax[1])
plt.tight_layout()

```

![plot 18 energy](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_18_energy_001.png)

```
segments: 60; hours assigned to the true campaign: 97.3%

```

## The energy target: models of best-practice operation

A model of all operation learns the average practice, faults included. Segmentation lets us keep, in each regime, only the segments with the lowest duty for their conditions.

```Python
average = [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)().fit(P[X], P["Q_fuel"])
seg_excess = (P["Q_fuel"] - average.predict(P[X])).groupby(seg).mean()
best = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(seg, index=P.index).map(seg_excess) <= regime.map(
    {r: seg_excess[[np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)(seg[regime == r])].quantile(0.25) for r in range(3)}
)
target = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)([np.nan](https://numpy.org/doc/stable/reference/constants.html#numpy.nan), index=P.index)
for r in range(3):
    model = [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)().fit(
        P.loc[best & (regime == r), X], P.loc[best & (regime == r), "Q_fuel"]
    )
    target[regime == r] = model.predict(P.loc[regime == r, X])
deviation = P["Q_fuel"] - target  # energy performance indicator
global_best = [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)().fit(P.loc[best, X], P.loc[best, "Q_fuel"])
true_excess = P["Q_fuel"] - T["Q_target"]
rows = {}
for name, tgt in [
    ("average operation (all data)", [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(average.predict(P[X]), index=P.index)),
    ("best practice, one model", [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(global_best.predict(P[X]), index=P.index)),
    ("best practice, local models", target),
]:
    e = tgt - T["Q_target"]
    dev_ = P["Q_fuel"] - tgt
    rows[name] = {
        "bias [GJ/h]": e.mean(),
        "RMSE [GJ/h]": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)((e**2).mean()),
        "corr. with true excess (daily)": dev_.resample("D")
        .mean()
        .corr(true_excess.resample("D").mean()),
    }
pss.plotting.show_table([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).T.round(2), "18_energy/tbl-targets")
print(f"hours used for the best-practice models: {best.mean():.0%}")

```

```
                              bias [GJ/h]  RMSE [GJ/h]  corr. with true excess (daily)
average operation (all data)         4.92         5.42                            0.78
best practice, one model             1.66         2.77                             0.8
best practice, local models          2.14         3.05                            0.82
hours used for the best-practice models: 27%

```

Figure: measured duty, target and deviation

```Python
daily = (
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            "measured": P.Q_fuel,
            "target": target,
            "deviation": deviation,
            "true excess": true_excess,
        }
    )
    .resample("D")
    .mean()
)
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
ax[0].plot(
    daily.index, daily.measured, color="#6B7785", lw=0.9, label="measured fired duty"
)
ax[0].plot(
    daily.index,
    daily.target,
    color="#0072B2",
    lw=1.1,
    label="energy target (soft sensor)",
)
ax[0].set_ylabel("GJ/h")
ax[0].legend(fontsize=8, ncol=2, loc="upper left")
[pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(ax[1], events, label=False)
ax[1].plot(
    daily.index,
    daily["true excess"],
    color="#14304A",
    lw=0.8,
    ls="--",
    label="true excess (simulation)",
)
ax[1].plot(
    daily.index, daily.deviation, color="#D55E00", lw=1.1, label="deviation from target"
)
ax[1].axhline(0, color="#6B7785", lw=0.6)
ax[1].set_ylabel("GJ/h")
ax[1].legend(fontsize=8, ncol=2, loc="upper left")
months(ax[1])
plt.tight_layout()

```

![plot 18 energy](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_18_energy_002.png)

Monitoring the deviation: cumulative excess energy and an EWMA chart

```Python
cumulative = (daily.deviation * 24).cumsum() / 1000  # TJ of fuel above target
ref = daily.deviation[best.resample("D").mean() > 0.5]  # days of best practice
ewma = [pss.monitor.EWMA](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.EWMA.html#pysoftsensor.monitor.EWMA)(0.2, 3.0).fit(ref).run(daily.deviation)
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True)
[pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(ax[0], events, label=False)
ax[0].plot(cumulative.index, cumulative, color="#D55E00", lw=1.2)
ax[0].set_ylabel("cumulative excess [TJ]")
[pss.plotting.shade_events](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.plotting.shade_events.html#pysoftsensor.plotting.shade_events)(ax[1], events, label=False)
ax[1].plot(ewma.index, ewma.value, ".", ms=2, color="#6B7785")
ax[1].plot(
    ewma.index, ewma.stat, color="#0072B2", lw=1.1, label="EWMA of daily deviation"
)
ax[1].plot(
    ewma.index, ewma.ucl, color="#D55E00", ls="--", lw=0.8, label="control limit"
)
ax[1].set_ylabel("GJ/h")
ax[1].legend(fontsize=8, loc="upper left")
months(ax[1])
plt.tight_layout()
alarm_days = ewma.alarm.groupby(ewma.index.to_period("M")).sum()
energy = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        "deviation [GJ/h]": daily.deviation.resample("ME").mean(),
        "true excess [GJ/h]": daily["true excess"].resample("ME").mean(),
        "excess fuel [TJ]": deviation.resample("ME").sum() / 1000,
        "EWMA alarm days": alarm_days.to_numpy(),
    }
)
energy.index = energy.index.strftime("%b")
energy.index.name = None
pss.plotting.show_table(energy.round(1), "18_energy/tbl-monthly")

```

![plot 18 energy](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_18_energy_003.png)

```
     deviation [GJ/h]  true excess [GJ/h]  excess fuel [TJ]  EWMA alarm days
Jan              -1.2                 1.3              -0.9               16
Feb               1.7                 4.1               1.2               19
Mar               2.2                 4.7               1.6               18
Apr               2.6                 6.3               1.9               30
May               4.4                 7.3               3.2               31
Jun               6.4                 8.6               4.6               30
Jul               8.3                 9.7               6.2               31
Aug               0.9                 2.7               0.7               15
Sep              -0.3                 1.5              -0.2                2
Oct               1.2                 3.7               0.9               17
Nov               2.9                 4.9               2.1               29
Dec               4.1                 4.1                 3               30

```

|  | deviation [GJ/h] | true excess [GJ/h] | excess fuel [TJ] | EWMA alarm days |
|---|---|---|---|---|
| Jan | -1.2 | 1.3 | -0.9 | 16 |
| Feb | 1.7 | 4.1 | 1.2 | 19 |
| Mar | 2.2 | 4.7 | 1.6 | 18 |
| Apr | 2.6 | 6.3 | 1.9 | 30 |
| May | 4.4 | 7.3 | 3.2 | 31 |
| Jun | 6.4 | 8.6 | 4.6 | 30 |
| Jul | 8.3 | 9.7 | 6.2 | 31 |
| Aug | 0.9 | 2.7 | 0.7 | 15 |
| Sep | -0.3 | 1.5 | -0.2 | 2 |
| Oct | 1.2 | 3.7 | 0.9 | 17 |
| Nov | 2.9 | 4.9 | 2.1 | 29 |
| Dec | 4.1 | 4.1 | 3.0 | 30 |

Root cause: which variables explain the deviation?

```Python
causes = ["T_in", "O2", "T_stack", "T_amb", "F_feed", "rho_feed", "COT"]
C = P[causes].resample("D").mean()
ols = [pss.select.ols_ranking](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.ols_ranking.html#pysoftsensor.select.ols_ranking)(C, daily.deviation)
rf = [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor)(300, min_samples_leaf=3, random_state=0).fit(
    C, daily.deviation
)
perm = [permutation_importance](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html#sklearn.inspection.permutation_importance)(rf, C, daily.deviation, n_repeats=20, random_state=0)
ranking = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        "OLS error reduction ratio": ols["ERR"],
        "random forest permutation importance": [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
            perm.importances_mean, index=causes
        ),
    }
).loc[causes]
ranking = ranking.sort_values("OLS error reduction ratio", ascending=False)
pss.plotting.show_table(ranking.round(3), "18_energy/tbl-rootcause")

# the burner fault: a short episode that a yearly ranking dilutes
fault = slice(
    events.start[events.description.str.contains("burner")].iloc[0]
    - [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("20D"),
    events.start[events.description.str.contains("burner")].iloc[0]
    + [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("20D"),
)
Cf, df = C.loc[fault], daily.deviation.loc[fault]
print(
    "ranking around the burner fault:",
    [pss.select.ols_ranking](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.ols_ranking.html#pysoftsensor.select.ols_ranking)(Cf, df)["ERR"].round(2).head(3).to_dict(),
)

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax[0].scatter(C.T_in, daily.deviation, s=6, color="#0072B2")
ax[0].set_xlabel("feed temperature after preheat [°C]")
ax[0].set_ylabel("deviation [GJ/h]")
ax[1].scatter(C.O2, daily.deviation, s=6, color="#D55E00")
ax[1].set_xlabel("excess O$_2$ [vol %]")
plt.tight_layout()

```

![plot 18 energy](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_18_energy_004.png)

```
          OLS error reduction ratio  random forest permutation importance
T_in                          0.756                                  1.41
O2                            0.071                                 0.062
rho_feed                      0.023                                 0.043
T_stack                       0.012                                 0.034
F_feed                        0.011                                 0.094
T_amb                             0                                 0.035
COT                               0                                 0.014
ranking around the burner fault: {'T_in': 0.39, 'T_stack': 0.35, 'O2': 0.05}

```

**Total running time of the script:** (0 minutes 5.978 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
