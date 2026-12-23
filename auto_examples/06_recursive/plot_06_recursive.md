> Unmeasured inputs of a blending tank and activity times of an assembly line are estimated recursively from routine measurements, with prior knowledge imposed as constraints.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html

# Recursive and Constrained Estimation

Unmeasured inputs of a blending tank and activity times of an assembly line are estimated recursively from routine measurements, with prior knowledge imposed as constraints.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss
from pysoftsensor import estimation as es

pss.set_style()

```

## A blending tank with five inlet streams

The outlet property and the inlet flows are measured; the five inlet properties are not. The tank balance turns the outlet measurements into a linear regression in the unknown inlet properties.

```Python
data = [pss.datasets.make_blending](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_blending.html#pysoftsensor.datasets.make_blending)()
flows = data[[f"q{i}" for i in range(1, 6)]]
Phi, y = [es.blending_regression](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.blending_regression.html#pysoftsensor.estimation.blending_regression)(data["x"], flows, volume=1.0, dt=1.0)
nominal = pss.datasets.BLENDING_NOMINAL
lb, ub = 0.8 * nominal, 1.2 * nominal  # prior knowledge: ±20 % around nominal
U = data[[f"u{i}" for i in range(1, 6)]].to_numpy()

```

Five estimators, with and without constraints

```Python
estimators = {
    "moving-window LS": [es.MovingWindowLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.MovingWindowLS.html#pysoftsensor.estimation.MovingWindowLS)(nominal, window=40),
    "moving-window LS, bounds": [es.MovingWindowLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.MovingWindowLS.html#pysoftsensor.estimation.MovingWindowLS)(nominal, window=40, lb=lb, ub=ub),
    "RLS": [es.ConstrainedRLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS)(nominal, forgetting=0.95, P0=10.0),
    "RLS-QP": [es.ConstrainedRLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS)(nominal, forgetting=0.95, P0=10.0, lb=lb, ub=ub),
    "Kalman filter": [es.RandomWalkKalman](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.RandomWalkKalman.html#pysoftsensor.estimation.RandomWalkKalman)(nominal, Q=1e-4, R=1e-4, P0=0.1),
    "Kalman filter, bounds": [es.RandomWalkKalman](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.RandomWalkKalman.html#pysoftsensor.estimation.RandomWalkKalman)(
        nominal, Q=1e-4, R=1e-4, P0=0.1, lb=lb, ub=ub
    ),
}
estimates = {name: est.run(Phi, y) for name, est in estimators.items()}
def index(E, start=30):
    """Sum over the streams of the RMS relative estimation error (Abonyi 2019)."""
    E = E.to_numpy()[start:]
    return float(
        [np.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html#numpy.sum)([np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.nanmean](https://numpy.org/doc/stable/reference/generated/numpy.nanmean.html#numpy.nanmean)(((E - U[start:]) / U[start:]) ** 2, axis=0)))
    )

def worst(E, start=30):
    E = E.to_numpy()[start:]
    return float([np.nanmax](https://numpy.org/doc/stable/reference/generated/numpy.nanmax.html#numpy.nanmax)(np.abs(E / U[start:] - 1)))

pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
        {
            "performance index": {k: index(v) for k, v in estimates.items()},
            "largest relative error": {k: worst(v) for k, v in estimates.items()},
        }
    ).round(3),
    "06_recursive/tbl-blending",
)

```

```
                          performance index  largest relative error
moving-window LS                      0.576                   0.864
moving-window LS, bounds              0.448                   0.272
RLS                                   0.439                   0.426
RLS-QP                                0.369                   0.265
Kalman filter                         0.285                   0.179
Kalman filter, bounds                 0.285                   0.179

```

|  | performance index | largest relative error |
|---|---|---|
| moving-window LS | 0.576 | 0.864 |
| moving-window LS, bounds | 0.448 | 0.272 |
| RLS | 0.439 | 0.426 |
| RLS-QP | 0.369 | 0.265 |
| Kalman filter | 0.285 | 0.179 |
| Kalman filter, bounds | 0.285 | 0.179 |

Figure: the estimates of two inlet properties

```Python
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
k = [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(len(data))
for a, i in zip(ax, [0, 2]):
    a.plot(k, U[:, i], color="#14304A", lw=1.4, label="true")
    a.plot(k, estimates["RLS"].iloc[:, i], color="#6B7785", lw=0.8, label="RLS")
    a.plot(k, estimates["RLS-QP"].iloc[:, i], color="#D55E00", lw=1.1, label="RLS-QP")
    a.axhline(ub[i], color="#009E73", ls="--", lw=0.8)
    a.axhline(lb[i], color="#009E73", ls="--", lw=0.8)
    a.set_ylabel(f"$u_{i + 1}$")
    a.set_ylim(lb[i] * 0.85, ub[i] * 1.12)
ax[0].legend(ncol=3, fontsize=8, loc="upper left")
ax[1].set_xlabel("sampling instant")
plt.tight_layout()

```

![plot 06 recursive](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_06_recursive_001.png)

Figure: the trace of the covariance matrix with and without the wind-up safeguard

```Python
fig, ax = plt.subplots(figsize=(6.4, 2.2))
for max_trace, c, lab in [
    (None, "#0072B2", "forgetting λ = 0.95"),
    (5.0, "#D55E00", "with max. trace 5"),
]:
    rls = [es.ConstrainedRLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS)(
        nominal, forgetting=0.95, P0=0.1, lb=lb, ub=ub, max_trace=max_trace
    )
    E = rls.run(Phi, y)
    ax.semilogy(
        [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(1, len(rls.trace_) + 1),
        rls.trace_,
        color=c,
        label=f"{lab} (index {index(E):.2f})",
    )
ax.set_xlabel("update")
ax.set_ylabel("trace of P")
ax.legend(fontsize=8)
plt.tight_layout()

```

![plot 06 recursive](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_06_recursive_002.png)

## An assembly line: activity times and operator efficiencies

Fixture sensors give the time every product spends at every workstation; the bill of activities of the product variant gives how many activities of each type were done there.

```Python
line = [pss.datasets.make_assembly_line](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_assembly_line.html#pysoftsensor.datasets.make_assembly_line)()
R = line["records"]
acts = line["activities"]
stations = sorted(line["stations"])
nom = pss.datasets.ACTIVITY_NOMINAL.to_numpy()
theta = [es.ConstrainedRLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS)(
    nom, forgetting=0.995, P0=1.0, lb=0.5 * nom, ub=2.0 * nom, names=acts
)
n_st = len(stations)
eff = [es.ConstrainedRLS](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS)(
    [np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)(n_st),
    forgetting=0.99,
    P0=0.01,
    lb=0.7,
    ub=1.4,
    A_eq=[np.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)((1, n_st)) / n_st,
    b_eq=[1.0],  # mean efficiency = 1
    names=[f"station {s}" for s in stations],
)
history_theta, history_eff = , 
for product, rows in R.groupby("product"):
    for counts, t, s in zip(rows[acts].to_numpy(float), rows["time"], rows["station"]):
        i = stations.index(s)
        theta.update(counts * eff.theta_[i], t)  # station time = eff · countsᵀ θ
        phi = [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(n_st)
        phi[i] = counts @ theta.theta_
        eff.update(phi, t)
    history_theta.append(theta.theta_.copy())
    history_eff.append(eff.theta_.copy())
TH = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(history_theta, columns=acts)
EF = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(history_eff, columns=[f"station {s}" for s in stations])
truth = line["truth"]

```

Figure: tracking the planted changes

```Python
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
for a_name, c in [("a2", "#0072B2"), ("a5", "#D55E00"), ("a1", "#009E73")]:
    ax[0].plot(
        TH[a_name] / pss.datasets.ACTIVITY_NOMINAL[a_name],
        color=c,
        lw=1.1,
        label=a_name,
    )
    ax[0].plot(
        truth[a_name].to_numpy() / pss.datasets.ACTIVITY_NOMINAL[a_name],
        color=c,
        lw=0.7,
        ls="--",
    )
ax[0].set_xlabel("product")
ax[0].set_ylabel("activity time / nominal")
ax[0].legend(fontsize=8)
for s, c in zip(
    ["station 2", "station 5", "station 1"], ["#D55E00", "#6B7785", "#0072B2"]
):
    ax[1].plot(EF[s], color=c, lw=1.1, label=s)
ax[1].set_xlabel("product")
ax[1].set_ylabel("relative operator time")
ax[1].legend(fontsize=8)
plt.tight_layout()

```

![plot 06 recursive](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_06_recursive_003.png)

Table: estimates after 150 and 1000 products

```Python
true_norm = truth.copy()
for s in stations:
    true_norm[f"eff_{s}"] = truth[f"eff_{s}"] / truth[
        [f"eff_{q}" for q in stations]
    ].mean(axis=1)
rows = {}
for p in [150, 999]:
    rows[f"estimate, product {p + 1}"] = list(TH.iloc[p][["a2", "a5"]]) + [
        EF.iloc[p]["station 2"]
    ]
    rows[f"true, product {p + 1}"] = list(truth.iloc[p][["a2", "a5"]]) + [
        true_norm.iloc[p]["eff_2"]
    ]
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, index=["a2 [s]", "a5 [s]", "station 2 efficiency"]).T.round(3),
    "06_recursive/tbl-line",
)

```

```
                        a2 [s]  a5 [s]  station 2 efficiency
estimate, product 151     19.9    14.9                  1.01
true, product 151           20      15                     1
estimate, product 1000    24.2    18.1                   1.1
true, product 1000          23      18                  1.08

```

|  | a2 [s] | a5 [s] | station 2 efficiency |
|---|---|---|---|
| estimate, product 151 | 19.851 | 14.863 | 1.013 |
| true, product 151 | 20.000 | 15.000 | 1.000 |
| estimate, product 1000 | 24.165 | 18.093 | 1.096 |
| true, product 1000 | 23.000 | 18.000 | 1.082 |

## A semi-mechanistic soft sensor with an extended Kalman filter

The melt index of the Pannon Polymer reactor follows a first-order mixing model of the bed; the instantaneous melt index depends on the gas composition and temperature through a correlation whose intercept a0 drifts with the catalyst. The EKF estimates the melt index and the intercept together, correcting both whenever a laboratory result arrives.

```Python
pol = [pss.datasets.make_polymer](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer)()
P = pol.process
dt = 10 / 60  # hours between samples
tau = (P.bed_mass / P.prod_rate.clip(lower=1)).rolling("1h").mean().to_numpy()
inputs = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(P.H2_C2), P.C4_C2, P.T_reactor, tau])
z = [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(len(P), [np.nan](https://numpy.org/doc/stable/reference/constants.html#numpy.nan))  # ln MI, only at sample times
pos = P.index.get_indexer([pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(pol.lab.sample_time), method="nearest")
z[pos] = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(pol.lab.value.to_numpy())
def f(x, u):  # x = [ln MI of the bed, intercept a0]
    ln_mi_inst = x[1] + 1.05 * u[0] + 3.5 * u[1] + 0.045 * (u[2] - 88)
    return [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([x[0] + dt / u[3] * (ln_mi_inst - x[0]), x[1]])

def h(x, u):
    return [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([x[0]])

ekf = [es.ExtendedKalmanFilter](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ExtendedKalmanFilter.html#pysoftsensor.estimation.ExtendedKalmanFilter)(
    f,
    h,
    x0=[[np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(pol.lab.value.iloc[0]), 2.0],
    P0=[0.1, 0.1],
    Q=[1e-5, 1e-5],
    R=0.04**2,
    names=["lnMI", "a0"],
)
state = ekf.run(inputs, z, index=P.index)  # NaN in z: prediction only
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
days = (P.index - P.index[0]) / [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("1D")
ax[0].plot(days, pol.truth.MI, color="#14304A", lw=1.2, label="true MI")
ax[0].plot(days, [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)(state.lnMI), color="#D55E00", lw=0.9, label="EKF estimate")
lab_days = ([pd.DatetimeIndex](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html#pandas.DatetimeIndex)(pol.lab.sample_time) - P.index[0]) / [pd.Timedelta](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html#pandas.Timedelta)("1D")
ax[0].plot(
    lab_days,
    pol.lab.value,
    "o",
    ms=1.4,
    color="#009E73",
    alpha=0.6,
    zorder=1,
    label="laboratory",
)
ax[0].set_ylabel("melt index")
ax[0].legend(fontsize=8, ncol=3)
ax[1].plot(days, pol.truth.a0, color="#14304A", lw=1.2, label="true $a_0$")
ax[1].plot(days, state.a0, color="#D55E00", lw=0.9, label="estimated $a_0$")
ax[1].fill_between(
    days,
    state.a0 - 2 * state.a0_sd,
    state.a0 + 2 * state.a0_sd,
    color="#D55E00",
    alpha=0.15,
    lw=0,
)
ax[1].set_ylabel("intercept $a_0$")
ax[1].set_xlabel("day")
ax[1].legend(fontsize=8)
plt.tight_layout()

err_a0 = state.a0 - pol.truth.a0
print(
    f"a0 RMSE {[np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)((err_a0**2).mean()):.3f}; "
    f"MI relative RMSE {[np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)((([np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)(state.lnMI) / pol.truth.MI - 1) ** 2).mean()):.3f}"
)

```

![plot 06 recursive](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_06_recursive_004.png)

```
a0 RMSE 0.024; MI relative RMSE 0.020

```

**Total running time of the script:** (0 minutes 17.932 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
