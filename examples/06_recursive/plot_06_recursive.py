"""
Recursive and Constrained Estimation
====================================

Unmeasured inputs of a blending tank and activity times of an assembly line are estimated
recursively from routine measurements, with prior knowledge imposed as constraints.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss
from pysoftsensor import estimation as es

pss.set_style()

# %%
# A blending tank with five inlet streams
# ---------------------------------------
# The outlet property and the inlet flows are measured; the five inlet properties are not.
# The tank balance turns the outlet measurements into a linear regression in the unknown
# inlet properties.
# [snippet:regression]
data = pss.datasets.make_blending()
flows = data[[f"q{i}" for i in range(1, 6)]]
Phi, y = es.blending_regression(data["x"], flows, volume=1.0, dt=1.0)
nominal = pss.datasets.BLENDING_NOMINAL
lb, ub = 0.8 * nominal, 1.2 * nominal  # prior knowledge: ±20 % around nominal
# [/snippet:regression]
U = data[[f"u{i}" for i in range(1, 6)]].to_numpy()

# %%
# Five estimators, with and without constraints
# [snippet:estimators]
estimators = {
    "moving-window LS": es.MovingWindowLS(nominal, window=40),
    "moving-window LS, bounds": es.MovingWindowLS(nominal, window=40, lb=lb, ub=ub),
    "RLS": es.ConstrainedRLS(nominal, forgetting=0.95, P0=10.0),
    "RLS-QP": es.ConstrainedRLS(nominal, forgetting=0.95, P0=10.0, lb=lb, ub=ub),
    "Kalman filter": es.RandomWalkKalman(nominal, Q=1e-4, R=1e-4, P0=0.1),
    "Kalman filter, bounds": es.RandomWalkKalman(
        nominal, Q=1e-4, R=1e-4, P0=0.1, lb=lb, ub=ub
    ),
}
estimates = {name: est.run(Phi, y) for name, est in estimators.items()}
# [/snippet:estimators]


def index(E, start=30):
    """Sum over the streams of the RMS relative estimation error (Abonyi 2019)."""
    E = E.to_numpy()[start:]
    return float(
        np.sum(np.sqrt(np.nanmean(((E - U[start:]) / U[start:]) ** 2, axis=0)))
    )


def worst(E, start=30):
    E = E.to_numpy()[start:]
    return float(np.nanmax(np.abs(E / U[start:] - 1)))


pss.plotting.show_table(
    pd.DataFrame(
        {
            "performance index": {k: index(v) for k, v in estimates.items()},
            "largest relative error": {k: worst(v) for k, v in estimates.items()},
        }
    ).round(3),
    "06_recursive/tbl-blending",
)

# %%
# Figure: the estimates of two inlet properties
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
k = np.arange(len(data))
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

# %%
# Figure: the trace of the covariance matrix with and without the wind-up safeguard
fig, ax = plt.subplots(figsize=(6.4, 2.2))
for max_trace, c, lab in [
    (None, "#0072B2", "forgetting λ = 0.95"),
    (5.0, "#D55E00", "with max. trace 5"),
]:
    rls = es.ConstrainedRLS(
        nominal, forgetting=0.95, P0=0.1, lb=lb, ub=ub, max_trace=max_trace
    )
    E = rls.run(Phi, y)
    ax.semilogy(
        np.arange(1, len(rls.trace_) + 1),
        rls.trace_,
        color=c,
        label=f"{lab} (index {index(E):.2f})",
    )
ax.set_xlabel("update")
ax.set_ylabel("trace of P")
ax.legend(fontsize=8)
plt.tight_layout()

# %%
# An assembly line: activity times and operator efficiencies
# -----------------------------------------------------------
# Fixture sensors give the time every product spends at every workstation; the bill of
# activities of the product variant gives how many activities of each type were done there.
line = pss.datasets.make_assembly_line()
R = line["records"]
acts = line["activities"]
stations = sorted(line["stations"])
nom = pss.datasets.ACTIVITY_NOMINAL.to_numpy()

# [snippet:line]
theta = es.ConstrainedRLS(
    nom, forgetting=0.995, P0=1.0, lb=0.5 * nom, ub=2.0 * nom, names=acts
)
n_st = len(stations)
eff = es.ConstrainedRLS(
    np.ones(n_st),
    forgetting=0.99,
    P0=0.01,
    lb=0.7,
    ub=1.4,
    A_eq=np.ones((1, n_st)) / n_st,
    b_eq=[1.0],  # mean efficiency = 1
    names=[f"station {s}" for s in stations],
)
history_theta, history_eff = [], []
for product, rows in R.groupby("product"):
    for counts, t, s in zip(rows[acts].to_numpy(float), rows["time"], rows["station"]):
        i = stations.index(s)
        theta.update(counts * eff.theta_[i], t)  # station time = eff · countsᵀ θ
        phi = np.zeros(n_st)
        phi[i] = counts @ theta.theta_
        eff.update(phi, t)
    history_theta.append(theta.theta_.copy())
    history_eff.append(eff.theta_.copy())
# [/snippet:line]
TH = pd.DataFrame(history_theta, columns=acts)
EF = pd.DataFrame(history_eff, columns=[f"station {s}" for s in stations])
truth = line["truth"]

# %%
# Figure: tracking the planted changes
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

# %%
# Table: estimates after 150 and 1000 products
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
    pd.DataFrame(rows, index=["a2 [s]", "a5 [s]", "station 2 efficiency"]).T.round(3),
    "06_recursive/tbl-line",
)

# %%
# A semi-mechanistic soft sensor with an extended Kalman filter
# -------------------------------------------------------------
# The melt index of the Pannon Polymer reactor follows a first-order mixing model of the bed;
# the instantaneous melt index depends on the gas composition and temperature through a
# correlation whose intercept a0 drifts with the catalyst.  The EKF estimates the melt index
# and the intercept together, correcting both whenever a laboratory result arrives.
pol = pss.datasets.make_polymer()
P = pol.process
dt = 10 / 60  # hours between samples
tau = (P.bed_mass / P.prod_rate.clip(lower=1)).rolling("1h").mean().to_numpy()
inputs = np.column_stack([np.log(P.H2_C2), P.C4_C2, P.T_reactor, tau])
z = np.full(len(P), np.nan)  # ln MI, only at sample times
pos = P.index.get_indexer(pd.DatetimeIndex(pol.lab.sample_time), method="nearest")
z[pos] = np.log(pol.lab.value.to_numpy())


# [snippet:ekf]
def f(x, u):  # x = [ln MI of the bed, intercept a0]
    ln_mi_inst = x[1] + 1.05 * u[0] + 3.5 * u[1] + 0.045 * (u[2] - 88)
    return np.array([x[0] + dt / u[3] * (ln_mi_inst - x[0]), x[1]])


def h(x, u):
    return np.array([x[0]])


ekf = es.ExtendedKalmanFilter(
    f,
    h,
    x0=[np.log(pol.lab.value.iloc[0]), 2.0],
    P0=[0.1, 0.1],
    Q=[1e-5, 1e-5],
    R=0.04**2,
    names=["lnMI", "a0"],
)
state = ekf.run(inputs, z, index=P.index)  # NaN in z: prediction only
# [/snippet:ekf]

fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
days = (P.index - P.index[0]) / pd.Timedelta("1D")
ax[0].plot(days, pol.truth.MI, color="#14304A", lw=1.2, label="true MI")
ax[0].plot(days, np.exp(state.lnMI), color="#D55E00", lw=0.9, label="EKF estimate")
lab_days = (pd.DatetimeIndex(pol.lab.sample_time) - P.index[0]) / pd.Timedelta("1D")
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
    f"a0 RMSE {np.sqrt((err_a0**2).mean()):.3f}; "
    f"MI relative RMSE {np.sqrt(((np.exp(state.lnMI) / pol.truth.MI - 1) ** 2).mean()):.3f}"
)
