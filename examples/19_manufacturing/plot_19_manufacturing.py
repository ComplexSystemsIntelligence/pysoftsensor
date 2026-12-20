"""
Manufacturing and Beyond
========================

Two soft sensors of discrete manufacturing.  On a simulated wire-harness assembly line, station
times recorded by fixture sensors are compared with the standard times of the bill of activities
to detect slower activities and operators.  On a CNC machine, a retrofitted vibration sensor tells
the operating state; the states are very unequally frequent, so the soft sensor is an imbalanced
classification problem, and the minority states are augmented with Borderline-SMOTE.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import pysoftsensor as pss

pss.set_style()

# %%
# Example 19.1 -- station times of a wire-harness assembly line as a fault signal
# Fixture sensors record the time every product spends at every station; the bill of activities
# of the variant and the standard activity times give the expected time.
# [snippet:harness]
line = pss.datasets.make_assembly_line()
R = line["records"].copy()
acts = line["activities"]
std_times = pss.datasets.ACTIVITY_NOMINAL[acts].to_numpy()
R["expected"] = R[acts].to_numpy(float) @ std_times  # standard time of the station work
R["ratio"] = np.log(R["time"] / R["expected"])  # > 0: slower than standard
charts, first, late = {}, {}, {}
for s, g in R.groupby("station"):
    g = g.set_index("product")["ratio"]
    chart = pss.monitor.EWMA(lam=0.1, L=4.0).fit(
        g.loc[:149]
    )  # reference: first 150 products
    charts[s] = chart.run(g)
    hit = charts[s].index[(charts[s].alarm) & (charts[s].index >= 150)]
    first[s] = int(hit[0]) if len(hit) else "none"
    late[s] = round(
        100 * float(np.exp(g.loc[400:].mean()) - 1), 1
    )  # slower than standard [%]
alarms = pd.DataFrame(
    {
        "activities at station": {s: ", ".join(a) for s, a in line["stations"].items()},
        "first alarm (product)": first,
        "time above standard after product 400 [%]": late,
    }
).rename_axis("station")
print(alarms)
# [/snippet:harness]
pss.plotting.show_table(alarms, "19_manufacturing/tbl-harness")
fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.4), sharex=True, sharey=True)
for ax, (s, c) in zip(axes.ravel(), charts.items()):
    ax.plot(c.index, 100 * c.stat, lw=0.9, color="#0072B2")
    ax.plot(c.index, 100 * c.ucl, lw=0.7, ls="--", color="#D55E00")
    ax.plot(c.index, 100 * c.lcl, lw=0.7, ls="--", color="#D55E00")
    for x in (200, 250, 300):
        ax.axvline(x, color="#C9D1D9", lw=0.7)
    ax.set_title(f"station {s}: {', '.join(line['stations'][s])}", fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("product")
fig.supylabel("EWMA of log(time / standard) [%]", fontsize=9)
plt.tight_layout()

# %%
# Vibration windows of a CNC machine and their spectral fingerprints
# [snippet:data]
machine = pss.datasets.make_machine_states()  # 10 s windows, 3 axes, 24 Hz
features = machine["features"]  # mean PSD in five 1-Hz bands per axis
labels = machine["labels"]  # states as logged by the operators
print(pd.Series(labels).value_counts())
# [/snippet:data]
states = list(pss.datasets.MACHINE_STATES)
colors = dict(
    zip(states, ["#0072B2", "#6B7785", "#009E73", "#E69F00", "#D55E00", "#CC79A7"])
)
fs = machine["fs"]

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
t = np.arange(machine["signals"].shape[2]) / fs
for s in ["production", "downtime", "tool replacement"]:
    i = np.flatnonzero(machine["true_labels"] == s)[0]
    ax[0].plot(t, machine["signals"][i, 2], lw=0.8, color=colors[s], label=s)
for s in states:
    idx = np.flatnonzero(machine["true_labels"] == s)
    f, P = welch(
        machine["signals"][idx, 2], fs=fs, nperseg=machine["signals"].shape[2], axis=-1
    )
    ax[1].semilogy(f, np.median(P, axis=0), color=colors[s], lw=1.1, label=s)
for b in range(6):
    ax[1].axvline(b, color="#C9D1D9", lw=0.6)
ax[0].set_xlabel("time [s]")
ax[0].set_ylabel("vertical acceleration [g]")
ax[0].legend(fontsize=6.5, loc="upper right")
ax[1].set_xlabel("frequency [Hz]")
ax[1].set_ylabel("median PSD (vertical)")
ax[1].set_xlim(0, 6)
ax[1].legend(fontsize=6, ncol=2, loc="lower left")
plt.tight_layout()

# %%
# Borderline-SMOTE: where the synthetic samples go
X = StandardScaler().fit_transform(features)
pc = PCA(2).fit(X)
# [snippet:smote]
X_res, y_res, synthetic, groups = pss.prep.borderline_smote(
    X, labels, k=5, m=10, return_groups=True
)
# [/snippet:smote]
Z, Zs = pc.transform(X), pc.transform(X_res[synthetic])
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for s in ["production", "downtime"]:
    m = labels == s
    ax.scatter(Z[m, 0], Z[m, 1], s=4, color=colors[s], alpha=0.25, lw=0, label=s)
focus = "transition"
mk = {"safe": "o", "danger": "D", "noise": "x"}
for g, marker in mk.items():
    m = (labels == focus) & (groups == g).to_numpy()
    ax.scatter(
        Z[m, 0],
        Z[m, 1],
        s=18,
        marker=marker,
        color=colors[focus],
        label=f"{focus}: {g} ({m.sum()})",
    )
ms = y_res[synthetic] == focus
ax.scatter(
    Zs[ms, 0],
    Zs[ms, 1],
    s=5,
    color="#14304A",
    alpha=0.5,
    lw=0,
    label=f"{focus}: synthetic",
)
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.legend(fontsize=7, loc="upper left", markerscale=1.5)
plt.tight_layout()
print(pd.crosstab(labels, groups.to_numpy()))

# %%
# Cross-validation: without oversampling, oversampling inside the folds, and the pitfall
# [snippet:cv]
sampler = lambda X, y: pss.prep.borderline_smote(X, y, k=5, m=10)  # noqa: E731
models = {
    "decision tree": DecisionTreeClassifier(max_depth=6, random_state=0),
    "random forest": RandomForestClassifier(200, max_depth=8, random_state=0),
    "k-NN": KNeighborsClassifier(7),
}
results = {
    (name, scheme): pss.validate.oversampled_cv(
        model, X, labels, sampler, scheme=scheme
    )
    for name, model in models.items()
    for scheme in ["none", "inside", "before"]
}
# [/snippet:cv]
rows = {}
for (name, scheme), r in results.items():
    rows[
        (
            name,
            {
                "none": "no oversampling",
                "inside": "SMOTE inside training folds",
                "before": "SMOTE before splitting",
            }[scheme],
        )
    ] = {
        "macro precision": r["macro_precision"],
        "macro recall": r["macro_recall"],
        "macro F1": r["macro_f1"],
        "macro precision incl. synthetic": r.get(
            "macro_precision_with_synthetic", np.nan
        ),
    }
tab = pd.DataFrame(rows).T
tab.index = [f"{a}, {b}" for a, b in tab.index]
pss.plotting.show_table(tab.round(2), "19_manufacturing/tbl-smote")

# %%
# Recall of each state with the random forest
fig, ax = plt.subplots(figsize=(6.4, 2.4))
w = 0.38
x = np.arange(len(states))
for k, (scheme, col, lab) in enumerate(
    [
        ("none", "#6B7785", "no oversampling"),
        ("inside", "#D55E00", "Borderline-SMOTE inside folds"),
    ]
):
    rec = results[("random forest", scheme)]["recall"].reindex(states)
    ax.bar(x + (k - 0.5) * w, rec, w, color=col, label=lab)
ax.set_xticks(x, [s.replace(" ", "\n") for s in states], fontsize=7.5)
ax.set_ylabel("recall")
ax.set_ylim(0, 1)
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()
