"""
Hybrid and Semi-Mechanistic Models
==================================

The computations and figures of the chapter *Hybrid and Semi-Mechanistic Models* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)


def logged(model):
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


polymer = pss.datasets.make_polymer()
pdev, pops = polymer.split("2026-03-20")


# %%
# Example 5.1 -- a semi-mechanistic melt index sensor
# [snippet:s1]
def mixed_inputs(df):
    df = df.copy()
    df["lnH2"] = np.log(df.H2_C2)
    tau = (
        (df.bed_mass / df.prod_rate.clip(lower=1)).rolling("1h").mean()
    )  # residence time [h]
    for c in ["lnH2", "C4_C2", "T_reactor"]:
        df[c + "_mix"] = pss.prep.mixing_filter(df[c], tau)
    return df


MIXED = ["lnH2_mix", "C4_C2_mix", "T_reactor_mix"]
STATIC = ["lnH2", "C4_C2", "T_reactor"]
PR = mixed_inputs(pdev.process)
table = pss.prep.align_lab(PR, pdev.lab, inputs=MIXED + STATIC, window="10min")
truth = pss.prep.align_lab(
    PR, pdev.lab, inputs=MIXED + STATIC, window="10min", value_col="true"
).y
hyb = LinearRegression().fit(table[MIXED], np.log(table.y))
# [/snippet:s1]

# %%
# Table ``tbl-kinetic``
pss.plotting.show_table(
    pd.DataFrame(
        {"estimated": hyb.coef_, "simulator": [1.05, 3.5, 0.045]},
        index=["a1: ln(H2/C2)", "a2: C4/C2", "a3: T"],
    ).round(3),
    "05_hybrid/tbl-kinetic",
)

# %%
# Example 5.2 -- forward chaining and an unseen grade
# [snippet:compare]
grade = pdev.process.grade.reindex(
    pd.DatetimeIndex(table.sample_time), method="pad"
).to_numpy()
seen, unseen = grade != "D", grade == "D"
candidates = {
    "static PLS (recipe)": (STATIC, logged(pss.models.PLSRegressor())),
    "random forest (recipe)": (
        STATIC,
        logged(RandomForestRegressor(300, min_samples_leaf=3, random_state=0)),
    ),
    "semi-mechanistic (mixed inputs)": (MIXED, logged(LinearRegression())),
}
rows = []
for name, (inp, m) in candidates.items():
    p = pss.validate.cross_val_predictions(m, table[inp], table.y)
    fc = pss.validate.metrics(truth, p)["RMSE"]
    f = m.fit(table[inp][seen], table.y[seen])
    ex = pss.validate.metrics(truth[unseen], f.predict(table[inp][unseen]))["RMSE"]
    rows.append((name, fc, ex))
# [/snippet:compare]
pss.plotting.show_table(
    pd.DataFrame(rows, columns=["model", "forward-chaining", "unseen grade D"])
    .set_index("model")
    .round(3),
    "05_hybrid/tbl-hybrid-cv",
)

# %%
# Example 5.3 -- two months of operation with grade transitions and a catalyst change
# [snippet:operation]
sensors = {
    "static PLS": pss.SoftSensor(
        logged(pss.models.PLSRegressor()), STATIC, window="30min", features=mixed_inputs
    ).fit(pdev.process, pdev.lab),
    "semi-mechanistic": pss.SoftSensor(
        logged(LinearRegression()), MIXED, window="10min", features=mixed_inputs
    ).fit(pdev.process, pdev.lab),
}
runs = {
    k: pss.simulate_operation(s, pops.process, pops.lab, adapt="bias")
    for k, s in sensors.items()
}
# [/snippet:operation]
w0, w1 = "2026-04-10", "2026-04-24"
fig, ax = plt.subplots(figsize=(6.4, 2.6))
T = pops.truth.MI.loc[w0:w1]
ax.plot(T.index, T, color="#6B7785", lw=1.2, label="true MI")
for (k, r), col in zip(runs.items(), ["#E69F00", "#0072B2"]):
    tl = r.timeline.loc[w0:w1]
    ax.plot(tl.index, tl.yhat, lw=1.0, color=col, label=k)
lw = pops.lab[(pops.lab.sample_time >= w0) & (pops.lab.sample_time < w1)]
ax.plot(lw.sample_time, lw.value, "o", ms=3, color="#1F2933", label="laboratory")
ax.set_ylabel("MI [g/10 min]")
ax.legend(ncol=4, loc="upper left", fontsize=8)
plt.tight_layout()

# %%
# Table ``tbl-hybrid-operation``
rows = {}
for k, s in sensors.items():
    for adapt in ["none", "bias"]:
        r = pss.simulate_operation(s, pops.process, pops.lab, adapt=adapt)
        rows[(k, adapt)] = r.summary(pops.truth.MI)[["RMSE", "bias", "R2"]]
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "05_hybrid/tbl-hybrid-operation")
