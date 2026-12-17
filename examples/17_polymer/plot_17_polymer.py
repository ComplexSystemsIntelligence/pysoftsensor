"""
Case Study: Melt Index in Grade Transitions
===========================================

The computations and figures of the chapter *Case Study: Melt Index in Grade Transitions* of the book, in the order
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
# [snippet:s1]
def mixed_inputs(df):
    df = df.copy()
    df["lnH2"] = np.log(df.H2_C2)
    tau = (df.bed_mass / df.prod_rate.clip(lower=1)).rolling("1h").mean()   # residence time [h]
    for c in ["lnH2", "C4_C2", "T_reactor"]:
        df[c + "_mix"] = pss.prep.mixing_filter(df[c], tau)
    return df

MIXED = ["lnH2_mix", "C4_C2_mix", "T_reactor_mix"]
sensor = pss.SoftSensor(logged(LinearRegression()), MIXED, window="10min", features=mixed_inputs,
                        name="PE-MI", target="MI", unit="g/10 min").fit(pdev.process, pdev.lab)
print(sensor)
# [/snippet:s1]

# %%
# Table ``tbl-polymer-grades``
T = sensor.table_.copy()
T["grade"] = pdev.process.grade.reindex(T.sample_time, method="pad").to_numpy()
fc = pss.validate.cross_val_predictions(sensor.model, T[MIXED], T.y,
                                        cv=pss.validate.BlockedTimeSplit(5, gap=6))
rows = {}
for g in sorted(T.grade.unique()):
    m = (T.grade == g).to_numpy()
    held = logged(LinearRegression()).fit(T.loc[~m, MIXED], T.y[~m]).predict(T.loc[m, MIXED])
    ok = ~np.isnan(fc[m])
    rows[g] = {"samples": int(m.sum()),
               "forward chaining": np.sqrt(np.mean(np.log(fc[m][ok] / T.y[m][ok]) ** 2)),
               "grade left out": np.sqrt(np.mean(np.log(held / T.y[m]) ** 2))}
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), '17_polymer/tbl-polymer-grades')

# %%
# Table ``tbl-polymer-operation``
truth = pops.truth.MI
runs = {a: pss.simulate_operation(sensor, pops.process, pops.lab, adapt=a) for a in ["none", "bias"]}
rows = {}
for a, r in runs.items():
    tl = r.timeline
    s = r.summary(truth)[["RMSE", "bias", "R2", "alarms"]]
    s["interval coverage"] = ((truth >= tl.lo) & (truth <= tl.hi)).mean()
    rows[a] = s
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), '17_polymer/tbl-polymer-operation')

# %%
# Table ``tbl-polymer-switching``
grade = pops.process.grade
target = truth.groupby(grade).apply(lambda x: x.iloc[len(x) // 2:].median())
TOL = 0.08

def entry(series, t0, tgt, hold="1h"):
    x = series.loc[t0:t0 + pd.Timedelta("3D")]
    ok = ((x / tgt - 1).abs() <= TOL).astype(float).rolling(hold).min() == 1
    return ok.idxmax() - pd.Timedelta(hold) if ok.any() else pd.NaT

def lab_entry(t0, tgt):
    L = pops.lab[(pops.lab.sample_time >= t0) & (pops.lab.sample_time < t0 + pd.Timedelta("3D"))]
    inb = (L.value / tgt - 1).abs() <= TOL
    two = inb & inb.shift(1, fill_value=False)
    return L.result_time[two].iloc[0] if two.any() else pd.NaT

starts = grade.index[grade.ne(grade.shift())][1:]
hours = lambda t, t0: (t - t0) / pd.Timedelta("1h")
rows = []
for t0 in starts:
    g, tgt = grade.loc[t0], target[grade.loc[t0]]
    rows.append({"start": t0.strftime("%d %b %H:%M"), "to grade": g,
                 "true": hours(entry(truth, t0, tgt), t0),
                 "soft sensor": hours(entry(runs["bias"].timeline.yhat, t0, tgt), t0),
                 "laboratory": hours(lab_entry(t0, tgt), t0)})
sw = pd.DataFrame(rows).set_index("start")
sw["lead over laboratory"] = sw["laboratory"] - sw["soft sensor"]
pss.plotting.show_table(sw.round(1), '17_polymer/tbl-polymer-switching')

# %%
# Setup
early = (sw["soft sensor"] < sw["true"]).sum()
lag_soft = (sw["soft sensor"] - sw["true"]).median()
lag_lab = (sw["laboratory"] - sw["true"]).median()
lead = sw["lead over laboratory"].sum()

# %%
# Figure ``fig-polymer-transition``
t0 = starts[6]
w = slice(t0 - pd.Timedelta("6h"), t0 + pd.Timedelta("30h"))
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
for col, c in [("true", "#14304A"), ("soft sensor", "#D55E00"), ("laboratory", "#6B7785")]:
    ax.axvline(t0 + pd.Timedelta(hours=row[col]), color=c, ls="--", lw=1)
ax.set_ylabel("MI [g/10 min]"); ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()

# %%
# [snippet:s7]
card = sensor.card(purpose="melt index between laboratory results; switching support in grade transitions",
                   owner="production engineer, PE line")
card.limitations = ["validated for grades A–D; a new grade outside MI 0.8–7 g/10 min needs revalidation",
                    "a new catalyst batch shifts the level: bias update required, review after each batch",
                    "on-specification decisions are confirmed by a laboratory result"]
print(print(card.to_markdown().split("## Valid")[0]))
# [/snippet:s7]
