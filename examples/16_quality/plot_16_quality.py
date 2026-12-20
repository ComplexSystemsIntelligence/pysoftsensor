"""
Case Study: The Pannon Column from Start to Finish
==================================================

The computations and figures of the chapter *Case Study: The Pannon Column from Start to Finish* of the book, in the order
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

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)


def logged(model):
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
truth, running = ops.truth.C4_bottom, ops.truth.running

# %%
# Table ``tbl-column-quality``
q = pss.prep.quality_report(dev.process)
pss.plotting.show_table(
    q.loc[
        ["T_tray6", "T_tray12", "T_bottom", "P_top", "T_top", "Q_reb", "F_feed"],
        ["missing %", "spikes %", "frozen %"],
    ].round(2),
    "16_quality/tbl-column-quality",
)

# %%
# [snippet:cs2]
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
print(f"{len(dev.lab) - len(lab)} laboratory gross errors removed; {len(lab)} results used")
# [/snippet:cs2]

# %%
# Example 16.1 -- choosing the column sensor among three candidates
# [snippet:candidates]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
cands = {
    "PLS, 4 inputs": (pss.models.PLSRegressor(), INPUTS),
    "log-PLS, 4 inputs": (logged(pss.models.PLSRegressor()), INPUTS),
    "log-PLS, 6 inputs": (
        logged(pss.models.PLSRegressor()),
        INPUTS + ["T_top", "Q_reb"],
    ),
}
rows = {}
for k, (m, inp) in cands.items():
    s = pss.SoftSensor(m, inp, window="30min").fit(dev.process, lab)
    p = pss.validate.cross_val_predictions(
        s.model, s.table_[inp], s.table_.y, cv=pss.validate.BlockedTimeSplit(5, gap=6)
    )
    ok = ~np.isnan(p)
    rows[k] = pss.validate.metrics(s.table_.y[ok], p[ok])
# [/snippet:candidates]
pss.plotting.show_table(
    pd.DataFrame(rows).T[["n", "RMSE", "bias", "R2", "max_abs"]].round(3),
    "16_quality/tbl-column-candidates",
)

# %%
# [snippet:cs4]
sensor = pss.SoftSensor(
    logged(pss.models.PLSRegressor()),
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
# [/snippet:cs4]

# %%
# Table ``tbl-column-acceptance``
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
tl = run.timeline.where(running)
e = tl.yhat - truth
g = e.index.to_period("M")
L = run.labs
lo = run.timeline.lo.reindex(L.sample_time, method="pad").to_numpy()
hi = run.timeline.hi.reindex(L.sample_time, method="pad").to_numpy()
cover = pd.Series(
    (L.value.to_numpy() >= lo) & (L.value.to_numpy() <= hi),
    index=pd.DatetimeIndex(L.sample_time),
)
acc = pd.DataFrame(
    {
        "RMSE": e.groupby(g).apply(lambda x: np.sqrt(np.nanmean(x**2))),
        "bias": e.groupby(g).mean(),
        "laboratory coverage": cover.groupby(cover.index.to_period("M")).mean(),
        "outside domain": (~run.timeline.inside)
        .where(running)
        .astype(float)
        .groupby(g)
        .mean(),
    }
)
acc["meets criteria"] = np.where(
    (acc.RMSE < 0.10) & (acc.bias.abs() < 0.05) & (acc["laboratory coverage"] >= 0.85),
    "yes",
    "no",
)
pss.plotting.show_table(acc.round(3), "16_quality/tbl-column-acceptance")

# %%
# Table ``tbl-column-events``
rows = []
for _, ev in (
    ops.events[ops.events.start >= ops.process.index[0]].sort_values("start").iterrows()
):
    L = run.labs[
        (run.labs.result_time >= ev.start)
        & (run.labs.result_time <= ev.end + pd.Timedelta("7D"))
    ]
    al = L.result_time[L.alarm]
    rows.append(
        {
            "event": ev.kind,
            "start": ev.start.strftime("%d %b"),
            "days": round((ev.end - ev.start) / pd.Timedelta("1D"), 1),
            "outside domain": round(
                float((~run.timeline.inside.loc[ev.start : ev.end]).mean()), 2
            ),
            "EWMA alarm [h]": round((al.min() - ev.start) / pd.Timedelta("1h"), 1)
            if len(al)
            else "–",
        }
    )
pss.plotting.show_table(
    pd.DataFrame(rows).set_index("event"), "16_quality/tbl-column-events"
)

# %%
# Figure ``fig-column-triangle``
A = ops.analyser["value"].dropna()
est = run.timeline.yhat.reindex(A.index, method="nearest")
ok = running.reindex(A.index, method="nearest")
d_gc = (A - est)[ok].resample("1D").mean()
d_lab = run.labs.set_index("sample_time").residual.resample("1D").mean()
fig, ax = plt.subplots(figsize=(6.4, 2.4))
pss.plotting.shade_events(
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


# %%
# ---------------------------------------------------------------- (from 17_polymer)
# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
# [snippet:ys1]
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
sensor = pss.SoftSensor(
    logged(LinearRegression()),
    MIXED,
    window="10min",
    features=mixed_inputs,
    name="PE-MI",
    target="MI",
    unit="g/10 min",
).fit(pdev.process, pdev.lab)
print(sensor)
# [/snippet:ys1]

# %%
# Table ``tbl-polymer-grades``
T = sensor.table_.copy()
T["grade"] = pdev.process.grade.reindex(T.sample_time, method="pad").to_numpy()
fc = pss.validate.cross_val_predictions(
    sensor.model, T[MIXED], T.y, cv=pss.validate.BlockedTimeSplit(5, gap=6)
)
rows = {}
for g in sorted(T.grade.unique()):
    m = (T.grade == g).to_numpy()
    held = (
        logged(LinearRegression())
        .fit(T.loc[~m, MIXED], T.y[~m])
        .predict(T.loc[m, MIXED])
    )
    ok = ~np.isnan(fc[m])
    rows[g] = {
        "samples": int(m.sum()),
        "forward chaining": np.sqrt(np.mean(np.log(fc[m][ok] / T.y[m][ok]) ** 2)),
        "grade left out": np.sqrt(np.mean(np.log(held / T.y[m]) ** 2)),
    }
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "16_quality/tbl-polymer-grades")

# %%
# Table ``tbl-polymer-operation``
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
    pd.DataFrame(rows).T.round(3), "16_quality/tbl-polymer-operation"
)

# %%
# Example 16.2 -- when is the product on specification?
# [snippet:switching]
grade = pops.process.grade
target = truth.groupby(grade).apply(lambda x: x.iloc[len(x) // 2 :].median())
TOL = 0.08


def entry(series, t0, tgt, hold="1h"):
    x = series.loc[t0 : t0 + pd.Timedelta("3D")]
    ok = ((x / tgt - 1).abs() <= TOL).astype(float).rolling(hold).min() == 1
    return ok.idxmax() - pd.Timedelta(hold) if ok.any() else pd.NaT


def lab_entry(t0, tgt):
    L = pops.lab[
        (pops.lab.sample_time >= t0) & (pops.lab.sample_time < t0 + pd.Timedelta("3D"))
    ]
    inb = (L.value / tgt - 1).abs() <= TOL
    two = inb & inb.shift(1, fill_value=False)
    return L.result_time[two].iloc[0] if two.any() else pd.NaT


starts = grade.index[grade.ne(grade.shift())][1:]
hours = lambda t, t0: (t - t0) / pd.Timedelta("1h")
rows = []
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
sw = pd.DataFrame(rows).set_index("start")
sw["lead over laboratory"] = sw["laboratory"] - sw["soft sensor"]
# [/snippet:switching]
pss.plotting.show_table(sw.round(1), "16_quality/tbl-polymer-switching")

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
for col, c in [
    ("true", "#14304A"),
    ("soft sensor", "#D55E00"),
    ("laboratory", "#6B7785"),
]:
    ax.axvline(t0 + pd.Timedelta(hours=row[col]), color=c, ls="--", lw=1)
ax.set_ylabel("MI [g/10 min]")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()

# %%
# [snippet:ys7]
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
# [/snippet:ys7]
