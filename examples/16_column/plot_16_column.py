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
pss.plotting.show_table(q.loc[["T_tray6", "T_tray12", "T_bottom", "P_top", "T_top", "Q_reb", "F_feed"],
      ["missing %", "spikes %", "frozen %"]].round(2), '16_column/tbl-column-quality')

# %%
# [snippet:s2]
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
print(print(f"{len(dev.lab) - len(lab)} laboratory gross errors removed; {len(lab)} results used"))
# [/snippet:s2]

# %%
# Table ``tbl-column-candidates``
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
cands = {"PLS, 4 inputs": (pss.models.PLSRegressor(), INPUTS),
         "log-PLS, 4 inputs": (logged(pss.models.PLSRegressor()), INPUTS),
         "log-PLS, 6 inputs": (logged(pss.models.PLSRegressor()), INPUTS + ["T_top", "Q_reb"])}
rows = {}
for k, (m, inp) in cands.items():
    s = pss.SoftSensor(m, inp, window="30min").fit(dev.process, lab)
    p = pss.validate.cross_val_predictions(s.model, s.table_[inp], s.table_.y,
                                           cv=pss.validate.BlockedTimeSplit(5, gap=6))
    ok = ~np.isnan(p)
    rows[k] = pss.validate.metrics(s.table_.y[ok], p[ok])
pss.plotting.show_table(pd.DataFrame(rows).T[["n", "RMSE", "bias", "R2", "max_abs"]].round(3), '16_column/tbl-column-candidates')

# %%
# [snippet:s4]
sensor = pss.SoftSensor(logged(pss.models.PLSRegressor()), INPUTS, window="30min", name="DC-C4",
                        target="C4_bottom", unit="mol %", output_limits=(0.01, 10)).fit(dev.process, lab)
card = sensor.card(purpose="C4 in the debutaniser bottoms: analyser back-up and plausibility check",
                   owner="process control engineer, area 2", approved_by="unit owner",
                   monitoring={"domain": "T², SPE 99 %", "residuals": "EWMA λ 0.2",
                               "adaptation": "bias update, gain 0.3"})
print(print("release check – missing fields:", card.check() or "none"))
# [/snippet:s4]

# %%
# Table ``tbl-column-acceptance``
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
tl = run.timeline.where(running)
e = tl.yhat - truth
g = e.index.to_period("M")
L = run.labs
lo = run.timeline.lo.reindex(L.sample_time, method="pad").to_numpy()
hi = run.timeline.hi.reindex(L.sample_time, method="pad").to_numpy()
cover = pd.Series((L.value.to_numpy() >= lo) & (L.value.to_numpy() <= hi),
                  index=pd.DatetimeIndex(L.sample_time))
acc = pd.DataFrame({"RMSE": e.groupby(g).apply(lambda x: np.sqrt(np.nanmean(x ** 2))),
                    "bias": e.groupby(g).mean(),
                    "laboratory coverage": cover.groupby(cover.index.to_period("M")).mean(),
                    "outside domain": (~run.timeline.inside).where(running).astype(float).groupby(g).mean()})
acc["meets criteria"] = np.where((acc.RMSE < 0.10) & (acc.bias.abs() < 0.05)
                                 & (acc["laboratory coverage"] >= 0.85), "yes", "no")
pss.plotting.show_table(acc.round(3), '16_column/tbl-column-acceptance')

# %%
# Table ``tbl-column-events``
rows = []
for _, ev in ops.events[ops.events.start >= ops.process.index[0]].sort_values("start").iterrows():
    L = run.labs[(run.labs.result_time >= ev.start) & (run.labs.result_time <= ev.end + pd.Timedelta("7D"))]
    al = L.result_time[L.alarm]
    rows.append({"event": ev.kind, "start": ev.start.strftime("%d %b"),
                 "days": round((ev.end - ev.start) / pd.Timedelta("1D"), 1),
                 "outside domain": round(float((~run.timeline.inside.loc[ev.start:ev.end]).mean()), 2),
                 "EWMA alarm [h]": round((al.min() - ev.start) / pd.Timedelta("1h"), 1) if len(al) else "–"})
pss.plotting.show_table(pd.DataFrame(rows).set_index("event"), '16_column/tbl-column-events')

# %%
# Figure ``fig-column-triangle``
A = ops.analyser["value"].dropna()
est = run.timeline.yhat.reindex(A.index, method="nearest")
ok = running.reindex(A.index, method="nearest")
d_gc = (A - est)[ok].resample("1D").mean()
d_lab = run.labs.set_index("sample_time").residual.resample("1D").mean()
fig, ax = plt.subplots(figsize=(6.4, 2.4))
pss.plotting.shade_events(ax, ops.events[ops.events.kind.isin(["analyser drift", "sensor fault"])])
ax.plot(d_gc.index, d_gc, color="#0072B2", lw=1.2, label="chromatograph − soft sensor")
ax.plot(d_lab.index, d_lab, "o-", ms=2.5, lw=0.8, color="#D55E00", label="laboratory − soft sensor")
ax.axhline(0, color="#6B7785", lw=0.6)
ax.set_ylabel("difference [mol %]"); ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
