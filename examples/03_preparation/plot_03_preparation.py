"""
Preparing Data: Cleaning, Alignment and Delays
==============================================

The computations and figures of the chapter *Preparing Data: Cleaning, Alignment and Delays* of the book, in the order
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
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

# %%
# Figure ``fig-hampel``
x = dev.process.F_reflux.loc["2026-03-10":"2026-03-12"]
f, m = pss.prep.hampel(x, "1h", 4)
fig, ax = plt.subplots(figsize=(6.4, 2.1))
ax.plot(x.index, x, lw=0.6, color="#6B7785", label="raw")
ax.plot(f.index, f, lw=0.9, color="#2E6DB4", label="cleaned")
ax.plot(x.index[m], x[m], "o", ms=4, color="#D55E00", label="flagged")
ax.set_ylabel("F_reflux [t/h]"); ax.legend(ncol=3, loc="upper left")
plt.tight_layout()

# %%
# [snippet:s2]
frozen = pss.prep.flatline(dev.process.drop(columns="SP_tray6"), "2h")
found = frozen.any(axis=1)
runs = (found != found.shift()).cumsum()[found]
episodes = pd.DataFrame({"start": runs.index.to_series().groupby(runs).first(),
                         "end": runs.index.to_series().groupby(runs).last()})
episodes["tag"] = [frozen.loc[s:e].sum().idxmax() for s, e in zip(episodes.start, episodes.end)]
print(episodes.reset_index(drop=True))
# [/snippet:s2]

# %%
# Figure ``fig-delay``
lag_t, c_t = pss.prep.estimate_delay(dev.process.Q_reb, dev.process.T_bottom, "2h")
gc = dev.analyser.value.resample("15min").mean()
lag_a, c_a = pss.prep.estimate_delay(dev.process.Q_reb.resample("15min").mean(), gc, "3h")
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.1))
ax[0].stem(c_t.index, c_t.values, basefmt=" "); ax[0].set_xlabel("lag [min]")
ax[0].set_title("Q_reb → T_bottom")
ax[1].stem(c_a.index, c_a.values, basefmt=" "); ax[1].set_xlabel("lag [min]")
ax[1].set_title("Q_reb → analyser")
plt.tight_layout()

# %%
# Figure ``fig-window``
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
res = []
for w in ["5min", "15min", "30min", "1h", "2h", "4h", "8h"]:
    t = pss.prep.align_lab(dev.process, lab, window=w, inputs=INPUTS)
    truth_t = pss.prep.align_lab(dev.process, lab, window=w, inputs=INPUTS, value_col="true")
    p = pss.validate.cross_val_predictions(pss.models.PLSRegressor(), t[INPUTS], t.y)
    res.append((w, pss.validate.metrics(truth_t.y, p)["RMSE"]))
res = pd.DataFrame(res, columns=["window", "RMSE"])
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(res.window, res.RMSE, "o-")
ax.set_xlabel("averaging window"); ax.set_ylabel("RMSE vs truth [mol %]")
plt.tight_layout()

# %%
# Table ``tbl-lab-outliers``
rows = []
g = dev.lab.gross_error
for ns in [3, 4, 5, 6]:
    m = pss.prep.lab_outliers(dev.lab, n_sigmas=ns)
    rows.append((ns, int(m.sum()), int((m & g).sum()), int(g.sum()), int((m & ~g).sum())))
pss.plotting.show_table(pd.DataFrame(rows, columns=["threshold [σ]", "flagged", "true gross errors found",
                            "gross errors present", "false flags"]).set_index("threshold [σ]"), '03_preparation/tbl-lab-outliers')

# %%
# [snippet:s6]
st = pss.prep.steady_state(dev.process.T_bottom.resample("10min").mean(), "2h")
print(print(f"share of steady 10-minute intervals: {st.mean():.0%}"))
# [/snippet:s6]

# %%
# Table ``tbl-regimes``
cols = ["T_tray6", "T_tray12", "T_bottom"]
H = dev.process[cols][dev.truth.running].resample("1h").mean().dropna()
reg = pss.prep.OperatingRegimes(2).fit(H)
mode = dev.truth["mode"].resample("1h").first().loc[H.index]
pss.plotting.show_table(pd.crosstab(pd.Series(reg.predict(H), index=H.index, name="regime"), mode), '03_preparation/tbl-regimes')

# %%
# Table ``tbl-features``
def compensate(df):
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = pss.prep.pressure_compensate(df[tag], df.P_top, slope, 10.5)
    return df
P = compensate(dev.process)
PC = ["T_tray6_pc", "T_tray12_pc", "T_bottom_pc"]
ALL = ["F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12", "T_bottom",
       "Q_reb", "F_bottom", "L_sump"]
variants = [("all eleven tags", ALL, False), ("temperatures + pressure", INPUTS, False),
            ("pressure-compensated temperatures", PC, False),
            ("temperatures + pressure, log target", INPUTS, True),
            ("pressure-compensated, log target", PC, True)]
rows = []
for name, inp, log in variants:
    t = pss.prep.align_lab(P, lab, inputs=inp)
    tt = pss.prep.align_lab(P, lab, inputs=inp, value_col="true")
    m = pss.models.PLSRegressor()
    if log:
        m = TransformedTargetRegressor(m, func=np.log, inverse_func=np.exp)
    p = pss.validate.cross_val_predictions(m, t[inp], t.y)
    r = pss.validate.metrics(tt.y, p)
    rows.append((name, r["RMSE"], r["bias"], r["R2"]))
feat = pd.DataFrame(rows, columns=["inputs", "RMSE", "bias", "R2"]).set_index("inputs").round(3)
pss.plotting.show_table(feat, '03_preparation/tbl-features')
