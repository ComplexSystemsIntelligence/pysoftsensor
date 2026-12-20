"""
Data for Soft Sensors
=====================

How the historian and the laboratory record a (simulated) debutanizer, what makes the data
difficult, and how they are cleaned and aligned into the training table of a soft sensor.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

# %%
# Example 3.1 -- the three time stamps of a laboratory result
# [snippet:labtimes]
lab = column.lab.copy()
lab["delay [h]"] = (lab.result_time - lab.sample_time) / pd.Timedelta(hours=1)
print(
    lab[["sample_time", "result_time", "delay [h]", "value", "true"]].head(6).round(3)
)
print(
    f"{len(column.lab)} results for {len(column.process)} historian time stamps; delay "
    f"{lab['delay [h]'].min():.1f}-{lab['delay [h]'].max():.1f} h, "
    f"median {lab['delay [h]'].median():.1f} h"
)
# [/snippet:labtimes]
pss.plotting.show_table(
    lab[["sample_time", "result_time", "delay [h]", "value", "true"]].head(6).round(3),
    "03_data/tbl-lab-times",
)

# %%
# Example 3.2 -- feedback control hides the disturbance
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

# %%
# Example 3.3 -- collinearity: the correlation matrix of the tags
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

# %%
# Example 3.4 -- the operating point moves over the year
cols = ["T_tray6", "T_tray12", "T_bottom", "P_top", "T_top"]
H = column.process[cols][column.truth.running].resample("1h").mean().dropna()
scaler = StandardScaler().fit(H.loc[:"2026-04-30"])
Z = PCA(2).fit(scaler.transform(H.loc[:"2026-04-30"])).transform(scaler.transform(H))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
sc = ax.scatter(Z[:, 0], Z[:, 1], c=H.index.month, cmap="viridis", s=3)
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("month")
plt.tight_layout()

# %%
# A quality report of the historian
pss.plotting.show_table(
    pss.prep.quality_report(dev.process.drop(columns="SP_tray6")).round(2),
    "03_data/tbl-quality",
)

# %%
# Example 3.5 -- spikes and the Hampel identifier
# [snippet:hampel]
x = dev.process.F_reflux.loc["2026-03-10":"2026-03-12"]
cleaned, flagged = pss.prep.hampel(x, window="1h", n_sigmas=4)  # median ± 4·1.4826·MAD
print(f"{flagged.sum()} of {len(x)} samples flagged and replaced by the running median")
# [/snippet:hampel]
fig, ax = plt.subplots(figsize=(6.4, 2.1))
ax.plot(x.index, x, lw=0.6, color="#6B7785", label="raw")
ax.plot(cleaned.index, cleaned, lw=0.9, color="#0072B2", label="cleaned")
ax.plot(x.index[flagged], x[flagged], "o", ms=4, color="#D55E00", label="flagged")
ax.set_ylabel("F_reflux [t/h]")
ax.legend(ncol=3, loc="upper left", fontsize=8)
plt.tight_layout()

# %%
# Example 3.6 -- frozen values
# [snippet:frozen]
frozen = pss.prep.flatline(dev.process.drop(columns="SP_tray6"), "2h")
found = frozen.any(axis=1)
runs = (found != found.shift()).cumsum()[found]
episodes = pd.DataFrame(
    {
        "start": runs.index.to_series().groupby(runs).first(),
        "end": runs.index.to_series().groupby(runs).last(),
    }
)
episodes["tag"] = [
    frozen.loc[s:e].sum().idxmax() for s, e in zip(episodes.start, episodes.end)
]
print(episodes.reset_index(drop=True))
# [/snippet:frozen]

# %%
# Example 3.7 -- estimating a delay, and how feedback misleads
# [snippet:delay]
lag_t, c_t = pss.prep.estimate_delay(dev.process.Q_reb, dev.process.T_bottom, "2h")
gc = dev.analyser.value.resample("15min").mean()
lag_a, c_a = pss.prep.estimate_delay(
    dev.process.Q_reb.resample("15min").mean(), gc, "3h"
)
print(f"delay estimate Q_reb -> T_bottom: {lag_t}; Q_reb -> analyser: {lag_a}")
# [/snippet:delay]
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.1))
ax[0].stem(c_t.index, c_t.values, basefmt=" ")
ax[0].set_xlabel("lag [min]")
ax[0].set_title("Q_reb → T_bottom", fontsize=9)
ax[1].stem(c_a.index, c_a.values, basefmt=" ")
ax[1].set_xlabel("lag [min]")
ax[1].set_title("Q_reb → analyser", fontsize=9)
plt.tight_layout()

# %%
# Example 3.8 -- aligning laboratory results: the length of the window
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
# [snippet:align]
table = pss.prep.align_lab(
    dev.process, lab, window="30min", inputs=INPUTS
)  # sampling time!
print(table.head(3).round(2))
# [/snippet:align]
res = []
for w in ["5min", "15min", "30min", "1h", "2h", "4h", "8h"]:
    t = pss.prep.align_lab(dev.process, lab, window=w, inputs=INPUTS)
    truth_t = pss.prep.align_lab(
        dev.process, lab, window=w, inputs=INPUTS, value_col="true"
    )
    p = pss.validate.cross_val_predictions(pss.models.PLSRegressor(), t[INPUTS], t.y)
    wrong = pss.prep.align_lab(
        dev.process, lab, window=w, inputs=INPUTS, time_col="result_time"
    )
    pw = pss.validate.cross_val_predictions(
        pss.models.PLSRegressor(), wrong[INPUTS], wrong.y
    )
    truth_w = pss.prep.align_lab(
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
            pss.validate.metrics(truth_t.y, p)["RMSE"],
            pss.validate.metrics(truth_w.y, pw)["RMSE"],
        )
    )
res = pd.DataFrame(res, columns=["window", "sampling time", "result time"])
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

# %%
# Example 3.9 -- laboratory gross errors
# [snippet:labout]
flag = pss.prep.lab_outliers(dev.lab, n_sigmas=5)  # Hampel on the sequence of results
print(
    f"{flag.sum()} results flagged, {int((flag & dev.lab.gross_error).sum())} of "
    f"{int(dev.lab.gross_error.sum())} gross errors among them"
)
# [/snippet:labout]
rows = []
g = dev.lab.gross_error
for ns in [3, 4, 5, 6]:
    m = pss.prep.lab_outliers(dev.lab, n_sigmas=ns)
    rows.append(
        (ns, int(m.sum()), int((m & g).sum()), int(g.sum()), int((m & ~g).sum()))
    )
pss.plotting.show_table(
    pd.DataFrame(
        rows,
        columns=[
            "threshold [σ]", "flagged", "true gross errors found",
            "gross errors present", "false flags"
        ],
    ).set_index("threshold [σ]"),
    "03_data/tbl-lab-outliers",
)

# %%
# Example 3.10 -- steady states and operating regimes
# [snippet:regimes]
steady = pss.prep.steady_state(dev.process.T_bottom.resample("10min").mean(), "2h")
H = (
    dev.process[["T_tray6", "T_tray12", "T_bottom"]][dev.truth.running]
    .resample("1h")
    .mean()
    .dropna()
)
regimes = pss.prep.OperatingRegimes(2).fit(H)  # Gaussian mixture on scaled inputs
print(f"steady 10-minute intervals: {steady.mean():.0%}")
# [/snippet:regimes]
mode = dev.truth["mode"].resample("1h").first().loc[H.index]
pss.plotting.show_table(
    pd.crosstab(pd.Series(regimes.predict(H), index=H.index, name="regime"), mode),
    "03_data/tbl-regimes",
)


# %%
# Example 3.11 -- features from process knowledge
# [snippet:features]
def compensate(df):
    """Pressure-compensated temperatures: T_pc = T - dTb/dP * (P - P0)."""
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = pss.prep.pressure_compensate(df[tag], df.P_top, slope, 10.5)
    return df


log_pls = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
# [/snippet:features]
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
rows = []
for name, inp, log in variants:
    t = pss.prep.align_lab(Pc, lab, inputs=inp)
    tt = pss.prep.align_lab(Pc, lab, inputs=inp, value_col="true")
    m = log_pls if log else pss.models.PLSRegressor()
    p = pss.validate.cross_val_predictions(m, t[inp], t.y)
    r = pss.validate.metrics(tt.y, p)
    rows.append((name, r["RMSE"], r["bias"], r["R2"]))
feat = (
    pd.DataFrame(rows, columns=["inputs", "RMSE", "bias", "R2"])
    .set_index("inputs")
    .round(3)
)
pss.plotting.show_table(feat, "03_data/tbl-features")
