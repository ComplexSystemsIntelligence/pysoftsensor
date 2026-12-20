"""
Validation and Uncertainty
==========================

The computations and figures of the chapter *Validation and Uncertainty* of the book, in the order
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
from sklearn.model_selection import KFold

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

# %%
# Example 10.1 -- the same sensor under four validation schemes
# [snippet:schemes]
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
table = pss.prep.align_lab(dev.process, lab, inputs=INPUTS)
truth_t = pss.prep.align_lab(dev.process, lab, inputs=INPUTS, value_col="true").y
schemes = {
    "random 5-fold": KFold(5, shuffle=True, random_state=0),
    "blocked 5-fold, gap 9 samples": pss.validate.BlockedTimeSplit(
        5, gap=9, mode="blocked"
    ),
    "forward chaining, 5 folds": pss.validate.BlockedTimeSplit(5),
    "forward chaining, gap 9 samples": pss.validate.BlockedTimeSplit(5, gap=9),
}
rows = {}
for name, cv in schemes.items():
    p = pss.validate.cross_val_predictions(model, table[INPUTS], table.y, cv)
    rows[name] = {
        "RMSE vs lab": pss.validate.metrics(table.y, p)["RMSE"],
        "RMSE vs truth": pss.validate.metrics(truth_t, p)["RMSE"],
        "bias vs truth": pss.validate.metrics(truth_t, p)["bias"],
    }
# [/snippet:schemes]
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "10_validation/tbl-schemes")

# %%
# Example 10.2 -- separating the model's error from the laboratory's
# [snippet:s2]
ok = ~column.lab.gross_error
lab_sd = float((column.lab.value - column.lab.true)[ok].std())
p_fc = pss.validate.cross_val_predictions(model, table[INPUTS], table.y)
r_sd = float(np.nanstd(table.y - p_fc))
m_sd = float(np.nanstd(truth_t - p_fc))
model_sd = float(np.sqrt(max(r_sd**2 - lab_sd**2, 0)))  # eq. (error decomposition)
print(
    f"laboratory {lab_sd:.3f}, residual vs lab {r_sd:.3f}, "
    f"model (decomposed) {model_sd:.3f}, model vs truth {m_sd:.3f} mol %"
)
# [/snippet:s2]

# %%
# Example 10.3 -- industrial accuracy indicators
# [snippet:indicators]
sensor = pss.SoftSensor(
    model, INPUTS, alpha=0.1, name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
L = run.labs[~run.labs.gross_error]
true_at = ops.truth.C4_bottom.reindex(
    pd.DatetimeIndex(L.sample_time), method="pad"
).to_numpy()
pss.plotting.show_table(
    pd.DataFrame(
        {
            "vs truth": pss.validate.metrics(true_at, L.yhat_at_sample, tol=0.1),
            "vs laboratory": pss.validate.metrics(L.value, L.yhat_at_sample, tol=0.1),
        }
    ).round(3),
    "10_validation/tbl-indicators",
)
# [/snippet:indicators]

# %%
# Example 10.4 -- coverage of prediction intervals under drift
# [snippet:coverage]
lin = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS, alpha=0.1).fit(dev.process, lab)
truth = ops.truth.C4_bottom.where(ops.truth.running)
cov = {}
for adapt in ["none", "bias"]:
    tl = pss.simulate_operation(lin, ops.process, ops.lab, adapt=adapt).timeline
    ok = truth.notna()
    if adapt == "none":
        cov["fixed split-conformal"] = (
            (truth >= tl.yhat_raw - lin.q_) & (truth <= tl.yhat_raw + lin.q_)
        )[ok]
    cov[f"rolling conformal, {adapt} adaptation"] = (
        (truth >= tl.lo) & (truth <= tl.hi)
    )[ok]
cov = pd.DataFrame({k: v.resample("15D").mean() for k, v in cov.items()})
print(cov.round(2))
# [/snippet:coverage]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for c in cov:
    ax.plot(cov.index, cov[c], "o-", ms=3, label=c)
ax.axhline(0.9, color="#D55E00", ls="--", lw=1)
ax.set_ylabel("coverage (15-day)")
ax.set_ylim(0.4, 1.02)
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()

# %%
# Example 10.5 -- SPC evaluation of the gas chromatograph
# [snippet:analyser]
rep = pss.validate.analyser_check(
    column.analyser.value, column.lab[~column.lab.gross_error]
)
pr = rep.pairs
# [/snippet:analyser]
fig, ax = plt.subplots(figsize=(6.4, 2.3))
ev = column.events[column.events.kind == "analyser drift"].iloc[0]
ax.axvspan(ev.start, ev.end, color="#E8ECF0")
ax.plot(pr.time, pr.d, ".", ms=3, color="#6B7785", label="difference")
ax.plot(pr.time, pr.ewma, lw=1.2, color="#0072B2", label="EWMA")
w = 3.0 * (rep.limits[1] - rep.bias) / 3.0 * np.sqrt(0.2 / 1.8)
ax.axhline(rep.bias + w, color="#0072B2", ls="--", lw=0.8)
ax.axhline(rep.bias - w, color="#0072B2", ls="--", lw=0.8)
ax.axhline(rep.limits[1], color="#D55E00", ls=":", lw=0.8)
ax.axhline(rep.limits[0], color="#D55E00", ls=":", lw=0.8)
al = pr[pr.alarm_ewma]
ax.plot(al.time, al.ewma, "o", ms=3, color="#D55E00", label="EWMA alarm")
ax.set_ylabel("analyser − lab [mol %]")
ax.legend(ncol=3, fontsize=8, loc="upper left")
plt.tight_layout()

# %%
# Table ``tbl-analyser``
pss.plotting.show_table(rep.summary().to_frame("value"), "10_validation/tbl-analyser")
