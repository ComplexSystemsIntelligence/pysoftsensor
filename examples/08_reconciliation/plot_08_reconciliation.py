"""
Data Reconciliation and Data Fusion
===================================

The computations and figures of the chapter *Data Reconciliation and Data Fusion* of the book, in the order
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
from sklearn.pipeline import make_pipeline

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
print(pd.set_option("display.width", 110))

# %%
# Example 8.1 -- reconciling a mixer-splitter network with a biased meter
# [snippet:network]
streams = ["F1", "F2", "F3", "F4", "F5"]
A = pss.reconcile.unit_balance_matrix(
    streams, {"mixer": (["F1", "F2"], ["F3"]), "splitter": (["F3"], ["F4", "F5"])}
)
rng = np.random.default_rng(1)
hours = pd.date_range("2026-01-01", periods=200, freq="h")
F1 = 40 + 2 * np.sin(np.arange(200) / 15) + rng.normal(0, 0.3, 200)
F2 = 25 + rng.normal(0, 0.3, 200)
F3 = F1 + F2
F4 = 0.55 * F3
true = pd.DataFrame(
    {"F1": F1, "F2": F2, "F3": F3, "F4": F4, "F5": F3 - F4}, index=hours
)
sigma = pd.Series({"F1": 0.4, "F2": 0.3, "F3": 0.6, "F4": 0.4, "F5": 0.4})
meas = true + rng.normal(0, 1, true.shape) * sigma.to_numpy()
meas.loc[hours[100] :, "F3"] *= 1.04
dr = pss.reconcile.DataReconciler(A, sigma)
rec, tests = dr.transform(meas), dr.tests(meas)
# [/snippet:network]
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.1), sharex=True)
ax[0].plot(hours, meas.F3, lw=0.8, color="#6B7785", label="measured F3")
ax[0].plot(hours, rec.F3, lw=1.0, color="#0072B2", label="reconciled F3")
ax[0].plot(hours, true.F3, lw=1.0, color="#1F2933", ls="--", label="true F3")
ax[0].set_ylabel("flow [t/h]")
ax[0].legend(ncol=3, fontsize=8, loc="upper left")
ax[1].semilogy(hours, tests.p_value, lw=0.8)
ax[1].axhline(0.05, color="#D55E00", ls="--", lw=1)
ax[1].set_ylabel("global test p")
plt.tight_layout()

# %%
# Table ``tbl-gross-error``
before, after = tests.iloc[:100], tests.iloc[100:]
pss.plotting.show_table(
    pd.DataFrame(
        {
            "global test rejects": [
                before.gross_error.mean(),
                after.gross_error.mean(),
            ],
            "most frequent suspect": [
                before.suspect[before.gross_error].mode().iat[0]
                if before.gross_error.any()
                else "–",
                after.suspect[after.gross_error].mode().iat[0],
            ],
        },
        index=["hours 0–99 (no bias)", "hours 100–199 (F3 biased)"],
    ).round(2),
    "08_reconciliation/tbl-gross-error",
)

# %%
# Example 8.2 -- fusing the analyser and the soft sensor of the column
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(model, ["T_tray6", "T_tray12", "T_bottom", "P_top"]).fit(
    dev.process, lab
)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
idx = run.timeline.index
truth = ops.truth.C4_bottom.where(ops.truth.running)
ss = run.timeline.yhat
gc = ops.analyser.value.reindex(idx, method="pad", limit=6)
L = ops.lab.dropna(subset=["value"]).set_index("sample_time")


# [snippet:fusion]
def lab_var(est):
    return np.nanvar(est.reindex(L.index, method="pad") - L.value)


def fuse(a, b):
    va, vb = lab_var(a), lab_var(b)
    return pd.Series(np.where(a.notna(), (vb * a + va * b) / (va + vb), b), index=idx)


# [/snippet:fusion]

# analyser with its own bias update from the laboratory
bias, steps = 0.0, [(idx[0], 0.0)]
for _, r in ops.lab.dropna(subset=["value"]).sort_values("result_time").iterrows():
    g = gc.asof(r.sample_time)
    if np.isnan(g) or abs(r.value - (g + bias)) > 0.5:
        continue
    bias += 0.3 * (r.value - (g + bias))
    steps.append((r.result_time, bias))
bs = pd.Series(dict(steps)).sort_index()
gc_corr = gc + bs[~bs.index.duplicated(keep="last")].reindex(idx, method="pad").fillna(
    0.0
)
rows = {}
for name, est in [
    ("analyser (raw)", gc),
    ("analyser (bias-corrected)", gc_corr),
    ("soft sensor", ss),
    ("fused: raw analyser + soft sensor", fuse(gc, ss)),
    ("fused: corrected analyser + soft sensor", fuse(gc_corr, ss)),
]:
    m = pss.validate.metrics(truth, est)
    rows[name] = {"RMSE": m["RMSE"], "bias": m["bias"], "available": est.notna().mean()}
pss.plotting.show_table(pd.DataFrame(rows).T.round(3), "08_reconciliation/tbl-fusion")

# %%
# Example 8.3 -- fusing spectra and process variables
# [snippet:blocks]
sp = pss.datasets.make_spectra()
X, Pp = sp.meta["spectra"], sp.process
y, tr = sp.lab.value.to_numpy(), sp.lab.true.to_numpy()
n = len(y) // 2


def test(model, data):
    model.fit(data.iloc[:n], y[:n])
    return pss.validate.metrics(tr[n:], model.predict(data.iloc[n:]))["RMSE"]


Xs = pd.DataFrame(pss.prep.SNV().transform(X), index=X.index, columns=X.columns)
scale = (
    (Pp - Pp.iloc[:n].mean())
    / Pp.iloc[:n].std()
    * 0.05
    * np.sqrt(X.shape[1] / Pp.shape[1])
)
low = pd.concat([Xs, scale], axis=1)
spec_model = make_pipeline(
    pss.prep.SNV(), pss.models.PLSRegressor(max_components=12)
).fit(X.iloc[:n], y[:n])
scores = pd.DataFrame(
    spec_model[-1].transform(spec_model[0].transform(X)), index=X.index
)
scores.columns = [f"t{i + 1}" for i in scores.columns]
mid = pd.concat([scores, Pp], axis=1)
# [/snippet:blocks]
pss.plotting.show_table(
    pd.Series(
        {
            "spectra (SNV + PLS)": test(
                make_pipeline(
                    pss.prep.SNV(), pss.models.PLSRegressor(max_components=12)
                ),
                X,
            ),
            "process variables (PLS)": test(pss.models.PLSRegressor(), Pp),
            "low-level fusion (concatenated, block-scaled)": test(
                pss.models.PLSRegressor(max_components=12), low
            ),
            "mid-level fusion (spectral scores + process)": test(
                pss.models.PLSRegressor(), mid
            ),
        },
        name="RMSE",
    )
    .round(3)
    .to_frame(),
    "08_reconciliation/tbl-spectral-fusion",
)
