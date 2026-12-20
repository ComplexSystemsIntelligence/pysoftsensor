"""
Deployment: From Notebook to Plant
==================================

The computations and figures of the chapter *Deployment: From Notebook to Plant* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

import pysoftsensor as pss

pss.set_style()
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 110)
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]

# %%
# Example 12.1 -- one object from the notebook to the edge
# [snippet:s1]
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
folder = Path(tempfile.mkdtemp())
path = pss.deploy.save(sensor, folder / "dc-c4.joblib")
print(sorted(p.name for p in folder.iterdir()))
# [/snippet:s1]

# [snippet:replay]
runner = pss.deploy.OnlineRunner(pss.deploy.load(path))  # on the edge device
day = ops.process.loc["2026-05-03", INPUTS]
online = pd.DataFrame(
    [runner.step(t, row.to_dict()) for t, row in day.iterrows()]
).set_index("time")
batch = sensor.predict(ops.process.loc[:"2026-05-03 23:59", INPUTS]).loc["2026-05-03"]
diff = (online.yhat - batch.yhat).abs()  # identical after the warm-up
# [/snippet:replay]
pss.plotting.show_table(
    pd.Series(
        {
            "samples": len(online),
            "max |online − batch| [mol %]": diff.iloc[6:].max(),
            "estimates inside domain": online.inside.mean(),
        }
    ).to_frame("value"),
    "12_deployment/tbl-online-batch",
)

# %%
# A board of deployed models judged against the reproducibility of the laboratory
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

lab_ok = ops.lab[~ops.lab.gross_error]
s_R = 1.3 * float((column.lab.value - column.lab.true)[~column.lab.gross_error].std())
candidates = {
    "PLS, bias update": pss.simulate_operation(
        sensor, ops.process, ops.lab, adapt="bias"
    ).timeline.yhat,
    "PLS, no update": pss.simulate_operation(
        sensor, ops.process, ops.lab, adapt="none"
    ).timeline.yhat,
    "random forest": pss.SoftSensor(
        RandomForestRegressor(200, min_samples_leaf=5, random_state=0),
        INPUTS,
        window="30min",
    )
    .fit(dev.process, lab)
    .predict(ops.process)
    .yhat,
    "online analyser": ops.analyser.value,
}
# Example 12.2 -- ranking deployed models by the reproducibility of the laboratory
# [snippet:board]
board = pss.validate.ModelBoard(n_request=10, window=60)
R = pss.validate.reproducibility_limit(s_R)  # R = 2.8 s_R of the laboratory
for name in candidates:
    board.register(name, R)
for t, ref in lab_ok.set_index("sample_time").value.items():
    for name, est in candidates.items():
        e = est.asof(t)
        if np.isfinite(e):
            board.add(name, t, e, ref)
print(board.ranking())
# [/snippet:board]
rank = board.ranking()
pss.plotting.show_table(rank.astype(float).round(2), "12_deployment/tbl-board")

fig, ax = plt.subplots(figsize=(6.4, 2.6))
log = board.log
for (name, g), col in zip(
    log.groupby("model", sort=False), ["#0072B2", "#6B7785", "#009E73", "#D55E00"]
):
    g = g.set_index("time")
    ax.plot(g.index, g.indication.cumsum(), color=col, lw=1.2, label=name)
    req = g[g.request]
    ax.plot(
        req.index, g.indication.cumsum()[req.index], "o", ms=4, mfc="white", mec=col
    )
ax.set_ylabel("cumulative indications")
ax.legend(fontsize=8, loc="upper left")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
plt.tight_layout()
print(f"reproducibility limit R = {R:.3f} mol %")
