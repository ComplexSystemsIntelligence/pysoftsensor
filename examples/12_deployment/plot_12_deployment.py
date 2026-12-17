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
# [snippet:s1]
model = TransformedTargetRegressor(pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp)
sensor = pss.SoftSensor(model, INPUTS, window="30min", name="DC-C4", target="C4_bottom",
                        unit="mol %").fit(dev.process, lab)
folder = Path(tempfile.mkdtemp())
path = pss.deploy.save(sensor, folder / "dc-c4.joblib")
print(sorted(p.name for p in folder.iterdir()))
# [/snippet:s1]

# %%
# Table ``tbl-online-batch``
runner = pss.deploy.OnlineRunner(pss.deploy.load(path))
day = ops.process.loc["2026-05-03", INPUTS]
online = pd.DataFrame([runner.step(t, row.to_dict()) for t, row in day.iterrows()]).set_index("time")
batch = sensor.predict(ops.process.loc[:"2026-05-03 23:59", INPUTS]).loc["2026-05-03"]
diff = (online.yhat - batch.yhat).abs()
pss.plotting.show_table(pd.Series({"samples": len(online), "max |online − batch| [mol %]": diff.iloc[6:].max(),
           "estimates inside domain": online.inside.mean()}).to_frame("value"), '12_deployment/tbl-online-batch')
