"""
Quick start
===========

A butane soft sensor for the Pannon Column debutanizer, from data to operation.

Run:  python examples/quickstart.py
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor

import pysoftsensor as pss

# 1. data: simulated debutanizer with known truth; four months for development, four for operation
data = pss.datasets.make_column()
dev, ops = data.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]       # drop gross laboratory errors

# 2. the sensor: tray temperatures and pressure, 30-minute averages, PLS on ln(C4)
model = TransformedTargetRegressor(pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp)
sensor = pss.SoftSensor(model, inputs=["T_tray6", "T_tray12", "T_bottom", "P_top"],
                        window="30min",
                        name="DC-C4", target="C4_bottom", unit="mol %")
sensor.fit(dev.process, lab)
print(sensor)
print("90 % interval half-width:", round(sensor.q_, 3), "mol %")

# 3. replay four months of operation with and without the bias update
for adapt in ["none", "bias"]:
    run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt=adapt)
    s = run.summary(ops.truth["C4_bottom"], ops.truth["running"])
    print(f"{adapt:5s}  RMSE={s['RMSE']:.3f}  bias={s['bias']:+.3f}  R2={s['R2']:.3f}  "
          f"EWMA alarms={int(s['alarms'])}  outside domain={s['outside_domain_%']:.0f} %")

# 4. the data sheet of the released version
card = sensor.card(purpose="Butane in stabilised gasoline between laboratory samples",
                   owner="Process control team")
print(card.to_markdown())
