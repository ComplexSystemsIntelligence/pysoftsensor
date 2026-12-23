> The example builds a soft sensor for the butane content of the bottom product of the simulated Pannon Column debutanizer, replays four months of operation and prints the soft sensor card.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/quickstart.html

# Quick start

The example builds a soft sensor for the butane content of the bottom product of the simulated *Pannon Column* debutanizer, replays four months of operation and prints the soft sensor card. The data generator returns the true composition at every time step, so the estimate can be judged against the truth, not only against noisy laboratory results.

```python
import numpy as np
from sklearn.compose import TransformedTargetRegressor
import pysoftsensor as pss

data = pss.datasets.make_column()                   # 240 days, 5-minute historian
dev, ops = data.split("2026-05-01")                 # development / operation
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]

model = TransformedTargetRegressor(pss.models.PLSRegressor(),
                                   func=np.log, inverse_func=np.exp)
sensor = pss.SoftSensor(model, inputs=["T_tray6", "T_tray12", "T_bottom", "P_top"],
                        window="30min", name="DC-C4", target="C4_bottom", unit="mol %")
sensor.fit(dev.process, lab)

for adapt in ["none", "bias"]:
    run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt=adapt)
    print(adapt, run.summary(ops.truth["C4_bottom"], ops.truth["running"]).round(3).to_dict())

```

Output (abridged):

```text
none   RMSE=0.156  bias=-0.080  R2=0.923  EWMA alarms=160  outside domain=26 %
bias   RMSE=0.062  bias=-0.008  R2=0.988  EWMA alarms=47  outside domain=26 %

```

A feed change in the operation period shifts the relation between tray temperatures and composition. Without adaptation the estimate drifts away (bias −0.08 mol %, many EWMA alarms); the filtered bias update with every laboratory result removes most of the error. The applicability domain flags a quarter of the period as new operating conditions – a signal that the model should be retrained once enough new laboratory data have accumulated.

The full script is [examples/quickstart.py](https://github.com/ComplexSystemsIntelligence/pysoftsensor/blob/main/examples/quickstart.py); the book works through every step in detail.
