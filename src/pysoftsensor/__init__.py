"""pysoftsensor – soft sensor development and operation in Python.

Companion package of the open textbook *Soft Sensors in Practice: A Lifecycle Methodology
with Python* (Abonyi, Kummer, Hanzelik; University of Pannonia, 2026).

The package covers the whole lifecycle of a soft sensor (inferential sensor, virtual
analyser): data preparation and alignment of laboratory results, input selection, model
families (PLS, locally weighted and just-in-time models, hybrid and additive models), data
reconciliation, validation with time-aware splits and conformal intervals, explanation,
deployment, monitoring, adaptation and lifecycle records.  It builds on NumPy, pandas, SciPy
and scikit-learn; every model is a scikit-learn estimator.

Example::

    import pysoftsensor as pss
    data = pss.datasets.make_column()                 # simulated debutanizer with known truth
    dev, ops = data.split("2026-05-01")
    sensor = pss.SoftSensor(pss.models.PLSRegressor(), inputs=["T_tray6", "T_tray12",
                            "T_bottom", "P_top", "F_feed", "F_reflux"], window="30min")
    sensor.fit(dev.process, dev.lab)
    run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
    run.summary(ops.truth["C4_bottom"])
"""
from __future__ import annotations

from . import (
               adapt,
               datasets,
               deploy,
               estimation,
               explain,
               lifecycle,
               models,
               monitor,
               plotting,
               prep,
               reconcile,
               select,
               validate,
)
from .core import OperationResult, SoftSensor, simulate_operation
from .lifecycle import ModelRegistry, SoftSensorCard
from .plotting import set_style

__version__ = "1.0.0"
__all__ = ["SoftSensor", "simulate_operation", "OperationResult", "SoftSensorCard",
           "ModelRegistry", "set_style", "datasets", "prep", "select", "models", "reconcile",
           "validate", "explain", "monitor", "adapt", "estimation", "lifecycle", "deploy", "plotting",
           "__version__"]
