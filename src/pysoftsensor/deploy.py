"""Deployment helpers: saving, an online runner for edge devices, a REST service and ONNX export.

The same fitted :class:`~pysoftsensor.core.SoftSensor` object is used everywhere: in the
notebook where it was developed, in the replay of historical operation, on an edge computer
next to the process and behind a REST endpoint.  Keeping one object avoids the most common
deployment error – features computed differently online than in training.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from .adapt import BiasCorrector

__all__ = ["save", "load", "OnlineRunner", "make_api", "to_onnx"]


def save(sensor, path) -> Path:
    """Pickle a fitted sensor with joblib (and write its card next to it as JSON)."""
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sensor, path)
    try:
        sensor.card().to_json(path.with_suffix(".card.json"))
    except Exception:  # noqa: BLE001  (a card is optional)
        pass
    return path


def load(path):
    """Load a sensor saved with :func:`save`."""
    import joblib
    return joblib.load(path)


class OnlineRunner:
    """Run a fitted sensor sample by sample, as on an edge device.

    ``step(time, values)`` receives the newest values of the input tags (a dict), keeps a buffer
    long enough for the averaging window and the longest delay, and returns the estimate.
    ``lab(time_sampled, value)`` feeds a laboratory result back for the bias update.
    """

    def __init__(self, sensor, gain: float = 0.3, max_step: float | None = None):
        self.sensor = sensor
        self.bias = BiasCorrector(gain, max_step)
        horizon = pd.Timedelta(sensor.window) + max(
            [pd.Timedelta(v) for v in sensor.delays.values()] + [pd.Timedelta(0)])
        self.horizon = horizon + pd.Timedelta(sensor.window)
        self.buffer = deque()
        self.log = []

    def step(self, time, values: dict) -> dict:
        time = pd.Timestamp(time)
        self.buffer.append((time, values))
        while self.buffer and self.buffer[0][0] < time - self.horizon:
            self.buffer.popleft()
        df = pd.DataFrame([v for _, v in self.buffer], index=[t for t, _ in self.buffer])
        x = self.sensor.features_frame(df).iloc[[-1]]
        raw = float(self.sensor._raw(x)[0])
        inside = bool(self.sensor.domain_.score(x)["inside"].iloc[0])
        out = {"time": time, "yhat_raw": raw, "yhat": raw + self.bias.bias,
               "lo": raw + self.bias.bias - self.sensor.q_, "hi": raw + self.bias.bias + self.sensor.q_,
               "inside": inside}
        self.log.append(out)
        return out

    def lab(self, sample_time, value: float) -> float:
        """Bias update with a laboratory result taken at ``sample_time``."""
        t = pd.Timestamp(sample_time)
        past = [e for e in self.log if e["time"] <= t]
        if not past:
            return self.bias.bias
        return self.bias.update(value, past[-1]["yhat_raw"], t)

    def history(self) -> pd.DataFrame:
        return pd.DataFrame(self.log).set_index("time")


def make_api(sensor, title: str | None = None):  # pragma: no cover - optional dependency
    """A FastAPI application serving the sensor (``pip install pysoftsensor[deploy]``).

    Endpoints: ``GET /card`` – the soft sensor card; ``POST /predict`` – body
    ``{"rows": [{"time": ..., "<tag>": value, ...}, ...]}`` with the recent history of the inputs,
    returns the estimate at the last time stamp with its interval and applicability flag.
    """
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title=title or sensor.name)

    class Rows(BaseModel):
        rows: list[dict]

    @app.get("/card")
    def card():
        return sensor.card().to_dict()

    @app.post("/predict")
    def predict(body: Rows):
        df = pd.DataFrame(body.rows)
        df["time"] = pd.to_datetime(df["time"])
        out = sensor.predict(df.set_index("time")).iloc[-1]
        return {k: (None if (isinstance(v, float) and np.isnan(v)) else
                    (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)))
                for k, v in out.items()}

    return app


def to_onnx(sensor, path=None):  # pragma: no cover - optional dependency
    """Export the model part of the sensor to ONNX (needs ``skl2onnx``; scikit-learn models only)."""
    from skl2onnx import to_onnx as _to_onnx
    X = sensor.table_[sensor.inputs].to_numpy(np.float32)[:1]
    onx = _to_onnx(sensor.model_, X)
    if path:
        Path(path).write_bytes(onx.SerializeToString())
    return onx
