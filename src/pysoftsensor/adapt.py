"""Adaptation and maintenance of soft sensors.

Process drift is the rule, not the exception: catalysts age, heat exchangers foul, feeds
change.  Three levels of adaptation are common in industry, from the lightest to the heaviest:

1. **bias update** – shift the estimate by a filtered laboratory residual (cheap, robust,
   cannot fix a changed gain);
2. **recursive / moving-window re-estimation** – update the model parameters with the newest
   data (follows slow changes, can forget useful history or adapt to faults);
3. **retraining** – rebuild the model, triggered by a rule on monitoring statistics, with
   validation before release.

:class:`RetrainPolicy` turns monitoring alarms into retraining decisions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from .estimation import trace_limit

__all__ = ["BiasCorrector", "RLSRegressor", "MovingWindowRegressor", "RetrainPolicy"]


class BiasCorrector:
    """Exponentially filtered bias update.

    After every laboratory result: ``b ← b + gain · (y_lab − (ŷ + b))``, clipped to
    ``±max_step`` per update to protect against laboratory gross errors.  The corrected
    estimate is ŷ + b.
    """

    def __init__(self, gain: float = 0.3, max_step: float | None = None):
        self.gain = gain
        self.max_step = max_step
        self.bias = 0.0
        self.history = []

    def update(self, y_lab: float, yhat: float, time=None) -> float:
        step = self.gain * (y_lab - (yhat + self.bias))
        if self.max_step is not None:
            step = float(np.clip(step, -self.max_step, self.max_step))
        self.bias += step
        self.history.append((time, self.bias))
        return self.bias

    def correct(self, yhat):
        return np.asarray(yhat, float) + self.bias


class RLSRegressor(RegressorMixin, BaseEstimator):
    """Recursive least squares with exponential forgetting.

    θ_k = θ_{k−1} + K_k (y_k − φ_kᵀ θ_{k−1}),  K_k = P φ / (λ + φᵀ P φ),
    P_k = (P − K φᵀ P)/λ.  A forgetting factor λ < 1 discounts old data with an effective memory
    of about 1/(1 − λ) samples.  Inputs are scaled with the statistics of the initial fit.

    When the inputs carry no new information (constant operation), forgetting inflates P
    exponentially and the next informative sample spoils the model (wind-up).  Above
    ``max_trace`` the forgetting is therefore switched off (λ = 1): ``"auto"`` is ten times the
    trace of P after :meth:`fit`, a number sets the limit, ``None`` removes the protection.
    """

    def __init__(self, forgetting: float = 0.98, delta: float = 100.0, alpha: float = 1.0,
                 max_trace: float | str | None = "auto"):
        self.forgetting = forgetting
        self.delta = delta
        self.alpha = alpha
        self.max_trace = max_trace

    def fit(self, X, y):
        A = np.asarray(X, float)
        self.mu_, self.sd_ = A.mean(axis=0), A.std(axis=0) + 1e-12
        Phi = np.c_[np.ones(len(A)), (A - self.mu_) / self.sd_]
        y = np.asarray(y, float).ravel()
        reg = self.alpha * np.eye(Phi.shape[1])
        reg[0, 0] = 0.0
        self.theta_ = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)
        self.P_ = np.linalg.inv(Phi.T @ Phi + reg + 1.0 / self.delta * np.eye(Phi.shape[1]))
        self.max_trace_ = trace_limit(self.max_trace, self.P_)
        self.n_features_in_ = A.shape[1]
        return self

    def partial_fit(self, X, y):
        A = np.atleast_2d(np.asarray(X, float))
        for x, yk in zip(A, np.asarray(y, float).ravel()):
            phi = np.r_[1.0, (x - self.mu_) / self.sd_]
            Pphi = self.P_ @ phi
            lam = 1.0 if np.trace(self.P_) > self.max_trace_ else self.forgetting
            K = Pphi / (lam + phi @ Pphi)
            self.theta_ = self.theta_ + K * (yk - phi @ self.theta_)
            self.P_ = (self.P_ - np.outer(K, Pphi)) / lam
            self.P_ = 0.5 * (self.P_ + self.P_.T)
        return self

    def predict(self, X):
        A = np.atleast_2d(np.asarray(X, float))
        return np.c_[np.ones(len(A)), (A - self.mu_) / self.sd_] @ self.theta_


class MovingWindowRegressor(RegressorMixin, BaseEstimator):
    """Refit ``estimator`` on the newest ``window`` samples whenever :meth:`partial_fit` is called."""

    def __init__(self, estimator=None, window: int = 120):
        self.estimator = estimator
        self.window = window

    def fit(self, X, y):
        self.X_ = pd.DataFrame(X).reset_index(drop=True)
        self.y_ = pd.Series(np.asarray(y, float))
        return self._refit()

    def _refit(self):
        Xw, yw = self.X_.iloc[-self.window:], self.y_.iloc[-self.window:]
        self.estimator_ = clone(self.estimator).fit(Xw, yw)
        self.n_features_in_ = self.X_.shape[1]
        return self

    def partial_fit(self, X, y):
        X = pd.DataFrame(X, columns=self.X_.columns)
        self.X_ = pd.concat([self.X_, X], ignore_index=True)
        self.y_ = pd.concat([self.y_, pd.Series(np.asarray(y, float))], ignore_index=True)
        return self._refit()

    def predict(self, X):
        return self.estimator_.predict(pd.DataFrame(X, columns=self.X_.columns))


class RetrainPolicy:
    """Decide when to retrain from a stream of alarms.

    Retrain when at least ``min_alarms`` of the last ``window`` laboratory comparisons raised an
    alarm, provided that ``cooldown`` comparisons have passed since the last retraining and at
    least ``min_new`` new laboratory results are available.  The rule avoids retraining on a
    single gross error and gives each new model time to prove itself.
    """

    def __init__(self, min_alarms: int = 3, window: int = 6, cooldown: int = 15, min_new: int = 20):
        self.min_alarms = min_alarms
        self.window = window
        self.cooldown = cooldown
        self.min_new = min_new
        self.alarms = []
        self.since = 10 ** 9
        self.log = []

    def update(self, alarm: bool, n_new: int, time=None) -> bool:
        self.alarms = (self.alarms + [bool(alarm)])[-self.window:]
        self.since += 1
        go = (sum(self.alarms) >= self.min_alarms and self.since >= self.cooldown
              and n_new >= self.min_new)
        if go:
            self.since = 0
            self.alarms = []
            self.log.append(time)
        return go
