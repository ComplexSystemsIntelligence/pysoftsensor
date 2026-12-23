"""Recursive and constrained estimation of unmeasured inputs, parameters and states.

Many soft sensors estimate a quantity that enters a *known* model linearly – the inlet
concentrations of a blending tank, the duration of the activities of an assembly line, a
kinetic constant – rather than learning an input–output map from data.  The estimate is then
updated recursively as measurements arrive, and prior knowledge (bounds, balances) is imposed
as constraints:

* :class:`ConstrainedRLS` – recursive least squares with forgetting, whose estimate is projected
  onto linear equality and inequality constraints by a quadratic programme in the metric of the
  covariance matrix (Abonyi 2019, *Chemical Engineering Transactions* 76, 727–732);
* :class:`RandomWalkKalman` – Kalman filter for parameters that follow a random walk;
* :class:`MovingWindowLS` – least squares on a moving window, optionally with bounds;
* :class:`ExtendedKalmanFilter` – state and parameter estimation with a nonlinear model
  (numerical Jacobians), e.g. the semi-mechanistic melt index model;
* :func:`blending_regression` – turns outlet measurements of a well-mixed tank into the linear
  regression ``y(k) = φ(k−1)ᵀ u(k−1)`` in the unknown inlet properties.

All estimators share :meth:`run`, which processes a whole data set and returns the trajectory
of the estimates as a DataFrame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize

__all__ = ["ConstrainedRLS", "RandomWalkKalman", "MovingWindowLS", "ExtendedKalmanFilter",
           "blending_regression", "project"]


def project(theta, P, A_eq=None, b_eq=None, A_ub=None, b_ub=None, lb=None, ub=None):
    """Project an estimate onto linear constraints in the metric of ``P⁻¹``.

    Solves ``min (θc − θ)ᵀ P⁻¹ (θc − θ)`` subject to ``A_eq θc = b_eq``, ``A_ub θc ≤ b_ub`` and
    ``lb ≤ θc ≤ ub``.  Directions in which the estimate is uncertain (large ``P``) absorb most of
    the correction – the projection of the constrained Kalman filter and of constrained RLS.
    """
    theta = np.asarray(theta, float)
    n = theta.size
    lb = np.full(n, -np.inf) if lb is None else np.broadcast_to(np.asarray(lb, float), (n,))
    ub = np.full(n, np.inf) if ub is None else np.broadcast_to(np.asarray(ub, float), (n,))
    feasible = np.all(theta >= lb - 1e-12) and np.all(theta <= ub + 1e-12)
    if A_ub is not None:
        feasible &= bool(np.all(np.asarray(A_ub) @ theta <= np.asarray(b_ub) + 1e-12))
    if A_eq is not None:
        feasible &= bool(np.allclose(np.asarray(A_eq) @ theta, b_eq, atol=1e-10))
    if feasible:
        return theta.copy()
    W = np.linalg.pinv(P + 1e-12 * np.eye(n))
    W = 0.5 * (W + W.T)
    cons = []
    if A_eq is not None:
        Ae, be = np.atleast_2d(A_eq), np.atleast_1d(b_eq)
        cons.append({"type": "eq", "fun": lambda x: Ae @ x - be, "jac": lambda x: Ae})
    if A_ub is not None:
        Au, bu = np.atleast_2d(A_ub), np.atleast_1d(b_ub)
        cons.append({"type": "ineq", "fun": lambda x: bu - Au @ x, "jac": lambda x: -Au})
    bounds = [(None if not np.isfinite(a) else a, None if not np.isfinite(b) else b)
              for a, b in zip(lb, ub)]
    x0 = np.clip(theta, np.where(np.isfinite(lb), lb, -1e300), np.where(np.isfinite(ub), ub, 1e300))
    res = optimize.minimize(lambda x: (x - theta) @ W @ (x - theta), x0,
                            jac=lambda x: 2 * W @ (x - theta), bounds=bounds, constraints=cons,
                            method="SLSQP", options={"ftol": 1e-12, "maxiter": 200})
    return res.x


class _Recursive:
    names: list | None = None

    def _frame(self, rows, index):
        cols = self.names or [f"theta_{i}" for i in range(len(rows[0]))]
        return pd.DataFrame(np.asarray(rows), index=index, columns=cols)

    def run(self, Phi, y, index=None) -> pd.DataFrame:
        """Update with every row of ``Phi`` and ``y``; return the estimates after each update."""
        Phi = np.asarray(Phi, float)
        y = np.asarray(y, float)
        rows = []
        for phi, yk in zip(Phi, y):
            if np.isfinite(yk) and np.all(np.isfinite(phi)):
                self.update(phi, yk)
            rows.append(self.theta_.copy())
        return self._frame(rows, index if index is not None else np.arange(len(y)))


def trace_limit(max_trace, P0) -> float:
    """Trace of P above which recursive least squares stops forgetting (see ``max_trace``)."""
    if max_trace is None:
        return np.inf
    if isinstance(max_trace, str):
        if max_trace != "auto":
            raise ValueError("max_trace must be a number, 'auto' or None")
        return 10.0 * float(np.trace(P0))
    return float(max_trace)


class ConstrainedRLS(_Recursive):
    """Recursive least squares with forgetting and constraint projection (RLS-QP).

    Parameters
    ----------
    theta0 : array
        Initial estimate (e.g. nominal values).
    forgetting : float
        Forgetting factor λ (effective memory ≈ 1/(1 − λ) samples).
    P0 : float or array
        Initial covariance (scalar times identity or a matrix).
    lb, ub, A_eq, b_eq, A_ub, b_ub
        Prior knowledge as bounds, linear equalities and inequalities (see :func:`project`).
    max_trace : float, "auto" or None
        Safeguard against estimator wind-up: when the data carry too little excitation, the
        forgetting inflates ``P`` without bound; above ``max_trace`` the forgetting is switched
        off (λ = 1) until new information arrives.  ``"auto"`` is ten times the trace of the
        initial covariance.  The default is ``None``, no protection: the right limit depends on
        the units of the regressors and on ``P0``, and a limit that is too low slows the
        tracking.  Set one if the regressors may stay constant for long.
    names : list of str, optional
        Names of the estimated quantities (columns of :meth:`run`).
    """

    def __init__(self, theta0, forgetting=0.98, P0=100.0, lb=None, ub=None, A_eq=None, b_eq=None,
                 A_ub=None, b_ub=None, max_trace=None, names=None):
        self.theta_ = np.asarray(theta0, float).copy()
        n = self.theta_.size
        self.P_ = np.eye(n) * P0 if np.isscalar(P0) else np.asarray(P0, float).copy()
        self.forgetting = forgetting
        self.lb, self.ub, self.A_eq, self.b_eq, self.A_ub, self.b_ub = lb, ub, A_eq, b_eq, A_ub, b_ub
        self.max_trace = max_trace
        self.max_trace_ = trace_limit(max_trace, self.P_)
        self.names = names
        self.constrained = any(v is not None for v in (lb, ub, A_eq, A_ub))
        self.trace_ = []

    def update(self, phi, y):
        phi = np.asarray(phi, float)
        lam = 1.0 if np.trace(self.P_) > self.max_trace_ else self.forgetting
        Pphi = self.P_ @ phi
        K = Pphi / (lam + phi @ Pphi)
        self.theta_ = self.theta_ + K * (y - phi @ self.theta_)
        self.P_ = (self.P_ - np.outer(K, Pphi)) / lam
        self.P_ = 0.5 * (self.P_ + self.P_.T)
        if self.constrained:
            self.theta_ = project(self.theta_, self.P_, self.A_eq, self.b_eq, self.A_ub, self.b_ub,
                                  self.lb, self.ub)
        self.trace_.append(np.trace(self.P_))
        return self.theta_


class RandomWalkKalman(_Recursive):
    """Kalman filter for parameters that follow a random walk: θ_k = θ_{k−1} + w, y = φᵀθ + v.

    ``Q`` (scalar or vector of variances per parameter) sets how fast the parameters may move,
    ``R`` the measurement noise variance.  Bounds are imposed by projection, as in
    :class:`ConstrainedRLS`.
    """

    def __init__(self, theta0, Q=1e-4, R=1e-2, P0=1.0, lb=None, ub=None, names=None):
        self.theta_ = np.asarray(theta0, float).copy()
        n = self.theta_.size
        self.P_ = np.eye(n) * P0
        self.Q = np.diag(np.broadcast_to(np.asarray(Q, float), (n,)))
        self.R = float(R)
        self.lb, self.ub = lb, ub
        self.names = names

    def update(self, phi, y):
        phi = np.asarray(phi, float)
        self.P_ = self.P_ + self.Q
        S = phi @ self.P_ @ phi + self.R
        K = self.P_ @ phi / S
        self.theta_ = self.theta_ + K * (y - phi @ self.theta_)
        self.P_ = self.P_ - np.outer(K, phi @ self.P_)
        if self.lb is not None or self.ub is not None:
            self.theta_ = project(self.theta_, self.P_, lb=self.lb, ub=self.ub)
        return self.theta_


class MovingWindowLS(_Recursive):
    """Least squares on the most recent ``window`` samples, optionally within bounds."""

    def __init__(self, theta0, window=50, lb=None, ub=None, names=None):
        self.theta_ = np.asarray(theta0, float).copy()
        self.window = window
        self.lb, self.ub = lb, ub
        self.names = names
        self._Phi, self._y = [], []

    def update(self, phi, y):
        self._Phi.append(np.asarray(phi, float))
        self._y.append(float(y))
        self._Phi, self._y = self._Phi[-self.window:], self._y[-self.window:]
        A, b = np.asarray(self._Phi), np.asarray(self._y)
        if len(b) < A.shape[1]:
            return self.theta_
        n = A.shape[1]
        lb = -np.inf if self.lb is None else self.lb
        ub = np.inf if self.ub is None else self.ub
        res = optimize.lsq_linear(A, b, bounds=(np.broadcast_to(lb, (n,)), np.broadcast_to(ub, (n,))))
        self.theta_ = res.x
        return self.theta_


class ExtendedKalmanFilter:
    """Extended Kalman filter with numerical Jacobians.

    ``f(x, u)`` returns the next state, ``h(x, u)`` the measurement vector.  Measurements may
    be missing (``NaN``): the filter then only predicts.  Typical use in this package: the
    state contains a model output (log melt index of the reactor bed) and an unknown parameter
    (kinetic constant) modelled as a random walk – the semi-mechanistic state estimation of
    Feil et al. (2004).
    """

    def __init__(self, f, h, x0, P0, Q, R, names=None, eps=1e-6):
        self.f, self.h = f, h
        self.x_ = np.asarray(x0, float).copy()
        n = self.x_.size
        self.P_ = np.asarray(P0, float) if np.ndim(P0) == 2 else np.diag(np.broadcast_to(P0, (n,)))
        self.Q = np.asarray(Q, float) if np.ndim(Q) == 2 else np.diag(np.broadcast_to(Q, (n,)))
        self.R = np.atleast_2d(np.asarray(R, float)) if np.ndim(R) else np.array([[float(R)]])
        self.names = names
        self.eps = eps

    def _jac(self, fun, x, u):
        f0 = np.atleast_1d(fun(x, u))
        J = np.empty((f0.size, x.size))
        for i in range(x.size):
            dx = np.zeros_like(x)
            dx[i] = self.eps * max(1.0, abs(x[i]))
            J[:, i] = (np.atleast_1d(fun(x + dx, u)) - f0) / dx[i]
        return f0, J

    def step(self, u, z=None):
        """One prediction (with input ``u``) and, if ``z`` is given and finite, one correction."""
        x, F = self._jac(self.f, self.x_, u)
        self.P_ = F @ self.P_ @ F.T + self.Q
        self.x_ = x
        if z is not None and np.all(np.isfinite(np.atleast_1d(z))):
            hx, H = self._jac(self.h, self.x_, u)
            S = H @ self.P_ @ H.T + self.R
            K = self.P_ @ H.T @ np.linalg.inv(S)
            self.x_ = self.x_ + K @ (np.atleast_1d(z) - hx)
            self.P_ = (np.eye(self.x_.size) - K @ H) @ self.P_
        return self.x_

    def run(self, U, Z, index=None) -> pd.DataFrame:
        rows, sd = [], []
        for u, z in zip(U, Z):
            self.step(u, z)
            rows.append(self.x_.copy())
            sd.append(np.sqrt(np.diag(self.P_)))
        cols = self.names or [f"x{i}" for i in range(self.x_.size)]
        out = pd.DataFrame(rows, columns=cols, index=index)
        for c, s in zip(cols, np.asarray(sd).T):
            out[c + "_sd"] = s
        return out


def blending_regression(outlet, flows, volume=1.0, dt=1.0):
    """Regression form of a well-mixed tank for inlet-property estimation.

    With constant volume ``V`` and inlet flows ``q_i`` (columns of ``flows``) the outlet property
    obeys ``V dx/dt = Σ q_i (u_i − x)``.  For inputs constant over a sampling interval the
    discrete model is exact: ``x(k) = a x(k−1) + (1 − a) Σ q_i u_i / q`` with
    ``a = exp(−q Δt / V)``, ``q = Σ q_i``.  Rearranged, ``y(k) = φ(k−1)ᵀ u`` with
    ``y(k) = q (x(k) − a x(k−1)) / (1 − a)`` and ``φ = q_i``.

    Returns ``(Phi, y)`` aligned so that row ``k`` relates the flows of interval ``k−1`` to the
    outlet measured at ``k``; the first row is ``NaN``.
    """
    x = np.asarray(outlet, float)
    Q = np.asarray(flows, float)
    q = Q.sum(axis=1)
    a = np.exp(-q * dt / volume)
    y = np.full(len(x), np.nan)
    y[1:] = q[:-1] * (x[1:] - a[:-1] * x[:-1]) / (1 - a[:-1])
    Phi = np.full_like(Q, np.nan)
    Phi[1:] = Q[:-1]
    return Phi, y
