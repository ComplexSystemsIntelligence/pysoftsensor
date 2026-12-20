"""Soft sensor model families with a scikit-learn interface.

Every class here is a regular scikit-learn estimator (``fit`` / ``predict``, ``get_params``),
so it can be placed in pipelines, cross-validated and saved with joblib.

* :class:`PLSRegressor` – partial least squares with scaling and a cross-validated number of
  latent variables, the work-horse of industrial soft sensors.
* :class:`LWPLS` – locally weighted PLS: a new PLS model for every query, weighting the
  training samples by their similarity to the query.
* :class:`JITRegressor` – just-in-time (lazy) learning with any local model.
* :class:`HybridRegressor` – a first-principles model corrected by a data-driven model
  (additive, multiplicative or in logarithmic space).
* :class:`SplineGAM` – a generalised additive model with spline shape functions, an
  interpretable nonlinear model whose per-input effects can be plotted and checked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

__all__ = ["PLSRegressor", "LWPLS", "JITRegressor", "HybridRegressor", "SplineGAM", "logged"]


def logged(model):
    """Wrap a regressor so that it is fitted on ln(y) and predicts in the original units.

    For positive targets that span orders of magnitude (impurity compositions, melt index), a
    model of the logarithm often matches the physics and guarantees positive estimates.
    """
    from sklearn.compose import TransformedTargetRegressor

    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def _names(X):
    return list(X.columns) if hasattr(X, "columns") else [f"x{i}" for i in range(np.shape(X)[1])]


class PLSRegressor(RegressorMixin, BaseEstimator):
    """PLS regression with autoscaling and an optional cross-validated number of components.

    Parameters
    ----------
    n_components : int or 'cv'
        Number of latent variables, or ``'cv'`` to choose it by time-ordered cross-validation
        up to ``max_components`` (the one-standard-error rule picks the smallest model within
        one standard error of the best).
    max_components : int
        Upper limit when ``n_components='cv'``.
    cv : int or splitter
        Cross-validation for the choice (default: 5 forward-chaining folds).
    """

    def __init__(self, n_components="cv", max_components: int = 10, cv=5):
        self.n_components = n_components
        self.max_components = max_components
        self.cv = cv

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        self.feature_names_in_ = None
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.y_mean_, self.y_std_ = y.mean(), y.std() or 1.0
        yz = (y - self.y_mean_) / self.y_std_
        if self.n_components == "cv":
            cv = TimeSeriesSplit(self.cv) if isinstance(self.cv, int) else self.cv
            kmax = int(min(self.max_components, X.shape[1], len(y) // 3))
            res = []
            for a in range(1, kmax + 1):
                s = -cross_val_score(PLSRegression(a, scale=False), Z, yz, cv=cv,
                                     scoring="neg_root_mean_squared_error")
                res.append((a, s.mean(), s.std() / np.sqrt(len(s))))
            self.cv_curve_ = pd.DataFrame(res, columns=["n_components", "rmse", "se"]).set_index(
                "n_components") * self.y_std_
            best = self.cv_curve_["rmse"].idxmin()
            limit = self.cv_curve_.loc[best, "rmse"] + self.cv_curve_.loc[best, "se"]
            self.n_components_ = int(self.cv_curve_.index[self.cv_curve_["rmse"] <= limit].min())
        else:
            self.n_components_ = int(min(self.n_components, X.shape[1]))
        self.pls_ = PLSRegression(self.n_components_, scale=False).fit(Z, yz)
        # coefficients in original units: y = intercept + X @ coef
        b = self.pls_.coef_.ravel() * self.y_std_ / self.scaler_.scale_
        self.coef_ = b
        self.intercept_ = self.y_mean_ - self.scaler_.mean_ @ b
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "pls_")
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def transform(self, X):
        """Latent variable scores of ``X``."""
        return self.pls_.transform(self.scaler_.transform(np.asarray(X, float)))


class LWPLS(RegressorMixin, BaseEstimator):
    """Locally weighted PLS (LW-PLS).

    For every query x_q the training samples get the weight
    ``ω_i = exp(−d_i / (φ · σ_d))`` where d_i is the Euclidean distance in the autoscaled
    input space and σ_d its standard deviation; a weighted PLS model with ``n_components``
    latent variables is then built around the query.  Small φ gives very local models
    (flexible, noisy), large φ approaches global PLS.  The algorithm follows Kim et al.
    (2011, *Int. J. Pharm.* 421, 269–274).
    """

    def __init__(self, n_components: int = 3, phi: float = 1.0):
        self.n_components = n_components
        self.phi = phi

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(np.asarray(X, float))
        self.X_ = self.scaler_.transform(np.asarray(X, float))
        self.y_ = np.asarray(y, float).ravel()
        self.n_features_in_ = self.X_.shape[1]
        return self

    def _predict_one(self, xq):
        X, y = self.X_, self.y_
        d = np.sqrt(((X - xq) ** 2).sum(axis=1))
        w = np.exp(-d / (self.phi * (d.std() or 1.0)))
        sw = w.sum()
        xm = w @ X / sw
        ym = w @ y / sw
        Xc, yc, xqc = X - xm, y - ym, xq - xm
        yhat = ym
        for _ in range(min(self.n_components, X.shape[1])):
            wv = Xc.T @ (w * yc)
            nrm = np.linalg.norm(wv)
            if nrm < 1e-12:
                break
            wv /= nrm
            t = Xc @ wv
            tw = (w * t) @ t
            p = Xc.T @ (w * t) / tw
            q = (w * yc) @ t / tw
            tq = xqc @ wv
            yhat += tq * q
            Xc = Xc - np.outer(t, p)
            yc = yc - t * q
            xqc = xqc - tq * p
        return yhat

    def predict(self, X):
        check_is_fitted(self, "X_")
        Q = self.scaler_.transform(np.asarray(X, float))
        return np.array([self._predict_one(q) for q in Q])


class JITRegressor(RegressorMixin, BaseEstimator):
    """Just-in-time learning: fit a local model on the ``k`` nearest training samples.

    The database can be extended online with :meth:`partial_fit` as new laboratory results
    arrive – this is why JIT models adapt naturally to slow process changes.
    """

    def __init__(self, k: int = 50, estimator=None, recency_weight: float = 0.0):
        self.k = k
        self.estimator = estimator
        self.recency_weight = recency_weight

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(np.asarray(X, float))
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y, float).ravel()
        self.n_features_in_ = self.X_.shape[1]
        return self

    def partial_fit(self, X, y):
        """Append new samples to the database (the scaler is kept)."""
        if not hasattr(self, "X_"):
            return self.fit(X, y)
        self.X_ = np.vstack([self.X_, np.asarray(X, float)])
        self.y_ = np.r_[self.y_, np.asarray(y, float).ravel()]
        return self

    def predict(self, X):
        check_is_fitted(self, "X_")
        base = self.estimator or RidgeCV(alphas=np.logspace(-3, 3, 13))
        Z = self.scaler_.transform(self.X_)
        Q = self.scaler_.transform(np.asarray(X, float))
        # recency: older samples look farther away
        age = (len(Z) - 1 - np.arange(len(Z))) / max(len(Z) - 1, 1)
        k = min(self.k, len(Z))
        out = np.empty(len(Q))
        for i, q in enumerate(Q):
            d = np.sqrt(((Z - q) ** 2).sum(axis=1)) + self.recency_weight * age
            nb = np.argpartition(d, k - 1)[:k]
            m = clone(base).fit(Z[nb], self.y_[nb])
            out[i] = m.predict(q[None, :])[0]
        return out


class HybridRegressor(RegressorMixin, BaseEstimator):
    """First-principles model + data-driven correction.

    Parameters
    ----------
    first_principles : callable
        ``f(X) -> y0``: the mechanistic prediction from the inputs (a DataFrame is passed when
        the model is fitted on a DataFrame, so column names can be used).
    residual : estimator
        Data-driven model of the correction (default: ridge regression).
    mode : {'additive', 'multiplicative', 'log'}
        ``y = f + g``, ``y = f · (1 + g)`` or ``ln y = ln f + g``.
    correction_inputs : list, optional
        Columns used by the residual model (default: all).
    """

    def __init__(self, first_principles=None, residual=None, mode: str = "additive",
                 correction_inputs=None):
        self.first_principles = first_principles
        self.residual = residual
        self.mode = mode
        self.correction_inputs = correction_inputs

    def _f(self, X):
        return np.asarray(self.first_principles(X), float).ravel()

    def _Xc(self, X):
        if self.correction_inputs is None:
            return np.asarray(X, float)
        return np.asarray(pd.DataFrame(X)[self.correction_inputs], float)

    def fit(self, X, y):
        y = np.asarray(y, float).ravel()
        f = self._f(X)
        if self.mode == "additive":
            r = y - f
        elif self.mode == "multiplicative":
            r = y / f - 1.0
        elif self.mode == "log":
            r = np.log(y) - np.log(f)
        else:
            raise ValueError("mode must be 'additive', 'multiplicative' or 'log'")
        self.residual_ = clone(self.residual if self.residual is not None else Ridge(1.0))
        self.residual_.fit(self._Xc(X), r)
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "residual_")
        f, g = self._f(X), self.residual_.predict(self._Xc(X))
        if self.mode == "additive":
            return f + g
        if self.mode == "multiplicative":
            return f * (1.0 + g)
        return np.exp(np.log(f) + g)

    def first_principles_predict(self, X):
        """The uncorrected mechanistic prediction."""
        return self._f(X)


class SplineGAM(RegressorMixin, BaseEstimator):
    """Generalised additive model: y = b + Σ_j s_j(x_j) with cubic B-spline shape functions.

    Each shape function is a penalised (ridge) combination of B-splines (the penalty is chosen by
    efficient leave-one-out cross-validation when ``alpha='cv'``), so the model captures
    smooth nonlinear effects while every input's contribution can still be plotted – the kind of
    transparency operators and process engineers ask for.  :meth:`shape_functions` returns the
    curves.
    """

    def __init__(self, n_knots: int = 5, degree: int = 3, alpha="cv"):
        self.n_knots = n_knots
        self.degree = degree
        self.alpha = alpha

    def fit(self, X, y):
        self.feature_names_in_ = np.array(_names(X))
        A = np.asarray(X, float)
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=self.degree,
                                         extrapolation="linear").fit(A)
        B = self.spline_.transform(A)
        self.B_mean_ = B.mean(axis=0)
        yy = np.asarray(y, float).ravel()
        if self.alpha == "cv":
            self.ridge_ = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit(B - self.B_mean_, yy)
        else:
            self.ridge_ = Ridge(alpha=self.alpha).fit(B - self.B_mean_, yy)
        self.n_features_in_ = A.shape[1]
        self.x_range_ = np.c_[A.min(axis=0), A.max(axis=0)]
        return self

    def predict(self, X):
        check_is_fitted(self, "ridge_")
        return self.ridge_.predict(self.spline_.transform(np.asarray(X, float)) - self.B_mean_)

    def contributions(self, X) -> pd.DataFrame:
        """Additive contribution s_j(x_j) of each input for every row of ``X``."""
        A = np.asarray(X, float)
        B = self.spline_.transform(A) - self.B_mean_
        nb = B.shape[1] // A.shape[1]
        coef = self.ridge_.coef_
        out = {n: B[:, j * nb:(j + 1) * nb] @ coef[j * nb:(j + 1) * nb]
               for j, n in enumerate(self.feature_names_in_)}
        return pd.DataFrame(out, index=getattr(X, "index", None))

    def shape_functions(self, n: int = 100) -> dict:
        """Shape function of every input on a grid over its training range."""
        out = {}
        mid = self.x_range_.mean(axis=1)
        for j, name in enumerate(self.feature_names_in_):
            grid = np.linspace(*self.x_range_[j], n)
            A = np.tile(mid, (n, 1))
            A[:, j] = grid
            out[name] = pd.Series(self.contributions(A)[name].to_numpy(), index=grid, name=name)
        return out
