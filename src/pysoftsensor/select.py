"""Input selection and sensor placement.

Which measurements should a soft sensor use, and – when the instrumentation can still be
changed – where should new sensors go?  Ranking methods give a quick screening; wrapper
selection judges subsets by the cross-validated error of the actual model; greedy placement
chooses sensors that most reduce the estimation variance of the target under a Gaussian model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = ["vip", "rank_inputs", "ols_ranking", "forward_selection", "greedy_sensor_placement"]


def vip(pls: PLSRegression, feature_names=None) -> pd.Series:
    """Variable importance in projection (VIP) of a fitted PLS model.

    VIP_j = sqrt( p · Σ_a SSY_a · w_ja² / Σ_a SSY_a ), where SSY_a is the output variance
    explained by component *a* and w the normalised weights.  Inputs with VIP > 1 are
    usually considered important (Wold et al., 2001).
    """
    if hasattr(pls, "steps"):
        pls = pls.steps[-1][1]
    t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    p = w.shape[0]
    ssy = np.sum(t ** 2, axis=0) * np.sum(q ** 2, axis=0)
    wn = w / np.linalg.norm(w, axis=0, keepdims=True)
    v = np.sqrt(p * (wn ** 2 @ ssy) / ssy.sum())
    names = feature_names if feature_names is not None else [f"x{i}" for i in range(p)]
    return pd.Series(v, index=names, name="VIP").sort_values(ascending=False)


def rank_inputs(X: pd.DataFrame, y, method: str = "corr", n_components: int = 3,
                random_state: int = 0) -> pd.Series:
    """Rank candidate inputs by a filter criterion.

    ``method``: ``'corr'`` (absolute Pearson correlation), ``'spearman'``, ``'mi'`` (mutual
    information, captures nonlinear dependence), ``'vip'`` (PLS VIP scores) or ``'lasso'``
    (absolute standardised Lasso coefficients with a cross-validated penalty).
    """
    y = np.asarray(y, float)
    if method in ("corr", "spearman"):
        m = "pearson" if method == "corr" else "spearman"
        s = X.apply(lambda c: abs(pd.Series(c.to_numpy()).corr(pd.Series(y), method=m)))
    elif method == "mi":
        s = pd.Series(mutual_info_regression(X.to_numpy(), y, random_state=random_state),
                      index=X.columns)
    elif method == "vip":
        Z = StandardScaler().fit_transform(X)
        pls = PLSRegression(n_components=min(n_components, X.shape[1]), scale=False).fit(Z, y)
        s = vip(pls, X.columns)
    elif method == "lasso":
        Z = StandardScaler().fit_transform(X)
        las = LassoCV(cv=TimeSeriesSplit(5), random_state=random_state).fit(Z, y)
        s = pd.Series(np.abs(las.coef_), index=X.columns)
    else:
        raise ValueError(f"unknown method '{method}'")
    return s.sort_values(ascending=False).rename(method)


def forward_selection(X: pd.DataFrame, y, estimator=None, cv=None, max_features=None,
                      scoring: str = "neg_root_mean_squared_error", tol: float = 0.0):
    """Greedy forward (wrapper) selection with time-ordered cross-validation.

    In each round the input whose addition gives the lowest cross-validated error is added;
    the search stops when the improvement is below ``tol`` or ``max_features`` is reached.

    Returns
    -------
    selected : list
        Inputs in the order they were added.
    path : DataFrame
        The cross-validated error after each addition.
    """
    estimator = estimator or make_pipeline(StandardScaler(), PLSRegression(2))
    cv = cv or TimeSeriesSplit(5)
    max_features = max_features or X.shape[1]
    selected, path, best_prev = [], [], np.inf
    remaining = list(X.columns)
    while remaining and len(selected) < max_features:
        scores = {}
        for c in remaining:
            cols = selected + [c]
            est = clone(estimator)
            if hasattr(est, "steps") and isinstance(est.steps[-1][1], PLSRegression):
                est.steps[-1][1].n_components = min(est.steps[-1][1].n_components, len(cols))
            scores[c] = -cross_val_score(est, X[cols], y, cv=cv, scoring=scoring).mean()
        c_best = min(scores, key=scores.get)
        if best_prev - scores[c_best] <= tol and selected:
            break
        best_prev = scores[c_best]
        selected.append(c_best)
        remaining.remove(c_best)
        path.append((c_best, scores[c_best]))
    return selected, pd.DataFrame(path, columns=["added", "cv_error"])


def greedy_sensor_placement(cov: pd.DataFrame, target: str, k: int,
                            noise: dict | float = 0.0, candidates=None) -> pd.DataFrame:
    """Choose ``k`` sensors that most reduce the conditional variance of ``target``.

    Under a joint Gaussian model with covariance ``cov``, the variance of the target given
    the measured set S is ``σ²_t − Σ_tS (Σ_SS + R)⁻¹ Σ_St`` where R is the measurement-noise
    covariance.  The greedy algorithm adds, in each step, the candidate that lowers this
    variance most – a simple and effective heuristic for the (NP-hard) placement problem.

    Returns
    -------
    DataFrame
        The order of selection, the remaining target variance and the share explained.
    """
    names = [c for c in (candidates or cov.columns) if c != target]
    R = {c: (noise.get(c, 0.0) if isinstance(noise, dict) else noise) for c in names}
    var0 = float(cov.loc[target, target])
    chosen, rows = [], []
    for _ in range(min(k, len(names))):
        best, best_v = None, np.inf
        for c in names:
            if c in chosen:
                continue
            S = chosen + [c]
            Sss = cov.loc[S, S].to_numpy() + np.diag([R[s] for s in S])
            Sts = cov.loc[target, S].to_numpy()
            v = var0 - Sts @ np.linalg.solve(Sss, Sts)
            if v < best_v:
                best, best_v = c, v
        chosen.append(best)
        rows.append((best, best_v, 1 - best_v / var0))
    return pd.DataFrame(rows, columns=["sensor", "target_variance", "explained"]).rename_axis("step")


def ols_ranking(X: pd.DataFrame, y, max_terms: int | None = None) -> pd.DataFrame:
    """Orthogonal least squares (OLS) ranking of candidate explanatory variables.

    Forward selection with Gram–Schmidt orthogonalisation: at every step the candidate whose
    orthogonalised regressor explains most of the remaining variance of ``y`` (the largest
    *error reduction ratio*, ERR) is added.  Used for root-cause analysis of energy deviations
    by Kulcsár et al. (2014).  Returns the selected variables in order with their ERR and the
    cumulative explained variance.
    """
    Z = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    y = np.asarray(y, float) - np.mean(y)
    W = Z.to_numpy(float).copy()
    names = list(X.columns)
    chosen, rows = [], []
    sy = float(y @ y)
    basis = []
    for _ in range(min(max_terms or len(names), len(names))):
        best, best_err, best_w = None, -1.0, None
        for j, nm in enumerate(names):
            if nm in chosen:
                continue
            w = W[:, j].copy()
            for b in basis:
                w -= (b @ w) / (b @ b) * b
            ww = w @ w
            if ww < 1e-10 * len(w):
                continue
            err = (w @ y) ** 2 / (ww * sy)
            if err > best_err:
                best, best_err, best_w = nm, err, w
        if best is None:
            break
        chosen.append(best)
        basis.append(best_w)
        rows.append((best, best_err))
    out = pd.DataFrame(rows, columns=["variable", "ERR"]).set_index("variable")
    out["cumulative"] = out.ERR.cumsum()
    return out
