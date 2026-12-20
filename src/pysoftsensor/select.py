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

__all__ = ["vip", "rank_inputs", "ols_ranking", "forward_selection", "stability_selection",
           "conditional_variance", "greedy_sensor_placement", "pareto_sensor_placement"]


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


def conditional_variance(cov: pd.DataFrame, target: str, sensors, noise: dict | float = 0.0) -> float:
    """Variance of the best linear estimate error of ``target`` from the measured ``sensors``.

    ``σ²_t − Σ_tS (Σ_SS + R)⁻¹ Σ_St`` under a joint Gaussian model with covariance ``cov`` and
    independent measurement noise with variances ``noise`` (a dict per sensor or one number).
    """
    S = list(sensors)
    var0 = float(cov.loc[target, target])
    if not S:
        return var0
    R = np.diag([(noise.get(c, 0.0) if isinstance(noise, dict) else noise) for c in S])
    Sss = cov.loc[S, S].to_numpy() + R
    Sts = cov.loc[target, S].to_numpy()
    return float(var0 - Sts @ np.linalg.solve(Sss, Sts))


def greedy_sensor_placement(cov, target: str, k: int, noise: dict | float = 0.0,
                            candidates=None, criterion: str = "mean",
                            tolerate_failures: int = 0) -> pd.DataFrame:
    """Choose ``k`` sensors that most reduce the conditional variance of ``target``.

    Under a joint Gaussian model with covariance ``cov``, the variance of the target given
    the measured set S is ``σ²_t − Σ_tS (Σ_SS + R)⁻¹ Σ_St`` where R is the measurement-noise
    covariance.  The greedy algorithm adds, in each step, the candidate that lowers this
    variance most – a simple and effective heuristic for the (NP-hard) placement problem.

    ``cov`` may also be a dict of covariance matrices, one per operating regime; the variance
    is then normalised per regime (share left unexplained) and combined by ``criterion``:
    ``'mean'`` or ``'max'`` (worst regime).  With ``tolerate_failures=1`` each candidate set
    is scored by its worst case after the loss of any one sensor (a fault-tolerant design).

    Returns
    -------
    DataFrame
        The order of selection, the remaining (relative, for several regimes) target variance
        and the share explained.
    """
    from itertools import combinations

    covs = cov if isinstance(cov, dict) else {"all": cov}
    first = next(iter(covs.values()))
    names = [c for c in (candidates or first.columns) if c != target]

    def score(S):
        if tolerate_failures and len(S) > tolerate_failures:
            subsets = [list(x) for x in combinations(S, len(S) - tolerate_failures)]
        else:
            subsets = [S]
        vals = []
        for C in covs.values():
            v0 = float(C.loc[target, target])
            worst = max(conditional_variance(C, target, sub, noise) for sub in subsets)
            vals.append(worst / v0 if len(covs) > 1 else worst)
        return float(np.max(vals) if criterion == "max" else np.mean(vals))

    var0 = score([]) if len(covs) == 1 else 1.0
    chosen, rows = [], []
    for _ in range(min(k, len(names))):
        best, best_v = None, np.inf
        for c in names:
            if c in chosen:
                continue
            v = score(chosen + [c])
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


def stability_selection(X: pd.DataFrame, y, n_resamples: int = 100, alpha: float | None = None,
                        fraction: float = 0.5, block: int = 10, random_state: int = 0) -> pd.Series:
    """Selection frequency of each input in Lasso fits on random subsamples (stability selection).

    Meinshausen & Bühlmann (2010).  Each resample draws ``fraction`` of the training rows in
    contiguous blocks of ``block`` rows (so that autocorrelated neighbours stay together), fits a
    Lasso on standardised inputs and records which coefficients are non-zero.  ``alpha`` is the
    penalty; by default it is chosen once by time-ordered cross-validation on all data.  Inputs
    selected in a large share of resamples (e.g. above 0.6) are stable.
    """
    from sklearn.linear_model import Lasso

    Z = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    y = np.asarray(y, float)
    if alpha is None:
        alpha = float(LassoCV(cv=TimeSeriesSplit(5), random_state=random_state).fit(Z, y).alpha_)
    rng = np.random.default_rng(random_state)
    n = len(Z)
    starts = np.arange(0, n, block)
    counts = np.zeros(X.shape[1])
    for _ in range(n_resamples):
        pick = rng.choice(starts, size=max(1, int(fraction * len(starts))), replace=False)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in pick])
        coef = Lasso(alpha=alpha, max_iter=20000).fit(Z.iloc[idx], y[idx]).coef_
        counts += np.abs(coef) > 1e-10
    return pd.Series(counts / n_resamples, index=X.columns, name="frequency").sort_values(ascending=False)


def pareto_sensor_placement(cov, target: str, noise: dict | float = 0.0, cost: dict | float = 1.0,
                            candidates=None, max_sensors: int | None = None,
                            tolerate_failures: int = 1, max_sets: int = 200_000) -> pd.DataFrame:
    """All sensor sets of a small candidate list with three objectives, and their Pareto front.

    Every set is scored by its cost, the share of the target variance it leaves unexplained, and
    the share left unexplained after the worst loss of ``tolerate_failures`` sensors. With several
    regimes (``cov`` a dict) the unexplained shares are the worst over the regimes. The column
    ``pareto`` marks the sets that no other set beats in all three objectives at once. The search is
    exhaustive and therefore limited to small candidate lists (``2**n`` sets); for large problems
    the multi-objective metaheuristics of the ``datareconciliation.placement`` module (NSGA-II, MOGA,
    simulated annealing) search the same kind of front.
    """
    from itertools import combinations

    covs = cov if isinstance(cov, dict) else {"all": cov}
    first = next(iter(covs.values()))
    names = [c for c in (candidates or first.columns) if c != target]
    kmax = len(names) if max_sensors is None else min(max_sensors, len(names))
    n_sets = sum(int(np.prod(range(len(names) - k + 1, len(names) + 1)) / np.prod(range(1, k + 1)))
                 for k in range(1, kmax + 1))
    if n_sets > max_sets:
        raise ValueError(f"{n_sets} sets exceed max_sets={max_sets}; reduce the candidates or use a metaheuristic")
    price = (lambda c: cost.get(c, 1.0)) if isinstance(cost, dict) else (lambda c: float(cost))

    def unexplained(S):
        if not S:
            return 1.0
        return max(conditional_variance(C, target, S, noise) / float(C.loc[target, target]) for C in covs.values())

    rows = []
    for k in range(1, kmax + 1):
        for S in combinations(names, k):
            S = list(S)
            u = unexplained(S)
            if tolerate_failures and k > tolerate_failures:
                uf = max(unexplained(list(T)) for T in combinations(S, k - tolerate_failures))
            else:
                uf = 1.0
            rows.append({"sensors": ", ".join(S), "n": k, "cost": float(sum(price(c) for c in S)),
                         "unexplained": u, "unexplained_after_failure": uf})
    df = pd.DataFrame(rows)
    F = df[["cost", "unexplained", "unexplained_after_failure"]].round(12).to_numpy()
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        keep[i] = not dom.any()
    df["pareto"] = keep
    return df.sort_values(["pareto", "cost", "unexplained"], ascending=[False, True, True]).reset_index(drop=True)
