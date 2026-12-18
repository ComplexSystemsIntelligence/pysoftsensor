"""Explaining soft sensor estimates.

Operators accept a soft sensor when they can see *why* it moves.  For linear models (PLS,
ridge) the contribution of every input to a single estimate is exact: coefficient × deviation
from the training mean.  For any model, permutation importance tells which inputs the
accuracy depends on, and partial dependence shows the average shape of an input's effect.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

__all__ = ["linear_contributions", "importance", "dependence", "shapley_values"]


def _linear_parts(model):
    m = model.steps[-1][1] if hasattr(model, "steps") else model
    coef = np.ravel(m.coef_)
    if hasattr(model, "steps") and len(model.steps) > 1:
        sc = model.steps[0][1]
        coef = coef / getattr(sc, "scale_", 1.0)
    return coef


def linear_contributions(model, X: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Contribution of each input to each estimate of a linear model.

    contribution_j = b_j · (x_j − x̄_j), with x̄ the mean of ``reference`` (default: ``X``);
    the contributions sum to the deviation of the estimate from the estimate at the mean.
    Works for :class:`~pysoftsensor.models.PLSRegressor`, scikit-learn linear models and
    pipelines ending in one (with a scaler in front).
    """
    coef = _linear_parts(model)
    ref = X if reference is None else reference
    return (X - ref.mean()) * coef


def importance(model, X, y, n_repeats: int = 10, random_state: int = 0,
               scoring: str = "neg_root_mean_squared_error") -> pd.DataFrame:
    """Permutation importance: increase of the error when an input is shuffled."""
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state,
                               scoring=scoring)
    return pd.DataFrame({"importance": r.importances_mean, "sd": r.importances_std},
                        index=list(X.columns)).sort_values("importance", ascending=False)


def dependence(model, X: pd.DataFrame, feature: str, grid_resolution: int = 30) -> pd.Series:
    """Partial dependence of the estimate on one input (averaged over the other inputs)."""
    pd_ = partial_dependence(model, X, [feature], grid_resolution=grid_resolution, kind="average")
    return pd.Series(pd_["average"][0], index=pd_["grid_values"][0], name=feature)


def _predict(model, Z, columns):
    Z = pd.DataFrame(Z, columns=columns)
    return np.asarray(model.predict(Z), dtype=float).ravel()


def shapley_values(model, X: pd.DataFrame, background: pd.DataFrame, max_background: int = 100,
                   n_permutations: int = 200, exact_max: int = 10, random_state: int = 0) -> pd.DataFrame:
    """Shapley values of the inputs for each estimate (interventional, model-agnostic).

    The value of a coalition S of inputs is the average estimate when the inputs in S take
    their values from the row being explained and the others from the background data,
    v(S) = E_b[f(x_S, b_{-S})].  The Shapley value of input j averages its marginal
    contribution v(S ∪ {j}) − v(S) over all orderings of the inputs:

        φ_j = Σ_{S ⊆ N∖{j}} |S|! (p − |S| − 1)! / p! · [v(S ∪ {j}) − v(S)].

    The values sum to f(x) − E_b[f(b)] (the *base value*, returned in the column ``base``).
    With ``p ≤ exact_max`` inputs all 2^p coalitions are evaluated; otherwise the sum is
    estimated from ``n_permutations`` random orderings (Štrumbelj and Kononenko, 2014).
    For a linear model with independent background the result equals
    :func:`linear_contributions`.
    """
    rng = np.random.default_rng(random_state)
    cols = list(X.columns)
    p = len(cols)
    B = background[cols]
    if len(B) > max_background:
        B = B.sample(max_background, random_state=random_state)
    Bv = B.to_numpy(float)
    base = float(_predict(model, Bv, cols).mean())
    out = np.zeros((len(X), p))
    for r, x in enumerate(X[cols].to_numpy(float)):
        cache = {}

        def v(S, x=x, cache=cache):
            key = frozenset(S)
            if key not in cache:
                if not S:
                    cache[key] = base
                else:
                    Z = Bv.copy()
                    idx = list(S)
                    Z[:, idx] = x[idx]
                    cache[key] = float(_predict(model, Z, cols).mean())
            return cache[key]

        if p <= exact_max:
            for j in range(p):
                others = [k for k in range(p) if k != j]
                for size in range(p):
                    w = factorial(size) * factorial(p - size - 1) / factorial(p)
                    for S in combinations(others, size):
                        out[r, j] += w * (v(set(S) | {j}) - v(set(S)))
        else:
            for _ in range(n_permutations):
                order = rng.permutation(p)
                S = set()
                prev = base
                for j in order:
                    S = S | {j}
                    cur = v(S)
                    out[r, j] += cur - prev
                    prev = cur
            out[r] /= n_permutations
    res = pd.DataFrame(out, index=X.index, columns=cols)
    res["base"] = base
    return res
