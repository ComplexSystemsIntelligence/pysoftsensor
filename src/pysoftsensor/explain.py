"""Explaining soft sensor estimates.

Operators accept a soft sensor when they can see *why* it moves.  For linear models (PLS,
ridge) the contribution of every input to a single estimate is exact: coefficient × deviation
from the training mean.  For any model, permutation importance tells which inputs the
accuracy depends on, and partial dependence shows the average shape of an input's effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

__all__ = ["linear_contributions", "importance", "dependence"]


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
