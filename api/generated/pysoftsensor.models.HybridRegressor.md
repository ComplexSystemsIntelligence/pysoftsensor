> First-principles model + data-driven correction. f(X) -> y0: the mechanistic prediction from the inputs (a DataFrame is passed when the model is fitted on a DataFrame, so column names can be used).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.HybridRegressor.html

# pysoftsensor.models.HybridRegressor

classpysoftsensor.models.HybridRegressor(*first_principles=None*, *residual=None*, *mode='additive'*, *correction_inputs=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#HybridRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

First-principles model + data-driven correction.

Parameters:

**first_principles**callable

`f(X)->y0`: the mechanistic prediction from the inputs (a DataFrame is passed when the model is fitted on a DataFrame, so column names can be used).

**residual**estimator

Data-driven model of the correction (default: ridge regression).

**mode**{‘additive’, ‘multiplicative’, ‘log’}

`y=f+g`, `y=f·(1+g)` or `lny=lnf+g`.

**correction_inputs**list, optional

Columns used by the residual model (default: all).

first_principles_predict(*X*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#HybridRegressor.first_principles_predict)

The uncorrected mechanistic prediction.
