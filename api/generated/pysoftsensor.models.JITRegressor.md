> Just-in-time learning: fit a local model on the k nearest training samples. The database can be extended online with partial_fit() as new laboratory results arrive – this is why JIT models adapt naturally to slow process changes.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.JITRegressor.html

# pysoftsensor.models.JITRegressor

classpysoftsensor.models.JITRegressor(*k=50*, *estimator=None*, *recency_weight=0.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#JITRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Just-in-time learning: fit a local model on the `k` nearest training samples.

The database can be extended online with [`partial_fit()`] as new laboratory results arrive – this is why JIT models adapt naturally to slow process changes.

partial_fit(*X*, *y*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#JITRegressor.partial_fit)

Append new samples to the database (the scaler is kept).

## Examples using `pysoftsensor.models.JITRegressor`

!

[Data-Driven Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

Data-Driven Models
