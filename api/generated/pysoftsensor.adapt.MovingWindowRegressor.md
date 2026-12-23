> Refit estimator on the newest window samples whenever partial_fit() is called.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.MovingWindowRegressor.html

# pysoftsensor.adapt.MovingWindowRegressor

classpysoftsensor.adapt.MovingWindowRegressor(*estimator=None*, *window=120*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/adapt.html#MovingWindowRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Refit `estimator` on the newest `window` samples whenever `partial_fit()` is called.
