> Split conformal prediction intervals for any regressor. The model is fitted on the first 1 − calib_fraction of the (time-ordered) data, the absolute residuals of the last part give the empirical quantile q, and the interval is ŷ…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.SplitConformal.html

# pysoftsensor.validate.SplitConformal

classpysoftsensor.validate.SplitConformal(*estimator=None*, *alpha=0.1*, *calib_fraction=0.25*, *refit=True*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#SplitConformal)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Split conformal prediction intervals for any regressor.

The model is fitted on the first `1−calib_fraction` of the (time-ordered) data, the absolute residuals of the last part give the empirical quantile q, and the interval is `ŷ±q`. Under exchangeability the coverage is at least `1−alpha` (Vovk et al., 2005); under drift it is not, which is what [`RollingConformal`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.RollingConformal.html#pysoftsensor.validate.RollingConformal) addresses.
