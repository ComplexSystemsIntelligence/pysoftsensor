> Identify operating regimes with a Gaussian mixture model on scaled inputs. fit learns n_regimes clusters; predict returns the regime label, transform the membership probabilities.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.OperatingRegimes.html

# pysoftsensor.prep.OperatingRegimes

classpysoftsensor.prep.OperatingRegimes(*n_regimes=2*, *random_state=0*, *covariance_type='full'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#OperatingRegimes)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin)

Identify operating regimes with a Gaussian mixture model on scaled inputs.

`fit` learns `n_regimes` clusters; `predict` returns the regime label, `transform` the membership probabilities. Labels are ordered by the mean of the first input so that they are reproducible between runs.

## Examples using `pysoftsensor.prep.OperatingRegimes`

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors
