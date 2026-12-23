> Contribution of each input to each estimate of a linear model. contribution_j = b_j · (x_j − x̄_j), with x̄ the mean of reference (default: X); the contributions sum to the deviation of the estimate from the estimate at the mean.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.linear_contributions.html

# pysoftsensor.explain.linear_contributions

pysoftsensor.explain.linear_contributions(*model*, *X*, *reference=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/explain.html#linear_contributions)

Contribution of each input to each estimate of a linear model.

contribution_j = b_j · (x_j − x̄_j), with x̄ the mean of `reference` (default: `X`); the contributions sum to the deviation of the estimate from the estimate at the mean. Works for [`PLSRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor), scikit-learn linear models and pipelines ending in one (with a scaler in front).

## Examples using `pysoftsensor.explain.linear_contributions`

!

[Interpretable Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)

Interpretable Soft Sensors
