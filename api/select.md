> Input selection and sensor placement. Which measurements should a soft sensor use, and – when the instrumentation can still be changed – where should new sensors go? Ranking methods give a quick screening;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/select.html

# Inputs and sensors

Input selection and sensor placement.

Which measurements should a soft sensor use, and – when the instrumentation can still be changed – where should new sensors go? Ranking methods give a quick screening; wrapper selection judges subsets by the cross-validated error of the actual model; greedy placement chooses sensors that most reduce the estimation variance of the target under a Gaussian model.

Filter ranking, forward selection, orthogonal least squares, stability selection and greedy sensor placement over regimes and failures.

## Functions

| [`vip`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.vip.html#pysoftsensor.select.vip)(pls[, feature_names]) | Variable importance in projection (VIP) of a fitted PLS model. |
|---|---|
| [`rank_inputs`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.rank_inputs.html#pysoftsensor.select.rank_inputs)(X, y[, method, n_components, ...]) | Rank candidate inputs by a filter criterion. |
| [`ols_ranking`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.ols_ranking.html#pysoftsensor.select.ols_ranking)(X, y[, max_terms]) | Orthogonal least squares (OLS) ranking of candidate explanatory variables. |
| [`forward_selection`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.forward_selection.html#pysoftsensor.select.forward_selection)(X, y[, estimator, cv, ...]) | Greedy forward (wrapper) selection with time-ordered cross-validation. |
| [`stability_selection`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.stability_selection.html#pysoftsensor.select.stability_selection)(X, y[, n_resamples, ...]) | Selection frequency of each input in Lasso fits on random subsamples (stability selection). |
| [`conditional_variance`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(cov, target, sensors[, ...]) | Variance of the best linear estimate error of `target` from the measured `sensors`. |
| [`greedy_sensor_placement`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(cov, target, k[, ...]) | Choose `k` sensors that most reduce the conditional variance of `target`. |
| [`pareto_sensor_placement`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.pareto_sensor_placement.html#pysoftsensor.select.pareto_sensor_placement)(cov, target[, ...]) | All sensor sets of a small candidate list with three objectives, and their Pareto front. |
