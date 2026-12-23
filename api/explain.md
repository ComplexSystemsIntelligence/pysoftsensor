> Explaining soft sensor estimates. Operators accept a soft sensor when they can see why it moves.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/explain.html

# Interpretation

Explaining soft sensor estimates.

Operators accept a soft sensor when they can see *why* it moves. For linear models (PLS, ridge) the contribution of every input to a single estimate is exact: coefficient × deviation from the training mean. For any model, permutation importance tells which inputs the accuracy depends on, and partial dependence shows the average shape of an input’s effect.

Linear contributions, permutation importance, partial dependence and Shapley values.

## Functions

| [`linear_contributions`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.linear_contributions.html#pysoftsensor.explain.linear_contributions)(model, X[, reference]) | Contribution of each input to each estimate of a linear model. |
|---|---|
| [`importance`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.importance.html#pysoftsensor.explain.importance)(model, X, y[, n_repeats, ...]) | Permutation importance: increase of the error when an input is shuffled. |
| [`dependence`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.dependence.html#pysoftsensor.explain.dependence)(model, X, feature[, grid_resolution]) | Partial dependence of the estimate on one input (averaged over the other inputs). |
| [`shapley_values`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.shapley_values.html#pysoftsensor.explain.shapley_values)(model, X, background[, ...]) | Shapley values of the inputs for each estimate (interventional, model-agnostic). |
