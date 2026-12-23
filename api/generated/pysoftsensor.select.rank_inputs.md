> Rank candidate inputs by a filter criterion. method: 'corr' (absolute Pearson correlation), 'spearman', 'mi' (mutual information, captures nonlinear dependence), 'vip' (PLS VIP scores) or 'lasso' (absolute standardised Lasso…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.rank_inputs.html

# pysoftsensor.select.rank_inputs

pysoftsensor.select.rank_inputs(*X*, *y*, *method='corr'*, *n_components=3*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#rank_inputs)

Rank candidate inputs by a filter criterion.

`method`: `'corr'` (absolute Pearson correlation), `'spearman'`, `'mi'` (mutual information, captures nonlinear dependence), `'vip'` (PLS VIP scores) or `'lasso'` (absolute standardised Lasso coefficients with a cross-validated penalty).

## Examples using `pysoftsensor.select.rank_inputs`

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs
