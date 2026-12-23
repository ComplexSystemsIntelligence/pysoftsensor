> Greedy forward (wrapper) selection with time-ordered cross-validation. In each round the input whose addition gives the lowest cross-validated error is added;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.forward_selection.html

# pysoftsensor.select.forward_selection

pysoftsensor.select.forward_selection(*X*, *y*, *estimator=None*, *cv=None*, *max_features=None*, *scoring='neg_root_mean_squared_error'*, *tol=0.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#forward_selection)

Greedy forward (wrapper) selection with time-ordered cross-validation.

In each round the input whose addition gives the lowest cross-validated error is added; the search stops when the improvement is below `tol` or `max_features` is reached.

Returns:

**selected**list

Inputs in the order they were added.

**path**DataFrame

The cross-validated error after each addition.

## Examples using `pysoftsensor.select.forward_selection`

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs
