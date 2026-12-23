> Selection frequency of each input in Lasso fits on random subsamples (stability selection). Meinshausen & Bühlmann (2010).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.stability_selection.html

# pysoftsensor.select.stability_selection

pysoftsensor.select.stability_selection(*X*, *y*, *n_resamples=100*, *alpha=None*, *fraction=0.5*, *block=10*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#stability_selection)

Selection frequency of each input in Lasso fits on random subsamples (stability selection).

Meinshausen & Bühlmann (2010). Each resample draws `fraction` of the training rows in contiguous blocks of `block` rows (so that autocorrelated neighbours stay together), fits a Lasso on standardised inputs and records which coefficients are non-zero. `alpha` is the penalty; by default it is chosen once by time-ordered cross-validation on all data. Inputs selected in a large share of resamples (e.g. above 0.6) are stable.

## Examples using `pysoftsensor.select.stability_selection`

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs
