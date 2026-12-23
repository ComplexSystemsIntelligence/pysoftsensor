> Hampel identifier: flag points far from the rolling median. A point is an outlier when it deviates from the centred rolling median by more than n_sigmas times the scaled median absolute deviation (1.4826 · MAD, a robust estimate…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.hampel.html

# pysoftsensor.prep.hampel

pysoftsensor.prep.hampel(*s*, *window='1h'*, *n_sigmas=4.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#hampel)

Hampel identifier: flag points far from the rolling median.

A point is an outlier when it deviates from the centred rolling median by more than `n_sigmas` times the scaled median absolute deviation (1.4826 · MAD, a robust estimate of the standard deviation for Gaussian noise).

Returns:

**filtered**Series

The series with outliers replaced by the rolling median.

**mask**Series of bool

True where a point was flagged.

## Examples using `pysoftsensor.prep.hampel`

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors
