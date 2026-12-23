> Estimate the dead time from x to y by cross-correlation of the differenced signals.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.estimate_delay.html

# pysoftsensor.prep.estimate_delay

pysoftsensor.prep.estimate_delay(*x*, *y*, *max_lag='3h'*, *step=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#estimate_delay)

Estimate the dead time from `x` to `y` by cross-correlation of the differenced signals.

Both series are resampled to a common grid (`step`, default: the sampling interval of `x`) and differenced, so slow trends do not dominate the correlation.

Returns:

**lag**Timedelta

The lag with the largest absolute correlation (`y` follows `x` by `lag`).

**curve**Series

Correlation as a function of the lag (in minutes).

## Examples using `pysoftsensor.prep.estimate_delay`

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors
