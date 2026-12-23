> Bottom-up segmentation of a multivariate time series into homogeneous periods. Starts from segments of min_length samples and repeatedly merges the pair of neighbouring segments whose merger increases the total cost least, until…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.segment_timeseries.html

# pysoftsensor.prep.segment_timeseries

pysoftsensor.prep.segment_timeseries(*X*, *n_segments=20*, *min_length=24*, *cost='mean'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#segment_timeseries)

Bottom-up segmentation of a multivariate time series into homogeneous periods.

Starts from segments of `min_length` samples and repeatedly merges the pair of neighbouring segments whose merger increases the total cost least, until `n_segments` remain. `cost='mean'`: within-segment sum of squared deviations from the segment mean of the standardised variables (piecewise-constant fit); `cost='linear'`: residual sum of squares of a linear regression of the first column on the others within the segment (piecewise-linear *models*, suited to selecting data for energy-targeting models).

Returns an integer array of segment labels (0, 1, …) aligned with the rows of `X`. The idea follows the time-series segmentation used for energy targeting by Abonyi et al. (2014), here with a simple and fast bottom-up search instead of fuzzy clustering.

## Examples using `pysoftsensor.prep.segment_timeseries`

!

[Energy Monitoring with Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)

Energy Monitoring with Soft Sensors
