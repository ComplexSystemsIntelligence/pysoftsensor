> Individuals and moving-range chart as in ASTM D6299 (quality-control samples). ref gives the samples that set the limits (default: all). σ is estimated as MR̄/1.128; the MR chart limit is 3.267·MR̄.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.imr_chart.html

# pysoftsensor.validate.imr_chart

pysoftsensor.validate.imr_chart(*values*, *ref=None*, *L=3.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#imr_chart)

Individuals and moving-range chart as in ASTM D6299 (quality-control samples).

`ref` gives the samples that set the limits (default: all). σ is estimated as MR̄/1.128; the MR chart limit is 3.267·MR̄. Returns the value, moving range, limits and the flags `I_out` and `MR_out`.

## Examples using `pysoftsensor.validate.imr_chart`

!

[Monitoring a Soft Sensor in Operation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)

Monitoring a Soft Sensor in Operation
