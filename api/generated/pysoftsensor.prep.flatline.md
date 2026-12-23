> Flag frozen (flat-lined) values: runs where the signal changes by at most tol. Real sensors are noisy;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.flatline.html

# pysoftsensor.prep.flatline

pysoftsensor.prep.flatline(*df*, *min_duration='2h'*, *tol=0.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#flatline)

Flag frozen (flat-lined) values: runs where the signal changes by at most `tol`.

Real sensors are noisy; a value that does not change at all for hours usually means a communication loss, historian compression set too coarse, or a dead transmitter.

## Examples using `pysoftsensor.prep.flatline`

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors
