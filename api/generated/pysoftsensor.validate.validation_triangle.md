> Pairwise comparison of an online analyser, a soft sensor and the laboratory. The three measure the same quality. Analyser and soft sensor are compared continuously (period means of their difference, freq);

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.validation_triangle.html

# pysoftsensor.validate.validation_triangle

pysoftsensor.validate.validation_triangle(*analyser*, *sensor*, *lab*, *freq='1D'*, *tolerance='15min'*, *k=3.0*, *ref=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#validation_triangle)

Pairwise comparison of an online analyser, a soft sensor and the laboratory.

The three measure the same quality. Analyser and soft sensor are compared continuously (period means of their difference, `freq`); each laboratory result is compared with both at its sampling time. A difference is flagged when it leaves its reference behaviour by more than `k` robust standard deviations; the reference is the period `ref` (a slice of timestamps, e.g. `slice("2026-05-01","2026-05-31")`) or, by default, the whole record. When two of the three agree and the third disagrees with both, the third is named the suspect – the simultaneous and indirect validation of analysers and soft sensors proposed by Abonyi et al. (2014).

## Examples using `pysoftsensor.validate.validation_triangle`

!

[Monitoring a Soft Sensor in Operation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)

Monitoring a Soft Sensor in Operation
