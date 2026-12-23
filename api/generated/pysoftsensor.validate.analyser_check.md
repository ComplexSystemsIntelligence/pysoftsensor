> Statistical process control of an online analyser against laboratory results. Each laboratory sample is paired with the analyser reading closest to its sample time (within tolerance).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.analyser_check.html

# pysoftsensor.validate.analyser_check

pysoftsensor.validate.analyser_check(*analyser*, *lab*, *tolerance='20min'*, *n_ref=40*, *ewma_lambda=0.2*, *L=3.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#analyser_check)

Statistical process control of an online analyser against laboratory results.

Each laboratory sample is paired with the analyser reading closest to its sample time (within `tolerance`). The difference d = analyser − lab is monitored with an individuals chart and an EWMA chart whose limits are estimated from the first `n_ref` pairs; a t-test checks the bias over the reference period. This is the approach of Kulcsár and Abonyi (2013) for the performance evaluation of on-line analysers.

## Examples using `pysoftsensor.validate.analyser_check`

!

[Validation and Uncertainty](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)

Validation and Uncertainty
