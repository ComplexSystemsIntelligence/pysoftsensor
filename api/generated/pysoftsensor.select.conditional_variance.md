> Variance of the best linear estimate error of target from the measured sensors. σ²_t − Σ_tS (Σ_SS + R)⁻¹ Σ_St under a joint Gaussian model with covariance cov and independent measurement noise with variances noise (a dict per…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html

# pysoftsensor.select.conditional_variance

pysoftsensor.select.conditional_variance(*cov*, *target*, *sensors*, *noise=0.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#conditional_variance)

Variance of the best linear estimate error of `target` from the measured `sensors`.

`σ²_t−Σ_tS(Σ_SS+R)⁻¹Σ_St` under a joint Gaussian model with covariance `cov` and independent measurement noise with variances `noise` (a dict per sensor or one number).

## Examples using `pysoftsensor.select.conditional_variance`

!

[Where to Measure: Sensor Placement](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)

Where to Measure: Sensor Placement
