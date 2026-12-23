> First-order (perfectly mixed tank) filter with a possibly time-varying time constant. y_k = y_{k−1} + Δt/τ_k · (u_k − y_{k−1}), with Δt and τ in hours.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.mixing_filter.html

# pysoftsensor.prep.mixing_filter

pysoftsensor.prep.mixing_filter(*u*, *tau*, *initial=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#mixing_filter)

First-order (perfectly mixed tank) filter with a possibly time-varying time constant.

y_k = y_{k−1} + Δt/τ_k · (u_k − y_{k−1}), with Δt and τ in hours. Applied to the logarithm of an instantaneous polymer property, with τ = bed mass / production rate, it gives the property of the product leaving a fluidised-bed reactor (McAuley & MacGregor, 1991) – the mechanistic core of a hybrid soft sensor.

## Examples using `pysoftsensor.prep.mixing_filter`

!

[Hybrid and Semi-Mechanistic Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)

Hybrid and Semi-Mechanistic Models

!

[Case Study: The Pannon Column from Start to Finish](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)

Case Study: The Pannon Column from Start to Finish
