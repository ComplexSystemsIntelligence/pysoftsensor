> Well-mixed blending tank with five inlet streams of unmeasured property. The benchmark of Abonyi (2019): constant volume V = 1, five inlet streams with flows around 0.06 (measured), inlet properties u_i that change stepwise and…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_blending.html

# pysoftsensor.datasets.make_blending

pysoftsensor.datasets.make_blending(*n=600*, *seed=2026*, *volume=1.0*, *dt=1.0*, *noise=0.002*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_blending)

Well-mixed blending tank with five inlet streams of unmeasured property.

The benchmark of Abonyi (2019): constant volume `V=1`, five inlet streams with flows around 0.06 (measured), inlet properties `u_i` that change stepwise and carry slow non-stationary disturbances (a drift `k/150`-type ramp and a periodic term `sin(k/13.6)`), and the outlet property measured with noise. The inlet properties stay within ±20 % of their nominal values (`BLENDING_NOMINAL`) – the prior knowledge used as bounds.

Returns a DataFrame with flows `q1…q5`, the measured outlet `x` and the true inlet properties `u1…u5` (the hidden truth) at every sampling instant.

## Examples using `pysoftsensor.datasets.make_blending`

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation
