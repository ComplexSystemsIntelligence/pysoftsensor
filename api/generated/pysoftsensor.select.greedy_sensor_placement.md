> Choose k sensors that most reduce the conditional variance of target. Under a joint Gaussian model with covariance cov, the variance of the target given the measured set S is σ²_t − Σ_tS (Σ_SS + R)⁻¹ Σ_St where R is the…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html

# pysoftsensor.select.greedy_sensor_placement

pysoftsensor.select.greedy_sensor_placement(*cov*, *target*, *k*, *noise=0.0*, *candidates=None*, *criterion='mean'*, *tolerate_failures=0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#greedy_sensor_placement)

Choose `k` sensors that most reduce the conditional variance of `target`.

Under a joint Gaussian model with covariance `cov`, the variance of the target given the measured set S is `σ²_t−Σ_tS(Σ_SS+R)⁻¹Σ_St` where R is the measurement-noise covariance. The greedy algorithm adds, in each step, the candidate that lowers this variance most – a simple and effective heuristic for the (NP-hard) placement problem.

`cov` may also be a dict of covariance matrices, one per operating regime; the variance is then normalised per regime (share left unexplained) and combined by `criterion`: `'mean'` or `'max'` (worst regime). With `tolerate_failures=1` each candidate set is scored by its worst case after the loss of any one sensor (a fault-tolerant design).

Returns:

DataFrame

The order of selection, the remaining (relative, for several regimes) target variance and the share explained.

## Examples using `pysoftsensor.select.greedy_sensor_placement`

!

[Where to Measure: Sensor Placement](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)

Where to Measure: Sensor Placement
