> Kalman filter for parameters that follow a random walk: θ_k = θ_{k−1} + w, y = φᵀθ + v. Q (scalar or vector of variances per parameter) sets how fast the parameters may move, R the measurement noise variance.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.RandomWalkKalman.html

# pysoftsensor.estimation.RandomWalkKalman

classpysoftsensor.estimation.RandomWalkKalman(*theta0*, *Q=0.0001*, *R=0.01*, *P0=1.0*, *lb=None*, *ub=None*, *names=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/estimation.html#RandomWalkKalman)

Bases: `_Recursive`

Kalman filter for parameters that follow a random walk: θ_k = θ_{k−1} + w, y = φᵀθ + v.

`Q` (scalar or vector of variances per parameter) sets how fast the parameters may move, `R` the measurement noise variance. Bounds are imposed by projection, as in [`ConstrainedRLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS).

## Examples using `pysoftsensor.estimation.RandomWalkKalman`

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation
