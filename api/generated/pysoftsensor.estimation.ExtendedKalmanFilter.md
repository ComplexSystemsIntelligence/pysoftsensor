> Extended Kalman filter with numerical Jacobians. f(x, u) returns the next state, h(x, u) the measurement vector. Measurements may be missing (NaN): the filter then only predicts.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ExtendedKalmanFilter.html

# pysoftsensor.estimation.ExtendedKalmanFilter

classpysoftsensor.estimation.ExtendedKalmanFilter(*f*, *h*, *x0*, *P0*, *Q*, *R*, *names=None*, *eps=1e-06*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/estimation.html#ExtendedKalmanFilter)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Extended Kalman filter with numerical Jacobians.

`f(x,u)` returns the next state, `h(x,u)` the measurement vector. Measurements may be missing (`NaN`): the filter then only predicts. Typical use in this package: the state contains a model output (log melt index of the reactor bed) and an unknown parameter (kinetic constant) modelled as a random walk – the semi-mechanistic state estimation of Feil et al. (2004).

step(*u*, *z=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/estimation.html#ExtendedKalmanFilter.step)

One prediction (with input `u`) and, if `z` is given and finite, one correction.

## Examples using `pysoftsensor.estimation.ExtendedKalmanFilter`

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation
