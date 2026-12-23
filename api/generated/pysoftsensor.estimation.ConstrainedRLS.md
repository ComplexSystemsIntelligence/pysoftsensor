> Recursive least squares with forgetting and constraint projection (RLS-QP). Initial estimate (e.g. nominal values). Forgetting factor λ (effective memory ≈ 1/(1 − λ) samples).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html

# pysoftsensor.estimation.ConstrainedRLS

classpysoftsensor.estimation.ConstrainedRLS(*theta0*, *forgetting=0.98*, *P0=100.0*, *lb=None*, *ub=None*, *A_eq=None*, *b_eq=None*, *A_ub=None*, *b_ub=None*, *max_trace=None*, *names=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/estimation.html#ConstrainedRLS)

Bases: `_Recursive`

Recursive least squares with forgetting and constraint projection (RLS-QP).

Parameters:

**theta0**array

Initial estimate (e.g. nominal values).

**forgetting**float

Forgetting factor λ (effective memory ≈ 1/(1 − λ) samples).

**P0**float or array

Initial covariance (scalar times identity or a matrix).

**lb, ub, A_eq, b_eq, A_ub, b_ub**

Prior knowledge as bounds, linear equalities and inequalities (see [`project()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.project.html#pysoftsensor.estimation.project)).

**max_trace**float, “auto” or None

Safeguard against estimator wind-up: when the data carry too little excitation, the forgetting inflates `P` without bound; above `max_trace` the forgetting is switched off (λ = 1) until new information arrives. `"auto"` is ten times the trace of the initial covariance. The default is `None`, no protection: the right limit depends on the units of the regressors and on `P0`, and a limit that is too low slows the tracking. Set one if the regressors may stay constant for long.

**names**list of str, optional

Names of the estimated quantities (columns of `run()`).

## Examples using `pysoftsensor.estimation.ConstrainedRLS`

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation
