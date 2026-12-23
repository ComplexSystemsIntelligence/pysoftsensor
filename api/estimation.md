> Recursive and constrained estimation of unmeasured inputs, parameters and states. Many soft sensors estimate a quantity that enters a known model linearly – the inlet concentrations of a blending tank, the duration of the…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/estimation.html

# Recursive and constrained estimation

Recursive and constrained estimation of unmeasured inputs, parameters and states.

Many soft sensors estimate a quantity that enters a *known* model linearly – the inlet concentrations of a blending tank, the duration of the activities of an assembly line, a kinetic constant – rather than learning an input–output map from data. The estimate is then updated recursively as measurements arrive, and prior knowledge (bounds, balances) is imposed as constraints:

- [`ConstrainedRLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS) – recursive least squares with forgetting, whose estimate is projected onto linear equality and inequality constraints by a quadratic programme in the metric of the covariance matrix (Abonyi 2019, *Chemical Engineering Transactions* 76, 727–732);

- [`RandomWalkKalman`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.RandomWalkKalman.html#pysoftsensor.estimation.RandomWalkKalman) – Kalman filter for parameters that follow a random walk;

- [`MovingWindowLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.MovingWindowLS.html#pysoftsensor.estimation.MovingWindowLS) – least squares on a moving window, optionally with bounds;

- [`ExtendedKalmanFilter`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ExtendedKalmanFilter.html#pysoftsensor.estimation.ExtendedKalmanFilter) – state and parameter estimation with a nonlinear model (numerical Jacobians), e.g. the semi-mechanistic melt index model;

- [`blending_regression()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.blending_regression.html#pysoftsensor.estimation.blending_regression) – turns outlet measurements of a well-mixed tank into the linear regression `y(k)=φ(k−1)ᵀu(k−1)` in the unknown inlet properties.

All estimators share `run()`, which processes a whole data set and returns the trajectory of the estimates as a DataFrame.

Recursive least squares with forgetting and projection onto bounds and balances, Kalman filters.

## Classes

| [`ConstrainedRLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ConstrainedRLS.html#pysoftsensor.estimation.ConstrainedRLS)(theta0[, forgetting, P0, lb, ...]) | Recursive least squares with forgetting and constraint projection (RLS-QP). |
|---|---|
| [`RandomWalkKalman`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.RandomWalkKalman.html#pysoftsensor.estimation.RandomWalkKalman)(theta0[, Q, R, P0, lb, ub, ...]) | Kalman filter for parameters that follow a random walk: θ_k = θ_{k−1} + w, y = φᵀθ + v. |
| [`MovingWindowLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.MovingWindowLS.html#pysoftsensor.estimation.MovingWindowLS)(theta0[, window, lb, ub, names]) | Least squares on the most recent `window` samples, optionally within bounds. |
| [`ExtendedKalmanFilter`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.ExtendedKalmanFilter.html#pysoftsensor.estimation.ExtendedKalmanFilter)(f, h, x0, P0, Q, R[, ...]) | Extended Kalman filter with numerical Jacobians. |

## Functions

| [`blending_regression`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.blending_regression.html#pysoftsensor.estimation.blending_regression)(outlet, flows[, volume, dt]) | Regression form of a well-mixed tank for inlet-property estimation. |
|---|---|
| [`project`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.project.html#pysoftsensor.estimation.project)(theta, P[, A_eq, b_eq, A_ub, b_ub, ...]) | Project an estimate onto linear constraints in the metric of `P⁻¹`. |
