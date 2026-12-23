> Soft sensor model families with a scikit-learn interface. Every class here is a regular scikit-learn estimator (fit / predict, get_params), so it can be placed in pipelines, cross-validated and saved with joblib.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/models.html

# Models

Soft sensor model families with a scikit-learn interface.

Every class here is a regular scikit-learn estimator (`fit` / `predict`, `get_params`), so it can be placed in pipelines, cross-validated and saved with joblib.

- [`PLSRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor) – partial least squares with scaling and a cross-validated number of latent variables, the work-horse of industrial soft sensors.

- [`LWPLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.LWPLS.html#pysoftsensor.models.LWPLS) – locally weighted PLS: a new PLS model for every query, weighting the training samples by their similarity to the query.

- [`JITRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.JITRegressor.html#pysoftsensor.models.JITRegressor) – just-in-time (lazy) learning with any local model.

- [`HybridRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.HybridRegressor.html#pysoftsensor.models.HybridRegressor) – a first-principles model corrected by a data-driven model (additive, multiplicative or in logarithmic space).

- [`SplineGAM`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.SplineGAM.html#pysoftsensor.models.SplineGAM) – a generalised additive model with spline shape functions, an interpretable nonlinear model whose per-input effects can be plotted and checked.

PLS with cross-validated size, locally weighted PLS, just-in-time learning, hybrid and additive models.

## Classes

| [`PLSRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)([n_components, max_components, cv]) | PLS regression with autoscaling and an optional cross-validated number of components. |
|---|---|
| [`LWPLS`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.LWPLS.html#pysoftsensor.models.LWPLS)([n_components, phi]) | Locally weighted PLS (LW-PLS). |
| [`JITRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.JITRegressor.html#pysoftsensor.models.JITRegressor)([k, estimator, recency_weight]) | Just-in-time learning: fit a local model on the `k` nearest training samples. |
| [`HybridRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.HybridRegressor.html#pysoftsensor.models.HybridRegressor)([first_principles, ...]) | First-principles model + data-driven correction. |
| [`SplineGAM`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.SplineGAM.html#pysoftsensor.models.SplineGAM)([n_knots, degree, alpha]) | Generalised additive model: y = b + Σ_j s_j(x_j) with cubic B-spline shape functions. |

## Functions

| [`logged`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html#pysoftsensor.models.logged)(model) | Wrap a regressor so that it is fitted on ln(y) and predicts in the original units. |
|---|---|
