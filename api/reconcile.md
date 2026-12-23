> Data reconciliation and gross error detection. Measurements of flows, compositions and energies rarely satisfy the balance equations they should obey.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/reconcile.html

# Reconciliation and fusion

Data reconciliation and gross error detection.

Measurements of flows, compositions and energies rarely satisfy the balance equations they should obey. Data reconciliation adjusts them – as little as their accuracy allows – so that the balances close; the size of the adjustments, compared with the measurement uncertainty, reveals gross errors (biased or failed instruments).

For linear constraints `Ax=b` and measurement covariance Σ the weighted least-squares solution is

x̂ = x − Σ Aᵀ (A Σ Aᵀ)⁻¹ (A x − b),

the constraint residual r = A x − b has covariance V = A Σ Aᵀ, the *global test* statistic rᵀ V⁻¹ r follows a χ² distribution with rank(A) degrees of freedom, and the *measurement test* compares each adjustment with its standard deviation (Narasimhan & Jordache, 2000).

Data reconciliation, gross-error tests, serial elimination and inverse-variance fusion.

## Classes

| [`ReconciliationResult`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.ReconciliationResult.html#pysoftsensor.reconcile.ReconciliationResult)(x, x_hat, adjustment, ...) | Result of one reconciliation. |
|---|---|
| [`DataReconciler`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.DataReconciler.html#pysoftsensor.reconcile.DataReconciler)(A, sigma[, alpha]) | Reconcile a time series of measurements row by row and run gross error detection. |

## Functions

| [`reconcile`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.reconcile.html#pysoftsensor.reconcile.reconcile)(x, sigma, A[, b, names, alpha]) | Linear data reconciliation with the global and measurement tests. |
|---|---|
| [`unit_balance_matrix`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.unit_balance_matrix.html#pysoftsensor.reconcile.unit_balance_matrix)(streams, units) | Incidence matrix from `{unit:(inletstreams,outletstreams)}`: +1 in, −1 out. |
