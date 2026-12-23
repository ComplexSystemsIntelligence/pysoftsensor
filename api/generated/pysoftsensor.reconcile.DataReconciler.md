> Reconcile a time series of measurements row by row and run gross error detection. Constraint matrix with measurement names as columns. Standard deviation of each measurement.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.DataReconciler.html

# pysoftsensor.reconcile.DataReconciler

classpysoftsensor.reconcile.DataReconciler(*A*, *sigma*, *alpha=0.05*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/reconcile.html#DataReconciler)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Reconcile a time series of measurements row by row and run gross error detection.

Parameters:

**A**DataFrame

Constraint matrix with measurement names as columns.

**sigma**dict or Series

Standard deviation of each measurement.

**alpha**float

Significance level of the global test.

serial_elimination(*x*, *max_remove=2*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/reconcile.html#DataReconciler.serial_elimination)

Remove suspect measurements one by one until the global test passes.

A removed measurement is treated as unmeasured: its column is projected out of the constraints, and it is estimated from the remaining balances when observable. Returns the list of removed measurements and the final result.

tests(*df*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/reconcile.html#DataReconciler.tests)

Global test p-value, the gross-error flag and the most suspect measurement per row.

transform(*df*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/reconcile.html#DataReconciler.transform)

Reconciled values (same shape as `df[A.columns]`).

## Examples using `pysoftsensor.reconcile.DataReconciler`

!

[Data Reconciliation and Data Fusion](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)

Data Reconciliation and Data Fusion
