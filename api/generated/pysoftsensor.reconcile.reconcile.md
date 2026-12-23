> Linear data reconciliation with the global and measurement tests. Standard deviations of the measurements (independent errors). Constraint matrix (rows: balances, columns: measurements).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.reconcile.html

# pysoftsensor.reconcile.reconcile

pysoftsensor.reconcile.reconcile(*x*, *sigma*, *A*, *b=None*, *names=None*, *alpha=0.05*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/reconcile.html#reconcile)

Linear data reconciliation with the global and measurement tests.

Parameters:

**x**array-like

Measured values.

**sigma**array-like

Standard deviations of the measurements (independent errors).

**A**array-like or DataFrame

Constraint matrix (rows: balances, columns: measurements).

**b**array-like, optional

Right-hand side (default zero).
