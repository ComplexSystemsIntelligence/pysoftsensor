> Result of one reconciliation. True when the global test rejects the hypothesis of random errors only. p-value of the global test The measurement with the largest standardised adjustment.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.reconcile.ReconciliationResult.html

# pysoftsensor.reconcile.ReconciliationResult

classpysoftsensor.reconcile.ReconciliationResult(*x*, *x_hat*, *adjustment*, *z*, *chi2*, *dof*, *p_value*, *alpha=0.05*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/reconcile.html#ReconciliationResult)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Result of one reconciliation.

adjustment

x_hat − x

chi2

global test statistic

dof

degrees of freedom

propertygross_error

True when the global test rejects the hypothesis of random errors only.

p_value

p-value of the global test

propertysuspect

The measurement with the largest standardised adjustment.

x

measured values

x_hat

reconciled values

z

measurement test statistic (adjustment / its std. dev.)
