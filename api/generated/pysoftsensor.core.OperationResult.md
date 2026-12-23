> Outcome of simulate_operation(). Accuracy against the laboratory results, or against the true signal when given. mask (boolean series on the process grid) restricts the comparison, e.g. to the periods when the unit was running.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.OperationResult.html

# pysoftsensor.core.OperationResult

classpysoftsensor.core.OperationResult(*timeline*, *labs*, *retrains=<factory>*, *sensor=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#OperationResult)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Outcome of [`simulate_operation()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.simulate_operation.html#pysoftsensor.core.simulate_operation).

score(*truth=None*, *tol=None*, *mask=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#OperationResult.score)

Accuracy against the laboratory results, or against the true signal when given.

`mask` (boolean series on the process grid) restricts the comparison, e.g. to the periods when the unit was running.
