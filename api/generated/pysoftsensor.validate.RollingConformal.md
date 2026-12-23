> Prediction intervals from the most recent window laboratory residuals. Online, every new laboratory result adds a residual;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.RollingConformal.html

# pysoftsensor.validate.RollingConformal

classpysoftsensor.validate.RollingConformal(*alpha=0.1*, *window=30*, *initial=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#RollingConformal)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Prediction intervals from the most recent `window` laboratory residuals.

Online, every new laboratory result adds a residual; the interval half-width is the (1 − alpha) quantile of the last `window` absolute residuals, so it widens automatically when the process drifts away from the model.
