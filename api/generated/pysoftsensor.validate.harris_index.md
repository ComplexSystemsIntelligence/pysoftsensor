> Modified Harris index of a residual sequence (Abonyi, Farsang, Kulcsár 2014). The residuals I_t between a reference (primary test method or analyser) and a soft sensor or analyser are predicted by an autoregressive model of order…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.harris_index.html

# pysoftsensor.validate.harris_index

pysoftsensor.validate.harris_index(*residuals*, *order=5*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#harris_index)

Modified Harris index of a residual sequence (Abonyi, Farsang, Kulcsár 2014).

The residuals `I_t` between a reference (primary test method or analyser) and a soft sensor or analyser are predicted by an autoregressive model of order `order`, `F_{t+1}=f(I_t,…,I_{t−M})`, fitted by least squares. With `e_t=I_t−F_t` the one-step prediction error,

η = 1 − σ²_e / σ²_I .

η ≈ 0: the residuals are unpredictable noise – the measurement system is as good as its noise allows. η → 1: most of the residual variance is systematic (bias, drift, autocorrelated error) and could be removed by maintenance or adaptation. The index adapts the minimum-variance benchmark of control performance assessment (Harris et al. 1999) to the monitoring of analysers and soft sensors.

Returns η, the variances, the AR coefficients and the predictions.

## Examples using `pysoftsensor.validate.harris_index`

!

[Monitoring a Soft Sensor in Operation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)

Monitoring a Soft Sensor in Operation
