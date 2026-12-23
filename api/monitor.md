> Monitoring a soft sensor in operation. Two kinds of signals tell that a soft sensor should not be trusted: input side – the current inputs are outside the region the model was trained on (applicability domain, Hotelling T² and…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/monitor.html

# Monitoring

Monitoring a soft sensor in operation.

Two kinds of signals tell that a soft sensor should not be trusted:

- **input side** – the current inputs are outside the region the model was trained on (applicability domain, Hotelling T² and SPE of a PCA model), or their distribution has shifted (population stability index, Kolmogorov–Smirnov test);

- **output side** – the residuals against new laboratory results drift away from zero (Shewhart, EWMA and CUSUM charts).

Input-side signals are available at every time step, before any laboratory result arrives; output-side signals confirm the problem and quantify it.

Applicability domain (T², SPE), Shewhart, EWMA and CUSUM charts, drift statistics.

## Classes

| [`ApplicabilityDomain`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.ApplicabilityDomain.html#pysoftsensor.monitor.ApplicabilityDomain)([n_components, alpha]) | PCA-based applicability domain: Hotelling T² and squared prediction error (SPE). |
|---|---|
| [`Shewhart`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.Shewhart.html#pysoftsensor.monitor.Shewhart)([L, target, sigma]) | Individuals (Shewhart) chart with ±L·σ limits; σ from the average moving range. |
| [`EWMA`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.EWMA.html#pysoftsensor.monitor.EWMA)([lam, L, target, sigma]) | Exponentially weighted moving average chart (Roberts, 1959). |
| [`CUSUM`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.CUSUM.html#pysoftsensor.monitor.CUSUM)([k, h, target, sigma]) | Tabular CUSUM (Page, 1954) with reference value k·σ and decision interval h·σ. |

## Functions

| [`psi`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.psi.html#pysoftsensor.monitor.psi)(ref, cur[, bins]) | Population stability index between a reference and a current sample. |
|---|---|
| [`drift_table`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.drift_table.html#pysoftsensor.monitor.drift_table)(ref, cur[, bins]) | PSI and Kolmogorov–Smirnov p-value for every common column. |
