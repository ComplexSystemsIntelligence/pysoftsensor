> Exponentially weighted moving average chart (Roberts, 1959). z_k = λ r_k + (1 − λ) z_{k−1}; the limits ±L σ √(λ/(2−λ) [1 − (1−λ)^{2k}]) approach their asymptotic value after a few samples.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.EWMA.html

# pysoftsensor.monitor.EWMA

classpysoftsensor.monitor.EWMA(*lam=0.2*, *L=2.7*, *target=None*, *sigma=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/monitor.html#EWMA)

Bases: `_Chart`

Exponentially weighted moving average chart (Roberts, 1959).

z_k = λ r_k + (1 − λ) z_{k−1}; the limits ±L σ √(λ/(2−λ) [1 − (1−λ)^{2k}]) approach their asymptotic value after a few samples. Small λ (0.05–0.25) detects small persistent biases – exactly the typical failure of a soft sensor.

## Examples using `pysoftsensor.monitor.EWMA`

!

[Monitoring a Soft Sensor in Operation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)

Monitoring a Soft Sensor in Operation

!

[Energy Monitoring with Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)

Energy Monitoring with Soft Sensors

!

[Manufacturing and Beyond](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)

Manufacturing and Beyond
