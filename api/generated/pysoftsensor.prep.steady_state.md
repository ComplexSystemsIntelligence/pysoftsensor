> Steady-state indicator from a rolling linear slope and rolling standard deviation. A window is steady when the absolute least-squares slope (units per hour) and the residual spread stay below the tolerances.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.steady_state.html

# pysoftsensor.prep.steady_state

pysoftsensor.prep.steady_state(*s*, *window='2h'*, *slope_tol=None*, *std_tol=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#steady_state)

Steady-state indicator from a rolling linear slope and rolling standard deviation.

A window is steady when the absolute least-squares slope (units per hour) and the residual spread stay below the tolerances. Default tolerances are the 25th percentile of the respective statistics over the record, i.e. the calmest quarter of the data.

## Examples using `pysoftsensor.prep.steady_state`

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors
