> All sensor sets of a small candidate list with three objectives, and their Pareto front.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.pareto_sensor_placement.html

# pysoftsensor.select.pareto_sensor_placement

pysoftsensor.select.pareto_sensor_placement(*cov*, *target*, *noise=0.0*, *cost=1.0*, *candidates=None*, *max_sensors=None*, *tolerate_failures=1*, *max_sets=200000*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#pareto_sensor_placement)

All sensor sets of a small candidate list with three objectives, and their Pareto front.

Every set is scored by its cost, the share of the target variance it leaves unexplained, and the share left unexplained after the worst loss of `tolerate_failures` sensors. With several regimes (`cov` a dict) the unexplained shares are the worst over the regimes. The column `pareto` marks the sets that no other set beats in all three objectives at once. The search is exhaustive and therefore limited to small candidate lists (`2**n` sets); for large problems the multi-objective metaheuristics of the `datareconciliation.placement` module (NSGA-II, MOGA, simulated annealing) search the same kind of front.

## Examples using `pysoftsensor.select.pareto_sensor_placement`

!

[Where to Measure: Sensor Placement](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)

Where to Measure: Sensor Placement
