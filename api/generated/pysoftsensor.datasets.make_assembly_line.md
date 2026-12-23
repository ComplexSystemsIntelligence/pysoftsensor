> Paced assembly line with fixture sensors: activity times of a wire-harness-type product. A simplified version of the benchmark of Ruppert and Abonyi (2018). Products of n_types variants are built on six workstations;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_assembly_line.html

# pysoftsensor.datasets.make_assembly_line

pysoftsensor.datasets.make_assembly_line(*n_products=1000*, *n_types=24*, *seed=2026*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_assembly_line)

Paced assembly line with fixture sensors: activity times of a wire-harness-type product.

A simplified version of the benchmark of Ruppert and Abonyi (2018). Products of `n_types` variants are built on six workstations; each station performs some of eight activity types (`STATION_ACTIVITIES`), a product variant needs a known number of each activity (its bill of activities), and the fixture sensors record the time a product spends at each station. Station time = operator efficiency × Σ counts × activity times + noise.

Planted changes: activity `a2` becomes 15 % slower from the 200th product (a new supplier of a component), `a5` 20 % slower from the 300th, and the operator of station 2 works 10 % slower from the 250th product.

Returns a dict with `records` (one row per product and station: product, variant, station, activity counts, station time), `truth` (activity times and efficiencies per product) and `bom` (activity counts of the variants).

## Examples using `pysoftsensor.datasets.make_assembly_line`

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation

!

[Manufacturing and Beyond](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)

Manufacturing and Beyond

!

[The Running Cases](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/C_cases/plot_C_cases.html)

The Running Cases
