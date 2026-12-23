> Pannon Polymer: melt index (MI) of a gas-phase polyethylene reactor. The instantaneous MI of the polymer produced follows a log-linear kinetic relation of the hydrogen/ethylene ratio, the comonomer ratio and temperature;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html

# pysoftsensor.datasets.make_polymer

pysoftsensor.datasets.make_polymer(*days=150*, *freq_min=10*, *seed=2026*, *start='2026-01-01'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_polymer)

Pannon Polymer: melt index (MI) of a gas-phase polyethylene reactor.

The instantaneous MI of the polymer produced follows a log-linear kinetic relation of the hydrogen/ethylene ratio, the comonomer ratio and temperature; the MI of the product leaving the reactor is the residence-time weighted mixture of what has been produced, with a time constant equal to bed mass / production rate (a few hours). Grade transitions change the recipe; a slow catalyst-activity change and a catalyst batch switch alter the kinetic constant `a0` (unmeasured). MI is measured in the laboratory every 2 hours during transitions and every 4 hours otherwise, with a 1–1.5 h delay.

The structure follows McAuley and MacGregor (1991), *On-line inference of polymer properties in an industrial polyethylene reactor*, AIChE Journal 37(6), 825–835.

## Examples using `pysoftsensor.datasets.make_polymer`

!

[Data-Driven Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

Data-Driven Models

!

[Hybrid and Semi-Mechanistic Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)

Hybrid and Semi-Mechanistic Models

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation

!

[Case Study: The Pannon Column from Start to Finish](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)

Case Study: The Pannon Column from Start to Finish

!

[The Running Cases](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/C_cases/plot_C_cases.html)

The Running Cases
