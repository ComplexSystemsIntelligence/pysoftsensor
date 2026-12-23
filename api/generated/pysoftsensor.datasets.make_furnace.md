> Pannon Furnace: fired duty of a crude/vacuum furnace for energy monitoring. Hourly data of one year.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_furnace.html

# pysoftsensor.datasets.make_furnace

pysoftsensor.datasets.make_furnace(*days=365*, *seed=2026*, *start='2026-01-01'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_furnace)

Pannon Furnace: fired duty of a crude/vacuum furnace for energy monitoring.

Hourly data of one year. The fired duty that a *well-run* furnace needs – the energy target – follows from the heat absorbed by the feed (rate, density, heating from the preheat-train outlet to the coil outlet temperature) and from the efficiency of a clean furnace at its design excess air. Three product campaigns (different feed rates, densities and coil outlet temperatures) alternate. The measured duty exceeds the target because of

- fouling of the preheat train: the feed arrives colder by up to 14 °C before a cleaning at 60 % of the year;

- operating practice: periods with too much excess oxygen;

- a burner fault (high stack temperature) for nine days in autumn.

`truth` contains the energy target `Q_target`, the campaign label and the excess duty of each cause, so that targeting models and root-cause analyses can be checked.

## Examples using `pysoftsensor.datasets.make_furnace`

!

[Energy Monitoring with Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)

Energy Monitoring with Soft Sensors

!

[The Running Cases](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/C_cases/plot_C_cases.html)

The Running Cases
