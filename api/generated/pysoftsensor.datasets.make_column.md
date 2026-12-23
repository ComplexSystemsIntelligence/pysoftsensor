> Pannon Column: a debutanizer with a butane soft sensor. The column separates a light-naphtha feed into LPG (C3/C4, overhead) and a stabilised gasoline (C5+, bottom).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html

# pysoftsensor.datasets.make_column

pysoftsensor.datasets.make_column(*days=240*, *freq_min=5*, *seed=2026*, *start='2026-01-01'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_column)

Pannon Column: a debutanizer with a butane soft sensor.

The column separates a light-naphtha feed into LPG (C3/C4, overhead) and a stabilised gasoline (C5+, bottom). The quality variable is the butane content of the bottom product, `C4_bottom` [mol %], measured in the laboratory three times a day and by an online gas chromatograph every 15 minutes. A PI controller keeps the tray-6 temperature at its set point by manipulating the reboiler duty; because the temperature also depends on the unmeasured feed composition and on pressure, holding the temperature does not hold the quality – which is the reason for the soft sensor.

Planted, documented in `events`:

- two operating modes (summer / winter gasoline specification) with different set points;

- step changes of the unmeasured feed butane content every few days;

- a slow, unmeasured change of the heavy-component content of the feed (crude switch) that shifts the temperature–composition relationship (concept drift);

- reboiler fouling (efficiency loss) and a cleaning shutdown;

- a drifting bottom thermocouple, frozen (flat-lined) historian values, spikes and gaps;

- analyser outages and a calibration drift of the gas chromatograph;

- gross errors in the laboratory data.

Parameters:

**days**int

Length of the record.

**freq_min**int

Sampling interval of the historian in minutes.

**seed**int

Random seed (the result is deterministic).

**start**str

First time stamp.

Returns:

ProcessData

## Examples using `pysoftsensor.datasets.make_column`

!

[Quick start](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/quickstart.html)

Quick start

!

[Soft Sensors: Closing the Measurement Gap](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)

Soft Sensors: Closing the Measurement Gap

!

[The pysoftsensor Toolbox and the Lifecycle](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)

The pysoftsensor Toolbox and the Lifecycle

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors

!

[Data-Driven Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

Data-Driven Models

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs

!

[Data Reconciliation and Data Fusion](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)

Data Reconciliation and Data Fusion

!

[Where to Measure: Sensor Placement](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)

Where to Measure: Sensor Placement

!

[Validation and Uncertainty](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)

Validation and Uncertainty

!

[Interpretable Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)

Interpretable Soft Sensors

!

[Deployment: From Notebook to Plant](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)

Deployment: From Notebook to Plant

!

[Monitoring a Soft Sensor in Operation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)

Monitoring a Soft Sensor in Operation

!

[Adaptation and Maintenance](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/14_adaptation/plot_14_adaptation.html)

Adaptation and Maintenance

!

[MLOps for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html)

MLOps for Soft Sensors

!

[Case Study: The Pannon Column from Start to Finish](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)

Case Study: The Pannon Column from Start to Finish

!

[Outlook](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)

Outlook

!

[The Running Cases](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/C_cases/plot_C_cases.html)

The Running Cases
