> Out-of-sample predictions of every split pooled into one vector (NaN where a sample was never in a test set, e.g. the first block of forward chaining).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html

# pysoftsensor.validate.cross_val_predictions

pysoftsensor.validate.cross_val_predictions(*estimator*, *X*, *y*, *cv=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#cross_val_predictions)

Out-of-sample predictions of every split pooled into one vector (NaN where a sample was never in a test set, e.g. the first block of forward chaining).

Pooled metrics are more stable than the average of per-fold metrics: a short test block with little variation can give a meaningless per-fold R².

## Examples using `pysoftsensor.validate.cross_val_predictions`

!

[Soft Sensors: Closing the Measurement Gap](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)

Soft Sensors: Closing the Measurement Gap

!

[Data for Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

Data for Soft Sensors

!

[Data-Driven Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

Data-Driven Models

!

[Hybrid and Semi-Mechanistic Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)

Hybrid and Semi-Mechanistic Models

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs

!

[Validation and Uncertainty](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)

Validation and Uncertainty

!

[Case Study: The Pannon Column from Start to Finish](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)

Case Study: The Pannon Column from Start to Finish
