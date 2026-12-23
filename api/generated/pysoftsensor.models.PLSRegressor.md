> PLS regression with autoscaling and an optional cross-validated number of components.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html

# pysoftsensor.models.PLSRegressor

classpysoftsensor.models.PLSRegressor(*n_components='cv'*, *max_components=10*, *cv=5*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#PLSRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

PLS regression with autoscaling and an optional cross-validated number of components.

Parameters:

**n_components**int or ‘cv’

Number of latent variables, or `'cv'` to choose it by time-ordered cross-validation up to `max_components` (the one-standard-error rule picks the smallest model within one standard error of the best).

**max_components**int

Upper limit when `n_components='cv'`.

**cv**int or splitter

Cross-validation for the choice (default: 5 forward-chaining folds).

transform(*X*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#PLSRegressor.transform)

Latent variable scores of `X`.

## Examples using `pysoftsensor.models.PLSRegressor`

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

[Hybrid and Semi-Mechanistic Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)

Hybrid and Semi-Mechanistic Models

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs

!

[Data Reconciliation and Data Fusion](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)

Data Reconciliation and Data Fusion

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

[Case Study: Spectroscopic Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)

Case Study: Spectroscopic Soft Sensors

!

[Outlook](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)

Outlook
