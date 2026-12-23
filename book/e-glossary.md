# E Glossary

> Acceptance criteria. The accuracy and behaviour a soft sensor must achieve to be useful, fixed before modelling from its role (section 15.2). Adaptation.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/e-glossary.html

## Appendix E
Glossary

Acceptance criteria. The accuracy and behaviour a soft sensor must achieve to be useful, fixed before modelling from its role (section [15.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-lifecycle-crispmlq-for-soft-sensors)).

Adaptation. Updating a soft sensor in operation – bias update, recursive or moving-window re-estimation, retraining – to follow process changes (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)).

Advanced process control (APC). Control above the basic regulatory loops, typically model predictive control, often using soft sensors as controlled variables.

Applicability domain. The region of input space in which a soft sensor was trained and validated, described here by Hotelling’s T2 and the SPE of a PCA model (section [13.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#the-applicability-domain)).

Bias update. Adding a filtered offset, updated with every laboratory result, to the model’s estimate (eq. ([14.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#x17-165002r1))).

Calibration transfer. Mapping a spectroscopic calibration from one instrument or condition to another with transfer samples (section [17.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#maintaining-a-spectroscopic-sensor)).

Conformal prediction. Distribution-free construction of prediction intervals from calibration residuals (section [10.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#prediction-intervals)).

CRISP-ML(Q). A machine learning process model with six phases and quality assurance in each (section [15.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-lifecycle-crispmlq-for-soft-sensors)).

Data reconciliation. Adjusting redundant measurements so that they satisfy balance equations, with statistical tests for gross errors (chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion)).

Drift. A slow change of the process, the instruments or the relation between inputs and target.

EWMA chart. Control chart of an exponentially weighted moving average, sensitive to small persistent shifts (section [13.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#residual-control-charts)).

Forward chaining. Validation in which every model is tested on data later than its training data (section [10.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#splitting-timeordered-data)).

Gross error. A measurement or laboratory result with an error far larger than its normal noise.

Hybrid model. A model combining first-principles structure with data-driven parameters or corrections (chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models)).

Inferential sensor. Industrial term for a soft sensor, especially one used in control.

Just-in-time model. A local model built for each query from the most similar historical samples (section [4.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#local-and-justintime-models)).

Laboratory alignment. Pairing each laboratory result with the process data at its sampling time, over a window and with delays (section [3.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#aligning-laboratory-results)).

MLOps. Practices that make machine learning systems reproducible, deployable, monitored and maintainable (chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice)).

Model registry. Versioned storage of soft sensors with their cards and stages (section [15.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-model-registry)).

PAT. Process analytical technology: systems for timely measurement and control of quality in (pharmaceutical) manufacturing.

PLS. Partial least squares regression, the standard linear model for correlated inputs (section [4.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#partial-least-squares)).

PSI. Population stability index, a measure of distribution shift (eq. ([13.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#x16-151001r2))).

Shadow mode. Running a deployed soft sensor online without using its output, to verify it before release (section [12.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#commissioning)).

Soft sensor. A model that estimates a hard-to-measure variable from easy-to-measure ones, together with the data handling, validation, deployment, monitoring and maintenance that make it usable (chapter [1](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#soft-sensors-closing-the-measurement-gap)).

Soft sensor card. The data sheet of a soft sensor version: purpose, owner, inputs, model, validation, interval, valid ranges, monitoring, limitations, approval (section [15.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-soft-sensor-card)).

SPE. Squared prediction error of a PCA model, measuring the distance of an input vector from the model plane (eq. ([13.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#x16-150001r1))).

Training–serving skew. Difference between the feature computations used in training and in operation (section [12.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#one-object-for-development-and-operation)).

Virtual sensor. A soft sensor, especially outside the process industries (chapter [19](https://complexsystemsintelligence.github.io/pysoftsensor/book/19-manufacturing-and-beyond.html#manufacturing-and-beyond)).
