> The SoftSensor object and the online replay of a soft sensor’s life. A soft sensor is more than a regression model.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/core.html

# The soft sensor object

The [`SoftSensor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.SoftSensor.html#pysoftsensor.core.SoftSensor) object and the online replay of a soft sensor’s life.

A soft sensor is more than a regression model. It bundles

- the **input definition** – which tags, which window statistic, which transport delays, and any engineered features – applied identically in training and in operation;

- the **model** – any scikit-learn regressor;

- the **uncertainty** – a conformal prediction interval calibrated on the latest training data;

- the **applicability domain** – a PCA model of the training inputs;

- the **record** – training period, valid input ranges and validation metrics, from which the [`SoftSensorCard`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.SoftSensorCard.html#pysoftsensor.lifecycle.SoftSensorCard) is produced.

[`simulate_operation()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.simulate_operation.html#pysoftsensor.core.simulate_operation) replays the historian through the sensor as if it were running in the plant: estimates are produced on the process grid, laboratory results arrive with their real delays, the residual is monitored on a control chart and the sensor adapts (bias update, moving window or rule-based retraining).

SoftSensor, simulated operation and its result: one object for development, replay and operation.

## Classes

| [`SoftSensor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.SoftSensor.html#pysoftsensor.core.SoftSensor)(model, inputs[, window, delays, ...]) | A soft sensor: input definition + model + uncertainty + applicability domain. |
|---|---|
| [`OperationResult`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.OperationResult.html#pysoftsensor.core.OperationResult)(timeline, labs[, retrains, ...]) | Outcome of [`simulate_operation()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.simulate_operation.html#pysoftsensor.core.simulate_operation). |

## Functions

| [`simulate_operation`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.simulate_operation.html#pysoftsensor.core.simulate_operation)(sensor, process, lab[, ...]) | Replay a period of operation through a fitted soft sensor. |
|---|---|
