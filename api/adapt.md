> Adaptation and maintenance of soft sensors. Process drift is the rule, not the exception: catalysts age, heat exchangers foul, feeds change. Three levels of adaptation are common in industry, from the lightest to the heaviest:

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/adapt.html

# Adaptation

Adaptation and maintenance of soft sensors.

Process drift is the rule, not the exception: catalysts age, heat exchangers foul, feeds change. Three levels of adaptation are common in industry, from the lightest to the heaviest:

1. **bias update** – shift the estimate by a filtered laboratory residual (cheap, robust, cannot fix a changed gain);

2. **recursive / moving-window re-estimation** – update the model parameters with the newest data (follows slow changes, can forget useful history or adapt to faults);

3. **retraining** – rebuild the model, triggered by a rule on monitoring statistics, with validation before release.

[`RetrainPolicy`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.RetrainPolicy.html#pysoftsensor.adapt.RetrainPolicy) turns monitoring alarms into retraining decisions.

Bias update, recursive and moving-window adaptation, retraining rules.

## Classes

| [`BiasCorrector`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.BiasCorrector.html#pysoftsensor.adapt.BiasCorrector)([gain, max_step]) | Exponentially filtered bias update. |
|---|---|
| [`RLSRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.RLSRegressor.html#pysoftsensor.adapt.RLSRegressor)([forgetting, delta, alpha, ...]) | Recursive least squares with exponential forgetting. |
| [`MovingWindowRegressor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.MovingWindowRegressor.html#pysoftsensor.adapt.MovingWindowRegressor)([estimator, window]) | Refit `estimator` on the newest `window` samples whenever `partial_fit()` is called. |
| [`RetrainPolicy`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.RetrainPolicy.html#pysoftsensor.adapt.RetrainPolicy)([min_alarms, window, ...]) | Decide when to retrain from a stream of alarms. |
