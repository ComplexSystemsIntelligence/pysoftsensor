> Validation of soft sensors: time-aware splitting, industrial metrics, prediction intervals and the evaluation of online analysers against laboratory results.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/validate.html

# Validation

Validation of soft sensors: time-aware splitting, industrial metrics, prediction intervals and the evaluation of online analysers against laboratory results.

Random K-fold cross-validation is optimistic for process data: neighbouring samples are correlated and slow drifts make the future different from the past. The splitters here keep time order and leave a gap between training and test data. The metrics go beyond RMSE: bias, the share of estimates within the laboratory tolerance and the agreement in the direction of changes are what operators notice first.

Time-ordered splits, industrial metrics, conformal intervals, analyser checks, the validation triangle, the modified Harris index and the model board.

## Classes

| [`ModelBoard`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.ModelBoard.html#pysoftsensor.validate.ModelBoard)([n_request, window]) | Ranking of deployed soft sensor models by their agreement with the reference method. |
|---|---|
| [`BlockedTimeSplit`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.BlockedTimeSplit.html#pysoftsensor.validate.BlockedTimeSplit)([n_splits, gap, mode, ...]) | Time-ordered splitter with a gap. |
| [`SplitConformal`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.SplitConformal.html#pysoftsensor.validate.SplitConformal)([estimator, alpha, ...]) | Split conformal prediction intervals for any regressor. |
| [`RollingConformal`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.RollingConformal.html#pysoftsensor.validate.RollingConformal)([alpha, window, initial]) | Prediction intervals from the most recent `window` laboratory residuals. |
| [`AnalyserReport`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.AnalyserReport.html#pysoftsensor.validate.AnalyserReport)(pairs, bias, sd, t_stat, ...) | Comparison of an online analyser with laboratory results. |

## Functions

| [`oversampled_cv`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.oversampled_cv.html#pysoftsensor.validate.oversampled_cv)(estimator, X, y[, sampler, ...]) | Stratified cross-validation of a classifier trained on oversampled data. |
|---|---|
| [`reproducibility_limit`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.reproducibility_limit.html#pysoftsensor.validate.reproducibility_limit)(s_R) | Reproducibility limit R = 2.8 · s_R (ISO 5725-6): two results obtained in different laboratories differ by more than R with a probability of about 5 %. |
| [`metrics`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(y, yhat[, tol]) | Industrial accuracy indicators of a soft sensor. |
| [`cross_validate`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_validate.html#pysoftsensor.validate.cross_validate)(estimator, X, y[, cv, tol]) | Fit and score `estimator` on every split; returns one row of [`metrics()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics) per fold. |
| [`cross_val_predictions`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(estimator, X, y[, cv]) | Out-of-sample predictions of every split pooled into one vector (NaN where a sample was never in a test set, e.g. the first block of forward chaining). |
| [`analyser_check`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.analyser_check.html#pysoftsensor.validate.analyser_check)(analyser, lab[, tolerance, ...]) | Statistical process control of an online analyser against laboratory results. |
| [`harris_index`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.harris_index.html#pysoftsensor.validate.harris_index)(residuals[, order]) | Modified Harris index of a residual sequence (Abonyi, Farsang, Kulcsár 2014). |
| [`rolling_harris_index`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.rolling_harris_index.html#pysoftsensor.validate.rolling_harris_index)(residuals[, window, ...]) | Modified Harris index on a moving window of the residual sequence. |
| [`imr_chart`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.imr_chart.html#pysoftsensor.validate.imr_chart)(values[, ref, L]) | Individuals and moving-range chart as in ASTM D6299 (quality-control samples). |
| [`validation_triangle`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.validation_triangle.html#pysoftsensor.validate.validation_triangle)(analyser, sensor, lab[, ...]) | Pairwise comparison of an online analyser, a soft sensor and the laboratory. |
