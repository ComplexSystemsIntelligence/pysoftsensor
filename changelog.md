> Release history of pysoftsensor: new methods, changes and fixes in every version.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/changelog.html

# Changelog

## 1.1.0 – 2026-12-23

- Fixed: `adapt.RLSRegressor` no longer winds up. While the inputs stayed constant, forgetting inflated the covariance matrix exponentially, and the first new sample made the model useless. Above the new parameter `max_trace` (default `"auto"`, ten times the trace after `fit`) the forgetting is switched off, and the matrix is kept symmetric. `max_trace=None` restores the old behaviour. With persistently exciting data the result is unchanged.

- `estimation.ConstrainedRLS` accepts `max_trace="auto"`; its default remains `None`.

- `select.pareto_sensor_placement`: all sensor sets of a small candidate list scored by cost, the unexplained share of the target variance (worst regime) and the share after the worst sensor loss, with the three-objective Pareto front.

- Book, chapter 9: a section on the Pareto front of cost, accuracy and fault tolerance (Example 9.5), and the link to the multi-objective sensor placement of the data reconciliation book (QR structure, information-matrix criteria, detection power, NSGA-II).

## 1.0.0 – 2026-12-20

First public release, together with the companion open book *Soft Sensors in Python: A lifecycle methodology with pysoftsensor* (sources in `book/`, every computed figure produced by the example gallery).

- `datasets`: three simulated cases with known truth and documented planted events – Pannon Column (debutanizer), Pannon Polymer (melt index during grade transitions), Pannon Spectra (NIR-like spectra with process data), Pannon Furnace (energy monitoring), machine states from vibration, a blending tank and an assembly line (recursive estimation); loaders of the debutanizer and SRU benchmarks.

- `prep`: laboratory alignment with transport delays, delay estimation, Hampel filter, frozen values, range checks, quality report, steady-state detection, operating regimes, lag features, pressure compensation, residence-time mixing filter, SNV, MSC and Savitzky–Golay, bottom-up time-series segmentation, SMOTE and Borderline-SMOTE, spectral band powers.

- `explain`: Shapley values (exact for few inputs, sampled otherwise).

- `select`: correlation, mutual information, VIP and Lasso ranking, orthogonal least squares ranking, forward selection, stability selection, the conditional variance of a target given a set of sensors, and greedy sensor placement over operating regimes and with tolerance to sensor failures.

- `estimation`: recursive least squares with forgetting and projection onto bounds, equality and inequality constraints, moving-window least squares, random-walk Kalman filter, extended Kalman filter, regression form of a blending tank.

- `models`: PLS with cross-validated size, LW-PLS, just-in-time learning, hybrid models, spline additive models, and `logged` for models of the logarithm of the target.

- `reconcile`: linear data reconciliation, global and measurement tests, serial elimination.

- `validate`: time-ordered splits, industrial metrics, split and rolling conformal intervals, SPC evaluation of online analysers, I/MR charts (ASTM D6299), the validation triangle of laboratory, analyser and soft sensor, the modified Harris index, cross-validation with oversampling inside the folds, the reproducibility limit and a model board with validation requests.

- `explain`, `monitor`, `adapt`, `lifecycle`, `deploy`: contributions and importance; applicability domain, Shewhart, EWMA and CUSUM charts, PSI and KS tests; bias update, RLS, moving windows, retraining rules; soft sensor card and model registry; online runner, REST service and ONNX export.

- `SoftSensor` and `simulate_operation`: one object from development to operation, and the replay of operation with adaptation.
