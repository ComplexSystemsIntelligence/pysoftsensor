# Changelog

## 1.0.0 – 2026-12-17

First public release, together with the open textbook *Soft Sensors in Practice: A Lifecycle
Methodology with Python*.

- `datasets`: three simulated cases with known truth and documented planted events – Pannon
  Column (debutanizer), Pannon Polymer (melt index during grade transitions), Pannon Spectra
  (NIR-like spectra with process data); loaders of the debutanizer and SRU benchmarks.
- `prep`: laboratory alignment with transport delays, delay estimation, Hampel filter, frozen
  values, range checks, quality report, steady-state detection, operating regimes, lag features,
  pressure compensation, residence-time mixing filter, SNV, MSC and Savitzky–Golay.
- `select`: correlation, mutual information, VIP and Lasso ranking, forward selection, greedy
  sensor placement.
- `models`: PLS with cross-validated size, LW-PLS, just-in-time learning, hybrid models,
  spline additive models.
- `reconcile`: linear data reconciliation, global and measurement tests, serial elimination.
- `validate`: time-ordered splits, industrial metrics, split and rolling conformal intervals,
  SPC evaluation of online analysers.
- `explain`, `monitor`, `adapt`, `lifecycle`, `deploy`: contributions and importance;
  applicability domain, Shewhart, EWMA and CUSUM charts, PSI and KS tests; bias update, RLS,
  moving windows, retraining rules; soft sensor card and model registry; online runner, REST
  service and ONNX export.
- `SoftSensor` and `simulate_operation`: one object from development to operation, and the
  replay of operation with adaptation.
