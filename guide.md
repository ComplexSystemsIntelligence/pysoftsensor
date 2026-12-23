> pysoftsensor follows the lifecycle of a soft sensor in a plant. The stages correspond to the chapters of the book Soft Sensors in Practice.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/guide.html

# The soft sensor lifecycle

`pysoftsensor` follows the lifecycle of a soft sensor in a plant. The stages correspond to the chapters of the book *Soft Sensors in Practice*.

## 1. Data: historian and laboratory

```python
data = pss.datasets.make_column()           # or your own ProcessData(process, lab, ...)
pss.prep.quality_report(data.process)        # missing, spikes, frozen values per tag
clean, spikes = pss.prep.clean_spikes(data.process, "1h", 4)
lag, curve = pss.prep.estimate_delay(data.process["Q_reb"], data.process["T_bottom"], "2h")
table = pss.prep.align_lab(clean, data.lab, window="30min", delays={"T_bottom": "10min"})

```

`align_lab` summarises every input over the window *before* each laboratory sample (shifted by the transport delay), so the model never sees information that would not exist online.

## 2. Inputs

```python
pss.select.rank_inputs(table[tags], table.y, "mi")          # filter ranking
sel, path = pss.select.forward_selection(table[tags], table.y)   # wrapper selection
pss.select.greedy_sensor_placement(cov, "y", k=3)             # where to put new sensors

```

## 3. Models

All models are scikit-learn regressors: `PLSRegressor` (cross-validated number of latent variables with the one-standard-error rule), `LWPLS`, `JITRegressor`, `HybridRegressor` (first-principles model + data-driven correction, additive, multiplicative or in log space), `SplineGAM` (interpretable additive model).

## 4. Balances

```python
A = pss.reconcile.unit_balance_matrix(["F1", "F2", "F3"], {"mixer": (["F1", "F2"], ["F3"])})
res = pss.reconcile.reconcile([10.0, 5.0, 15.6], [0.1, 0.1, 0.1], A)
res.table(), res.gross_error, res.suspect

```

## 5. Validation and uncertainty

```python
cv = pss.validate.BlockedTimeSplit(5, gap=6)                # time order, with a gap
pss.validate.cross_validate(model, X, y, cv, tol=0.1)       # RMSE, bias, R², trend, within tol.
pss.validate.SplitConformal(model, alpha=0.1).fit(X, y).predict_interval(X_new)
pss.validate.analyser_check(analyser, lab).summary()        # online analyser vs. laboratory

```

## 6. The SoftSensor object

```python
sensor = pss.SoftSensor(model, inputs, window="30min", delays={...}, features=my_features)
sensor.fit(process, lab)
sensor.predict(process)            # yhat, lo, hi, T2_ratio, SPE_ratio, inside
sensor.card(purpose=..., owner=...).to_yaml("card.yaml")

```

`features` is a function applied to the historian before the inputs are computed – the same function in training and operation.

## 7. Operation, monitoring, adaptation

```python
run = pss.simulate_operation(sensor, process, lab, adapt="retrain",
                             policy=pss.adapt.RetrainPolicy(min_alarms=3, window=6))
run.timeline       # estimate, bias, interval, applicability domain on the process grid
run.labs           # every laboratory result with residual, EWMA statistic and alarm
run.retrains       # times of retraining

```

Monitoring tools are also available on their own: `ApplicabilityDomain`, `Shewhart`, `EWMA`, `CUSUM`, `psi`, `drift_table`; adaptation: `BiasCorrector`, `RLSRegressor`, `MovingWindowRegressor`, `RetrainPolicy`.

## 8. Deployment and records

```python
reg = pss.ModelRegistry("registry")
v = reg.register(sensor, sensor.card(owner="APC team"))
reg.promote("DC-C4", v, "production")
runner = pss.deploy.OnlineRunner(reg.load("DC-C4"))     # sample-by-sample on an edge device
runner.step(time, {"T_tray6": 99.1, ...}); runner.lab(sample_time, 1.42)
app = pss.deploy.make_api(sensor)                       # FastAPI service (optional extra)

```
