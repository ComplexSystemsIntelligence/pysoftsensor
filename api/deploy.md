> Deployment helpers: saving, an online runner for edge devices, a REST service and ONNX export.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/deploy.html

# Deployment

Deployment helpers: saving, an online runner for edge devices, a REST service and ONNX export.

The same fitted [`SoftSensor`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.SoftSensor.html#pysoftsensor.core.SoftSensor) object is used everywhere: in the notebook where it was developed, in the replay of historical operation, on an edge computer next to the process and behind a REST endpoint. Keeping one object avoids the most common deployment error – features computed differently online than in training.

Saving and loading, the online runner, a REST service and ONNX export.

## Classes

| [`OnlineRunner`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.OnlineRunner.html#pysoftsensor.deploy.OnlineRunner)(sensor[, gain, max_step]) | Run a fitted sensor sample by sample, as on an edge device. |
|---|---|

## Functions

| [`save`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.save.html#pysoftsensor.deploy.save)(sensor, path) | Pickle a fitted sensor with joblib (and write its card next to it as JSON). |
|---|---|
| [`load`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.load.html#pysoftsensor.deploy.load)(path) | Load a sensor saved with [`save()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.save.html#pysoftsensor.deploy.save). |
| [`make_api`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.make_api.html#pysoftsensor.deploy.make_api)(sensor[, title]) | A FastAPI application serving the sensor (`pipinstallpysoftsensor[deploy]`). |
| [`to_onnx`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.to_onnx.html#pysoftsensor.deploy.to_onnx)(sensor[, path]) | Export the model part of the sensor to ONNX (needs `skl2onnx`; scikit-learn models only). |
