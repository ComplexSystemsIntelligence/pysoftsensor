> Run a fitted sensor sample by sample, as on an edge device. step(time, values) receives the newest values of the input tags (a dict), keeps a buffer long enough for the averaging window and the longest delay, and returns the…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.deploy.OnlineRunner.html

# pysoftsensor.deploy.OnlineRunner

classpysoftsensor.deploy.OnlineRunner(*sensor*, *gain=0.3*, *max_step=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/deploy.html#OnlineRunner)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Run a fitted sensor sample by sample, as on an edge device.

`step(time,values)` receives the newest values of the input tags (a dict), keeps a buffer long enough for the averaging window and the longest delay, and returns the estimate. `lab(time_sampled,value)` feeds a laboratory result back for the bias update.

lab(*sample_time*, *value*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/deploy.html#OnlineRunner.lab)

Bias update with a laboratory result taken at `sample_time`.

## Examples using `pysoftsensor.deploy.OnlineRunner`

!

[The pysoftsensor Toolbox and the Lifecycle](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)

The pysoftsensor Toolbox and the Lifecycle

!

[Deployment: From Notebook to Plant](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)

Deployment: From Notebook to Plant
