> Build the soft sensor training table: one row per laboratory sample. For every laboratory sample taken at time t, each input tag is summarised over the window (t − d − window, t − d] where d is the tag’s transport delay (delays…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html

# pysoftsensor.prep.align_lab

pysoftsensor.prep.align_lab(*process*, *lab*, *window='30min'*, *stat='mean'*, *delays=None*, *inputs=None*, *time_col='sample_time'*, *value_col='value'*, *keep=('sample_time','result_time')*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#align_lab)

Build the soft sensor training table: one row per laboratory sample.

For every laboratory sample taken at time *t*, each input tag is summarised over the window `(t−d−window,t−d]` where *d* is the tag’s transport delay (`delays`, default 0). Using the process history *before* the sample time is essential: the model must not see information that would not exist when it runs online.

Parameters:

**process**DataFrame

Historian data (time index).

**lab**DataFrame

Laboratory results with `time_col` and `value_col`.

**window**str

Length of the averaging window.

**stat**{‘mean’, ‘median’, ‘last’}

Window statistic.

**delays**dict, optional

`{tag:'20min',...}` transport delay per tag.

**inputs**list, optional

Tags to use (default: all numeric columns).

Returns:

DataFrame

Inputs, the target column `y` and the kept time columns; rows with missing inputs are dropped.

## Examples using `pysoftsensor.prep.align_lab`

!

[Soft Sensors: Closing the Measurement Gap](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)

Soft Sensors: Closing the Measurement Gap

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

[Validation and Uncertainty](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)

Validation and Uncertainty

!

[Interpretable Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)

Interpretable Soft Sensors

!

[Outlook](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)

Outlook
