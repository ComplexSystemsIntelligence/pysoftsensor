> A soft sensor: input definition + model + uncertainty + applicability domain. Any scikit-learn regressor. Input tags (after features has been applied).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.SoftSensor.html

# pysoftsensor.core.SoftSensor

classpysoftsensor.core.SoftSensor(*model*, *inputs*, *window='30min'*, *delays=None*, *features=None*, *alpha=0.1*, *calib_fraction=0.25*, *ad_components=0.95*, *output_limits=None*, *name='softsensor'*, *target='y'*, *unit=''*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#SoftSensor)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A soft sensor: input definition + model + uncertainty + applicability domain.

Parameters:

**model**estimator

Any scikit-learn regressor.

**inputs**list

Input tags (after `features` has been applied).

**window**str

Averaging window of the inputs (e.g. `'30min'`).

**delays**dict, optional

Transport delay per input, `{'T_bottom':'15min'}`.

**features**callable, optional

`f(process)->process` adding engineered columns (applied in training and operation).

**alpha**float

Miscoverage of the prediction interval (0.1 → 90 % interval).

**output_limits**tuple or ‘auto’, optional

Clip the estimate to `(low,high)`; `'auto'` uses the training range of the target widened by half its span on both sides. A clipped estimate is a safeguard, not a measurement: the applicability-domain flag tells when it happens.

**calib_fraction**float

Share of the newest training samples used to calibrate the interval.

**name, target, unit**str

Descriptive fields used in the card.

card(***fields*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#SoftSensor.card)

The soft sensor card of the fitted sensor; `fields` fill the descriptive entries.

dataset(*process*, *lab*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#SoftSensor.dataset)

Training table: one row per laboratory sample (see [`align_lab()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)).

features_frame(*process*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#SoftSensor.features_frame)

The model inputs at every process time stamp, computed exactly as online.

fit(*process=None*, *lab=None*, *table=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#SoftSensor.fit)

Fit on historian + laboratory data, or on a prepared `table` (inputs + `y`).

predict(*process*, *interval=True*, *domain=True*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#SoftSensor.predict)

Estimates on the process time grid with the interval and the applicability domain.
