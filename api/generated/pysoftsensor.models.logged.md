> Wrap a regressor so that it is fitted on ln(y) and predicts in the original units.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html

# pysoftsensor.models.logged

pysoftsensor.models.logged(*model*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#logged)

Wrap a regressor so that it is fitted on ln(y) and predicts in the original units.

For positive targets that span orders of magnitude (impurity compositions, melt index), a model of the logarithm often matches the physics and guarantees positive estimates.

## Examples using `pysoftsensor.models.logged`

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs

!

[Outlook](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)

Outlook
