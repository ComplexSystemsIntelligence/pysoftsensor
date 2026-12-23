> Ranking of deployed soft sensor models by their agreement with the reference method.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.ModelBoard.html

# pysoftsensor.validate.ModelBoard

classpysoftsensor.validate.ModelBoard(*n_request=10*, *window=50*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#ModelBoard)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Ranking of deployed soft sensor models by their agreement with the reference method.

Every model is judged against the reproducibility limit `R` of the reference measurement of its target (after Hanzelik et al., 2022): an estimate whose deviation from a new reference result exceeds `R` is an *indication*. The board ranks the models by the share of indications among recent reference results (the overshoot), worst first, and raises a validation request for a model when its count of indications since its last validation reaches `n_request`.

Use [`add()`] for every new reference result, `ranking()` for the board and `validated()` after a model has been checked or recalibrated.

add(*name*, *time*, *estimate*, *reference*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#ModelBoard.add)

Record one comparison; returns True if it raises a validation request.

## Examples using `pysoftsensor.validate.ModelBoard`

!

[Deployment: From Notebook to Plant](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)

Deployment: From Notebook to Plant
