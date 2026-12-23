> Generalised additive model: y = b + Σ_j s_j(x_j) with cubic B-spline shape functions.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.SplineGAM.html

# pysoftsensor.models.SplineGAM

classpysoftsensor.models.SplineGAM(*n_knots=5*, *degree=3*, *alpha='cv'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#SplineGAM)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Generalised additive model: y = b + Σ_j s_j(x_j) with cubic B-spline shape functions.

Each shape function is a penalised (ridge) combination of B-splines (the penalty is chosen by efficient leave-one-out cross-validation when `alpha='cv'`), so the model captures smooth nonlinear effects while every input’s contribution can still be plotted – the kind of transparency operators and process engineers ask for. [`shape_functions()`] returns the curves.

contributions(*X*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#SplineGAM.contributions)

Additive contribution s_j(x_j) of each input for every row of `X`.

shape_functions(*n=100*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#SplineGAM.shape_functions)

Shape function of every input on a grid over its training range.

## Examples using `pysoftsensor.models.SplineGAM`

!

[Data-Driven Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

Data-Driven Models

!

[Interpretable Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)

Interpretable Soft Sensors
