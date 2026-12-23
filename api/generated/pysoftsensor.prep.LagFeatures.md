> Add lagged copies of the inputs (rows must be equidistant and in time order). lags=(0, 1, 2, 4) keeps the current value and appends values 1, 2 and 4 steps back – the input structure of a finite-impulse-response (FIR) or dynamic…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.LagFeatures.html

# pysoftsensor.prep.LagFeatures

classpysoftsensor.prep.LagFeatures(*lags=(0,1,2)*, *dropna=False*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#LagFeatures)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin)

Add lagged copies of the inputs (rows must be equidistant and in time order).

`lags=(0,1,2,4)` keeps the current value and appends values 1, 2 and 4 steps back – the input structure of a finite-impulse-response (FIR) or dynamic PLS model.
