> Recursive least squares with exponential forgetting. θ_k = θ_{k−1} + K_k (y_k − φ_kᵀ θ_{k−1}), K_k = P φ / (λ + φᵀ P φ), P_k = (P − K φᵀ P)/λ.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.RLSRegressor.html

# pysoftsensor.adapt.RLSRegressor

classpysoftsensor.adapt.RLSRegressor(*forgetting=0.98*, *delta=100.0*, *alpha=1.0*, *max_trace='auto'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/adapt.html#RLSRegressor)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Recursive least squares with exponential forgetting.

θ_k = θ_{k−1} + K_k (y_k − φ_kᵀ θ_{k−1}), K_k = P φ / (λ + φᵀ P φ), P_k = (P − K φᵀ P)/λ. A forgetting factor λ < 1 discounts old data with an effective memory of about 1/(1 − λ) samples. Inputs are scaled with the statistics of the initial fit.

When the inputs carry no new information (constant operation), forgetting inflates P exponentially and the next informative sample spoils the model (wind-up). Above `max_trace` the forgetting is therefore switched off (λ = 1): `"auto"` is ten times the trace of P after `fit()`, a number sets the limit, `None` removes the protection.
