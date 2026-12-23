> Shapley values of the inputs for each estimate (interventional, model-agnostic). The value of a coalition S of inputs is the average estimate when the inputs in S take their values from the row being explained and the others from…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.shapley_values.html

# pysoftsensor.explain.shapley_values

pysoftsensor.explain.shapley_values(*model*, *X*, *background*, *max_background=100*, *n_permutations=200*, *exact_max=10*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/explain.html#shapley_values)

Shapley values of the inputs for each estimate (interventional, model-agnostic).

The value of a coalition S of inputs is the average estimate when the inputs in S take their values from the row being explained and the others from the background data, v(S) = E_b[f(x_S, b_{-S})]. The Shapley value of input j averages its marginal contribution v(S ∪ {j}) − v(S) over all orderings of the inputs:

```python
φ_j = Σ_{S ⊆ N∖{j}} |S|! (p − |S| − 1)! / p! · [v(S ∪ {j}) − v(S)]

```

The values sum to f(x) − E_b[f(b)] (the *base value*, returned in the column `base`). With `p≤exact_max` inputs all 2^p coalitions are evaluated; otherwise the sum is estimated from `n_permutations` random orderings (Štrumbelj and Kononenko, 2014). For a linear model with independent background the result equals [`linear_contributions()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.explain.linear_contributions.html#pysoftsensor.explain.linear_contributions).

## Examples using `pysoftsensor.explain.shapley_values`

!

[Interpretable Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)

Interpretable Soft Sensors
