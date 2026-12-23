> Orthogonal least squares (OLS) ranking of candidate explanatory variables. Forward selection with Gram–Schmidt orthogonalisation: at every step the candidate whose orthogonalised regressor explains most of the remaining variance…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.ols_ranking.html

# pysoftsensor.select.ols_ranking

pysoftsensor.select.ols_ranking(*X*, *y*, *max_terms=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#ols_ranking)

Orthogonal least squares (OLS) ranking of candidate explanatory variables.

Forward selection with Gram–Schmidt orthogonalisation: at every step the candidate whose orthogonalised regressor explains most of the remaining variance of `y` (the largest *error reduction ratio*, ERR) is added. Used for root-cause analysis of energy deviations by Kulcsár et al. (2014). Returns the selected variables in order with their ERR and the cumulative explained variance.

## Examples using `pysoftsensor.select.ols_ranking`

!

[Selecting Inputs](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

Selecting Inputs

!

[Energy Monitoring with Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)

Energy Monitoring with Soft Sensors
