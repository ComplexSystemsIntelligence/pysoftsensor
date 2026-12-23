> Locally weighted PLS (LW-PLS). For every query x_q the training samples get the weight ω_i = exp(−d_i / (φ · σ_d)) where d_i is the Euclidean distance in the autoscaled input space and σ_d its standard deviation;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.LWPLS.html

# pysoftsensor.models.LWPLS

classpysoftsensor.models.LWPLS(*n_components=3*, *phi=1.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/models.html#LWPLS)

Bases: [`RegressorMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.RegressorMixin.html#sklearn.base.RegressorMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Locally weighted PLS (LW-PLS).

For every query x_q the training samples get the weight `ω_i=exp(−d_i/(φ·σ_d))` where d_i is the Euclidean distance in the autoscaled input space and σ_d its standard deviation; a weighted PLS model with `n_components` latent variables is then built around the query. Small φ gives very local models (flexible, noisy), large φ approaches global PLS. The algorithm follows Kim et al. (2011, *Int. J. Pharm.* 421, 269–274).

## Examples using `pysoftsensor.models.LWPLS`

!

[Data-Driven Models](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

Data-Driven Models
