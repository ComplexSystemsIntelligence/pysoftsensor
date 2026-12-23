> Multiplicative scatter correction against the mean spectrum of the training set. Each spectrum x is regressed on the reference r, x ≈ a + b·r, and corrected to (x − a)/b (Geladi, MacDougall & Martens, 1985).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.MSC.html

# pysoftsensor.prep.MSC

classpysoftsensor.prep.MSC[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#MSC)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin)

Multiplicative scatter correction against the mean spectrum of the training set.

Each spectrum x is regressed on the reference r, x ≈ a + b·r, and corrected to (x − a)/b (Geladi, MacDougall & Martens, 1985).

## Examples using `pysoftsensor.prep.MSC`

!

[Case Study: Spectroscopic Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)

Case Study: Spectroscopic Soft Sensors
