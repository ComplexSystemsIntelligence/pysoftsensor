> Savitzky–Golay smoothing or derivative along the wavelength axis (Savitzky & Golay, 1964). deriv=1 removes constant baselines, deriv=2 also linear ones;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SavGol.html

# pysoftsensor.prep.SavGol

classpysoftsensor.prep.SavGol(*window=11*, *polyorder=2*, *deriv=1*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#SavGol)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin)

Savitzky–Golay smoothing or derivative along the wavelength axis (Savitzky & Golay, 1964).

`deriv=1` removes constant baselines, `deriv=2` also linear ones; the window length and polynomial order set the trade-off between noise suppression and band distortion.

## Examples using `pysoftsensor.prep.SavGol`

!

[Case Study: Spectroscopic Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)

Case Study: Spectroscopic Soft Sensors
