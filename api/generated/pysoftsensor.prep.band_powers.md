> Average power spectral density of a signal in frequency bands (Welch’s method). signal is a 1-D window or a 2-D array of windows (one per row); bands a list of (f_low, f_high) pairs in Hz.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.band_powers.html

# pysoftsensor.prep.band_powers

pysoftsensor.prep.band_powers(*signal*, *fs*, *bands*, *nperseg=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#band_powers)

Average power spectral density of a signal in frequency bands (Welch’s method).

`signal` is a 1-D window or a 2-D array of windows (one per row); `bands` a list of `(f_low,f_high)` pairs in Hz. Returns one row of band powers per window.
