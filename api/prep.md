> Data preparation for soft sensors. The steps that decide most of a soft sensor’s quality happen before any model is fitted: matching infrequent, delayed laboratory results with the right slice of the process history, estimating…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/prep.html

# Data preparation

Data preparation for soft sensors.

The steps that decide most of a soft sensor’s quality happen before any model is fitted: matching infrequent, delayed laboratory results with the right slice of the process history, estimating transport delays, removing spikes and frozen values, recognising steady states and operating regimes. The functions here work on time-indexed [`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame) objects (the historian) and on laboratory tables with `sample_time`, `result_time` and `value`.

Laboratory alignment, delays, spikes, frozen values, steady states, regimes, spectral pre-processing, residence-time mixing, oversampling.

## Classes

| [`LagFeatures`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.LagFeatures.html#pysoftsensor.prep.LagFeatures)([lags, dropna]) | Add lagged copies of the inputs (rows must be equidistant and in time order). |
|---|---|
| [`OperatingRegimes`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.OperatingRegimes.html#pysoftsensor.prep.OperatingRegimes)([n_regimes, random_state, ...]) | Identify operating regimes with a Gaussian mixture model on scaled inputs. |
| [`SNV`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SNV.html#pysoftsensor.prep.SNV)() | Standard normal variate: centre and scale every spectrum by its own mean and std. |
| [`MSC`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.MSC.html#pysoftsensor.prep.MSC)() | Multiplicative scatter correction against the mean spectrum of the training set. |
| [`SavGol`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.SavGol.html#pysoftsensor.prep.SavGol)([window, polyorder, deriv]) | Savitzky–Golay smoothing or derivative along the wavelength axis (Savitzky & Golay, 1964). |

## Functions

| [`smote`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.smote.html#pysoftsensor.prep.smote)(X, y[, k, target, random_state]) | Synthetic Minority Oversampling Technique (Chawla et al., 2002). |
|---|---|
| [`borderline_smote`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.borderline_smote.html#pysoftsensor.prep.borderline_smote)(X, y[, k, m, target, ...]) | Borderline-SMOTE (Han, Wang and Mao, 2005; variant 1). |
| [`band_powers`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.band_powers.html#pysoftsensor.prep.band_powers)(signal, fs, bands[, nperseg]) | Average power spectral density of a signal in frequency bands (Welch's method). |
| [`segment_timeseries`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.segment_timeseries.html#pysoftsensor.prep.segment_timeseries)(X[, n_segments, ...]) | Bottom-up segmentation of a multivariate time series into homogeneous periods. |
| [`hampel`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.hampel.html#pysoftsensor.prep.hampel)(s[, window, n_sigmas]) | Hampel identifier: flag points far from the rolling median. |
| [`clean_spikes`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.clean_spikes.html#pysoftsensor.prep.clean_spikes)(df[, window, n_sigmas, columns]) | Apply [`hampel()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.hampel.html#pysoftsensor.prep.hampel) column by column; returns the cleaned frame and the outlier mask. |
| [`flatline`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.flatline.html#pysoftsensor.prep.flatline)(df[, min_duration, tol]) | Flag frozen (flat-lined) values: runs where the signal changes by at most `tol`. |
| [`range_check`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.range_check.html#pysoftsensor.prep.range_check)(df, limits) | Flag values outside physically plausible limits, `{tag:(low,high)}`. |
| [`quality_report`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.quality_report.html#pysoftsensor.prep.quality_report)(df[, window, n_sigmas, flat]) | Share of missing, spiky and frozen samples per tag – a first look at a historian export. |
| [`steady_state`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.steady_state.html#pysoftsensor.prep.steady_state)(s[, window, slope_tol, std_tol]) | Steady-state indicator from a rolling linear slope and rolling standard deviation. |
| [`estimate_delay`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.estimate_delay.html#pysoftsensor.prep.estimate_delay)(x, y[, max_lag, step]) | Estimate the dead time from `x` to `y` by cross-correlation of the differenced signals. |
| [`align_lab`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(process, lab[, window, stat, ...]) | Build the soft sensor training table: one row per laboratory sample. |
| [`lab_outliers`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(lab[, value_col, window, n_sigmas]) | Flag suspicious laboratory results with a Hampel identifier on the lab sequence. |
| [`pressure_compensate`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.pressure_compensate.html#pysoftsensor.prep.pressure_compensate)(T, P, slope, P0) | Pressure-compensated temperature `T−slope·(P−P0)`. |
| [`mixing_filter`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.mixing_filter.html#pysoftsensor.prep.mixing_filter)(u, tau[, initial]) | First-order (perfectly mixed tank) filter with a possibly time-varying time constant. |
