> Pannon Spectra: near-infrared-like absorbance spectra of a three-component blend. The analyte concentration (conc, w/w %) is the target.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_spectra.html

# pysoftsensor.datasets.make_spectra

pysoftsensor.datasets.make_spectra(*n=480*, *n_wl=300*, *seed=2026*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_spectra)

Pannon Spectra: near-infrared-like absorbance spectra of a three-component blend.

The analyte concentration (`conc`, w/w %) is the target. Each spectrum is the Beer–Lambert sum of three Gaussian-band component spectra, distorted by a baseline offset and slope, multiplicative scatter (path length), a temperature-dependent band shift and detector noise. Process variables (temperature, flows of the two feed streams, density) measured at the same time allow spectra and process data to be fused. The second half of the samples is recorded after a lamp change (an instrument-to-instrument shift), which makes calibration transfer and model maintenance visible.

Returns a [`ProcessData`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.ProcessData.html#pysoftsensor.datasets.ProcessData) whose `process` frame holds the process variables, `meta` holds the wavelength grid, and the spectra are in `meta['spectra']` (a DataFrame with one column per wavelength).

## Examples using `pysoftsensor.datasets.make_spectra`

!

[Data Reconciliation and Data Fusion](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)

Data Reconciliation and Data Fusion

!

[Case Study: Spectroscopic Soft Sensors](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)

Case Study: Spectroscopic Soft Sensors

!

[The Running Cases](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/C_cases/plot_C_cases.html)

The Running Cases
