> Vibration windows of a CNC machine with logged operating states. A three-axis accelerometer on top of the machine is sampled at fs Hz (24 Hz, as the low-cost MEMS sensor of the retrofitting study of Kummer et al., 2022).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_machine_states.html

# pysoftsensor.datasets.make_machine_states

pysoftsensor.datasets.make_machine_states(*window_s=10.0*, *fs=24.0*, *mislabel=0.08*, *seed=11*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#make_machine_states)

Vibration windows of a CNC machine with logged operating states.

A three-axis accelerometer on top of the machine is sampled at `fs` Hz (24 Hz, as the low-cost MEMS sensor of the retrofitting study of Kummer et al., 2022). Every window of `window_s` seconds belongs to one of six states with very different frequencies – production and downtime dominate, tool replacement is rare (`MACHINE_STATES`). Each state leaves its fingerprint in the spectrum: characteristic tones whose frequency and amplitude vary from window to window, plus broadband noise. A fraction `mislabel` of the production and downtime windows carries the wrong label, as manual logging does.

Returns a dict with `signals` (array windows × 3 axes × samples), `labels` (the logged state of each window), `true_labels`, `fs` and `features` – a DataFrame of the mean power spectral density in five 1-Hz bands per axis (0-1 … 4-5 Hz), log10.

## Examples using `pysoftsensor.datasets.make_machine_states`

!

[Manufacturing and Beyond](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)

Manufacturing and Beyond
