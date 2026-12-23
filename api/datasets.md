> Simulated industrial datasets with known ground truth. Real plant data are rarely shareable, and even when they are, nobody knows the true value of the quality variable between two laboratory samples.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/datasets.html

# Simulated plants and benchmarks

Simulated industrial datasets with known ground truth.

Real plant data are rarely shareable, and even when they are, nobody knows the *true* value of the quality variable between two laboratory samples. The simulators in this module generate three running cases whose structure follows published industrial soft sensor applications, but whose hidden truth (the quality variable at every time step, the planted faults and drifts) is returned as well. Every method can therefore be judged against the true answer.

- [`make_column()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column) – **Pannon Column**, a debutanizer: butane (C4) content of the bottom product estimated from tray temperatures, pressure and flows. Laboratory samples every eight hours with a delay, an online gas chromatograph with outages and drift, a closed temperature control loop, two operating modes, an unmeasured feed-quality drift and sensor faults.

- [`make_polymer()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer) – **Pannon Polymer**, a gas-phase polyethylene reactor: melt index of the product during grade transitions; the target follows a semi-mechanistic structure (instantaneous kinetics plus residence-time mixing), so hybrid models can be tested.

- [`make_spectra()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_spectra.html#pysoftsensor.datasets.make_spectra) – **Pannon Spectra**: near-infrared-like spectra and process variables of a blending step, for spectral pre-processing, PLS calibration and data fusion.

All generators are deterministic for a given `seed`. [`load_debutanizer()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.load_debutanizer.html#pysoftsensor.datasets.load_debutanizer) and [`load_sru()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.load_sru.html#pysoftsensor.datasets.load_sru) download the classic benchmark sets of Fortuna et al. (2007) from OpenML when an internet connection is available.

Simulators with known truth and planted faults: column, polymer reactor, spectra, furnace, blending tank, assembly line, machine tool; loaders of public benchmarks.

## Classes

| [`ProcessData`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.ProcessData.html#pysoftsensor.datasets.ProcessData)(process, lab[, analyser, truth, ...]) | Container of a simulated (or real) soft sensor case. |
|---|---|

## Functions

| [`make_column`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)([days, freq_min, seed, start]) | Pannon Column: a debutanizer with a butane soft sensor. |
|---|---|
| [`make_polymer`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer)([days, freq_min, seed, start]) | Pannon Polymer: melt index (MI) of a gas-phase polyethylene reactor. |
| [`make_spectra`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_spectra.html#pysoftsensor.datasets.make_spectra)([n, n_wl, seed]) | Pannon Spectra: near-infrared-like absorbance spectra of a three-component blend. |
| [`make_blending`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_blending.html#pysoftsensor.datasets.make_blending)([n, seed, volume, dt, noise]) | Well-mixed blending tank with five inlet streams of unmeasured property. |
| [`make_assembly_line`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_assembly_line.html#pysoftsensor.datasets.make_assembly_line)([n_products, n_types, seed]) | Paced assembly line with fixture sensors: activity times of a wire-harness-type product. |
| [`make_furnace`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_furnace.html#pysoftsensor.datasets.make_furnace)([days, seed, start]) | Pannon Furnace: fired duty of a crude/vacuum furnace for energy monitoring. |
| [`make_machine_states`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_machine_states.html#pysoftsensor.datasets.make_machine_states)([window_s, fs, ...]) | Vibration windows of a CNC machine with logged operating states. |
| [`load_debutanizer`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.load_debutanizer.html#pysoftsensor.datasets.load_debutanizer)() | Debutanizer benchmark of Fortuna et al. (2007): inputs u1–u7, output y (butane). |
| [`load_sru`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.load_sru.html#pysoftsensor.datasets.load_sru)() | Sulphur recovery unit benchmark of Fortuna et al. (2007): five inputs, two outputs. |
