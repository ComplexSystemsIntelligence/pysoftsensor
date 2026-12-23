# 17 Spectroscopic Soft Sensors

> A spectrometer measures hundreds of absorbances at once, and none of them is the quantity we want.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html

## Chapter 17
Spectroscopic Soft Sensors

A spectrometer measures hundreds of absorbances at once, and none of them is the quantity we want. The step from a spectrum to a concentration is a soft sensor – the most widespread kind in the pharmaceutical, food and petrochemical industries, under the name of process analytical technology (PAT) or chemometric calibration. This chapter applies the lifecycle of chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) to a simulated spectroscopic data set: near-infrared-like spectra of a three-component blend, distorted by scatter, baseline shifts and a temperature-dependent band shift, with a lamp change halfway through. It shows which pre-processing removes which distortion, how process data fused with the spectra improve the sensor, and how to keep a spectroscopic sensor valid when the instrument changes.

By the end of the chapter, the reader will be able to explain the physical distortions of process spectra and the pre-processing methods that address them; build and validate a PLS calibration with pre-processing as part of the model; interpret a regression vector against the spectra of the components; fuse spectra with process measurements; and plan the maintenance of a spectroscopic sensor across instrument changes.

| Lifecycle stage | Spectroscopic calibration and fusion |
|---|---|
| Good practice asks | Robust calibration across instruments and conditions. |
| Question | How are spectra turned into a reliable concentration estimate? |
| Input | Near-infrared-like spectra, process variables and laboratory references. |
| Result | A preprocessed, validated calibration and its fusion with process data. |

### 17.1 From spectra to concentrations

By the Beer–Lambert law, the absorbance spectrum of a mixture is, ideally, a weighted sum of the spectra of its components, the weights being their concentrations. A calibration inverts this relation: it estimates the concentration of one component from the whole spectrum. Because the spectra of the components overlap and the absorbances at neighbouring wavelengths are almost perfectly correlated, the natural model is PLS regression on all wavelengths [[26], [47]] – the same model as for process soft sensors (chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning)), applied to a few hundred instead of a few inputs.

Real process spectra deviate from the ideal in ways that have nothing to do with composition:

- Multiplicative scatter – path length, particle size, bubbles – scales the whole spectrum.
- Additive baseline offsets and slopes come from the instrument, the window, stray light.
- Band shifts follow the temperature (hydrogen bonding moves the overtone bands).
- Instrument changes – a new lamp, detector or probe – change the baseline and the response.

The Pannon Spectra case has all four (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)): 480 spectra at 300 wavelengths between 1100 and 2500 nm, taken every 45 minutes, each with a laboratory reference (repeatability 0.15 w/w %) and with the process measurements of the blending step – temperature, the two feed flows and a density meter. The lamp is replaced after the first half; the first 60 % of the first half is used for calibration, the rest of the first half for validation, and the second half shows the effect of the lamp change.

![Figure 17.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/17_spectra/plot_17_spectra_1.png)

Figure 17.1. Simulated spectra, raw (left) and after first-derivative Savitzky–Golay filtering and standard normal variate scaling (right), coloured by the analyte concentration. Scatter and baseline dominate the raw spectra; after pre-processing the differences follow the composition.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/17_spectra/plot_17_spectra.ipynb)[Example `plot_17_spectra.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)

### 17.2 Pre-processing as part of the model

Each pre-processing method addresses one kind of distortion [[129]]:

- Standard normal variate (SNV) centres and scales each spectrum by its own mean and standard deviation, removing additive offsets and multiplicative scatter [[130]].
- Multiplicative scatter correction (MSC) regresses each spectrum on the mean calibration spectrum and removes the fitted offset and slope [[131]].
- Savitzky–Golay derivatives [[132]] remove constant baselines (first derivative) and linear baselines (second derivative), while smoothing the noise; they also sharpen overlapping bands.

Pre-processing is part of the model: in pysoftsensor the methods are scikit-learn transformers, placed in a pipeline before the PLS regression, so that they are fitted on the calibration data only – MSC learns its reference spectrum there – and applied identically to every new spectrum. The number of PLS components is chosen by cross-validation with the one-standard-error rule (section [4.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#partial-least-squares)). 

Example 17.1 Which pre-processing?

Task. Compare six pre-processing options for a PLS calibration of the analyte, on spectra from the same lamp and after a lamp change.

What we compute. Each option is a pipeline with PLS; the number of components is chosen on the calibration set; errors against the true concentration.

```
PRE = {
    "none": ,
    "SNV": [pss.prep.SNV()],
    "MSC": [pss.prep.MSC()],
    "SG 1st derivative": [pss.prep.SavGol(15, 2, 1)],
    "SG 2nd derivative": [pss.prep.SavGol(21, 2, 2)],
    "SG 1st derivative + SNV": [pss.prep.SavGol(15, 2, 1), pss.prep.SNV()],
}
models, rows = {}, {}
for k, steps in PRE.items():
    m = make_pipeline(*steps, pss.models.PLSRegressor(max_components=15)).fit(
        X.iloc[cal], y[cal]
    )
    models[k] = m
    p_val, p_post = m.predict(X.iloc[val]), m.predict(X.iloc[post])
    rows[k] = {
        "components": m[-1].n_components_,
        "RMSE validation": rmse(p_val, y_true[val]),
        "RMSE after lamp change": rmse(p_post, y_true[post]),
        "bias after lamp change": float(np.mean(p_post - y_true[post])),
    }

```

Example 17_spectra/plot_17_spectra:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/17_spectra/plot_17_spectra.ipynb)

Table 17.1. PLS calibrations of the analyte concentration with different pre-processing: number of components chosen by cross-validation on the calibration set, RMSE against the true concentration on the validation set (same lamp) and after the lamp change, and the mean error after the lamp change [w/w %].

|  | components | RMSE validation | RMSE after lamp change | bias after lamp change |
|---|---|---|---|---|
| none | 6 | 0.468 | 0.498 | -0.139 |
| SNV | 5 | 0.453 | 0.355 | -0.063 |
| MSC | 4 | 0.478 | 0.345 | 0.021 |
| SG 1st derivative | 5 | 0.452 | 0.498 | -0.104 |
| SG 2nd derivative | 5 | 0.478 | 0.495 | -0.113 |
| SG 1st derivative + SNV | 8 | 0.35 | 0.276 | -0.094 |

What we see. The combination of a first derivative and SNV gives the most accurate calibration (RMSE 0.35 on validation, 0.28 after the lamp change, against 0.47 and 0.50 without pre-processing; table [17.1]).

Lesson. The lamp change, which adds an offset and a slope to every spectrum, shifts the raw calibration by a small bias but hardly affects the pre-processed ones – partly because the methods remove offsets and slopes, and partly because the calibration data already contained baseline variation of similar size. A calibration built on spectra from one perfectly stable day would be much more fragile; calibration data should contain the nuisance variation that operation will bring.

### 17.3 Reading the regression vector

A spectroscopic calibration can be checked against chemistry. The PLS regression vector – the weight of each wavelength in the estimate – should be large where the analyte absorbs and where it differs from the other components.

![Figure 17.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/17_spectra/plot_17_spectra_2.png)

Figure 17.2. Regression vector of the SG first-derivative + SNV calibration (top) and the derivatives of the pure-component spectra of the simulator (bottom). Some of the large weights sit on the analyte bands (around 1200, 1700 and 2100–2300 nm); the oscillating weights above 2400 nm, where no component absorbs, fit noise.

The calibration of the simulated spectra passes the check only in part (fig. [17.2]). Its weights follow the analyte’s bands, but beyond 2400 nm, where none of the components absorbs and the pre-processed spectra are almost flat, it puts large oscillating weights on what can only be noise. A regression vector with large weights where nothing absorbs is a warning sign: the model has learnt noise, a baseline artefact or a correlated nuisance – and may not survive the next instrument change. Trimming the wavelength range to the informative region is the usual remedy (Exercise 4).

### 17.4 Fusing spectra and process data

The remaining error of the calibration is more than twice the laboratory’s repeatability. Part of it comes from the temperature: the bands shift by 0.6 nm per ∘C, which the derivative turns into a change of shape that resembles a change of composition. The sample temperature is measured by the process – so the calibration can use it. Three ways of fusing it with the spectra are common: temperature as an extra input, interaction terms between temperature and the spectra (which let the model correct the band shift locally), and separate calibrations for temperature ranges. A soft sensor from the process data alone – here the density meter and the temperature – is the baseline. 

Example 17.2 Spectra and temperature

Task. Can the measured sample temperature correct the band shift that limits the calibration?

What we compute. Four calibrations: the process data alone (density and temperature), the pre-processed spectra, the spectra with the temperature as an extra input, and the spectra with temperature and temperature × spectrum interaction terms.

```
proc = spectra.process
Zs = (Z - Z[cal].mean(0)) / Z[cal].std(0)
Tz = ((proc["T"] - proc["T"].iloc[cal].mean()) / proc["T"].iloc[cal].std()).to_numpy()[
    :, None
]
inputs = {
    "process data (density, T)": proc[["density", "T"]].to_numpy(),
    "spectra": Zs,
    "spectra + T": np.hstack([Zs, Tz]),
    "spectra + T + T × spectra": np.hstack([Zs, Tz, Tz * Zs[:, ::10]]),
}
rows = {}
for k, F in inputs.items():
    mdl = (
        LinearRegression()
        if F.shape[1] < 5
        else pss.models.PLSRegressor(max_components=20)
    )
    mdl.fit(F[cal], y[cal])
    rows[k] = {
        "RMSE validation": rmse(mdl.predict(F[val]), y_true[val]),
        "RMSE after lamp change": rmse(mdl.predict(F[post]), y_true[post]),
    }

```

Example 17_spectra/plot_17_spectra:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/17_spectra/plot_17_spectra.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/17_spectra/plot_17_spectra.ipynb)

Table 17.2. Data fusion: RMSE [w/w %] against the true concentration of calibrations using the process data alone, the pre-processed spectra alone, the spectra with temperature as an extra input, and the spectra with temperature and temperature×spectrum interaction terms (every tenth wavelength).

|  | RMSE validation | RMSE after lamp change |
|---|---|---|
| process data (density, T) | 1.32 | 1.31 |
| spectra | 0.35 | 0.276 |
| spectra + T | 0.349 | 0.275 |
| spectra + T + T × spectra | 0.237 | 0.211 |

What we see. The density meter alone gives 1.3 w/w %; temperature as a simple extra input changes nothing (0.349 against 0.350); with interaction terms the error falls to 0.24 on validation and 0.21 after the lamp change (table [17.2]).

Lesson. The density meter alone cannot replace the spectrometer: density depends on all components and on the temperature. Temperature as a simple extra input does not help either, because the band shift is not additive. Fused with the spectra through interaction terms, which let the model correct the shift wavelength by wavelength, it removes about a third of the remaining error.

The same principle carries over from one spectrum and one process variable to several analytical techniques: in refinery laboratory applications, fusing the data of different measurements, at the level of the data, of extracted features or of the model outputs, improved the accuracy of machine learning estimates of product qualities [[85]]. Running such fused models routinely is what the edge framework of section [12.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#an-edge-framework-for-development-and-operation) was built for. Fusion of this kind is the rule in PAT applications: the spectrum carries the chemistry, the process measurements carry the conditions that distort it.

### 17.5 Maintaining a spectroscopic sensor

Instrument changes are the typical life events of a spectroscopic soft sensor: lamps age and are replaced, probes foul and are cleaned, spectrometers are serviced or exchanged. Three tools keep a calibration valid:

- Robust calibration design: include the expected nuisance variation – temperatures, baselines, scatter, ideally several instruments – in the calibration data, and pre-process it away.
- Calibration transfer: when a new instrument behaves differently, a few transfer samples measured on both are used to map one to the other (direct and piecewise direct standardisation) or to correct the prediction with a slope and bias; the bias update of chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance) is the simplest case.
- Monitoring: the applicability domain of section [13.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#the-applicability-domain), computed on the pre-processed spectra, flags spectra unlike the calibration – air bubbles, a fouled probe, an unexpected component; residual charts against the laboratory confirm accuracy. Standards such as ASTM D6122 describe the statistical validation of multivariate spectroscopic analysers [[97]].

In the pharmaceutical industry, spectroscopic calibrations used for process control or release are validated and maintained under the PAT framework [[123]]; the soft sensor card and the registry of chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) fit its documentation and change-control requirements.

The method in brief

A spectroscopic soft sensor.

1.
Design the calibration set to cover the composition range and the expected nuisance variation (temperature, baseline, scatter, instruments); measure laboratory references carefully.

2.
Put the pre-processing (SNV or MSC against scatter, Savitzky–Golay derivatives against baselines) into the model pipeline; choose it and the number of PLS components by cross-validation.

3.
Check the regression vector against the component spectra.

4.
Fuse the spectra with the process measurements that distort them, such as temperature.

5.
Monitor with the applicability domain of the pre-processed spectra and laboratory residual charts; handle instrument changes with transfer samples and bias correction.

Sample prompts for an AI assistant

- “I have NIR spectra of a [product] with reference values. Write a scikit-learn pipeline that compares SNV, MSC and Savitzky–Golay derivatives before PLS, chooses the number of components by grouped cross-validation over sampling days, and plots the regression vector.”
- “Our NIR analyser’s lamp was replaced and the predictions are biased. Explain slope/bias correction and piecewise direct standardisation, and how many transfer samples each needs.”

The principal component analysis behind spectral calibration is introduced in the [exploratory analysis](https://complexsystemsintelligence.github.io/data-mining/chapters/04-exploratory-analysis.html) chapter of the Data Science textbook [[11]]; locally weighted PLS has been applied to pharmaceutical spectra by [[55]], and the FDA’s PAT guidance [[123]] frames the validation of such sensors.

### 17.6 Summary

- Spectroscopic calibrations are soft sensors on hundreds of correlated inputs; PLS is their standard model.
- Scatter, baselines, band shifts and instrument changes distort process spectra; SNV, MSC and Savitzky–Golay derivatives remove them and belong in the model pipeline.
- Calibration data should contain the nuisance variation of operation; then instrument changes such as a lamp replacement do little harm.
- The regression vector can be checked against the component spectra.
- Fusing process measurements such as temperature with the spectra corrects band shifts.
- Monitoring, transfer samples and bias correction keep a spectroscopic sensor valid.

Next. From quality, measured or inferred, chapter [18](https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html#energy-monitoring-with-soft-sensors) turns to energy: a soft sensor that estimates how much fuel a well-run plant would need, and finds the causes when it needs more.

### Review questions



1.
Which distortions of a spectrum do SNV, MSC and a second derivative remove?

2.
Why must pre-processing be fitted on the calibration data only?

3.
What does a regression vector with large weights outside the absorption bands suggest?

4.
Why does the temperature affect a NIR calibration, and how can process data help?

5.
What is calibration transfer, and when is it needed?

### Exercises



1.
Window width. Vary the Savitzky–Golay window from 7 to 31 points. How do the number of components and the error change?

2.
A fragile calibration. Calibrate on the 50 spectra with the smallest baseline offsets only. How does this calibration perform after the lamp change, with and without pre-processing?

3.
Slope and bias correction. Use the first ten spectra after the lamp change as transfer samples: fit a slope and bias between predictions and references, and apply it to the rest.

4.
Wavelength range. Trim the spectra to 1150–2400 nm, or select intervals with the VIP scores of chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors). Does the regression vector become smoother, and does the calibration perform as well?
