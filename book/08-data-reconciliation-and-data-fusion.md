# 8 Data Reconciliation and Data Fusion

> A soft sensor is one more estimate among the many a plant produces: flow meters, analysers, laboratory results and other soft sensors all say something about the same process, and they rarely agree.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html

## Chapter 8
Data Reconciliation and Data Fusion

A soft sensor is one more estimate among the many a plant produces: flow meters, analysers, laboratory results and other soft sensors all say something about the same process, and they rarely agree. This chapter treats two ways of making them agree. Data reconciliation adjusts measurements so that they satisfy the balance equations they must obey, and uses the size of the adjustments to detect gross errors. Data fusion combines estimates of the same quantity from sources of different speed, accuracy and availability – a soft sensor and an analyser, spectra and process variables. Both turn redundancy into accuracy and into a way of finding faulty instruments.

Reconciliation is treated here only as far as soft sensors need it; the companion book Data Reconciliation in Python [[13]] develops it in full. The chapter prepares the next one, on the placement of sensors, where redundancy becomes a design criterion.

By the end of the chapter, the reader will be able to formulate linear data reconciliation as a constrained weighted least-squares problem and solve it; explain how gross errors are detected and how reconciliation supports soft sensors; fuse estimates by inverse-variance weighting and understand why biased sources must be corrected first; and compare low- and mid-level fusion of spectra and process variables.

| Lifecycle stage | Development and operation: consistent estimates |
|---|---|
| Good practice asks | Estimates that satisfy balances; redundancy used to detect faulty instruments. |
| Question | How can balances and several estimates of the same quantity be combined? |
| Input | Measured flows and compositions, analyser readings, soft sensor estimates. |
| Result | Reconciled measurements, gross error flags and fused estimates. |

### 8.1 Why measurements need reconciling

The flows entering a unit must equal the flows leaving it (at steady state, without accumulation); the components must balance, and so must the energy. Measured values never satisfy these equations exactly: every meter has random errors, and some have systematic ones – a fouled orifice plate, a miscalibrated transmitter, a stuck valve position. Data reconciliation finds the values closest to the measurements, in the sense of their accuracies, that satisfy the balances exactly [[78], [79], [80]]. The method goes back to [[78]]; [[79]] reviews its development and [[80]] is the standard textbook. For linear constraints 𝐀𝐱=𝐛 and independent measurement errors with variances σi2 (Σ=diag(σi2)) the problem is

| 𝐱^=arg⁡min𝐱(𝐱−𝐱m)⊤Σ−1(𝐱−𝐱m)subject to𝐀𝐱=𝐛, | (8.1) |
|---|---|

with the closed-form solution

| 𝐱^=𝐱m−Σ𝐀⊤(𝐀Σ𝐀⊤)−1(𝐀𝐱m−𝐛). | (8.2) |
|---|---|

Inaccurate measurements are adjusted more than accurate ones. The reconciled values are more precise than the raw ones – the balances add information – and the adjustments themselves are a diagnostic signal.

### 8.2 Gross errors

If all errors are random, the constraint residual 𝐫=𝐀𝐱m−𝐛 has zero mean and covariance 𝐕=𝐀Σ𝐀⊤. The global test compares 𝐫⊤𝐕−1𝐫 with a χ2 distribution whose degrees of freedom equal the number of independent balances; the measurement test names the measurement with the largest standardised adjustment; and serial elimination removes suspects until the global test passes [[80]]. Whether a gross error can be located, not only detected, depends on the redundancy of the network – an argument for redundant sensors that do not improve the estimate itself, taken up in chapter [9](https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html#where-to-measure-sensor-placement).

![Figure 8.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/08-network.png)

Figure 8.1. The simulated mixer–splitter network of ?? 8.1. Five meters measure the flows of two balances; the balances make the measurements redundant, so a biased meter can be detected.



Example 8.1 A biased flow meter

Task. Five meters measure the flows of a mixer and a splitter (fig. [8.1]); from hour 100, meter F3 reads 4 % too high. Does reconciliation notice, and what does it do to the reconciled values?

What we compute. 200 hours of simulated measurements with known meter accuracies are reconciled with eq. ([8.2]); the global test is run every hour.

```
streams = ["F1", "F2", "F3", "F4", "F5"]
A = pss.reconcile.unit_balance_matrix(
    streams, {"mixer": (["F1", "F2"], ["F3"]), "splitter": (["F3"], ["F4", "F5"])}
)
rng = np.random.default_rng(1)
hours = pd.date_range("2026-01-01", periods=200, freq="h")
F1 = 40 + 2 * np.sin(np.arange(200) / 15) + rng.normal(0, 0.3, 200)
F2 = 25 + rng.normal(0, 0.3, 200)
F3 = F1 + F2
F4 = 0.55 * F3
true = pd.DataFrame(
    {"F1": F1, "F2": F2, "F3": F3, "F4": F4, "F5": F3 - F4}, index=hours
)
sigma = pd.Series({"F1": 0.4, "F2": 0.3, "F3": 0.6, "F4": 0.4, "F5": 0.4})
meas = true + rng.normal(0, 1, true.shape) * sigma.to_numpy()
meas.loc[hours[100] :, "F3"] *= 1.04
dr = pss.reconcile.DataReconciler(A, sigma)
rec, tests = dr.transform(meas), dr.tests(meas)

```

Example 08_reconciliation/plot_08_reconciliation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/08_reconciliation/plot_08_reconciliation.ipynb)

![Figure 8.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/08_reconciliation/plot_08_reconciliation_1.png)

Figure 8.2. Data reconciliation of the simulated mixer–splitter network over 200 hours. Top: the measured and reconciled flow of the biased meter F3 and its true value. Bottom: the p-value of the global test; after the bias appears at hour 100 the test rejects most of the time.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/08_reconciliation/plot_08_reconciliation.ipynb)[Example `plot_08_reconciliation.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)

What we see. Before the bias, the global test rejects in 5 % of the hours, as its significance level promises; afterwards in 92 %, and the measurement test names F3 as the suspect. The reconciled F3 is pulled towards the balances but stays biased, because the bias is spread over the other meters (fig. [8.2]).

Lesson. Reconciliation with a gross error in the data distributes the error instead of removing it. The tests are what make reconciliation useful: they detect the error and name the suspect, after which the meter can be excluded or corrected.

The companion book develops what this chapter only sketches: [linear](https://complexsystemsintelligence.github.io/datareconciliation/book/04-linear-reconciliation.html), [nonlinear](https://complexsystemsintelligence.github.io/datareconciliation/book/05-nonlinear-reconciliation.html), [dynamic](https://complexsystemsintelligence.github.io/datareconciliation/book/07-dynamic-reconciliation.html) and [multi-scale](https://complexsystemsintelligence.github.io/datareconciliation/book/08-hierarchical-and-multi-scale-reconciliation.html) reconciliation, [gross errors and model errors](https://complexsystemsintelligence.github.io/datareconciliation/book/06-when-the-assumptions-fail-gross.html), the design of measurement networks and parameter estimation, and, in its second half, soft sensors seen from the balances – in particular [reconciliation before and beside the soft sensor](https://complexsystemsintelligence.github.io/datareconciliation/book/15-reconciliation-before-and-beside-the.html) [[13]].

### 8.3 Reconciliation and soft sensors

Data reconciliation and soft sensors support each other in several ways.

- Better inputs. Reconciled flows and compositions are more precise than raw measurements and free of known gross errors; a soft sensor that uses them inherits their quality.
- Unmeasured quantities. Balances can estimate unmeasured streams when the network is observable; combined with flowsheet models they estimate states such as catalyst activity. [[81]] monitored catalyst deactivation online in this way, by reconciling measurements with a flowsheeting model.
- Soft sensors as measurements. A soft sensor estimate with a known uncertainty can enter the reconciliation as one more measurement; a gross error then points either to an instrument or to the soft sensor itself.
- Hierarchical fusion. When several soft sensors estimate related quantities – compositions of streams that must balance – reconciling their estimates makes them consistent and more accurate. [[82]] developed this idea as a hierarchical, data-reconciliation-based fusion of machine learning models.
- Sensor placement. The choice of measurements determines which variables are observable and which gross errors detectable; placement for reconciliation must consider operating regimes [[83]].

### 8.4 Fusing estimates of the same quantity

Data fusion combines information from several sources about the same quantity. Three levels are usually distinguished:

- Low-level fusion concatenates the raw data of the sources and builds one model.
- Mid-level fusion extracts features from each source (e.g. latent variables) and builds a model on the combined features; multiblock PLS formalises this [[84]].
- High-level fusion combines the outputs of separate models, for example by weighted averaging.

For two unbiased estimates ŷ1 and ŷ2 with independent errors of variances σ12 and σ22, the minimum-variance combination is

| ŷ=σ22ŷ1+σ12ŷ2σ12+σ22,σŷ2=σ12σ22σ12+σ22, | (8.3) |
|---|---|

which is never worse than the better of the two. The bias update of a soft sensor (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)) is itself a fusion: it combines the fast, possibly biased soft sensor with the slow, unbiased laboratory. The conditions behind eq. ([8.3]) – unbiased sources with known and independent errors – are exactly the ones that fail in practice. 

Example 8.2 An analyser and a soft sensor

Task. The column has two continuous estimates of the bottom composition: the gas chromatograph, which drifts and has outages, and the soft sensor (PLS on the logarithm, with bias update). Is their fusion better than either?

What we compute. The two are fused with eq. ([8.3]), with error variances estimated against the laboratory results – first with the raw analyser, then with an analyser whose bias is itself updated from the laboratory. The analyser reading is held for at most 30 minutes; during outages the fused estimate falls back on the soft sensor. Errors over four months of operation are measured against the true composition.

```
def lab_var(est):
    return np.nanvar(est.reindex(L.index, method="pad") - L.value)


def fuse(a, b):
    va, vb = lab_var(a), lab_var(b)
    return pd.Series(np.where(a.notna(), (vb * a + va * b) / (va + vb), b), index=idx)

```

Example 08_reconciliation/plot_08_reconciliation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/08_reconciliation/plot_08_reconciliation.ipynb)

Table 8.1. Fusing the gas chromatograph and the soft sensor of the simulated column over four months of operation (error against the true composition, mol %). ’Available’ is the share of time an estimate exists.

|  | RMSE | bias | available |
|---|---|---|---|
| analyser (raw) | 0.091 | 0.031 | 0.983 |
| analyser (bias-corrected) | 0.058 | -0.004 | 0.983 |
| soft sensor | 0.062 | -0.008 | 0.998 |
| fused: raw analyser + soft sensor | 0.065 | 0.011 | 0.998 |
| fused: corrected analyser + soft sensor | 0.06 | -0.003 | 0.998 |

What we see. The raw analyser is the least accurate source in this period (RMSE 0.091 mol %) because of its calibration drift; fusing it with the soft sensor as if it were unbiased gives 0.065, worse than the soft sensor alone (0.062). Correcting the analyser’s bias with the laboratory brings it to 0.058, and the fused estimate to 0.060 – close to the better source, and available whenever either source is (table [17.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#data-fusion-rmse-ww-against-the-true-concentration-of-calibrations-using-the-process-data-alone-the-preprocessed-spectra-alone-the-spectra-with-temperature-as-an-extra-input-and-the-spectra-with-temperature-and-temperature-spectrum-interaction-terms-every-tenth-wavelength)).

Lesson. Validate and bias-correct every source before fusing; the analyser checks of section [13.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#continuous-validation-three-measurement-systems-of-one-quality) do exactly that. And because the error variances are estimated against laboratory results that include the laboratory’s own noise, the weights are uncertain when the sources are better than the laboratory: the main benefit of fusion is then availability and robustness rather than accuracy.

### 8.5 Fusing spectra and process variables

Fusion of data blocks of different nature – a spectrum of hundreds of absorbances and a handful of process variables – raises a question that the fusion of two estimates does not: how should the blocks be weighted? In low-level fusion, the block with more variables dominates unless the blocks are scaled; in mid-level fusion, the latent variables of each block are combined, which avoids the problem. 

Example 8.3 Spectra and process variables

Task. The simulated spectroscopic data set has two blocks for the same samples: 300-point spectra and four process variables (temperature, two feed flows and a density). Does fusing them improve the estimate of the concentration?

What we compute. A PLS model on the spectra after standard normal variate correction (chapter [17](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#spectroscopic-soft-sensors)), a model on the process variables, a low-level fusion of both blocks with block scaling, and a mid-level fusion of the spectral PLS scores with the process variables are trained on the first half of the record and tested on the second, measured after a lamp change.

```
sp = pss.datasets.make_spectra()
X, Pp = sp.meta["spectra"], sp.process
y, tr = sp.lab.value.to_numpy(), sp.lab.true.to_numpy()
n = len(y) // 2


def test(model, data):
    model.fit(data.iloc[:n], y[:n])
    return pss.validate.metrics(tr[n:], model.predict(data.iloc[n:]))["RMSE"]


Xs = pd.DataFrame(pss.prep.SNV().transform(X), index=X.index, columns=X.columns)
scale = (
    (Pp - Pp.iloc[:n].mean())
    / Pp.iloc[:n].std()
    * 0.05
    * np.sqrt(X.shape[1] / Pp.shape[1])
)
low = pd.concat([Xs, scale], axis=1)
spec_model = make_pipeline(
    pss.prep.SNV(), pss.models.PLSRegressor(max_components=12)
).fit(X.iloc[:n], y[:n])
scores = pd.DataFrame(
    spec_model[-1].transform(spec_model[0].transform(X)), index=X.index
)
scores.columns = [f"t{i + 1}" for i in scores.columns]
mid = pd.concat([scores, Pp], axis=1)

```

Example 08_reconciliation/plot_08_reconciliation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/08_reconciliation/plot_08_reconciliation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/08_reconciliation/plot_08_reconciliation.ipynb)

Table 8.2. Fusing spectra and process variables (simulated spectroscopic data). Models trained on the first half of the record, tested on the second half after the lamp change; RMSE against the true concentration (w/w %).

|  | RMSE |
|---|---|
| spectra (SNV + PLS) | 0.3 |
| process variables (PLS) | 1.25 |
| low-level fusion (concatenated, block-scaled) | 0.29 |
| mid-level fusion (spectral scores + process) | 0.294 |

What we see. The spectra carry most of the information (RMSE 0.30); the process variables alone are far less accurate (1.25). Fusion adds a little (0.29), because the temperature explains part of the band shifts that SNV cannot remove (table [8.2]).

Lesson. Block scaling matters in low-level fusion: without it, the 300 spectral variables swamp the four process variables. [[85]] studied the fusion of spectroscopic data for machine learning models systematically, and multiblock PLS formalises mid-level fusion [[84]]; chapter [17](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#spectroscopic-soft-sensors) returns to spectroscopic soft sensors.

The method in brief

Reconciling and fusing measurements.

1.
Write the balance equations of the network (incidence matrix) and the accuracy of every meter.

2.
Reconcile with eq. ([8.2]); run the global test on every data set and the measurement test on rejected ones; locate gross errors by serial elimination.

3.
Use reconciled values as soft sensor inputs; enter soft sensor estimates with their uncertainty as measurements where they help close balances.

4.
Before fusing estimates of the same quantity, validate and bias-correct each source against the laboratory; then combine by inverse-variance weighting, with fallback when a source is missing.

5.
For multi-block data (spectra + process), compare low-, mid- and high-level fusion with block scaling, under time-ordered validation.

Sample prompts for an AI assistant

- “Here is the flowsheet of our unit with the measured streams [describe]. Write the incidence matrix of the mass balances and tell me which flows are redundant, which are just observable and which are unobservable.”
- “Our analyser and our soft sensor disagree by 0.3 units on average. Propose a procedure to decide which one is biased, using laboratory results. Mention the assumptions.”

Try it in the browser

The interactive app Data reconciliation of a mixer: adjustments and the global test: [\fcdocs/apps/reconciliation.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/reconciliation.html)

### 8.6 Summary

- Data reconciliation adjusts measurements, in proportion to their inaccuracy, so that they satisfy balance equations; the solution of the linear problem is explicit.
- The global test detects gross errors, the measurement test points to suspects, serial elimination locates them; detectability depends on redundancy.
- Reconciliation gives soft sensors better inputs, estimates unmeasured quantities and can treat soft sensor estimates as measurements.
- Inverse-variance fusion of unbiased sources is never worse than the best source; biased sources must be corrected first, and the main benefit is often availability.
- Spectra and process variables can be fused at low, mid or high level; block scaling and time-ordered validation are essential.

Next. Redundant measurements made gross errors detectable and fused estimates robust. Chapter [9](https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html#where-to-measure-sensor-placement) turns the question around: which measurements should be installed so that a soft sensor can estimate its target well?

### Review questions



1.
Why are inaccurate measurements adjusted more than accurate ones in data reconciliation?

2.
What does the global test test, and how many degrees of freedom does it have?

3.
Why can a bias in F4 and one in F5 of the splitter not be distinguished from the splitter balance alone?

4.
In what sense is the bias update of a soft sensor a data fusion?

5.
Why can fusion with a biased source make the result worse than the best single source?

6.
What is block scaling, and why is it needed in low-level fusion?

### Exercises



1.
Serial elimination. Apply DataReconciler.serial_elimination to the hours after the bias in fig. [8.2]. How often is F3 removed first? What happens if you make F3 as accurate as the other meters?

2.
Detectability. Vary the size of the F3 bias from 0.5 % to 5 % and plot the share of rejected hours. What is the smallest detectable bias?

3.
Analyser–soft sensor disagreement. Monitor the difference between the gas chromatograph and the soft sensor of the column with an EWMA chart (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)). When does it signal during the analyser drift?

4.
High-level spectral fusion. Average the predictions of the spectral and the process model with inverse-variance weights estimated on the training half. Compare with table [8.2].
