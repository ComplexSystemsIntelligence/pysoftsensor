# 13 Monitoring and Continuous Validation

> Every soft sensor degrades; the question is whether anyone notices in time. This chapter builds the monitoring of a deployed soft sensor in two stages.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html

## Chapter 13
Monitoring and Continuous Validation

Every soft sensor degrades; the question is whether anyone notices in time. This chapter builds the monitoring of a deployed soft sensor in two stages. The first watches the soft sensor itself through two kinds of signals: input-side signals – the applicability domain and input drift tests – are available at every time step and warn that the sensor is working outside the conditions it was validated for; output-side signals – control charts of the residuals against laboratory results – confirm that the estimate is wrong and quantify the error. The second stage widens the view to all measurement systems of a quality: the laboratory, the online analyser and the soft sensor check each other, and a four-level continuous validation framework names the one that has changed and tells removable from irreducible error. Both stages are applied to four months of simulated operation of the debutanizer column, in which a feed change, a fouling and cleaning cycle, an analyser calibration drift and a drifting thermocouple are hidden. The chapter ends with a design that turns signals into actions.

By the end of the chapter, the reader will be able to define the applicability domain of a soft sensor with Hotelling’s T2 and the squared prediction error and compute their limits; test input distributions for drift; monitor residuals with Shewhart, EWMA and CUSUM charts and choose their parameters; handle laboratory gross errors in operation; keep the laboratory in statistical control with quality-control samples (ASTM D6299); validate an analyser and a soft sensor against the primary test method (ASTM D6122); use the triangle of laboratory, analyser and soft sensor to name a suspect; interpret the modified Harris index; and map monitoring signals to actions.

| Lifecycle stage | Operation: monitoring and validation |
|---|---|
| Good practice asks | Continuous evidence that the sensor and the measurement systems around it work inside their validated range. |
| Question | Is the soft sensor still working inside the conditions it was validated for, and if a quality measurement disagrees, which system has changed? |
| Input | Live inputs and estimates, laboratory results, QC samples, analyser readings. |
| Result | Domain flags, drift statistics, residual and validation charts, suspects, performance indices and actions. |

### 13.1 Two kinds of signals

A soft sensor can go wrong in two ways that call for different monitoring. Its inputs can move to conditions the model has not seen – a new feed, a new grade, a faulty instrument – where its estimate is an extrapolation of unknown quality. Its relation to the target can change – catalyst ageing, fouling, a modified flowsheet – so that even familiar inputs give wrong estimates. The first is visible immediately in the inputs; the second only when laboratory results arrive and disagree with the estimate. A complete monitoring scheme therefore combines input-side and output-side signals, and adds a third, more mundane layer: data health (missing, frozen, out-of-range inputs; section [3.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#cleaning-the-historian)). The input-side signals build on multivariate statistical process control [[48], [106]]; the output-side signals on classical control charts [[107]]. In the machine learning literature the same problem is known as concept drift [[108]].

### 13.2 The applicability domain

The applicability domain of a soft sensor is the region of input space in which it was trained and validated. For correlated process inputs it is naturally described by a principal component model of the training inputs, as in multivariate statistical process control [[48]]. Two statistics measure how far a new input vector 𝐱 (autoscaled with the training statistics) is from the training data:

| T2=∑a=1kta2λa,SPE=∥𝐱−𝐏𝐏⊤𝐱∥2, | (13.1) |
|---|---|

where ta are the scores on the first k principal components, λa their variances and 𝐏 the loadings. T2 measures the distance within the model plane – an unusual but familiar combination of inputs; SPE measures the distance from the plane – a combination that breaks the correlation structure of the training data, typical of a faulty sensor or a new phenomenon. fig. [13.1] shows the geometry. Their limits follow from the F distribution and from the approximation of [[109]]; pss.monitor.ApplicabilityDomain computes both, and every SoftSensor carries one.

![Figure 13.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/13-t2spe.png)

Figure 13.1. The two distances of the applicability domain. The training inputs span a plane of a few principal components;T2measures how far a new input vector lies from the centre within this plane, SPE how far it lies from the plane.



Example 13.1 The applicability domain in operation

Task. How often did the column sensor work outside its validated input region in four months of operation, and how good were those estimates?

What we compute. The T2 and SPE of the inputs against the PCA model carried by the sensor, divided by their 99 % limits, hourly; the share of time outside the domain and the error against the truth inside and outside, by month.

```
dom = sensor.domain_  # PCA model of the training inputs
tl = (
    run.timeline[ops.truth.running].resample("1h").mean()
)  # T2_ratio, SPE_ratio: statistic / 99 % limit

```

Example 13_monitoring/plot_13_monitoring:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)

![Figure 13.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/13_monitoring/plot_13_monitoring_1.png)

Figure 13.2. Applicability domain of the simulated column soft sensor over four months of operation: T2and SPE (hourly means, divided by their 99 % limits) with the planted events. The heavier crude and several later operating points break the correlation structure of the training data and push the SPE to its limit; the drifting bottom thermocouple drives it far above.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)[Example `plot_13_monitoring.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)

Table 13.1. Share of the time the inputs of the column soft sensor were outside the applicability domain (T2or SPE above its 99 % limit), and the mean error against the truth, inside and outside the domain, by month of operation.

| time | outside domain | mean \|error\| inside | mean \|error\| outside |
|---|---|---|---|
| 2026-05 | 0.192 | 0.069 | 0.131 |
| 2026-06 | 0.309 | 0.047 | 0.126 |
| 2026-07 | 0.206 | 0.097 | 0.277 |
| 2026-08 | 0.305 | 0.149 | 0.501 |

What we see. The inputs are outside the domain 19–31 % of the time in every month. Estimates outside the domain are two to three times less accurate than those inside (in August 0.50 against 0.15 mol %; table [13.1]). During the thermocouple drift the SPE is about twice its limit on average and 58 % of the estimates are flagged; the SPE contributions point to the bottom temperature as the suspect (Exercise 1).

Lesson. The domain flag does not say that an estimate is wrong – a model may extrapolate well, as the log-target PLS does along the physics – but that it has not been validated, which is exactly what an operator and an advanced controller need to know. The SPE, which detects broken correlations, is the more useful of the two statistics for instrument faults.

### 13.3 Input drift tests

The applicability domain judges single input vectors. Drift tests compare distributions: the inputs of the last day, week or month against those of the training period. Two common statistics are the population stability index (PSI), which compares histograms over quantile bins of the training data,

| PSI=∑b(pbcur−pbref)ln⁡pbcurpbref, | (13.2) |
|---|---|

with the rule of thumb that values below 0.1 mean stability and above 0.25 a large shift, and the two-sample Kolmogorov–Smirnov test. A fermentation soft sensor based on MLOps used a PSI threshold to trigger retraining automatically [[110]]. 

Example 13.2 Monthly input drift

Task. Do the input distributions of the column sensor drift during operation?

What we compute. The PSI of each input for each month of operation against the running periods of the development data.

```
F_dev = sensor.features_frame(dev.process)[dev.truth.running]
F_ops = sensor.features_frame(ops.process)[ops.truth.running]
psi = pd.DataFrame(
    {
        str(m): pss.monitor.drift_table(F_dev, g).PSI
        for m, g in F_ops.groupby(F_ops.index.to_period("M"))
    }
)

```

Example 13_monitoring/plot_13_monitoring:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)

Table 13.2. Population stability index of the four inputs of the simulated column soft sensor for each month of operation, against the development period. Every month shows large shifts: the operating point of a process moves with seasons, feeds and specifications.

| input | 2026-05 | 2026-06 | 2026-07 | 2026-08 |
|---|---|---|---|---|
| P_top | 0.63 | 1.21 | 1.18 | 3.84 |
| T_bottom | 1.72 | 3.42 | 1.15 | 2.56 |
| T_tray12 | 2.29 | 3.72 | 1.19 | 4.51 |
| T_tray6 | 3.44 | 4.22 | 0.82 | 4.26 |

What we see. Every input exceeds the 0.25 threshold in every month except the pressure in May, many by an order of magnitude; July, when the sensor errs most, shows the smallest values (table [13.2]).

Lesson. Distribution tests on process data flag every change of operating point, harmful or not. Seasonal specifications and throughput changes shift the input distributions without degrading the sensor. Drift statistics are therefore context for the other signals – a large PSI together with residual alarms points to a change that matters – rather than alarms by themselves.

### 13.4 Residual control charts

The output-side signal is the residual of the soft sensor against each new laboratory result, rk=ylab,k−ŷ(ts,k), computed when the result arrives. In normal operation the residuals scatter around zero with the standard deviation found in validation; a persistent shift means the sensor has drifted. Three control charts monitor them [[107]]:

- The Shewhart (individuals) chart signals when a single residual leaves ±L σ (typically L = 3). It detects large errors quickly and small shifts slowly.
- The EWMA chart [[111]] monitors zk=λrk+(1−λ)zk−1 with limits ±Lσλ∕(2−λ). With λ between 0.05 and 0.25 it detects small persistent biases – the typical failure of a soft sensor – in a few samples.
- The CUSUM chart [[112]] accumulates deviations beyond a reference value kσ in each direction and signals when the sum exceeds hσ; it is optimal for detecting a shift of a given size.

The performance of a chart is described by its average run length (ARL): the expected number of samples until a signal, which should be long when the process is in control (few false alarms) and short after a shift (fast detection). With three laboratory results a day, an in-control ARL of 370 samples – the classic 3σ Shewhart value – means one false alarm every four months. 

Example 13.3 Which chart notices first?

Task. Compare Shewhart, EWMA and CUSUM charts on the residuals of the column sensor without adaptation.

What we compute. The residuals against four months of laboratory results, with σ from the calibration residuals of the development period; Shewhart with L=3, EWMA with λ=0.2, L=2.7, CUSUM with k=0.5, h=5.

```
L = run.labs[~run.labs.gross_error].reset_index(drop=True)
res = L.residual.to_numpy()
calib = sensor.calib_residuals_
charts = {
    "Shewhart": pss.monitor.Shewhart(3, target=0).fit(calib).run(res),
    "EWMA (λ = 0.2)": pss.monitor.EWMA(0.2, 2.7, target=0).fit(calib).run(res),
    "CUSUM": pss.monitor.CUSUM(0.5, 5, target=0).fit(calib).run(res),
}

```

Example 13_monitoring/plot_13_monitoring:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)

![Figure 13.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/13_monitoring/plot_13_monitoring_2.png)

Figure 13.3. Residual control charts of the simulated column soft sensor (no adaptation) over four months of laboratory results: Shewhart (top), EWMA withλ= 0.2 (middle) and CUSUM with k = 0.5, h = 5 (bottom).σis estimated from the calibration residuals of the development period. The EWMA and CUSUM charts signal the slow drifts long before the Shewhart chart.

Table 13.3. Share of laboratory results raising an alarm and the date of the first alarm for each chart, column soft sensor without adaptation.

|  | alarm share | first alarm |
|---|---|---|
| Shewhart | 0.125 | 2026-07-16 |
| EWMA (λ = 0.2) | 0.573 | 2026-05-09 |
| CUSUM | 0.863 | 2026-05-09 |

What we see. The EWMA and CUSUM charts raise their first alarms on 9 May, before the new crude arrives; the Shewhart chart needs until 16 July, when the errors have become large. Without adaptation the charts stay in alarm once the sensor has drifted: 57 % of the laboratory results fall in EWMA alarm periods, 86 % in CUSUM alarm periods (table [13.3]).

Lesson. Small persistent biases are the typical failure of a soft sensor, and the charts designed for them find them months earlier. An alarm that persists says the sensor needs correction, the subject of chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance).

Charts on residuals inherit the properties of the laboratory: the residual includes the laboratory’s error (section [10.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#the-laboratory-is-not-the-truth)), so σ must be estimated from residuals – not from the model’s own error – and the charts cannot detect shifts much smaller than the laboratory’s repeatability in a reasonable time.

Try it in the browser

The interactive app Residual control charts:λ, L and the average run length: [\fcdocs/apps/ewma-chart.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/ewma-chart.html)

Gross errors in operation. A laboratory gross error produces one large residual. If it is treated as a real shift, the sensor is “corrected” in the wrong direction and the next results show the opposite error. If every large residual is ignored, a real step change is never followed. simulate_operation uses a simple rule that resolves the dilemma: an isolated residual beyond 5 σ is recorded as a gross error and not used for adaptation; two consecutive large residuals of the same sign are accepted as a real shift. The rule costs one laboratory interval of delay after a genuine step, which is usually acceptable; it is also a candidate for the review discussed in section [3.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#laboratory-gross-errors).

### 13.5 Continuous validation: three measurement systems of one quality

The signals so far watch the soft sensor alone. In a plant, however, the soft sensor is one of three measurement systems that report the same quality – the laboratory with its primary test method, the online analyser and the soft sensor – and each of them can drift while being used to check the others. The rest of the chapter develops the framework that we proposed for this situation [[113]], in four levels: statistical quality control of the laboratory, control charts of the paired differences against the laboratory, the validation triangle, and a modified Harris index.

Soft sensors are rarely the only measurement of a quality. In a refinery, the quality of a product stream is typically measured by the laboratory a few times a day, by an online analyser every few minutes, and estimated by one or more soft sensors every few seconds. The advanced process control uses the fastest reliable signal and falls back on the others when it fails. The value of the control lies in the reduction of the variance of the quality, which allows the plant to operate closer to the specification [[113]]; the variance of the measurement used for control sets a floor below which the variance of the quality cannot be pushed. A drifting analyser or soft sensor therefore costs money directly, through quality giveaway or off-specification product, long before anyone declares it broken.

Industrial experience with advanced control confirms this. Its models need maintenance whenever the process, the feed or the instrumentation changes; when maintenance is manual and reactive, the loss of benefit over a four- to five-year application life cycle can reach 50–60 % [[114]]. The remedies proposed for controllers apply equally to the soft sensors and analysers that feed them: baselines and key performance indicators for models as well as controllers, automated reports that detect changes quickly, diagnostic rules that isolate the root cause, and a proactive rather than reactive maintenance practice [[114]]. Surveys of process control practice name the maintenance of soft sensors as one of the main obstacles to their wider use [[3], [6]]. The validation at release (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)) answers whether a soft sensor is good enough; continuous validation answers whether it still is.

![Figure 13.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/10-hierarchy.png)

Figure 13.4. The hierarchy of variances in quality measurement. The repeatability of the laboratory limits the validation of the analyser and the soft sensor, and the error of the measurement used for control limits the variance of the product quality that the plant can achieve.

The variances form a hierarchy (fig. [13.4]). The laboratory error is part of every comparison with the laboratory: an analyser or soft sensor can never appear better than the repeatability of the primary test method allows (section [10.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#the-laboratory-is-not-the-truth)). The error of the analyser or soft sensor enters the control loop and, through it, the variance of the product. Validation therefore proceeds from the top: first the laboratory, then the analyser and the soft sensor against the laboratory, then the analyser and the soft sensor against each other.

### 13.6 Level 1: the laboratory in statistical control

ASTM D6299 describes how to monitor the stability, precision and bias of an analytical measurement system with quality-control (QC) samples [[115]]. A QC sample is a stable, homogeneous material with properties similar to the samples routinely tested; it is analysed at regular intervals like any other sample, and the results are plotted on control charts. Because the true value of the QC material does not change, any signal on the chart is a change of the measurement system: a new reagent, a recalibration, a new operator, a worn column.

The standard’s basic tool is the individuals and moving-range (I/MR) chart. The standard deviation is estimated from the average moving range of successive results, σ^=MR¯∕1.128; the I chart has limits x¯±3σ^, the MR chart an upper limit 3.267MR¯ [[107]]. EWMA and CUSUM charts are added to detect small shifts sooner. 

Example 13.4 A small shift in the laboratory

Task. Would the laboratory’s own quality control notice a shift smaller than its repeatability?

What we compute. A QC material is analysed once a day; I/MR and EWMA charts are run on the results.

```
chart = pss.validate.imr_chart(pd.Series(qc, index=qc_days), ref=qc[:30])
first = chart.index[chart.I_out | chart.MR_out]

```

Example 13_monitoring/plot_13_monitoring:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)

What we see. The example analyses a QC material of 2.0 mol % butane once a day from May, with the repeatability of the laboratory of the column data set (0.049 mol %). From 1 July, a new calibration gas shifts every result by 0.04 mol %, less than one standard deviation. The I/MR chart does not signal the shift in two months; the EWMA chart (λ=0.2) signals it on 13 July, twelve days after the change (fig. [13.5]). Shifts of this size are exactly the ones that matter for validation, because every comparison of analyser and soft sensor with the laboratory inherits them: during those twelve days, both would have appeared to be biased by 0.04 mol %.

![Figure 13.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/13_monitoring/plot_13_monitoring_3.png)

Figure 13.5. Quality-control samples of the simulated laboratory on an I/MR chart with an EWMA chart overlaid (green). A shift of 0.8 standard deviations from 1 July (dotted line) stays inside the Shewhart limits; the EWMA crosses its limit after twelve days.

Lesson. Validation starts at the top of the hierarchy: a laboratory that has shifted unnoticed makes every analyser and soft sensor look biased.

### 13.7 Level 2: analyser and soft sensor against the laboratory

ASTM D6122 extends the same techniques to online analysers: analyser results are compared with the results of the primary test method (PTM) on the same samples, and the differences are plotted on control charts [[97]]. When a difference leaves the control limits, the analyser result is invalid; persistent patterns call for recalibration. The analyser check of section [10.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validating-online-analysers), from our study of online analysers of a refinery [[98]], is the same procedure with a bias test and an EWMA chart. The soft sensor is treated identically: its residual against the laboratory is a paired difference. 

Example 13.5 Analyser and soft sensor against the laboratory

Task. Chart the paired differences of the gas chromatograph and of the bias-updated soft sensor against the laboratory over four months.

What we compute. Every laboratory result is paired with the analyser reading and the soft sensor estimate at its sampling time; individuals-chart limits are set on the first 60 pairs.

![Figure 13.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/13_monitoring/plot_13_monitoring_4.png)

Figure 13.6. Paired differences of the analyser (top) and the soft sensor (bottom) against the laboratory, simulated column, with the limits of individuals charts set on the first 60 pairs and a running median. Shaded: the feed change, the calibration drift of the analyser and the thermocouple drift.

What we see. The analyser difference rises from mid-June, when the gas chromatograph starts to drift, crosses the upper limit at the beginning of July and returns to zero with the recalibration on 13 July. The soft sensor residuals stay inside their limits for most of the period; during the drift of the bottom thermocouple in August they scatter more widely, but the bias update keeps their mean near zero (fig. [13.6]).

Lesson. The paired-difference chart finds the analyser drift, but only through laboratory results, and it cannot say which side of a difference is wrong.

The paired-difference charts have two weaknesses. They need laboratory results, which come three times a day at best and carry their own error; and they cannot say which side of a difference is wrong. The next two levels address these weaknesses.

### 13.8 Level 3: the validation triangle

When three measurement systems report the same quality, every pair can be compared (fig. [13.7]). The comparison of the analyser with the soft sensor needs no laboratory at all and is available continuously: this is the indirect validation of the soft sensor by the analyser, and of the analyser by the soft sensor, that we proposed in [[113]]. The two comparisons with the laboratory anchor the triangle to the primary test method. Together, the three differences make the diagnosis possible: when two systems agree and the third disagrees with both, the third is the suspect.

![Figure 13.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/10-triangle.png)

Figure 13.7. Simultaneous and indirect validation of the laboratory, the online analyser and the soft sensor. Each edge is a paired-difference comparison; the analyser–soft sensor edge needs no laboratory and is available continuously.

validate.validation_triangle computes the daily mean of each difference, compares it with its behaviour in a reference period – here May – using a robust estimate of the standard deviation, and names the suspect. 

Example 13.6 The validation triangle of the column

Task. Which of the three measurement systems of the column is wrong, day by day?

What we compute. validation_triangle with May as reference period.

```
tri = pss.validate.validation_triangle(
    gc,
    yhat,
    ops.lab[~ops.lab.gross_error],
    freq="1D",
    k=3.0,
    ref=slice("2026-05-01", "2026-05-31"),
)
suspects = tri["suspect"].replace("", np.nan).dropna()

```

Example 13_monitoring/plot_13_monitoring:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)

![Figure 13.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/13_monitoring/plot_13_monitoring_5.png)

Figure 13.8. The validation triangle of the simulated column: daily mean differences of the three pairs. Tick marks above the curves mark the days on which the triangle names a suspect (blue: analyser, vermilion: soft sensor, green: laboratory).

Table 13.4. Number of days per month on which the validation triangle names each measurement system as the suspect.

|  | analyser | soft sensor | laboratory |
|---|---|---|---|
| 2026-05 | 0 | 0 | 0 |
| 2026-06 | 4 | 0 | 0 |
| 2026-07 | 12 | 1 | 0 |
| 2026-08 | 0 | 2 | 1 |

What we see. The triangle names the analyser on 16 days, all of them during its calibration drift (fig. [13.8], table [13.4]); it starts to do so about a week after the drift begins, when the analyser has moved by more than three robust standard deviations from the other two. The thermocouple drift in August is largely hidden: the soft sensor is named on only two days.

Lesson. This is not a weakness of the triangle but of the configuration. The bias update of the soft sensor corrects it towards the laboratory after every result, so the soft sensor keeps agreeing with the laboratory while its inputs are wrong – the masking of faults by adaptation discussed in section [14.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#when-adaptation-hides-a-fault). The triangle validates outputs; the fault has to be seen in the inputs (section [13.2]) or in the bias correction itself.

### 13.9 Level 4: the modified Harris index

Control charts answer whether a measurement system has changed. Maintenance planning needs a different answer: how much of its error could be removed. A residual that is pure white noise cannot be improved by recalibration or adaptation; a residual with a bias, a drift or slow oscillations can. Control performance assessment faces the same question for control loops and answers it with the Harris index, which compares the variance of the controlled variable with the variance a minimum-variance controller would achieve, estimated from routine operating data [[116]]. We proposed a modified version of the index for analysers and soft sensors [[113]].

Let It be the residual of the analyser or soft sensor against the reference, It=ytPTM−ŷt. An autoregressive model of order M predicts the next residual from the past ones, Ft+1=f(It,…,It−M), with one-step prediction error et=It−Ft. The modified Harris index is

| η=1−σe2σI2, | (13.3) |
|---|---|

where σI2 is the mean square of the residuals, bias included, and σe2 the variance of the prediction error. η≈0 means that the residuals are unpredictable: the measurement system is as good as its noise allows. η→1 means that most of the residual is systematic and could be removed. 

Example 13.7 Removable and irreducible error

Task. How much of the residual of the analyser and of the soft sensor could be removed by recalibration or adaptation?

What we compute. The modified Harris index over a moving window of 45 laboratory results, with the root mean square residual, by month.

```
L = lab.set_index(t)[~lab.gross_error.to_numpy()]
res_sensor = (L.value - L.sensor).dropna()  # I_t = PTM − soft sensor
res_gc = (L.value - L.gc).dropna()  # I_t = PTM − analyser
eta_sensor = pss.validate.rolling_harris_index(res_sensor, window=45, order=2)
eta_gc = pss.validate.rolling_harris_index(res_gc, window=45, order=2)

```

Example 13_monitoring/plot_13_monitoring:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/13_monitoring/plot_13_monitoring.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/13_monitoring/plot_13_monitoring.ipynb)

![Figure 13.9](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/13_monitoring/plot_13_monitoring_6.png)

Figure 13.9. Modified Harris index of the analyser and the soft sensor against the laboratory over a moving window of 45 results. The index of the analyser rises during its calibration drift and falls after the recalibration; that of the bias-updated soft sensor stays low.

Table 13.5. Root mean square residual against the laboratory and modified Harris index, by month, for the analyser and the soft sensor.

|  | RMS analyser | ηanalyser | RMS soft sensor | ηsoft sensor |
|---|---|---|---|---|
| 2026-05 | 0.06 | 0.04 | 0.07 | 0.11 |
| 2026-06 | 0.09 | 0.4 | 0.07 | 0.01 |
| 2026-07 | 0.17 | 0.73 | 0.13 | 0.07 |
| 2026-08 | 0.07 | 0.07 | 0.14 | 0.05 |

What we see. The index of the analyser is 0.04 in May, rises to 0.40 in June and 0.73 in July, and falls to 0.07 after the recalibration (table [13.5], fig. [13.9]): during the drift, three quarters of its residual variance is removable. The soft sensor tells a different story. Its root mean square residual doubles from 0.07 to 0.14 mol % in July and August, yet its index stays below 0.1. The bias update has already removed the predictable part, and what remains is the noise added by the drifting thermocouple, which the update cannot follow.

Lesson. Read together, the two numbers form a diagnostic rule:

- RMS normal, ηlow: the system is in good order.
- RMS high, ηhigh: systematic error – recalibrate the analyser, adapt or retrain the soft sensor.
- RMS high, ηlow: the error is noise-like. For a soft sensor with adaptation, check the inputs and the size of the bias corrections: adaptation may be compensating a fault it cannot remove.

Because the index needs only the residual sequence, it can be computed for every analyser and soft sensor of a plant in the same way and reported as one key performance indicator of the whole measurement and control system, in the spirit of the automated maintenance reports described above.

### 13.10 An automated validation report

The four levels combine into a routine that runs without manual data extraction. Every day, the QC results update the laboratory chart; every laboratory result updates the paired-difference charts of the analyser and the soft sensor; the analyser–soft sensor difference is charted continuously; the triangle names suspects; and once a week the Harris index and the root mean square residual of each system are reported with the rule above. Signals become work orders with a named owner: the laboratory for level 1, the analyser technician for the analyser, the soft sensor owner for the model (section [15.9](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#people-and-roles)). The report is a natural part of the monitoring layer of chapter [13] and of the model card of section [15.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-soft-sensor-card).

The method in brief

Continuous validation in four levels. (1) Keep the laboratory in statistical control with QC samples on I/MR and EWMA charts (ASTM D6299). (2) Chart the paired differences of analyser and soft sensor against the primary test method (ASTM D6122), with limits set in a reference period. (3) Compare the analyser and the soft sensor continuously and use the triangle of the three systems to name the suspect of a disagreement. (4) Compute the modified Harris index of each residual sequence to separate removable from irreducible error, and read it together with the root mean square residual. (5) Turn signals into work orders for named owners, and report the indices as key performance indicators of the measurement system.

### 13.11 From signals to actions

Monitoring is useful only if every signal leads to a defined action by a defined person. fig. [13.10] summarises a typical scheme; the details belong in the monitoring section of the soft sensor card.

![Figure 13.10](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/11-signals.png)

Figure 13.10. Monitoring signals of a deployed soft sensor, their typical causes and actions. Input-side signals (data health, applicability domain, drift) come at every time step; the residual chart confirms with laboratory results.

Alarm fatigue is as real for soft sensors as for process alarms: a monitoring scheme that signals every day will be ignored. Three design rules help. Separate information from alarms – domain and drift statistics are displayed, residual-chart alarms are notified. Combine signals – a residual alarm with the inputs inside the domain points to a model problem (drift, fouling), one with the inputs outside to a new condition or a faulty instrument; contribution analysis of the SPE names the suspect input. Tie alarms to actions – an alarm without a defined response is noise.

Try it in the browser

The interactive app Applicability domain: Hotelling T2and SPE in two dimensions: [\fcdocs/apps/applicability-domain.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/applicability-domain.html)

The method in brief

Monitoring a deployed soft sensor.

1.
Data health: check every input for missing, frozen and out-of-range values at every cycle.

2.
Applicability domain: compute T2 and SPE of the inputs against the training PCA model at every cycle; flag estimates outside the 99 % limits; use SPE contributions to find suspect inputs.

3.
Drift: compute PSI and KS statistics of the inputs per day or week, as context.

4.
Residuals: when a laboratory result arrives, compute the residual at its sampling time and update EWMA (λ≈ 0.2) and Shewhart charts with σ from the validation residuals; treat isolated large residuals as gross errors.

5.
Map each signal to a cause and an action and a responsible person; review alarm rates regularly.

Sample prompts for an AI assistant

- “Our soft sensor’s residual EWMA chart signals, but its inputs are inside the applicability domain. List possible causes in order of likelihood for a [unit] and the checks that would distinguish them.”
- “Compute the in-control average run length of an EWMA chart withλ=0.2and L=2.7by simulation in Python, and the out-of-control ARL for shifts of 0.5, 1 and 2σ.”

Anomaly detection in general is treated in the [Detecting anomalies and deviations](https://complexsystemsintelligence.github.io/data-mining/chapters/11-anomaly-detection.html) chapter of the Data Science textbook [[11]], and the applicability domain of reconciliation-based models in the chapter [Monitoring, diagnosis and the applicability domain](https://complexsystemsintelligence.github.io/datareconciliation/book/17-monitoring-diagnosis-and-the-applicability.html) of the data reconciliation book [[13]].

### 13.12 Summary

- Soft sensors fail by moving out of their validated input region or by a change of the input–target relation; monitoring combines input-side, output-side and data-health signals.
- The applicability domain is described by Hotelling’s T2 and the SPE of a PCA model of the training inputs; the SPE detects broken correlations such as a drifting sensor.
- Input drift tests flag every change of operating point and serve as context rather than alarms.
- Residual charts against laboratory results confirm and quantify errors; EWMA and CUSUM detect the small persistent biases typical of drifting soft sensors. Isolated large residuals are treated as gross errors, confirmed shifts as real.
- The laboratory, the analyser and the soft sensor must be validated continuously and against each other; the laboratory limits every validation.
- The validation triangle names the suspect when two systems agree and one disagrees; the modified Harris index measures the removable share of the error.
- Every signal needs a cause, an action and a responsible person; separate information from alarms.

Next. Monitoring tells that a soft sensor has to change; chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance) shows how: from bias updates through recursive adaptation to retraining.

### Review questions



1.
What is the difference between what T2 and SPE detect?

2.
Why does an estimate outside the applicability domain not have to be wrong?

3.
Why are input drift statistics such as the PSI poor alarms for process soft sensors?

4.
How does the EWMA chart trade sensitivity to small shifts against response to large ones?

5.
Why must σ of the residual chart include the laboratory’s error?

6.
How should a single very large residual be handled in operation?

7.
Why must the laboratory itself be kept in statistical control before analysers and soft sensors are validated against it?

8.
How can adaptation hide a soft sensor fault from the validation triangle?

### Exercises



1.
Contributions. During the thermocouple drift, compute the SPE contributions of the four inputs (ApplicabilityDomain.contributions). Do they point to the bottom temperature?

2.
ARL by simulation. Estimate the in-control and out-of-control ARL of the EWMA chart with λ = 0.1, 0.2 and 0.4 by simulation, and choose λ for the column sensor.

3.
Domain with fewer components. Refit the applicability domain with 1, 2 and 3 principal components. How do the shares outside the domain change?

4.
Alarm design. Write the monitoring section of the column sensor’s card: signals, limits, actions, responsible roles.

5.
Repeat the QC-sample example with shifts of 0.5, 1 and 2 standard deviations and compare the detection delays of the I/MR, EWMA and CUSUM charts.

6.
Run the validation triangle with the soft sensor without adaptation (adapt="none"). Which suspects does it name in August, and why?

7.
Compute the modified Harris index of the analyser–soft sensor difference on hourly means. Why is it high even in May? What does this say about the choice of the reference signal?

8.
Write the weekly validation report of the column for July as a one-page summary for the plant manager.
