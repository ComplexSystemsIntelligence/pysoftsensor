# 10 Validation and Uncertainty

> A soft sensor is released on the strength of its validation. This chapter asks what validation must show and how to make it honest: how to split time-ordered, autocorrelated data;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html

## Chapter 10
Validation and Uncertainty

A soft sensor is released on the strength of its validation. This chapter asks what validation must show and how to make it honest: how to split time-ordered, autocorrelated data; how to separate the model’s error from the laboratory’s; which accuracy indicators matter to operators and engineers; how to attach a prediction interval with a coverage guarantee – and why that guarantee breaks under drift; and how to validate an online analyser against the laboratory with statistical process control. The results are the numbers that go into the soft sensor card.

By the end of the chapter, the reader will be able to choose a validation scheme that matches operation; decompose the observed error into model and laboratory contributions; report industrial accuracy indicators; construct split and rolling conformal prediction intervals and check their coverage; and evaluate an online analyser with individuals and EWMA charts against laboratory results.

| Lifecycle stage | Evaluation and release |
|---|---|
| Good practice asks | Independent, time-ordered validation with honest uncertainty and acceptance criteria. |
| Question | Is the soft sensor good enough for its purpose, and how uncertain is each estimate? |
| Input | A trained model, development and test periods, the laboratory error. |
| Result | Validation report with indicators, prediction intervals and a release decision. |

### 10.1 What validation must show

Validation answers a question that depends on the role of the soft sensor (section [1.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#what-soft-sensors-are-used-for)): Is it accurate enough to show trends to operators? To back up the analyser? To replace it? To close a control loop? The question defines the acceptance criteria – the required error, the allowed bias, the required trend agreement, the conditions under which the sensor must work – and they should be written down before the first model is fitted, together with the validation scheme. Criteria chosen after seeing the results tend to be met.

Three properties of soft sensor data make validation harder than in textbook machine learning:

1.
Time order and autocorrelation. Neighbouring samples are similar; a test sample with a training neighbour a few hours away is not a fair test [[90], [91]].

2.
Non-stationarity. The future contains conditions the past did not (fig. [3.3]); a good validation must include them, or at least simulate them.

3.
An imperfect reference. The target is measured by the laboratory, with its own error; the observed residual is the sum of the model’s error and the laboratory’s.

### 10.2 Splitting time-ordered data

fig. [10.1] summarises the schemes. Random K-fold interleaves test and training samples; with autocorrelated data it measures interpolation between neighbours and is optimistic (section [1.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#a-first-soft-sensor-and-why-it-is-not-enough)). Blocked cross-validation uses contiguous blocks as test sets and removes a gap on both sides to break the autocorrelation; it uses all data but trains partly on the future, so it suits stationary periods. Forward chaining trains on an expanding window of the past and tests on the next block; it is the honest default for soft sensors. An operation-like hold-out goes one step further: the last part of the record is replayed as if the sensor were running – with laboratory delays, monitoring and adaptation (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation), chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)).

![Figure 10.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/08-splits.png)

Figure 10.1. Validation schemes for time-ordered data. Random K-fold mixes past and future; blocked cross-validation with gaps reduces autocorrelation leakage but still trains on the future; forward chaining trains only on the past; an operation-like hold-out replays the end of the record with the real laboratory delays and adaptation.

pss.validate.BlockedTimeSplit implements forward chaining and blocked splits with a gap; it plugs into scikit-learn’s model selection functions. pss.validate.cross_val_predictions pools the out-of-sample predictions of all folds, which gives more stable indicators than averaging per-fold values. 

Example 10.1 One sensor, four validation schemes

Task. How much does the validation scheme change the measured error of the column sensor?

What we compute. The PLS sensor of ln C4 on the four temperature and pressure inputs is evaluated by random five-fold cross-validation, blocked cross-validation with a gap of nine samples, forward chaining, and forward chaining with a gap; errors are measured against the laboratory and against the truth.

```
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
table = pss.prep.align_lab(dev.process, lab, inputs=INPUTS)
truth_t = pss.prep.align_lab(dev.process, lab, inputs=INPUTS, value_col="true").y
schemes = {
    "random 5-fold": KFold(5, shuffle=True, random_state=0),
    "blocked 5-fold, gap 9 samples": pss.validate.BlockedTimeSplit(
        5, gap=9, mode="blocked"
    ),
    "forward chaining, 5 folds": pss.validate.BlockedTimeSplit(5),
    "forward chaining, gap 9 samples": pss.validate.BlockedTimeSplit(5, gap=9),
}
rows = {}
for name, cv in schemes.items():
    p = pss.validate.cross_val_predictions(model, table[INPUTS], table.y, cv)
    rows[name] = {
        "RMSE vs lab": pss.validate.metrics(table.y, p)["RMSE"],
        "RMSE vs truth": pss.validate.metrics(truth_t, p)["RMSE"],
        "bias vs truth": pss.validate.metrics(truth_t, p)["bias"],
    }

```

Example 10_validation/plot_10_validation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/10_validation/plot_10_validation.ipynb)

Table 10.1. The same soft sensor (PLS on ln C4) under different validation schemes, development period of the simulated column; error against the laboratory and against the truth at the sampling times (mol %).

|  | RMSE vs lab | RMSE vs truth | bias vs truth |
|---|---|---|---|
| random 5-fold | 0.05 | 0.025 | -0.001 |
| blocked 5-fold, gap 9 samples | 0.059 | 0.038 | 0.005 |
| forward chaining, 5 folds | 0.051 | 0.027 | 0.002 |
| forward chaining, gap 9 samples | 0.072 | 0.059 | 0.006 |

What we see. Against the truth, random cross-validation reports 0.025 mol %, forward chaining 0.027, blocked cross-validation with a gap 0.038, and forward chaining with a gap 0.059 (table [10.1]).

Lesson. With the physically right model the schemes differ less than with the naive model of ?? 1.3 – a well-specified model is less sensitive to how it is validated – but the ordering remains: schemes that train on the future, or on close neighbours, look better. The gap, which forces the model to estimate samples more than a day away from any training sample, gives the most sober picture.

### 10.3 The laboratory is not the truth

If the laboratory error eℓ is independent of the model error em, the observed residual r=ylab−ŷ has variance

| σr2=σm2+σℓ2, | (10.1) |
|---|---|

so the model’s own error can be estimated as σm2=σr2−σℓ2 when the laboratory’s repeatability σℓ is known – from duplicate analyses, from the method’s precision statement or from round-robin tests. Two consequences matter in practice. First, a soft sensor cannot be shown to be better than the laboratory by comparing it with the laboratory: when σm≪σℓ, the observed residual is dominated by laboratory noise. Second, acceptance criteria should be stated for σm, or for σr with the laboratory’s contribution made explicit. 

Example 10.2 How much of the residual is the laboratory’s?

Task. Separate the error of the column sensor from the error of the laboratory that validates it.

What we compute. The laboratory’s standard deviation is computed from the simulated true values; the forward-chaining residuals against the laboratory are decomposed with eq. ([10.1]) and compared with the residuals against the truth.

```
ok = ~column.lab.gross_error
lab_sd = float((column.lab.value - column.lab.true)[ok].std())
p_fc = pss.validate.cross_val_predictions(model, table[INPUTS], table.y)
r_sd = float(np.nanstd(table.y - p_fc))
m_sd = float(np.nanstd(truth_t - p_fc))
model_sd = float(np.sqrt(max(r_sd**2 - lab_sd**2, 0)))  # eq. (error decomposition)
print(
    f"laboratory {lab_sd:.3f}, residual vs lab {r_sd:.3f}, "
    f"model (decomposed) {model_sd:.3f}, model vs truth {m_sd:.3f} mol %"
)

```

Example 10_validation/plot_10_validation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/10_validation/plot_10_validation.ipynb)

What we see. The laboratory’s standard deviation is 0.049 mol %, the residual against the laboratory 0.051. Subtracting the laboratory variance leaves 0.017 mol % for the model, of the same order as its error against the truth, 0.027 mol %.

Lesson. The soft sensor is more accurate than the laboratory that validates it: most of the observed residual is the laboratory’s noise, and the estimate of the model’s own error from eq. ([10.1]) is correspondingly uncertain. In a real plant, where the truth is unknown, the laboratory’s repeatability – from duplicates or the method’s precision statement [[92]] – is indispensable for interpreting any validation.

### 10.4 Industrial accuracy indicators

RMSE summarises accuracy in one number, but operators and engineers ask more specific questions, and the validation report should answer them (table [10.2]):

- Bias – the mean error. A biased soft sensor shifts the product off specification systematically; a bias is also the first symptom of drift.
- Share within tolerance – how often the error is within the laboratory’s reproducibility or the specification’s margin. This is the number most easily understood outside the project team.
- Trend agreement – how often the estimate moves in the same direction as the true value between consecutive samples. Operators use soft sensors mostly for trends.
- Maximum error – the worst case in the validation period, with its time and circumstances.
- R2 – the share of variance explained. It depends on the variance of the target in the test period and is meaningless for a period with little variation.



Example 10.3 Indicators for the operators

Task. Report the industrial indicators of the column sensor over four months of operation with bias update.

What we compute. The estimates at the laboratory sampling times are compared with the truth and with the laboratory, with a tolerance of ±0.1 mol %.

```
sensor = pss.SoftSensor(
    model, INPUTS, alpha=0.1, name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
L = run.labs[~run.labs.gross_error]
true_at = ops.truth.C4_bottom.reindex(
    pd.DatetimeIndex(L.sample_time), method="pad"
).to_numpy()
pss.plotting.show_table(
    pd.DataFrame(
        {
            "vs truth": pss.validate.metrics(true_at, L.yhat_at_sample, tol=0.1),
            "vs laboratory": pss.validate.metrics(L.value, L.yhat_at_sample, tol=0.1),
        }
    ).round(3),
    "10_validation/tbl-indicators",
)

```

Example 10_validation/plot_10_validation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/10_validation/plot_10_validation.ipynb)

Table 10.2. Industrial accuracy indicators of the simulated column soft sensor (PLS on ln C4) over four months of operation with bias update, against the truth at the laboratory sampling times and against the laboratory itself. Tolerance±0.1 mol %.

|  | vs truth | vs laboratory |
|---|---|---|
| n | 327 | 327 |
| RMSE | 0.059 | 0.072 |
| MAE | 0.033 | 0.048 |
| bias | -0.007 | -0.001 |
| R2 | 0.988 | 0.982 |
| corr | 0.994 | 0.991 |
| max_abs | 0.567 | 0.494 |
| within_tol | 0.951 | 0.899 |
| trend | 0.996 | 0.949 |

What we see. Against the truth, 95 % of the estimates are within tolerance and the trend agrees in 99.6 % of the steps; against the laboratory, the same estimates are within tolerance in 90 % of the cases and agree in trend in 95 %. The largest error is 0.57 mol % (table [10.2]).

Lesson. The laboratory makes every indicator look worse than the sensor is, most of all the trend agreement, because the laboratory noise reverses small steps. Indicators should therefore be reported with their reference, and the largest errors examined one by one: here they fall in the period of the drifting thermocouple (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)).

### 10.5 Prediction intervals

An estimate without uncertainty invites over-confidence. A prediction interval[ŷ−q,ŷ+q] with coverage 1−α tells the operator how far the true value may be. Conformal prediction gives such intervals for any model with a distribution-free guarantee [[93], [94], [95]]. In its simplest, split form:

1.
Fit the model on a training part of the data.

2.
Compute the absolute residuals |yi−ŷi| on a separate calibration part of n samples.

3.
Take q as the ⌈(n+1)(1−α)⌉-th smallest residual.

![Figure 10.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/09-conformal.png)

Figure 10.2. Split conformal prediction. The model is fitted on one part of the data; the absolute residuals on a separate calibration part are sorted, and their⌈(n+1)(1−α)⌉-th smallest value qgives the half-width of the interval for every new estimate.

The construction is shown in fig. [10.2]. Its logic is a ranking argument: if a new residual and the n calibration residuals are exchangeable, the new one is equally likely to take any rank among the n+1, so it exceeds the chosen order statistic with probability at most α. No assumption about the model or the error distribution is needed. If the calibration and the future samples are exchangeable, the interval covers the true value with probability at least 1−α. pss.SoftSensor calibrates q on the newest calib_fraction of the training data; pss.validate.SplitConformal wraps any regressor.

The guarantee rests on exchangeability, which drift violates. Rolling conformal intervals take q from the most recent laboratory residuals instead, so the interval widens when the sensor starts to err (pss.validate.RollingConformal, used by simulate_operation). 

Example 10.4 Coverage under drift

Task. Do 90 % prediction intervals of a column sensor keep their coverage through four months of operation?

What we compute. A PLS sensor with a linear target is replayed with a fixed split-conformal interval, and with rolling conformal intervals without and with the bias update; coverage of the true composition is computed in 15-day periods.

```
lin = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS, alpha=0.1).fit(dev.process, lab)
truth = ops.truth.C4_bottom.where(ops.truth.running)
cov = {}
for adapt in ["none", "bias"]:
    tl = pss.simulate_operation(lin, ops.process, ops.lab, adapt=adapt).timeline
    ok = truth.notna()
    if adapt == "none":
        cov["fixed split-conformal"] = (
            (truth >= tl.yhat_raw - lin.q_) & (truth <= tl.yhat_raw + lin.q_)
        )[ok]
    cov[f"rolling conformal, {adapt} adaptation"] = (
        (truth >= tl.lo) & (truth <= tl.hi)
    )[ok]
cov = pd.DataFrame({k: v.resample("15D").mean() for k, v in cov.items()})
print(cov.round(2))

```

Example 10_validation/plot_10_validation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/10_validation/plot_10_validation.ipynb)

![Figure 10.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/10_validation/plot_10_validation_1.png)

Figure 10.3. Coverage of 90 % prediction intervals over four months of operation of a linear-target PLS soft sensor of the simulated column, judged against the true composition. A fixed split-conformal interval over-covers at first and under-covers after the process drifts; rolling conformal intervals with bias update stay close to the nominal level, widening when the sensor errs.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/10_validation/plot_10_validation.ipynb)[Example `plot_10_validation.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)

What we see. The fixed interval covers almost every true value until July and then only 74 and 34 % in two consecutive periods. The rolling interval without adaptation drops to 76–78 %; with the bias update it stays between 91 and 99 % (fig. [10.3]).

Lesson. A coverage guarantee is a statement about exchangeable data, and process drift breaks it. Intervals in operation must be recalibrated from recent laboratory residuals, and their coverage belongs among the monitored quantities.

Gaussian process regression [[51]] and ensembles also provide predictive variances; they are useful shapes of uncertainty – wider where data are sparse – but their calibration should still be checked against held-out laboratory results.

Try it in the browser

The interactive app Conformal prediction intervals: coverage under drift: [\fcdocs/apps/conformal.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/conformal.html)

### 10.6 Validating online analysers

Online analysers are validated against the laboratory with the same logic. Standard practices exist for process stream analysers in general [[96]] and for multivariate spectroscopic analysers [[97]]; their common core is statistical process control of the differences between the analyser and the reference. [[98]] developed an SPC-based performance evaluation of online analysers along these lines. pss.validate.analyser_check implements it:

1.
Pair every laboratory result with the analyser reading closest to its sampling time.

2.
Compute the differences d=yanalyser−ylab.

3.
Estimate the mean and the standard deviation of d (from the moving range) on a reference period, and test the bias.

4.
Monitor d with an individuals chart (large errors) and an EWMA chart (small persistent biases).



Example 10.5 Checking the gas chromatograph

Task. Evaluate the gas chromatograph of the column against the laboratory over eight months.

What we compute. analyser_check pairs 647 laboratory results with analyser readings, estimates the bias and the standard deviation of the differences in a reference period, tests the bias, and runs individuals and EWMA charts.

```
rep = pss.validate.analyser_check(
    column.analyser.value, column.lab[~column.lab.gross_error]
)
pr = rep.pairs

```

Example 10_validation/plot_10_validation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/10_validation/plot_10_validation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/10_validation/plot_10_validation.ipynb)

![Figure 10.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/10_validation/plot_10_validation_2.png)

Figure 10.4. SPC evaluation of the simulated column’s gas chromatograph against the laboratory. The individuals (grey) and EWMA (blue) statistics of the analyser–laboratory difference stay within their limits until the planted calibration drift (shaded), when the EWMA chart signals persistently.

Table 10.3. Summary of the analyser check: number of pairs, bias and standard deviation of the differences in the reference period, t-test of the bias, control limits of the individuals chart and the number of alarms.

|  | value |
|---|---|
| pairs | 647 |
| bias | 0.0061 |
| sd | 0.0797 |
| t | 0.482 |
| p_value | 0.632 |
| LCL | -0.293 |
| UCL | 0.305 |
| alarms | 50 |

What we see. In the reference period the analyser is unbiased (bias 0.006 mol %, p=0.63); the individuals limits are ±0.30 mol %. During the calibration drift the EWMA chart signals persistently; 50 of the 647 pairs raise an alarm (fig. [10.4], table [10.3]).

Lesson. The EWMA chart finds the slow drift that the individuals chart misses; the analyser check is the same tool as the residual monitoring of a soft sensor, and section [13.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#continuous-validation-three-measurement-systems-of-one-quality) extends it to the simultaneous validation of the laboratory, the analyser and the soft sensor.

The same procedure validates a soft sensor against the laboratory in operation – it is exactly the output-side monitoring of chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation).

### 10.7 The validation report

The validation of a soft sensor ends with a report that becomes part of its card (chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice)): the acceptance criteria and whether they were met; the data and the period used; the validation scheme; the indicators of section [10.4] against the laboratory and, where possible, an estimate of the model’s own error; the prediction interval and its coverage on held-out data; the range of inputs covered; known limitations (conditions not seen, inputs with doubtful reliability); and the result of an operation-like replay if available.

The method in brief

Validating a soft sensor.

1.
Write the acceptance criteria and the validation scheme before modelling; derive them from the sensor’s role.

2.
Use forward chaining (with a gap) for model selection and an operation-like hold-out for the final check; never random K-fold alone.

3.
Report bias, RMSE, share within tolerance, trend agreement and maximum error; separate the model’s error from the laboratory’s with eq. ([10.1]).

4.
Attach a conformal prediction interval; check its coverage on held-out data; in operation, use a rolling interval.

5.
Validate analysers and soft sensors against the laboratory with individuals and EWMA charts of the differences.

Sample prompts for an AI assistant

- “Our soft sensor will be used as [role]. Propose acceptance criteria (bias, RMSE, share within tolerance, trend agreement) and a validation scheme, given that the laboratory’s repeatability is [value]. Explain each choice.”
- “Explain split conformal prediction intervals to an operator in five sentences, without formulas, and say what can make the stated coverage wrong.”

Cross-validation, bias and variance and error measures are introduced in general in the [model evaluation](https://complexsystemsintelligence.github.io/data-mining/chapters/07-model-evaluation.html) chapter of the Data Science textbook [[11]]; [[90]] and [[91]] discuss cross-validation for dependent data, and [[99]] describe the MAPIE library for conformal prediction.

### 10.8 Summary

- Acceptance criteria and the validation scheme come first and follow from the sensor’s role.
- Forward chaining and operation-like hold-outs match operation; random K-fold is optimistic, blocked splits with gaps suit stationary periods.
- The laboratory’s error is part of every observed residual; estimate the model’s own error by subtracting the laboratory variance.
- Report bias, RMSE, share within tolerance, trend agreement and maximum error, not just R2.
- Split conformal intervals have a coverage guarantee under exchangeability; under drift, rolling intervals from recent residuals stay calibrated.
- Online analysers are validated against the laboratory with individuals and EWMA charts of the differences – the same tool monitors soft sensors.

Next. A validated sensor still has to be trusted by the people who use it. Chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors) shows how to explain what a soft sensor does and why it estimates what it estimates.

### Review questions



1.
Why should acceptance criteria be fixed before modelling?

2.
When is blocked cross-validation with gaps preferable to forward chaining, and when not?

3.
A soft sensor’s residual against the laboratory has a standard deviation of 0.12; the laboratory’s repeatability is 0.10. What is the model’s own error?

4.
Why is trend agreement important to operators?

5.
What assumption gives split conformal intervals their coverage guarantee, and what violates it in process plants?

6.
Why does an EWMA chart detect a small analyser bias earlier than an individuals chart?

### Exercises



1.
Gap size. Plot the forward-chaining error of the column soft sensor against the gap size (0–30 samples). At what gap does the error stop growing? Relate it to the autocorrelation of the target.

2.
Calibration fraction. Fit the soft sensor with calib_fraction of 0.1, 0.25 and 0.5 and compare the coverage of the fixed interval in operation.

3.
Interval width. Implement an interval whose width depends on the applicability-domain distance (T2 ratio) of the inputs and compare its coverage with the rolling conformal interval.

4.
Analyser reference period. Vary the reference period of analyser_check (20, 40, 80 pairs) and compare the time of the first EWMA alarm during the drift.
