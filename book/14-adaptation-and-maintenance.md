# 14 Adaptation and Maintenance

> Monitoring tells us that a soft sensor has drifted; adaptation corrects it. This chapter compares the three levels of adaptation used in industry – the bias update, recursive and moving-window re-estimation of the model, and…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html

## Chapter 14
Adaptation and Maintenance

Monitoring tells us that a soft sensor has drifted; adaptation corrects it. This chapter compares the three levels of adaptation used in industry – the bias update, recursive and moving-window re-estimation of the model, and rule-based retraining – on four months of operation of the simulated column. It then turns to the danger that comes with every adaptive sensor: adaptation corrects the estimate whatever the cause of the error, and so it can hide a fault that should have been repaired. The chapter ends with the maintenance tasks that keep a sensor healthy over years.

By the end of the chapter, the reader will be able to implement and tune a bias update; explain recursive least squares with forgetting and moving-window models and their stability problems; design a retraining rule; compare adaptation strategies on replayed operation; recognise when adaptation masks a fault; and plan the maintenance of a soft sensor.

| Lifecycle stage | Operation: maintenance |
|---|---|
| Good practice asks | Controlled updates that follow real changes without hiding faults. |
| Question | When and how should the model be updated? |
| Input | Monitoring signals, new laboratory results, the model registry. |
| Result | An adaptation strategy with its tuning and a retraining policy. |

### 14.1 Why soft sensors drift

The relation between the easy-to-measure inputs and the quality variable is not constant. Catalysts lose activity, heat exchangers and reboilers foul, feeds change with the crude slate or the supplier, analysers and laboratory methods are recalibrated, instruments drift and are replaced, and the plant itself is modified [[5]]. [[5]] list adaptation as one of the main open problems of data-driven soft sensors, and a large share of later research addresses it – just-in-time and locally weighted models (chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning)), recursive and moving-window methods, ensembles with adaptive weights.

In the simulated column the operation period holds a new crude, a fouling and cleaning cycle, an analyser calibration drift and a drifting thermocouple (section [16.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html#a-debutanizer-from-charter-to-operation)). Without adaptation, the monthly error of the log-PLS sensor against the true composition grows tenfold by August (table [14.2]).

### 14.2 Three levels of adaptation

From the lightest to the heaviest intervention:

1.
Bias update. The model is kept, and an offset is added and updated with every laboratory result:

| bk=bk−1+γ(ylab,k−ŷraw(ts,k)−bk−1),ŷ(t)=ŷraw(t)+bk, | (14.1) |
|---|---|

with a gain 0<γ≤1. The bias update is the workhorse of industrial inferential control: simple, transparent, stable, and able to follow slow drifts and steps of the level – but not changes of the sensitivities.

2.
Recursive or moving-window re-estimation. The model parameters are updated with every new laboratory sample. Recursive least squares with exponential forgetting updates the coefficients 𝜃 with gain 𝐊k=𝐏𝛗k∕(λ+𝛗k⊤𝐏𝛗k), where the forgetting factor λ<1 gives an effective memory of about 1∕(1−λ) samples; recursive PLS variants exist for collinear inputs [[117]]. A moving-window model is simply refitted on the newest N samples. Both follow changes of the sensitivities, but both need excitation: when the process sits at one operating point, the data contain no information about the slopes, the covariance matrix of RLS grows without bound (“estimator wind-up”) and the coefficients wander.

3.
Retraining. The model is rebuilt – automatically or by an engineer – on a new data set, when monitoring shows that the lighter methods are not enough. Retraining is the heaviest intervention: the new model must be validated and released like the first one (chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice)).

simulate_operation replays the operation period through a fitted sensor with any of these strategies: adapt="bias" (eq. ([14.1])), "window" (moving-window refit after every result), and "retrain" (bias update plus refitting when a RetrainPolicy fires: by default, three alarms of the residual EWMA chart in the last six results, at least 15 results since the last retraining and at least 20 new samples). 

Example 14.1 Four adaptation strategies

Task. Which adaptation strategy keeps the column sensor most accurate through four months of operation with a feed change, fouling and a drifting thermocouple?

What we compute. The released log-PLS sensor is replayed with no adaptation, the bias update, a moving-window refit and rule-based retraining; errors against the true composition while the unit runs.

```
runs = {
    a: pss.simulate_operation(sensor, ops.process, ops.lab, adapt=a)
    for a in ["none", "bias", "window", "retrain"]
}
summary = pd.DataFrame({a: r.summary(truth, running) for a, r in runs.items()}).T

```

Example 14_adaptation/plot_14_adaptation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/14_adaptation/plot_14_adaptation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/14_adaptation/plot_14_adaptation.ipynb)

Table 14.1. Four months of operation of the column soft sensor (log-PLS) with four adaptation strategies, scored against the true composition while the unit is running. Alarms: laboratory results raising an EWMA residual alarm.

|  | RMSE | bias | R2 | max_abs | alarms | retrains |
|---|---|---|---|---|---|---|
| none | 0.156 | -0.08 | 0.923 | 0.821 | 160 | 0 |
| bias | 0.062 | -0.008 | 0.988 | 0.582 | 47 | 0 |
| window | 0.074 | -0.032 | 0.982 | 0.436 | 74 | 0 |
| retrain | 0.064 | -0.014 | 0.987 | 0.475 | 37 | 3 |

Table 14.2. Monthly RMSE [mol %] of the column soft sensor against the true composition for the four adaptation strategies.

| time | none | bias | window | retrain |
|---|---|---|---|---|
| 2026-05 | 0.029 | 0.021 | 0.031 | 0.021 |
| 2026-06 | 0.036 | 0.021 | 0.021 | 0.021 |
| 2026-07 | 0.061 | 0.043 | 0.061 | 0.043 |
| 2026-08 | 0.309 | 0.116 | 0.133 | 0.119 |

![Figure 14.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/14_adaptation/plot_14_adaptation_1.png)

Figure 14.1. The column soft sensor in operation without adaptation (top) and with the bias update (bottom): estimate, laboratory results and the true composition (daily means), with the planted events shaded.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/14_adaptation/plot_14_adaptation.ipynb)[Example `plot_14_adaptation.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/14_adaptation/plot_14_adaptation.html)

What we see. Without adaptation the error grows month by month, to an RMSE of 0.156 mol % over the period. The simple bias update brings it to 0.062; the moving window to 0.074; rule-based retraining, with three retrainings, to 0.064 (table [14.1], table [14.2], fig. [14.1]).

Lesson. The simple bias update removes most of the error: for this sensor the slow changes – the heavier crude, the fouling, the analyser calibration – act mainly on the level of the estimate, which an offset can follow. The moving-window model follows them too, but its estimates are noisier: a refit on the last 120 laboratory samples, which span only a narrow range of operating points, re-estimates the sensitivities from little information. Rule-based retraining is no better than the bias update on average – and it retrains at the wrong moment, as ?? 14.3 shows.

### 14.3 Tuning the bias update

The gain γ trades tracking against noise. A small gain averages out laboratory error but follows changes slowly; a gain of one copies the last residual – including its laboratory error and, after a step change, the dead time of the laboratory – into every estimate until the next result. 

Example 14.2 Choosing the gain

Task. How sensitive is the column sensor to the gain of its bias update?

What we compute. The operation period is replayed with gains from 0 (no adaptation) to 1.

```
gains = [0, 0.1, 0.3, 0.5, 0.8, 1.0]
rmse = pd.Series(
    {
        g: pss.simulate_operation(
            sensor, ops.process, ops.lab, adapt="bias", gain=g
        ).score(truth, mask=running)["RMSE"]
        for g in gains
    },
    name="RMSE",
)

```

Example 14_adaptation/plot_14_adaptation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/14_adaptation/plot_14_adaptation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/14_adaptation/plot_14_adaptation.ipynb)

Table 14.3. RMSE [mol %] of the simulated column soft sensor in operation against the true composition, as a function of the gain of the bias update.

|  | 0.0 | 0.1 | 0.3 | 0.5 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| RMSE | 0.156 | 0.0884 | 0.0622 | 0.0574 | 0.0605 | 0.0666 |

What we see. The error falls from 0.156 without adaptation to 0.088 with a gain of 0.1 and 0.057 with 0.5, and rises again to 0.067 with a gain of 1 (table [14.3]).

Lesson. The error is flat between gains of about 0.3 and 0.8 – the usual situation, and the reason why practitioners choose a moderate gain and leave it.

Two safeguards matter more than the exact value: a limit on the step of a single update, so that an undetected laboratory gross error cannot move the estimate by much, and the gross-error rule of table [13.3]. The timing must also be right: the residual is computed with the estimate at the sampling time of the laboratory sample, not at the time the result arrives (section [3.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#aligning-laboratory-results)). Comparing the laboratory value with the current estimate – a common implementation error – adds the process change during the laboratory delay to every update.

Try it in the browser

The interactive app Bias update: gain, laboratory noise and step changes: [\fcdocs/apps/bias-update.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/bias-update.html)

### 14.4 When adaptation hides a fault

Adaptation corrects the estimate whatever the reason for the error. Most of the time the reason is a genuine process change and the correction is right. But when the reason is a faulty input – here the bottom thermocouple, which drifts by 0.35 ∘C a day from the end of July until it is replaced twelve days later – the bias update compensates the fault in the estimate, and the fault stays unnoticed. 

Example 14.3 Adaptation and a drifting thermocouple

Task. What do the bias update and rule-based retraining do when the bottom thermocouple drifts?

What we compute. The error during the fault and after the replacement, the bias accumulated by the bias update, the share of estimates outside the applicability domain, and the retraining times.

```
rows = {}
for a in ["none", "bias", "retrain"]:
    e = (runs[a].timeline.yhat - truth).where(running)
    tl = runs[a].timeline.loc[fault.start : fault.end]
    rows[a] = {
        "mean error during fault": e.loc[fault.start : fault.end].mean(),
        "mean error after replacement": e.loc[fault.end :].mean(),
        "bias at end of fault": tl.bias.iloc[-1],
        "outside domain during fault": 1 - tl.inside.mean(),
    }
print(
    "retraining times:", [t.strftime("%d %b %H:%M") for t in runs["retrain"].retrains]
)

```

Example 14_adaptation/plot_14_adaptation:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/14_adaptation/plot_14_adaptation.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/14_adaptation/plot_14_adaptation.ipynb)

Table 14.4. The drifting bottom thermocouple: mean error of the soft sensor against the true composition during the fault and in the weeks after the replacement, the bias accumulated by the bias update, and the share of estimates outside the applicability domain during the fault.

|  | mean error during fault | mean error after replacement | bias at end of fault | outside domain during fault |
|---|---|---|---|---|
| none | -0.416 | -0.086 | 0 | 0.579 |
| bias | -0.071 | 0.033 | 0.62 | 0.579 |
| retrain | -0.097 | 0.01 | 0.385 | 0.536 |

What we see. Without adaptation the mean error during the fault is −0.42 mol %; the bias update reduces it to −0.07 by accumulating an offset of 0.62, and 58 % of the estimates are outside the applicability domain. Retraining fires on 1, 7 and 13 August – during the drift and after the replacement (table [14.4]).

Lesson. The bias update keeps the error small during the fault by accumulating a large offset; when the thermocouple is replaced, the offset is suddenly wrong and has to be unlearnt from the next laboratory results. Retraining is worse in an instructive way: the retraining rule fires during the drift and again after the replacement, so the sensor learns the faulty thermocouple as if it were the process and then has to be retrained again.

The defence is to look at the input side before adapting. During the fault, a large share of the estimates are outside the applicability domain, and the SPE contributions point to the bottom temperature (section [13.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#the-applicability-domain)). A sensible policy therefore suspends retraining – and flags, rather than silently absorbs, a growing bias – when the inputs break their correlation structure, and asks the instrument technicians to check the suspect input. A large or growing accumulated bias is itself a diagnostic signal: it says that the model and the process disagree, and someone should find out why.

### 14.5 Maintenance

Adaptation handles the routine. Over years, a soft sensor also needs maintenance by people:

- Periodic review. Monthly or quarterly, the owner looks at the residual charts, the accumulated bias, the share of estimates outside the domain and the alarm log, and records the review in the card.
- Instrument changes. Every replaced, recalibrated or relocated input instrument is a potential step change for the sensor; maintenance orders on input tags should notify the sensor owner.
- Process changes. New catalysts, feeds, products and modifications of the flowsheet are evaluated before they happen: will the sensor still be valid, and what data will be needed to revalidate it?
- Laboratory changes. A new method or instrument in the laboratory changes the reference itself.
- Retirement. A sensor that is no longer used or can no longer be validated is retired, documented and removed from the control system, rather than left running unowned.

The method in brief

Adapting a soft sensor.

1.
Start with a bias update computed against the estimate at the sampling time; choose a moderate gain (0.3–0.5), limit the step and reject isolated gross errors.

2.
Use recursive or moving-window re-estimation only when the sensitivities change and the data contain enough excitation; watch for wind-up.

3.
Retrain by rule – persistent residual alarms, enough new data, a cooling-off period – and validate the retrained model before release.

4.
Before adapting, check the input side: suspend retraining and flag the bias when the inputs leave the applicability domain; investigate a large accumulated bias.

5.
Review the sensor periodically and connect it to the maintenance of its instruments, the process and the laboratory.

Sample prompts for an AI assistant

- “Implement recursive least squares with a forgetting factor and a covariance reset in Python, and show on simulated data with a step change of one coefficient how the forgetting factor trades tracking speed against noise.”
- “Our soft sensor’s bias has grown steadily for three weeks while its residual chart stays in control. What could cause this, and what should we check before accepting it?”

Adaptive soft sensors are reviewed by [[5]], and concept drift adaptation in machine learning by [[108]]; bias updates are standard industrial practice [[14]]. The chapter [Adaptive soft sensors and their lifecycle](https://complexsystemsintelligence.github.io/datareconciliation/book/18-adaptive-soft-sensors-and-their.html) of the data reconciliation book [[13]] discusses adaptation when the balances of the plant are also available.

### 14.6 Summary

- Soft sensors drift with catalysts, fouling, feeds, instruments and laboratory methods; adaptation is part of every long-lived sensor.
- The bias update is simple, stable and often sufficient; recursive and moving-window methods follow changing sensitivities but need excitation; retraining is the heaviest step and needs validation.
- The bias-update gain is uncritical over a wide range; step limits, gross-error rules and correct timing matter more.
- Adaptation corrects errors whatever their cause and can mask a faulty input; the input-side monitoring must gate adaptation, and a growing bias is a diagnostic signal.
- Maintenance connects the sensor to its owner, its instruments, the process and the laboratory.

Next. Adaptation and maintenance are recurring work for many people over many years. Chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) organises this work into a lifecycle and places it in industrial practice.

### Review questions



1.
What kinds of change can a bias update follow, and what kinds can it not?

2.
What is estimator wind-up in recursive least squares, and when does it happen?

3.
Why must the residual of the bias update be computed at the sampling time of the laboratory sample?

4.
How can an adaptive soft sensor hide a faulty instrument? How can this be prevented?

5.
What should happen to a soft sensor when its bottom thermocouple is replaced?

### Exercises



1.
Gated retraining. Modify the retraining strategy so that retraining is suspended while more than half of the estimates of the last day are outside the applicability domain. Does it avoid the retraining during the thermocouple drift?

2.
Recursive least squares. Fit pss.adapt.RLSRegressor on the development data and update it with every laboratory result of the operation period (partial_fit). Compare forgetting factors 0.95, 0.98 and 0.995.

3.
Wrong timing. Implement the bias update with the residual computed at the arrival time of the result instead of the sampling time. How much does the error grow?

4.
Bias as a signal. Plot the accumulated bias of the operation period and mark the planted events. Which events could have been diagnosed from it?
