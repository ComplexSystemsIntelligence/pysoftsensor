# 3 Data for Soft Sensors: From the Historian and the Laboratory to a Training Table

> Machine learning textbooks start from a table of independent samples with a label in the last column. A process plant delivers nothing of the kind.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html

## Chapter 3
Data for Soft Sensors: From the Historian and the Laboratory to a Training Table

Machine learning textbooks start from a table of independent samples with a label in the last column. A process plant delivers nothing of the kind. It delivers a historian full of autocorrelated, compressed signals sampled every few seconds, a laboratory table with a few hundred results recorded hours after their samples were taken, control loops that hide disturbances, and operating modes that change the relations between variables. The quality of a soft sensor is decided in the step that turns these records into a training table – one row per laboratory result, with the summary of the process state that produced it. This chapter first describes where process data come from and what makes them difficult, so that the methods of the following chapters can be chosen for the data we actually have; it then builds the training table step by step: cleaning the historian, estimating delays, aligning the laboratory results, screening them for gross errors, recognising steady states and operating regimes, and constructing inputs from process knowledge.

By the end of the chapter, the reader will be able to describe the data sources of a plant; explain sampling, compression and the three time stamps of a laboratory result; recognise the effects of feedback control, delays, collinearity and operating modes on data-driven models; apply range checks, the Hampel identifier and frozen-value detection; estimate a delay and explain why feedback can mislead the estimate; align laboratory results correctly; detect laboratory gross errors; and construct physically motivated features.

| Lifecycle stage | Data understanding and preparation |
|---|---|
| Good practice asks | Knowledge of how every data source is produced and timestamped; reproducible cleaning and alignment. |
| Question | What do the historian, the laboratory and the analyser really record, and which process state does each laboratory result describe? |
| Input | Historian export, laboratory table, analyser readings, event log. |
| Result | A clean, aligned training table with delays, regimes and features, and a record of every step. |

### 3.1 Where the data come from

The information systems of a plant are organised in levels, from the physical process up to enterprise planning, as described by the ISA-95 standard (IEC 62264, [[36]]) (fig. [3.1]). For a soft sensor three stores matter. The process historian stores the signals of the control system – measured values, set points, controller outputs, valve positions – often thousands of tags at intervals of seconds to minutes, for many years; it is the source of the inputs. The laboratory information management system (LIMS) stores the laboratory results with their sample identifiers, analysis methods and time stamps; it is the source of the target. Event records – alarm and event logs, shift logs, maintenance orders, production plans – give the context: why the process behaved as it did, when an instrument was replaced, when a new grade started.

![Figure 3.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/02-architecture.png)

Figure 3.1. Data sources of a soft sensor along the ISA-95 levels. Inputs come from the historian, targets and checks from the laboratory information system, context from event records; the estimate returns to the control system, the advanced controller and the operators.

A soft sensor closes a loop through these levels: it reads the historian and the laboratory system and writes its estimate back, where it is displayed, archived and possibly used by an advanced controller (section [1.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#how-soft-sensors-are-built-into-a-plant)). This placement has consequences that a purely data-scientific view easily misses. The soft sensor must use only information that exists at the time of the estimate; it must run with the reliability expected of a measurement; and its output becomes part of the data it will later be retrained on. Process data analytics as a discipline, and the monitoring methods built on such data, are reviewed by [[37]] and [[38]]; the characteristic problems of process data from the soft sensor developer’s point of view were described by [[3]].

### 3.2 How the historian and the laboratory record time

Historians rarely store every sample. To save space they compress the signals: a new value is stored only when it deviates from the line through the previously stored values by more than a dead band – the swinging-door algorithm and its relatives – and the values in between are reconstructed by interpolation when the data are exported. Compression is harmless for trends, but it removes noise, creates artificial straight segments and changes the apparent dynamics of the signals; [[39]] showed that it can distort data-driven analyses such as correlation and spectral analysis. Before exporting data for a soft sensor project it is worth checking the compression settings of the relevant tags, and exporting averages over intervals rather than interpolated snapshots.

The laboratory has its own way of recording time, and it causes more damage than compression. A laboratory result carries at least three time stamps: the sampling time, when the sample was taken from the process; the analysis time; and the result time, when the result became available in the LIMS. Only the sampling time tells which process state the sample represents; only the result time tells when the result could have been used. If a model is trained on the process data at the result time, it learns the relation between the quality and a process state that occurred hours later. If the sampling time recorded in the LIMS is the planned rather than the actual time, the alignment is off by the delay of the operator’s round. And in operation, a result can be used for monitoring or adaptation only after its result time; simulations of adaptive soft sensors that use results at their sampling time are too optimistic. 

Example 3.1 The three time stamps of a laboratory result

Task. How late are the laboratory results of the simulated debutanizer, and how much labelled information does its eight-month record contain?

What we compute. We compute the delay between sampling and result time for every result and count the results and the historian time stamps.

```
lab = column.lab.copy()
lab["delay [h]"] = (lab.result_time - lab.sample_time) / pd.Timedelta(hours=1)
print(
    lab[["sample_time", "result_time", "delay [h]", "value", "true"]].head(6).round(3)
)
print(
    f"{len(column.lab)} results for {len(column.process)} historian time stamps; delay "
    f"{lab[’delay [h]’].min():.1f}-{lab[’delay [h]’].max():.1f} h, "
    f"median {lab[’delay [h]’].median():.1f} h"
)

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

Table 3.1. The first laboratory results of the simulated Pannon Column. The result becomes available one and a half to four hours after the sample was taken; the true composition at the sampling time is known only in the simulation.

|  | sample_time | result_time | delay [h] | value | true |
|---|---|---|---|---|---|
| 0 | 2026-01-01 06:03:06 | 2026-01-01 08:39:42 | 2.61 | 1.47 | 1.38 |
| 1 | 2026-01-01 14:05:28 | 2026-01-01 17:16:31 | 3.18 | 1.24 | 1.25 |
| 2 | 2026-01-01 21:58:42 | 2026-01-01 23:47:58 | 1.82 | 1.23 | 1.22 |
| 3 | 2026-01-02 06:05:50 | 2026-01-02 07:46:33 | 1.68 | 1.5 | 1.47 |
| 4 | 2026-01-02 14:08:50 | 2026-01-02 17:30:28 | 3.36 | 1.31 | 1.34 |
| 5 | 2026-01-02 22:14:46 | 2026-01-03 01:46:30 | 3.53 | 1.47 | 1.49 |

What we see. The results arrive 1.5 to 4.0 hours after their samples, 2.8 hours in the median (table [3.1]). The historian holds 69 120 time stamps of twelve tags, but there are only 684 laboratory results.

Lesson. A historian export looks like big data; for a supervised model it is small data. Every model learns from the few hundred laboratory results, and neighbouring results are not even independent, because the process changes slowly. A useful rule is to count operating conditions rather than samples: how many distinct feed qualities, throughputs, grades and seasons does the record contain? A model can interpolate between them; it should not be expected to extrapolate beyond them. This is why prior knowledge, encoded in the choice of inputs and model structure, matters so much more for soft sensors than for data-rich applications.

pysoftsensor keeps the time stamps apart: prep.align_lab builds the training data from the process history before the sampling time, and simulate_operation uses a laboratory result only after its result time.

### 3.3 What makes process data difficult

Four properties of process data shape every later method: dynamics and delays, feedback control, collinearity and non-stationarity.

Dynamics and delays. Process variables respond to changes with a dead time – the transport delay through pipes and vessels – and with time constants, set by the inertia of the hold-ups. In the column, a change of the reboiler duty reaches the bottom composition after about fifteen minutes and then settles with a time constant of about forty minutes, while the laboratory sample describes the composition at one instant. A soft sensor that uses the instantaneous input values ignores this; one that averages the inputs over a window ending at the sampling time, or shifts each input by its delay, respects it (sections [3.6] and [3.7]).

Feedback control hides disturbances. Most interesting process variables are controlled. A controller holds its controlled variable at the set point by moving a manipulated variable, so disturbances appear not in the controlled variable but in the manipulated one and in variables outside the loop. 

Example 3.2 Feedback control hides the disturbance

Task. Where does a disturbance of the debutanizer feed show up in the data?

What we compute. We plot three weeks of the controlled tray-6 temperature with its set point, the manipulated reboiler duty and the true bottom composition.

![Figure 3.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/03_data/plot_03_data_1.png)

Figure 3.2. Feedback control in the simulated Pannon Column over three weeks. The controlled tray-6 temperature (top) follows its set point (dashed) closely; the disturbances are visible in the manipulated reboiler duty (middle) and in the bottom composition (bottom), which the controller does not hold constant.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)[Example `plot_03_data.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)

What we see. The tray-6 temperature stays close to its set point, while the reboiler duty moves to compensate the feed changes and the bottom composition varies by a factor of two (fig. [3.2]).

Lesson. A controlled variable carries little information about the target because it is controlled: its variation is mostly noise around the set point. And the correlation structure of closed-loop data reflects the controller as much as the process: the relation between the reboiler duty and the composition in the historian is shaped by how the controller reacts to disturbances, and it changes when the controller is retuned. Controller outputs and set points are therefore risky inputs (chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs)).

Collinearity. Process variables are strongly correlated: temperatures along a column, flows linked by mass balances, pressures linked by hydraulics. Ordinary least squares on such inputs gives unstable coefficients with large variances; latent-variable methods such as PLS, which project the inputs onto a few directions, were developed exactly for this situation [[16], [26]] (section [4.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#partial-least-squares)). 

Example 3.3 How correlated are the tags?

Task. Measure the correlation between the tags of the column and the target.

What we compute. We compute the correlation matrix of the hourly means of all tags and of the true composition in the development period.

![Figure 3.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/03_data/plot_03_data_2.png)

Figure 3.3. Correlation matrix of the tags of the simulated Pannon Column (development period, hourly means of running data). Temperatures and flows form correlated blocks; the target correlates most strongly, and negatively, with the bottom and tray-12 temperatures.

What we see. The temperatures form one strongly correlated block, the flows another (fig. [3.3]). The target correlates most strongly with the bottom and tray-12 temperatures, negatively: more butane in the bottom lowers its boiling point.

Lesson. Many inputs carry the same information. A model must either select among them (chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs)) or combine them into a few latent directions (chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning)).

Operating modes and non-stationarity. A process rarely operates in one state for long. Operating modes – product grades, seasonal specifications, throughput levels, feed sources – change the relations between variables. Between modes there are transitions, which are rare, short and often the most important periods for quality. Within a mode, slow drifts – catalyst deactivation, fouling, instrument ageing – change the process continuously [[3], [5]]. 

Example 3.4 The operating point moves over the year

Task. Does the column stay in the region of its first four months?

What we compute. A principal component analysis of the temperatures and the pressure is fitted to the first four months, and the hourly data of all eight months are projected onto its first two components.

![Figure 3.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/03_data/plot_03_data_3.png)

Figure 3.4. Scores of the first two principal components of the temperatures and the pressure of the simulated column (hourly means) over eight months, coloured by month. The summer specification and the later feed change move the operating point into regions the first months never visited.

What we see. The first component separates the stricter summer specification; after the feed change the operating point drifts along the second component into a region the training months never visited (fig. [3.4]).

Lesson. Non-stationarity is the main reason why soft sensors degrade, and better modelling alone cannot remove it: a model can only represent the conditions it has seen. The answers are physically meaningful inputs that carry the effect of the change (section [3.10]), model structures that extrapolate sensibly (chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models)), monitoring of whether the current inputs lie inside the training region (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)), and adaptation (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)).

### 3.4 A preparation pipeline

The rest of the chapter builds the training table (fig. [3.5]). Two branches – the historian and the laboratory – are cleaned separately and joined in the alignment step, which produces one row per laboratory result, with the input summaries that describe the process state at its sampling time. Process knowledge enters as engineered features. Every step must be reproducible in operation: whatever is done to the training data must be done in the same way, with the same parameters, to the data the deployed sensor sees, which is why the SoftSensor object keeps the window, the delays and the features with the model (chapter [2](https://complexsystemsintelligence.github.io/pysoftsensor/book/02-the-pysoftsensor-toolbox-and-the.html#the-pysoftsensor-toolbox-and-the-lifecycle)).

![Figure 3.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/03-pipeline.png)

Figure 3.5. The data preparation pipeline of a soft sensor. The historian and the laboratory branches are cleaned separately; the alignment step joins them into the training table. Process knowledge contributes engineered features.

### 3.5 Cleaning the historian

Industrial data contain characteristic defects [[3], [40]]: missing values from communication losses, historian outages or instruments out of service; outliers and spikes from electrical interference, instrument faults or transcription errors; frozen values when a transmitter or a communication link stops updating and the historian repeats the last value for hours; and slow drifts of sensor calibration. A first quality report of the column historian shows them (table [3.2]).

Table 3.2. Quality report of the simulated Pannon Column historian (first four months): share of missing values, spikes (Hampel identifier, 4σ, 1-hour window) and frozen values (unchanged for at least 2 hours), and the range of each tag.

|  | missing % | spikes % | frozen % | min | median | max |
|---|---|---|---|---|---|---|
| F_feed | 0 | 1.15 | 0 | 0 | 49 | 135 |
| T_feed | 0 | 0.91 | 0 | 57.8 | 64.3 | 69.1 |
| P_top | 0 | 0.86 | 0.61 | 9.95 | 10.4 | 11.1 |
| T_top | 0 | 0.95 | 0 | 0 | 52.8 | 134 |
| F_reflux | 0 | 1.06 | 0 | 0 | 36.5 | 95.7 |
| T_tray6 | 0 | 0.95 | 0 | 96.6 | 98.8 | 105 |
| T_tray12 | 0 | 0.94 | 0 | 107 | 111 | 119 |
| T_bottom | 0 | 0.9 | 0 | 118 | 123 | 133 |
| Q_reb | 0 | 0.97 | 0 | 6.47 | 9.98 | 14.1 |
| F_bottom | 0 | 1.12 | 0 | 0 | 37.3 | 108 |
| L_sump | 0 | 1 | 0 | 36.2 | 49.5 | 61.8 |

Physical limits. The first and cheapest check is a range check against physically plausible limits: a flow cannot be negative, a column top temperature cannot exceed the boiling point of the heaviest component, a level lies between 0 and 100 %. Limits come from instrument ranges and process knowledge, not from the data – limits derived from the data would declare every unusual but real event an error. prep.range_check returns the mask of violations.

Spikes. Isolated spikes – a flow reading of zero for one sample, a doubled value from interference – distort averages and, through them, the model. The Hampel identifier [[40], [41]] compares every point with the median of a centred window and flags it when the deviation exceeds a multiple of a robust estimate of the scale:

| \|xk−medk\|>nσ⋅1.4826⋅MADk, | (3.1) |
|---|---|

where medk is the window median and MADk the median absolute deviation from it; the factor 1.4826 makes the MAD a consistent estimate of the standard deviation for Gaussian noise. Medians are insensitive to the outliers they are meant to find. This is why the Hampel identifier works where a mean ± 3σ rule fails: a large spike inflates the standard deviation and hides itself. Flagged points are replaced by the window median. 

Example 3.5 Cleaning spikes with the Hampel identifier

Task. Remove the spikes from three days of the reflux flow of the column.

What we compute. A Hampel identifier with a one-hour window and a threshold of four robust standard deviations.

```
x = dev.process.F_reflux.loc["2026-03-10":"2026-03-12"]
cleaned, flagged = pss.prep.hampel(x, window="1h", n_sigmas=4)  # median ± 4⋅1.4826⋅MAD
print(f"{flagged.sum()} of {len(x)} samples flagged and replaced by the running median")

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

![Figure 3.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/03_data/plot_03_data_4.png)

Figure 3.6. The Hampel identifier on three days of the reflux flow of the simulated column (window 1 h, threshold 4σ). Spikes (red) are replaced by the running median; the ordinary variations of the signal are untouched.

What we see. Seven of 864 samples are flagged; they are the isolated spikes, while the genuine variations of the flow pass unchanged (fig. [3.6]).

Lesson. The window and the threshold set a trade-off: a short window and a low threshold also remove fast genuine changes, a long window and a high threshold leave smaller spikes in. For soft sensors, whose inputs are averaged over a window anyway, a conservative setting – a window comparable to the averaging window, a threshold of 4–5σ – is appropriate.

Frozen values and gaps. Real measurements always fluctuate a little, so a value that does not change at all for hours is suspicious. 

Example 3.6 Finding frozen values

Task. Find the periods in which a tag of the column stopped updating.

What we compute. prep.flatline flags runs of unchanged values longer than two hours; consecutive flags are joined into episodes. Set points are excluded, because they are supposed to stay constant.

```
frozen = pss.prep.flatline(dev.process.drop(columns="SP_tray6"), "2h")
found = frozen.any(axis=1)
runs = (found != found.shift()).cumsum()[found]
episodes = pd.DataFrame(
    {
        "start": runs.index.to_series().groupby(runs).first(),
        "end": runs.index.to_series().groupby(runs).last(),
    }
)
episodes["tag"] = [
    frozen.loc[s:e].sum().idxmax() for s, e in zip(episodes.start, episodes.end)
]
print(episodes.reset_index(drop=True))

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

What we see. Two episodes of eight to nine hours are found, both in the pressure transmitter. They are the communication losses planted in the simulation (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)).

Lesson. A frozen value looks perfectly plausible in a range check; only its lack of variation betrays it. In operation the same test protects the soft sensor from estimating with a dead input.

Gaps – periods with missing values in all tags – come from historian or network outages. Short gaps can be bridged by interpolation, but only up to a length that the process dynamics allow: interpolating across an hour of a signal with a time constant of minutes invents data. In the alignment step a laboratory result is simply dropped when its input window contains no valid data.

### 3.6 Estimating delays

A change in a process input reaches the quality variable with a dead time and a time constant. If the soft sensor uses the input at the sampling time, it relates the quality to a process state that had not yet had its effect. The classic estimate of a dead time is the lag that maximises the cross-correlation between the input and the output. Because slow trends dominate the correlation of raw process signals, it is computed on the differenced signals. 

Example 3.7 Estimating a delay, and how feedback misleads

Task. How long does a change of the reboiler duty take to reach the bottom composition?

What we compute. The cross-correlation of the differenced reboiler duty with the differenced bottom temperature, and with the gas chromatograph reading, for lags up to two and three hours.

```
lag_t, c_t = pss.prep.estimate_delay(dev.process.Q_reb, dev.process.T_bottom, "2h")
gc = dev.analyser.value.resample("15min").mean()
lag_a, c_a = pss.prep.estimate_delay(
    dev.process.Q_reb.resample("15min").mean(), gc, "3h"
)
print(f"delay estimate Q_reb -> T_bottom: {lag_t}; Q_reb -> analyser: {lag_a}")

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

![Figure 3.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/03_data/plot_03_data_5.png)

Figure 3.7. Cross-correlation of the differenced reboiler duty with the differenced bottom temperature (left) and with the gas chromatograph reading (right) of the simulated column. In the closed loop, the bottom temperature correlates with the duty instantaneously because the controller reacts to temperature; the analyser, outside the loop, reveals the delay of the composition response plus its own analysis time.

What we see. Between the duty and the bottom temperature the largest correlation is at lag zero; between the duty and the analyser it is at 45 minutes (fig. [3.7]).

Lesson. The zero lag is not a delay but feedback: the controller moves the duty in response to temperature changes, so the correlation reflects the controller, not the causal path. The analyser, which is outside the loop, shows the delay of the composition response together with its own sampling and analysis time. Delay estimates from closed-loop data should be cross-checked with step tests, with residence times computed from the flowsheet and with the operators’ experience. In the column, the tray and bottom temperatures respond to the composition almost immediately – they are thermodynamic consequences of it – so these inputs need no delay; flows and duties would.

### 3.7 Aligning laboratory results

The alignment step builds the training table. For a laboratory result with sampling time ts and an input xj with delay dj, the value of the input in the training row is its average over the window (ts−dj−w,ts−dj] (fig. [3.8]):

| x¯j(ts)=1\|Wj\|∑t∈Wjxj(t),Wj={t:ts−dj−w<t≤ts−dj}. | (3.2) |
|---|---|

![Figure 3.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/03-alignment.png)

Figure 3.8. Aligning a laboratory result with the process history. Each input is averaged over a window of lengthwending at the sampling time shifted back by the input’s delay. A window at the result time – when the value appears in the LIMS – relates the quality to a process state hours later.

Three choices define the alignment: the window lengthw, the statistic (mean, median, last value) and the delays. The window should be long enough to average out noise and short enough not to blur the changes the soft sensor must follow; a natural scale is the time constant of the quality response. 

Example 3.8 How long should the window be?

Task. Choose the averaging window of the column sensor, and measure what the wrong time stamp costs.

What we compute. For windows from five minutes to eight hours, the laboratory results are aligned, a PLS model is evaluated by time-ordered cross-validation, and its error is measured against the true composition at the sampling times. The same is repeated with windows that end, wrongly, at the result time.

```
table = pss.prep.align_lab(
    dev.process, lab, window="30min", inputs=INPUTS
)  # sampling time!
print(table.head(3).round(2))

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

![Figure 3.9](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/03_data/plot_03_data_6.png)

Figure 3.9. Effect of the averaging window on the error of a PLS soft sensor of the simulated column (time-ordered cross-validation, error against the true composition at the sampling times), with windows ending at the sampling time and, wrongly, at the result time. Windows of half an hour to an hour – comparable to the time constant of the composition – are best.

What we see. Windows of 30 minutes to an hour give the smallest error (0.14 mol %); shorter windows keep noise, windows of four hours and more average over different compositions and the error nearly doubles (fig. [3.9]). Aligning at the result time costs 40 % more error with windows of 5 to 15 minutes; with longer windows the cost is small, because the composition of this column changes slowly compared with the laboratory delay.

Lesson. The window is a model parameter with a physical meaning and should be chosen from the dynamics and checked on data. The wrong time stamp is a hidden error whose size depends on the process: modest for a slowly changing column, severe in grade transitions, where the composition changes within the laboratory delay.

Try it in the browser

The interactive app Aligning laboratory results: window, delay and the wrong time stamp: [\fcdocs/apps/lab-alignment.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/lab-alignment.html)

### 3.8 Laboratory gross errors

Laboratory results are the reference of a soft sensor, but they are not free of error. Besides the random analysis error (the repeatability), a small share of results are gross errors: a sample taken from the wrong point, a mislabelled bottle, a dilution error. A gross error in the training data pulls the model; in operation it triggers false alarms and wrong adaptation. Gross errors can be detected by comparison with the neighbouring results (a Hampel identifier on the sequence of laboratory values), by comparison with an independent measurement (the online analyser) and, once a first model exists, by its residual. 

Example 3.9 Screening the laboratory results

Task. Find the gross errors among the laboratory results of the development period.

What we compute. A Hampel identifier on the sequence of results (window of nine results) with thresholds from three to six robust standard deviations; the simulator tells which results are real gross errors.

```
flag = pss.prep.lab_outliers(dev.lab, n_sigmas=5)  # Hampel on the sequence of results
print(
    f"{flag.sum()} results flagged, {int((flag & dev.lab.gross_error).sum())} of "
    f"{int(dev.lab.gross_error.sum())} gross errors among them"
)

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

Table 3.3. Detecting laboratory gross errors in the development period of the simulated column with a Hampel identifier on the sequence of results (window of nine results).

| threshold [σ] | flagged | true gross errors found | gross errors present | false flags |
|---|---|---|---|---|
| 3 | 28 | 8 | 8 | 20 |
| 4 | 19 | 8 | 8 | 11 |
| 5 | 17 | 8 | 8 | 9 |
| 6 | 15 | 7 | 8 | 8 |

What we see. With a threshold of five, all eight gross errors are found, together with nine genuine results (table [3.3]). Lower thresholds flag more genuine results; at six, one gross error escapes.

Lesson. Three samples a day are too few to follow every change of the process, so a screen on the sequence also flags genuine rapid changes. Flagged results should be reviewed, not silently deleted: a result that coincides with a step in the bottom temperature is genuine, one that does not is suspect. In this book we remove the flagged results in development, accepting the loss of a few genuine samples, and treat isolated large residuals as gross errors in operation (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)).

### 3.9 Steady states and operating regimes

Some soft sensors – steady-state first-principles models and some calibration procedures in particular – should be trained or updated only when the process is at steady state. A simple and widely used detector compares the slope and the spread of a signal in a moving window with thresholds; the method of [[42]] refines this with filtered variance ratios. When a process has several operating modes, the relations between variables differ between them, and a single global model may fit none of them well. The modes may be known from the production plan, or identified from the data, for example by clustering with a Gaussian mixture model [[43]]. 

Example 3.10 Steady states and operating regimes of the column

Task. How often is the column at steady state, and can its two seasonal specifications be recovered from the temperatures alone?

What we compute. prep.steady_state tests the slope and the spread of the bottom temperature in two-hour windows; prep.OperatingRegimes fits a two-component Gaussian mixture to the scaled hourly temperatures.

```
steady = pss.prep.steady_state(dev.process.T_bottom.resample("10min").mean(), "2h")
H = (
    dev.process[["T_tray6", "T_tray12", "T_bottom"]][dev.truth.running]
    .resample("1h")
    .mean()
    .dropna()
)
regimes = pss.prep.OperatingRegimes(2).fit(H)  # Gaussian mixture on scaled inputs
print(f"steady 10-minute intervals: {steady.mean():.0%}")

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

Table 3.4. Operating regimes identified by a Gaussian mixture model on the hourly tray and bottom temperatures of the simulated column (rows) against the true specification (columns), development period.

| regime | summer | winter |
|---|---|---|
| 0 | 4 | 1700 |
| 1 | 1148 | 28 |

What we see. Only 15 % of the ten-minute intervals pass as steady: the column is almost always moving. The mixture model recovers the summer and winter specifications almost perfectly; 32 of 2880 hours are assigned to the wrong one (table [3.4]).

Lesson. A soft sensor trained only on steady-state data would throw away most of the record. Whether regime-specific models are worth their cost depends on the relation: if the same physics holds in all regimes – as in the column, where the temperature–composition relation does not depend on the specification – a global model with good features is better; if the physics changes – a different catalyst, a different product – local models are needed (section [4.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#local-and-justintime-models)).

### 3.10 Features from process knowledge

The most effective preparation step is often not a filter but a transformation that encodes what is known about the process. Two examples from distillation illustrate the idea.

Pressure-compensated temperatures. A tray temperature reflects composition at a given pressure; the boiling point of a mixture rises with pressure, so a pressure change moves the temperature without any change of composition. Subtracting the pressure effect, using the slope of the boiling point curve, gives a feature that tracks composition alone:

| Tpc=T−(∂Tb∂P)(P−P0). | (3.3) |
|---|---|

The slope is available from thermodynamic data or can be estimated from plant data at constant composition. The estimation of distillation compositions from several tray temperatures was analysed by [[15]], and pressure compensation is standard practice in the inferential control of columns [[44]].

Logarithmic composition. The impurity compositions of near-pure products span orders of magnitude, and tray temperatures respond to them approximately linearly in the logarithm of the composition. A linear model of ln⁡x instead of x therefore matches the physics; it also guarantees positive estimates. 

Example 3.11 Features from process knowledge

Task. Compare a PLS sensor built on all available tags, on the temperatures and the pressure, and on pressure-compensated temperatures, each with the composition and with its logarithm as target.

What we compute. The compensated temperatures use slopes of 3.1–3.4 K/bar around 10.5 bar; the logarithmic target is fitted with a transformed-target regressor that returns the estimate in mol %. All variants are evaluated by time-ordered cross-validation against the true composition.

```
def compensate(df):
    """Pressure-compensated temperatures: T_pc = T - dTb/dP * (P - P0)."""
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = pss.prep.pressure_compensate(df[tag], df.P_top, slope, 10.5)
    return df


log_pls = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)

```

Example 03_data/plot_03_data:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/03_data/plot_03_data.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/03_data/plot_03_data.ipynb)

Table 3.5. Effect of physically motivated features on a PLS soft sensor of the simulated column (time-ordered cross-validation on the development period, error against the true composition at the sampling times). PC: pressure-compensated temperatures; log: PLS on ln(C4) with the estimate transformed back.

| inputs | RMSE | bias | R2 |
|---|---|---|---|
| all eleven tags | 0.158 | -0.034 | 0.87 |
| temperatures + pressure | 0.142 | -0.031 | 0.895 |
| pressure-compensated temperatures | 0.123 | -0.035 | 0.921 |
| temperatures + pressure, log target | 0.027 | 0.002 | 0.996 |
| pressure-compensated, log target | 0.024 | -0.002 | 0.997 |

What we see. Adding every available tag makes the model worse than the four temperatures and the pressure: the additional tags bring controller actions and noise rather than information (table [3.5]). Pressure compensation helps a little. The logarithmic target reduces the error against the truth by a factor of about five, from 0.14 to 0.027 mol %.

Lesson. A linear model of the right variable captures the nonlinearity that no tuning of a linear model of the wrong variable can. Before reaching for a more flexible model, ask in which variables the physics is simple.

The method in brief

Building the training table of a soft sensor. (1) Check physical ranges; flag spikes with a Hampel identifier (window close to the averaging window, threshold 4–5σ) and replace them by the median; flag frozen values and gaps; exclude set points from these checks. (2) Estimate delays by cross-correlation of differenced signals – preferably against a measurement outside the control loop – and check them against residence times and step tests. (3) Align every laboratory result with the window (ts−dj−w,ts−dj] of each input, using the sampling time; drop results whose windows lack data. (4) Screen the laboratory results for gross errors and review the flagged ones. (5) Identify operating regimes from the plan or by clustering, and steady states where needed. (6) Construct features from process knowledge: compensations, ratios, balances, transformations of the target.

Sample prompts for an AI assistant

- “Our soft sensor estimates [target] in a [unit]. Inputs are [list]. Which physically motivated transformations or combined features would you consider (e.g. pressure compensation, ratios, balances, logarithms)? Explain the physics behind each and say how confident you are.”
- “Write Python code with pandas that aligns laboratory results (columns sample_time, value) with 30-minute means of historian tags ending at the sample time, with a per-tag delay. Make sure that no information after the sample time is used.”

The general methods of data preparation – cleaning, transformation, missing values – are introduced in the [Data preparation](https://complexsystemsintelligence.github.io/data-mining/chapters/03-data-preparation.html) chapter of the Data Science textbook [[11]], and the storage and analysis of plant data in its [Industrial process analytics](https://complexsystemsintelligence.github.io/data-mining/chapters/15-process-analytics.html) chapter. How balances detect and correct faulty measurements is the subject of the data reconciliation book [[13]], in particular its chapters on [measurement errors](https://complexsystemsintelligence.github.io/datareconciliation/book/02-measurements-errors-and-the-assumptions.html) and on [gross errors](https://complexsystemsintelligence.github.io/datareconciliation/book/06-when-the-assumptions-fail-gross.html). Classic open benchmark data sets of soft sensing are listed in chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases).

### 3.11 Summary

- Inputs come from the historian, targets from the laboratory system, context from event records. A historian export is big in time stamps and small in labelled, independent information.
- Historian compression distorts signals; export averages and check the compression settings.
- A laboratory result has a sampling time and a result time: train on the process state at the sampling time; use the result in operation only after the result time.
- Delays and time constants call for windows and shifts; feedback control hides disturbances in manipulated variables and shapes the correlations of the data; process variables are collinear; operating modes, transitions and drifts make process data non-stationary.
- Clean the historian with range checks, the Hampel identifier and frozen-value tests; estimate delays against measurements outside the control loop; align laboratory results with windows ending at the sampling time; screen laboratory gross errors and review them.
- Physically motivated features can improve a soft sensor more than any choice of model.

Next. With a training table in hand, chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning) turns to the models that map the inputs to the estimate, from linear regression and PLS to nonlinear, dynamic and local models.

### Review questions



1.
How can historian compression distort a data-driven analysis?

2.
What goes wrong if a model is trained on process data at the result time of the laboratory results?

3.
Why is a controlled variable often a poor input of a soft sensor, and why is a controller output a risky one?

4.
Why does the Hampel identifier use the median and the MAD instead of the mean and the standard deviation?

5.
Why can the cross-correlation between a controller output and a controlled variable be misleading for delay estimation?

6.
Write down the alignment window for a laboratory result sampled at 14:00 and an input with a 20-minute delay and a 30-minute averaging window.

7.
Why should flagged laboratory results be reviewed rather than deleted automatically?

### Exercises



1.
Effective sample size. Compute the autocorrelation of the true bottom composition at the laboratory sampling times. What lag separates nearly independent samples?

2.
Controller retuning. Fit a soft sensor that uses Q_reb as an input on the first two months and test it on months three and four. Explain what would happen if the tray-6 temperature controller were retuned.

3.
Spikes and averages. Add the raw and the Hampel-cleaned reflux flow as an input of the sensor of ?? 3.11. Does cleaning matter when the inputs are averaged over 30 minutes?

4.
Delay of a flow input. Add the feed flow with delays of 0, 15, 30 and 60 minutes to the inputs. Which delay gives the smallest error, and why might none of them help?

5.
Regime models. Fit separate PLS models for the two regimes of table [3.4] and compare them with the global model with the logarithmic target.
