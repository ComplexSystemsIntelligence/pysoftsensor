# 18 Energy Monitoring with Soft Sensors

> Energy management asks a question that no meter answers: how much energy should the plant have used today, given what it produced and under which conditions? The answer – the energy target or baseline – is an estimate of an…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html

## Chapter 18
Energy Monitoring with Soft Sensors

Energy management asks a question that no meter answers: how much energy should the plant have used today, given what it produced and under which conditions? The answer – the energy target or baseline – is an estimate of an unmeasurable quantity from routine process data, and it is therefore a soft sensor. It has a target variable that cannot be measured directly, inputs that describe the operating conditions, a model that must be validated, and a deviation that must be monitored and explained. This chapter applies the methodology of the book to the energy monitoring of a refinery furnace, following our work on segmentation-based targeting models and statistical process control for energy monitoring [[74], [133], [134]]. Time-series segmentation finds the operating regimes and the periods of best practice, local regression models give the target, control charts watch the deviation, and feature ranking points to its causes.

By the end of the chapter, the reader will be able to explain why an energy target is a soft sensor and what follows from this; segment multivariate process data into operating regimes; build a best-practice energy target from selected segments; monitor the deviation from the target with cumulative and EWMA charts; and rank candidate causes of excess energy use with orthogonal least squares and random forests.

| Lifecycle stage | Development and operation of an energy performance indicator |
|---|---|
| Good practice asks | Energy baselines and energy performance indicators that account for relevant variables (ISO 50006); documented, verified savings. |
| Question | How much fuel would a well-run furnace need today, and why does it need more? |
| Input | One year of hourly data of a furnace: feed rate, density, coil outlet temperature, ambient and preheat temperatures, flue gas oxygen and stack temperature, fired duty. |
| Result | A best-practice energy target, its daily deviation with control limits, monthly excess energy and a ranking of causes. |

### 18.1 The energy target is a soft sensor

The fuel meter of a furnace measures how much energy it used. What the energy manager wants to know is how much it should have used: a heavier feed, a higher coil outlet temperature or a cold winter day legitimately raise the fuel demand, while a fouled preheat train, too much excess air or a faulty burner raise it without reason. Standards of energy management therefore ask for energy baselines and energy performance indicators that are normalised for the relevant variables – production, product mix, weather – so that the effect of operating conditions can be separated from the effect of energy performance [[135]].

A normalised baseline is a model that maps the operating conditions to the energy that a plant of reference performance would need. Its output cannot be measured; it is estimated from measured inputs; it has to be validated against data that the model did not see; it degrades when the plant changes; and its residual – the deviation of the measured consumption from the target – is the quantity of interest. Every element of the soft sensor lifecycle applies:

- Purpose and target (chapter [1](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#soft-sensors-closing-the-measurement-gap)): the energy that a well-run plant needs under the current conditions – not the average consumption, which includes the faults we want to find.
- Data and preparation (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table) and section [3.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#a-preparation-pipeline)): operating regimes, transitions and shutdowns must be identified; the data of good operation must be selected.
- Inputs (chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs)): only variables that legitimately drive the demand may enter the target; variables that reflect performance (stack temperature, excess oxygen, preheat temperature) must stay out, or the model will explain the faults away.
- Validation and monitoring (chapters [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) and [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)): the deviation is monitored with control charts, and its causes are diagnosed.
- Adaptation (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)): after a revamp or a change of the fuel, the target has to be re-established – and an automatic adaptation would hide exactly the losses it should reveal.

The third point is specific to energy monitoring and deserves emphasis. In a quality soft sensor, every input that improves the prediction is welcome. In an energy target, an input that improves the fit by explaining a loss is harmful: if the preheat temperature were an input, the target would rise with fouling and the deviation would stay at zero.

### 18.2 A simulated furnace

The chapter works on a simulated crude oil furnace (fig. [18.1]). make_furnace simulates one year of hourly data of a crude oil furnace. The feed is heated from the outlet of the preheat train to the coil outlet temperature, which, together with the feed rate and density, is set by three product campaigns that alternate every one to four weeks. The fired duty that a clean furnace at design excess air would need is known in the simulation (the hidden truth), and three kinds of losses are planted: fouling of the preheat train, which lowers the furnace inlet temperature by up to 14 ∘C until a cleaning in August; periods of poor excess-air control; and a burner fault with a high stack temperature for nine days in October.

![Figure 18.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/18-furnace.png)

Figure 18.1. The simulated crude oil furnace with its measured tags. The feed is heated in the preheat train and in the radiant coil to the coil outlet temperature set by the product campaign; the fired duty, the stack temperature and the excess oxygen are measured. Only the feed rate and density, the temperatures that the campaign sets and the ambient temperature may enter the energy target; the stack temperature, the oxygen and the inlet temperature reflect performance.

The distinction drawn in the caption is the whole art of energy targeting. The feed rate, its density, the coil outlet temperature and the ambient temperature drive the demand legitimately; the furnace inlet temperature falls with fouling, the oxygen rises with poor air control and the stack temperature with a burner fault – they carry the losses that the target must reveal, and they become the candidate causes in the root cause analysis of section [18.6].

### 18.3 Operating regimes from time-series segmentation

A furnace that runs three campaigns has three relationships between conditions and demand, separated by transitions. Time-series segmentation divides the record into homogeneous segments; clustering the segment profiles groups them into regimes. Bottom-up segmentation starts from many short segments and repeatedly merges the neighbouring pair whose merger increases the approximation cost least [[136]]; fuzzy clustering-based segmentation is an alternative that also handles gradual transitions [[137]]. In our refinery study, segmentation was the tool that selected the data of each operating region for the targeting models [[133]]. 

Example 18.1 Finding the campaigns

Task. Recover the three product campaigns of the simulated furnace from one year of hourly data.

What we compute. Bottom-up segmentation into segments of at least one day, followed by clustering of the segment profiles.

```
seg = pss.prep.segment_timeseries(
    P[["F_feed", "rho_feed", "COT"]], n_segments=60, min_length=24
)
profile = P[["F_feed", "rho_feed", "COT"]].groupby(seg).mean()
km = KMeans(3, n_init=10, random_state=0).fit(
    (profile - profile.mean()) / profile.std()
)
regime = pd.Series(km.labels_[seg], index=P.index)

```

Example 18_energy/plot_18_energy:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/18_energy/plot_18_energy.ipynb)

![Figure 18.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/18_energy/plot_18_energy_1.png)

Figure 18.2. Feed rate and coil outlet temperature of the simulated furnace over one year, coloured by the operating regime found by segmentation and clustering; thin lines mark the segment boundaries.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/18_energy/plot_18_energy.ipynb)[Example `plot_18_energy.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)

What we see. Sixty segments of at least one day, grouped into three clusters, assign 97 % of the hours to the correct campaign (fig. [18.2]); the errors fall on the transitions.

Lesson. Segmentation recovers the operating regimes from the data alone, and the segments are the units from which best-practice periods can be selected.

### 18.4 A best-practice energy target

A regression of the fired duty on feed rate, density, coil outlet temperature and ambient temperature, fitted to all data, describes average operation – with an average amount of fouling and poor excess-air control built in. Its deviation is zero on average by construction, and a loss that persists for months becomes part of the baseline. Segmentation offers a better reference: in each regime, the segments with the lowest duty for their conditions are the plant’s best demonstrated practice. Fitting the target to these segments alone gives a model of how the furnace runs when it runs well. 

Example 18.2 Average or best practice?

Task. Compare an energy target fitted to all data with targets fitted to the best-practice segments of each regime.

What we compute. Regressions of the fired duty on feed rate, density, coil outlet temperature and ambient temperature; errors against the true duty of a clean furnace at design excess air.

```
average = LinearRegression().fit(P[X], P["Q_fuel"])
seg_excess = (P["Q_fuel"] - average.predict(P[X])).groupby(seg).mean()
best = pd.Series(seg, index=P.index).map(seg_excess) <= regime.map(
    {r: seg_excess[np.unique(seg[regime == r])].quantile(0.25) for r in range(3)}
)
target = pd.Series(np.nan, index=P.index)
for r in range(3):
    model = LinearRegression().fit(
        P.loc[best & (regime == r), X], P.loc[best & (regime == r), "Q_fuel"]
    )
    target[regime == r] = model.predict(P.loc[regime == r, X])
deviation = P["Q_fuel"] - target  # energy performance indicator

```

Example 18_energy/plot_18_energy:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/18_energy/plot_18_energy.ipynb)

Table 18.1. Three energy targets of the simulated furnace compared with the true duty of a clean furnace at design excess air: mean bias, RMS error, and the correlation of the daily deviation with the true excess duty.

|  | bias [GJ/h] | RMSE [GJ/h] | corr. with true excess (daily) |
|---|---|---|---|
| average operation (all data) | 4.92 | 5.42 | 0.78 |
| best practice, one model | 1.66 | 2.77 | 0.8 |
| best practice, local models | 2.14 | 3.05 | 0.82 |

What we see. The best-practice targets use 27 % of the hours and lower the bias against the true clean-furnace duty from 4.9 to 1.7–2.1 GJ/h (table [18.1]).

Lesson. The remaining bias is honest: even the best segments carry some fouling, and best demonstrated practice is not design performance. The local models of the three regimes do not beat a single best-practice model here, because the simulated furnace obeys the same heat balance in every campaign; in our refinery units, whose regimes differed in their physics, local models were needed [[133]]. The decisive step is the selection of the data, not the number of models.

![Figure 18.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/18_energy/plot_18_energy_2.png)

Figure 18.3. Daily fired duty of the furnace and its best-practice energy target (top), and the deviation from the target with the true excess duty of the simulation (bottom). The deviation grows with fouling, collapses after the cleaning in August and shows the excess-air episodes and the burner fault (shaded).

The deviation of the best-practice target follows the planted losses (fig. [18.3]): it grows from about zero in January to 8 GJ/h in July as the preheat train fouls, collapses after the cleaning in August, and shows the excess-air periods and the burner fault as peaks. Its daily correlation with the true excess duty is 0.82.

### 18.5 Monitoring the deviation

Two charts serve energy monitoring well. The cumulative sum of the deviation – the classic tool of monitoring and targeting – converts the deviation into lost energy: its slope is the current excess consumption, and a change of slope marks a change of performance. The EWMA chart of the daily deviation, with limits estimated on the best-practice days, turns the same information into alarms [[134]]. 

Example 18.3 Lost energy and alarms

Task. How much fuel does the furnace waste over the year, and when?

What we compute. The cumulative sum of the daily deviation from the best-practice target, and an EWMA chart with limits from the best-practice days.

```
cumulative = (daily.deviation * 24).cumsum() / 1000  # TJ of fuel above target
ref = daily.deviation[best.resample("D").mean() > 0.5]  # days of best practice
ewma = pss.monitor.EWMA(0.2, 3.0).fit(ref).run(daily.deviation)

```

Example 18_energy/plot_18_energy:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/18_energy/plot_18_energy.ipynb)

![Figure 18.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/18_energy/plot_18_energy_3.png)

Figure 18.4. Cumulative excess fuel above the best-practice target (top) and EWMA chart of the daily deviation with its upper control limit (bottom). The slope of the cumulative curve is the rate of loss; it flattens after the cleaning in August and steepens again with renewed fouling and the autumn events.

Table 18.2. Monthly mean deviation from the best-practice target, true excess duty, excess fuel and number of days with an EWMA alarm.

|  | deviation [GJ/h] | true excess [GJ/h] | excess fuel [TJ] | EWMA alarm days |
|---|---|---|---|---|
| Jan | -1.2 | 1.3 | -0.9 | 16 |
| Feb | 1.7 | 4.1 | 1.2 | 19 |
| Mar | 2.2 | 4.7 | 1.6 | 18 |
| Apr | 2.6 | 6.3 | 1.9 | 30 |
| May | 4.4 | 7.3 | 3.2 | 31 |
| Jun | 6.4 | 8.6 | 4.6 | 30 |
| Jul | 8.3 | 9.7 | 6.2 | 31 |
| Aug | 0.9 | 2.7 | 0.7 | 15 |
| Sep | -0.3 | 1.5 | -0.2 | 2 |
| Oct | 1.2 | 3.7 | 0.9 | 17 |
| Nov | 2.9 | 4.9 | 2.1 | 29 |
| Dec | 4.1 | 4.1 | 3 | 30 |

What we see. Over the year, the furnace burns about 24 TJ more fuel than its best-practice target, more than half of it in May–July (fig. [18.4], table [18.2]).

Lesson. The EWMA chart is a strict judge: limits set on the best days flag every day on which the furnace runs measurably worse than its best, which is most of the year. The alarms almost disappear only in September, after the cleaning. This is the right behaviour for an energy indicator, whose purpose is to show the size of the gap and its trend; the decision to clean the preheat train is economic and compares the cost of the cleaning with the slope of the cumulative curve.

### 18.6 Root cause analysis

A deviation says how much energy is lost, not why. The variables that were deliberately kept out of the target – furnace inlet temperature, excess oxygen, stack temperature – are the candidate causes, together with the inputs of the target, whose relation to the demand might be misrepresented. Ranking them by how much of the deviation they explain is a feature selection problem (chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs)). Our study on the units of a refinery compared orthogonal least squares, which adds the variables one at a time by their error reduction ratio, with the importance measures of random forests [[74]]. 

Example 18.4 Why is the furnace losing energy?

Task. Rank the candidate causes of the deviation from the energy target.

What we compute. Orthogonal least squares and the permutation importance of a random forest on the daily deviation, over the year and on a window around the burner fault.

```
causes = ["T_in", "O2", "T_stack", "T_amb", "F_feed", "rho_feed", "COT"]
C = P[causes].resample("D").mean()
ols = pss.select.ols_ranking(C, daily.deviation)
rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=0).fit(
    C, daily.deviation
)
perm = permutation_importance(rf, C, daily.deviation, n_repeats=20, random_state=0)

```

Example 18_energy/plot_18_energy:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/18_energy/plot_18_energy.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/18_energy/plot_18_energy.ipynb)

Table 18.3. Ranking of candidate causes of the daily deviation from the energy target over the year: error reduction ratio of orthogonal least squares and permutation importance of a random forest.

|  | OLS error reduction ratio | random forest permutation importance |
|---|---|---|
| T_in | 0.756 | 1.41 |
| O2 | 0.071 | 0.06 |
| rho_feed | 0.023 | 0.042 |
| T_stack | 0.012 | 0.036 |
| F_feed | 0.011 | 0.094 |
| T_amb | 0 | 0.035 |
| COT | 0 | 0.013 |

![Figure 18.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/18_energy/plot_18_energy_4.png)

Figure 18.5. Daily deviation from the energy target against the furnace inlet temperature (left) and the excess oxygen (right). The deviation falls linearly with the inlet temperature, the signature of preheat-train fouling; excess oxygen above 3.5 vol % adds a separate cluster of losses.

What we see. Both methods put the furnace inlet temperature first, with three quarters of the variance of the deviation, and excess oxygen second (table [18.3], fig. [18.5]). The burner fault, nine days in a year, barely registers in the yearly ranking; on a window of forty days around it, the stack temperature explains 35 % of the deviation, almost as much as the inlet temperature.

Lesson. Root cause analysis must be run on the period of the deviation it should explain, not only on the whole record – one more reason to segment the data.

### 18.7 Beyond the furnace

The same structure fits most energy monitoring tasks of the process industry: steam consumption of a distillation column normalised by feed and separation, electricity of a compressor station normalised by throughput and suction conditions, specific energy of a production line normalised by product mix. In each case the target is a soft sensor of the energy that good practice would need, and the methodology of this book – lifecycle, data selection, validation, monitoring and maintenance – applies unchanged. Our application to a refinery used partial least squares targets with input selection by self-organising maps, local models and statistical process control of the deviation [[134]]; the segmentation-based targeting of two refinery units showed that segment-wise data selection is what makes the targets meaningful [[133]].

The method in brief

Energy targeting as a soft sensor. (1) Define the target as the energy a well-run plant needs under the current conditions. (2) Choose as inputs only variables that legitimately drive the demand; keep performance variables out. (3) Segment the data into operating regimes and select, in each, the segments of best demonstrated practice. (4) Fit the target to the selected data, with local models where the regimes differ in their physics, and validate it on data it has not seen. (5) Monitor the deviation with its cumulative sum and an EWMA chart. (6) Rank the candidate causes of the deviation on the period of interest with orthogonal least squares and random forests. (7) Re-establish the target after changes of the plant – never adapt it automatically.

The segmentation and clustering methods used here are introduced in the [Clustering](https://complexsystemsintelligence.github.io/data-mining/chapters/05-clustering.html) and [Analysing time series](https://complexsystemsintelligence.github.io/data-mining/chapters/12-time-series.html) chapters of the Data Science textbook [[11]]; reconciled energy and mass balances make energy targets more reliable ([hierarchical and multi-scale reconciliation](https://complexsystemsintelligence.github.io/datareconciliation/book/08-hierarchical-and-multi-scale-reconciliation.html) in [[13]]).

### 18.8 Summary

- An energy target is a soft sensor: an estimate of an unmeasurable quantity from routine data, with the full lifecycle of validation, monitoring and maintenance.
- Inputs of an energy target must drive the demand, not reflect performance; otherwise the model explains losses away.
- Segmentation identifies operating regimes and best-practice periods; a target fitted to best practice reveals losses that an average model absorbs.
- The cumulative deviation shows the lost energy and its rate; EWMA charts turn it into alarms.
- Feature ranking on the period of a deviation points to its causes; short episodes need short windows.

Next. Energy targets are one way in which soft sensors leave the quality laboratory. Chapter [19](https://complexsystemsintelligence.github.io/pysoftsensor/book/19-manufacturing-and-beyond.html#manufacturing-and-beyond) follows them further, to assembly lines, machine tools and other fields.

### Review questions



1.
Why is an energy target a soft sensor, and what is its reference?

2.
Why must variables that reflect performance stay out of the inputs of an energy target?

3.
Why is a target fitted to best-practice periods better for monitoring than one fitted to all data?

4.
What does the slope of the cumulative deviation tell the energy manager?

5.
Why do short episodes such as a burner fault need short windows in root cause analysis?

### Exercises



1.
Add the furnace inlet temperature to the inputs of the target. What happens to the deviation, and why is this wrong for energy monitoring?

2.
Change the share of segments used as best practice from 25 % to 10 % and 50 %. How do the bias of the target and the number of alarms change?

3.
Estimate the economic optimum of the preheat-train cleaning: assume a fuel price and a cleaning cost, and use the slope of the cumulative deviation.

4.
Run the root cause ranking month by month. In which months does excess oxygen rank first?
