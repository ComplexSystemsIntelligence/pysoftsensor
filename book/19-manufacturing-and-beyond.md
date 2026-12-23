# 19 Manufacturing and Beyond

> The soft sensor idea – estimate what you cannot measure from what you can, with a model – reaches far beyond the process industries.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/19-manufacturing-and-beyond.html

## Chapter 19
Manufacturing and Beyond

The soft sensor idea – estimate what you cannot measure from what you can, with a model – reaches far beyond the process industries. This chapter shows how the methodology of the book carries over to discrete manufacturing, where the quantities of interest are times, states and faults rather than compositions, and surveys other fields where it applies with small changes. Two manufacturing soft sensors are worked out in detail. On a wire-harness assembly line, fixture sensors record how long each product spends at each workstation; compared with the standard times of the bill of activities, these station times reveal slower activities and slower operators, and a recursive estimator separates the two. On a machine tool, a retrofitted vibration sensor tells the operating state, a classification problem with very unequal class frequencies that is solved with Borderline-SMOTE. The chapter then turns to vehicles, buildings and utilities and bioprocesses, and ends with the edge devices on which many of these sensors run.

By the end of the chapter, the reader will be able to recognise soft sensor problems outside process plants; describe how event data, vibration signals and building data differ from process historian data; build an activity-time soft sensor and use its residuals for fault detection; build a classifier-type soft sensor for imbalanced machine states and validate it without leaking synthetic data; and transfer the lifecycle methodology of the book to such applications.

| Lifecycle stage | Transfer to manufacturing and other domains |
|---|---|
| Good practice asks | The same lifecycle discipline wherever a model replaces a measurement. |
| Question | Which soft sensors does discrete manufacturing need, and what changes in other fields? |
| Input | Simulated assembly-line and machine-tool data; examples from vehicles, buildings and bioprocesses. |
| Result | Activity-time and machine-state sensors, and a map of what carries over. |

### 19.1 What carries over

Every soft sensor in this book has the same anatomy: an inexpensive, frequent, indirect measurement; an expensive, rare or impossible reference; and a model in between, which must be validated on later data, deployed with the same computations it was trained with, monitored against the reference when it is available and maintained as conditions change. None of this is specific to distillation columns or reactors. What changes from field to field is the nature of the signals – events instead of slowly varying measurements, vibrations sampled at kilohertz, building data with weekly and seasonal patterns, biological variability – and therefore the feature engineering, the dynamics and the reference.



Table 19.1: Soft sensors outside the process industries.
|  |
|---|
| Field | Estimated quantity | Inputs | Reference | What differs |
|  |
|  |  |  |  |  |
| manufacturing lines | activity times, operator performance, faults | fixture sensors, positions, PLC events | time studies, product records | event data, human variability |
| vehicles | road quality, loads, tyre forces | accelerometers, gyroscopes, CAN bus | expert labels, instrumented tests | high-frequency signals, classification |
| buildings and utilities | flows, energy use, sensor faults | temperatures, valve positions, meters | portable meters, metering campaigns | weather, occupancy, seasonality |
| bioprocesses | biomass, substrate, product titre | off-gas, pH, dissolved oxygen, feeds, spectra | off-line assays | batch dynamics, biological variability |

### 19.2 Activity times in wire-harness assembly

Wire harnesses – the bundles of cables, connectors and clips that carry power and signals through a car – are still assembled largely by hand. Products of many variants move on a paced conveyor through a series of workstations, where operators lay wires on an assembly board, tape them, mount clips and fit connectors. The quantities that matter for running such a line are times: how long each activity takes, how fast each operator works, and whether a station is slowing down. They decide the balancing of the line, the standard times behind wages, and the response to faults, yet no instrument measures them. Time studies with a stopwatch are expensive, rare and disturb the work they measure.

[[23]] built a software sensor for this problem (fig. [19.1]). Fixture sensors on the assembly boards record when a product enters and leaves each station, and an indoor positioning system records where operators and products are; the manufacturing execution system provides the variant of each product and its bill of activities – how many activities of each type are done at each station. Merged, these data give for every product and station a measured time and a list of activities, from which the activity times and the operators’ speeds can be estimated recursively, with constraints that keep the estimates physically meaningful. The estimated parameters serve as performance indicators, as standard times for line balancing, and as fault signals; the study also used them to design informative product sequences. The recursive estimator is developed in section [6.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#activity-times-on-an-assembly-line); here we look at the simplest use of the same data, fault detection, and at what each approach can tell.

![Figure 19.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/19-harness.png)

Figure 19.1. An activity-time soft sensor on a wire-harness assembly line, after [[23]]. Fixture sensors (FS) and indoor positioning (IPS) record events at every station; with the variant and bill of activities from the MES, the soft sensor turns station times into activity times and operator speeds, which serve line balancing, fault detection and performance indicators.



Example 19.1 Station times as a fault signal

Task. On a simulated six-station line producing 1000 products of 24 variants, three changes are hidden: activity a2 becomes 15 % slower from product 200, the operator of station 2 slows down by 10 % from product 250, and activity a5 becomes 20 % slower from product 300. Which stations reveal the changes, and when?

What we compute. For every product and station, the measured time is divided by the standard time computed from the bill of activities and the nominal activity times. The logarithm of this ratio is charted per station with an EWMA chart (λ=0.1, limits at 4σ because six charts run in parallel), whose centre and σ are set on the first 150 products (simulated data).

```
line = pss.datasets.make_assembly_line()
R = line["records"].copy()
acts = line["activities"]
std_times = pss.datasets.ACTIVITY_NOMINAL[acts].to_numpy()
R["expected"] = R[acts].to_numpy(float) @ std_times  # standard time of the station work
R["ratio"] = np.log(R["time"] / R["expected"])  # > 0: slower than standard
charts, first, late = {}, {}, {}
for s, g in R.groupby("station"):
    g = g.set_index("product")["ratio"]
    chart = pss.monitor.EWMA(lam=0.1, L=4.0).fit(
        g.loc[:149]
    )  # reference: first 150 products
    charts[s] = chart.run(g)
    hit = charts[s].index[(charts[s].alarm) & (charts[s].index >= 150)]
    first[s] = int(hit[0]) if len(hit) else "none"
    late[s] = round(
        100 * float(np.exp(g.loc[400:].mean()) - 1), 1
    )  # slower than standard [%]
alarms = pd.DataFrame(
    {
        "activities at station": {s: ", ".join(a) for s, a in line["stations"].items()},
        "first alarm (product)": first,
        "time above standard after product 400 [%]": late,
    }
).rename_axis("station")
print(alarms)

```

Example 19_manufacturing/plot_19_manufacturing:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/19_manufacturing/plot_19_manufacturing.ipynb)

![Figure 19.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/19_manufacturing/plot_19_manufacturing_1.png)

Figure 19.2. EWMA charts of the log ratio of measured to standard station time on the simulated wire-harness line, one per station (dashed: control limits; vertical lines: products 200, 250 and 300, where the planted changes start). Stations whose work contains a slower activity, or whose operator slows down, leave the limits.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/19_manufacturing/plot_19_manufacturing.ipynb)[Example `plot_19_manufacturing.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)

Table 19.2. First alarm of the station-time EWMA charts on the simulated wire-harness line and the mean time above standard after product 400.

| station | activities at station | first alarm (product) | time above standard after product 400 [%] |
|---|---|---|---|
| 1 | a1, a2, a3 | 205 | 7.1 |
| 2 | a2, a3, a4, a5 | 207 | 19.9 |
| 3 | a1, a5, a6 | 308 | 5.8 |
| 4 | a4, a6, a7 | none | -0.1 |
| 5 | a3, a7, a8 | none | 0.1 |
| 6 | a1, a2, a8 | 209 | 5.6 |

What we see. Stations 1, 2 and 6, where activity a2 is done, alarm within ten products of the first change (products 205, 207, 209); station 3, where a5 is done, alarms at product 308. Stations 4 and 5, untouched by the changes, never alarm. After product 400 station 2 works 20 % above its standard time – the sum of the slower a2, the slower a5 and the slower operator – and the other affected stations 6–7 % (fig. [19.2], table [19.2]).

Lesson. Residuals against standard times detect changes quickly and point to the stations concerned, but they cannot say why a station is slower. Station 2 is affected by three causes at once; the pattern across stations – which stations share which activities – carries the information that separates them. The constrained recursive estimator of section [6.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#activity-times-on-an-assembly-line) exploits exactly this pattern to estimate the activity times and the operator speeds separately, and the separation is possible only when the same activity is done at several stations.

What differs from a process plant is the data: events (a fixture closed, a product entered a station) rather than sampled signals, and the variability of human work. Feature engineering turns event streams into durations and counts; validation must respect the grouping of data by operator and product variant, much as the column’s data were split by time (section [10.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#splitting-timeordered-data)). And the people whose work is measured must be part of the design: activity-time sensors are accepted when they are used to balance the line and remove obstacles, not to watch individuals.

### 19.3 Machine states from a retrofitted vibration sensor

Older machine tools rarely report what they are doing. Smart retrofitting adds a cheap sensor to such a machine and a model that turns the sensor signal into the information a modern production system expects. In the study of [[24]], a low-cost three-axis MEMS accelerometer, sampled at 24 Hz and placed on top of a CNC machine of a small manufacturing company, was turned into a soft sensor of the machine’s operating state: production, downtime, localisation of the part, part replacement, tool replacement and transition. The target is a class, not a number, but the lifecycle is the same: logged states serve as the laboratory, spectral features as the inputs, and a classifier as the model.

Spectral fingerprints. Every state moves the machine in its own way and leaves its own fingerprint in the frequency domain. The power spectral density of a window of the acceleration signal, estimated by Welch’s method, is averaged in five bands of 1 Hz between 0 and 5 Hz for each of the three axes; the fifteen band powers (on a logarithmic scale) are the inputs of the classifier. 

Example 19.2 The fingerprints of machine states

Task. What distinguishes the operating states of a machine tool in the signal of a retrofitted accelerometer?

What we compute. datasets.make_machine_states simulates vibration windows with the class sizes of the original study (1185 production windows, 20 tool replacements) and with a few per cent of mislabelled windows, as manual logging produces; the band powers of each window are computed.

```
machine = pss.datasets.make_machine_states()  # 10 s windows, 3 axes, 24 Hz
features = machine["features"]  # mean PSD in five 1-Hz bands per axis
labels = machine["labels"]  # states as logged by the operators
print(pd.Series(labels).value_counts())

```

Example 19_manufacturing/plot_19_manufacturing:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/19_manufacturing/plot_19_manufacturing.ipynb)

![Figure 19.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/19_manufacturing/plot_19_manufacturing_2.png)

Figure 19.3. Vertical acceleration of a simulated CNC machine in three states (left) and the median power spectral density of each state (right). The states differ in the frequency and strength of their characteristic tones; the five 1-Hz bands between the grey lines give the inputs of the classifier.

What we see. The states differ in the frequency and strength of their characteristic tones (fig. [19.3]); the class sizes differ by a factor of sixty.

Lesson. Spectral band powers are compact, physically interpretable inputs for vibration soft sensors; the imbalance of the classes, not the features, is the main difficulty.

An imbalanced problem. The machine produces most of the time and is idle much of the rest; tool replacement happens a few dozen times. A classifier trained on such data minimises its overall error by predicting the frequent states and largely ignoring the rare ones – which are exactly the ones a production manager wants to count. Four kinds of remedies exist: adapting the classifier, ensembles, cost-sensitive learning, and resampling the training data [[24]]. Resampling is the most common: undersampling removes samples of the majority classes, oversampling adds samples to the minority classes.

SMOTE. Copying minority samples adds no information and invites overfitting. The Synthetic Minority Oversampling Technique (SMOTE) creates new samples instead [[138]]. It takes a minority sample 𝐱i, finds its k nearest neighbours within the same class, picks one of them, 𝐱nn, and places a synthetic sample at a random point of the segment between the two,

| 𝐱new=𝐱i+g(𝐱nn−𝐱i),g∼U(0,1), | (19.1) |
|---|---|

until the class reaches the size of the largest one (fig. [19.4], left). The synthetic samples fill the region spanned by the class rather than piling up on existing points. Because neighbours are found by Euclidean distance, the inputs must be on comparable scales.

![Figure 19.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/20-smote.png)

Figure 19.4. SMOTE creates synthetic samples on segments between a minority sample and one of its nearest minority neighbours (left). Borderline-SMOTE first sorts the minority samples by their neighbourhood in the whole data set and creates new samples only from the borderline (DANGER) samples, never from isolated ones that look like mislabelled noise (right).

Borderline-SMOTE. Not every minority sample needs reinforcement. Samples deep inside their own class are classified correctly anyway; isolated samples surrounded by another class are often mislabelled. Borderline-SMOTE [[139]] therefore looks at the m nearest neighbours of each minority sample in the whole data set: if all of them belong to other classes, the sample is NOISE; if at least half do, it is in DANGER – on the border, where misclassification happens; otherwise it is SAFE. Synthetic samples are created only from the DANGER samples (fig. [19.4], right). This was the method of the original study, which used the implementation of the imbalanced-learn package [[140]]; pss.prep.borderline_smote implements it with scikit-learn alone and also returns the group of every sample. 

Example 19.3 Borderline-SMOTE on the machine states

Task. Where does Borderline-SMOTE place the synthetic windows of the rare transition state?

What we compute. pss.prep.borderline_smote on the scaled band powers; the result is shown on the first two principal components.

```
X_res, y_res, synthetic, groups = pss.prep.borderline_smote(
    X, labels, k=5, m=10, return_groups=True
)

```

Example 19_manufacturing/plot_19_manufacturing:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/19_manufacturing/plot_19_manufacturing.ipynb)

![Figure 19.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/19_manufacturing/plot_19_manufacturing_3.png)

Figure 19.5. The simulated vibration features projected onto their first two principal components. The rare transition state lies between production and downtime; Borderline-SMOTE marks 39 of its 52 windows as borderline and 13 as noise, and places the synthetic windows (dark) along the border.

What we see. The transition state lies between production and downtime; 39 of its 52 windows are borderline and 13 noise, and the synthetic windows fill the border region (fig. [19.5]).

Lesson. Oversampling from the border reinforces the samples that the classifier would otherwise get wrong, and ignoring isolated samples protects against amplifying mislabelled windows.

Validation with synthetic data. Oversampling changes the training data, and it is easy to let it change the test data as well. If the whole data set is oversampled before it is split into folds, synthetic samples interpolated from a real sample end up in other folds than that sample, and the model is tested on points that are, in effect, mixtures of its own training data. The correct scheme oversamples inside each training fold and scores the model on the untouched, real samples of the test fold only. pss.validate.oversampled_cv runs both schemes and the baseline without oversampling, with stratified ten-fold cross-validation. 

Example 19.4 Honest validation with synthetic data

Task. Does oversampling help the classifiers of the machine state, and how much does a leaky validation exaggerate the benefit?

What we compute. pss.validate.oversampled_cv with stratified ten-fold cross-validation for three classifiers: without oversampling, with Borderline-SMOTE inside the training folds, and with Borderline-SMOTE before splitting.

```
sampler = lambda X, y: pss.prep.borderline_smote(X, y, k=5, m=10)  # noqa: E731
models = {
    "decision tree": DecisionTreeClassifier(max_depth=6, random_state=0),
    "random forest": RandomForestClassifier(200, max_depth=8, random_state=0),
    "k-NN": KNeighborsClassifier(7),
}
results = {
    (name, scheme): pss.validate.oversampled_cv(
        model, X, labels, sampler, scheme=scheme
    )
    for name, model in models.items()
    for scheme in ["none", "inside", "before"]
}

```

Example 19_manufacturing/plot_19_manufacturing:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/19_manufacturing/plot_19_manufacturing.ipynb)

Table 19.3. Stratified ten-fold cross-validation of three classifiers of the machine state: macro-averaged precision, recall and F1 on the real windows, without oversampling, with Borderline-SMOTE inside the training folds, and with Borderline-SMOTE applied before splitting (last column: scored on real and synthetic windows together).

|  | macro precision | macro recall | macro F1 | macro precision incl. synthetic |
|---|---|---|---|---|
| decision tree, no oversampling | 0.64 | 0.61 | 0.62 | – |
| decision tree, SMOTE inside training folds | 0.51 | 0.61 | 0.54 | – |
| decision tree, SMOTE before splitting | 0.65 | 0.77 | 0.68 | 0.81 |
| random forest, no oversampling | 0.7 | 0.58 | 0.61 | – |
| random forest, SMOTE inside training folds | 0.66 | 0.68 | 0.66 | – |
| random forest, SMOTE before splitting | 0.77 | 0.88 | 0.81 | 0.91 |
| k-NN, no oversampling | 0.66 | 0.54 | 0.57 | – |
| k-NN, SMOTE inside training folds | 0.54 | 0.64 | 0.57 | – |
| k-NN, SMOTE before splitting | 0.69 | 0.88 | 0.74 | 0.92 |

![Figure 19.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/19_manufacturing/plot_19_manufacturing_4.png)

Figure 19.6. Recall of each machine state with a random forest, without oversampling and with Borderline-SMOTE inside the training folds. Oversampling lifts the rare states – tool replacement from 0.30 to 0.60, transition from 0 to 0.31 – at a small cost for the frequent ones.

What we see. Without oversampling the classifiers recognise the frequent states and miss the rare ones: the random forest never predicts a transition (table [19.3], fig. [19.6]). Oversampling inside the folds raises the macro-averaged recall of the random forest from 0.58 to 0.68 – every state now counts equally in training – while its macro precision falls slightly, because the boundaries move towards the majority classes and some production windows are now called something else. Whether this trade is worth it depends on the purpose: counting tool changes needs recall, a utilisation report needs precision. In the original study, with its own data and the macro average precision as criterion, Borderline-SMOTE improved the models by about 50 % and made the rare states recognisable at all [[24]]. Oversampling before splitting looks much better than it is: 0.91 macro precision on real and synthetic test windows, and still 0.77 on the real ones, against 0.66 for the honest scheme.

Lesson. Synthetic data must never reach the test folds. And, as always, the logged labels are not the truth: the mislabelled production and downtime windows set a ceiling for the precision of these two states, as the laboratory error does for a quality soft sensor (section [10.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#the-laboratory-is-not-the-truth)).

The method in brief

A state soft sensor from a retrofitted sensor. (1) Log the states for a representative period and attach an inexpensive sensor – vibration, current, sound – to the machine. (2) Cut the signal into windows and describe each window by band powers of its spectrum or other time- and frequency-domain features. (3) Inspect the class frequencies; plan for imbalance from the start. (4) Oversample the rare states with Borderline-SMOTE inside the training folds only, and score on real samples. (5) Compare several classifiers by macro-averaged precision and recall and by the recall of the states that matter. (6) Deploy, and monitor the predicted state distribution and new labelled periods as for any soft sensor (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)).

### 19.4 Vehicles, buildings and bioprocesses

Three more fields show how far the soft sensor anatomy reaches, and what changes in each: the nature of the signals, the reference and the unit of validation.

Vehicles and mobile machines. Vehicles are full of soft sensors – estimates of slip, tyre forces, loads, battery state – and their vibrations carry information about the road. [[25]] developed a low-cost, multi-sensor road quality monitoring system for passenger cars: accelerometers and gyroscopes at several points of the vehicle, signals resampled by spatial frequency to remove the dependence on speed, features from the power spectrum and principal component analysis, and a decision-tree classifier assigning road sections to four quality classes, tested on real roads. The study also examined how much the sensors on the axle add to those in the cabin – the sensor placement question of chapter [9](https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html#where-to-measure-sensor-placement) in a new setting.

Vibration soft sensors share a toolbox: windowing, spectral and wavelet features, order tracking, and increasingly deep networks trained on raw signals. The Python package of Bosch Research for vibrational soft sensors is an example of tooling specific to this domain [[141]]. The lifecycle steps of this book – forward validation, deployment with identical feature code, monitoring of the input distribution – apply unchanged; the applicability domain is computed on the spectral features.

Buildings and utilities. Building automation systems measure temperatures and valve positions everywhere but flows and energies rarely. Virtual sensors estimate the missing quantities – a water flow from a valve position and a pressure difference, a cooling load from temperatures – and serve as back-ups for faulty physical sensors. [[142]] reviewed virtual sensing in building systems, from physical to data-driven models. Wastewater treatment is a similar field with a longer tradition of soft sensors: [[143]] survey data-derived soft sensors for biological treatment plants, where nutrients, sludge properties and effluent quality are estimated from online measurements of flows, oxygen and redox potential.

The data of buildings and utilities are dominated by weather and use: daily and weekly patterns, seasons, holidays. A validation that does not span a full season is optimistic (fig. [3.3]), and a sensor trained in winter needs an applicability domain that warns in summer. Energy baselines of buildings and plants are soft sensors of the same kind; chapter [18](https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html#energy-monitoring-with-soft-sensors) develops them for a process furnace.

Bioprocesses. Fermentations and cell cultures were among the first applications of soft sensors: biomass, substrate and product concentrations are measured off-line, hours apart, while off-gas composition, oxygen uptake, base addition and increasingly spectra are measured online. [[144]] give a status report and recommendations for soft sensors in bioprocessing, and simulated industrial-scale benchmarks such as that of [[145]] allow methods to be compared on realistic data. A recent fermentation soft sensor combined drift-triggered retraining with an MLOps pipeline [[110]].

Bioprocess data come in batches: each run is a short trajectory from inoculation to harvest, and the natural unit of validation is the batch, not the sample – leave-batch-out validation instead of forward chaining within a run. Hybrid models built on mass balances (chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models)) are especially effective, because the balances hold in every batch while the kinetics vary.

### 19.5 At the edge

Many of these sensors run where the data are produced: on a vehicle’s control unit, a building controller or an industrial edge computer [[105]]. Edge deployment brings constraints – memory, computing power, intermittent connectivity – and benefits: low latency, local operation when the network is down, and no need to move raw high-frequency data. [[32]] described an edge-computing framework for the whole lifecycle of industrial software sensors, with model development and version control in the cloud and estimation at the edge. The deployment chapter’s rules (chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration)) apply with more force: one definition of the features for training and operation, a replay test, defined fail-safe behaviour – and, for fleets of devices, a registry that knows which version runs where.

The method in brief

Transferring the methodology to a new field.

1.
Identify the reference: what is measured rarely, expensively or not at all, and how it is labelled.

2.
Characterise the inputs: sampled or event data, frequency, dynamics, patterns of use and weather.

3.
Choose the validation unit: time blocks, batches, operators, vehicles or buildings – whatever the sensor must generalise across.

4.
Keep the lifecycle: one feature definition, validated intervals, monitoring of inputs and residuals, versioning and ownership.

Sample prompts for an AI assistant

- “We want to estimate [quantity] in [machine or building] from [available signals]. Map this to a soft sensor problem: reference, inputs, features, validation unit, and the main risks.”
- “Write Python code that resamples vehicle acceleration signals by distance travelled instead of time and computes power-spectrum features for a road-quality classifier.”

The classifiers and the evaluation of imbalanced problems used in the machine-state example are introduced in the [Classification](https://complexsystemsintelligence.github.io/data-mining/chapters/09-classification.html) chapter of the Data Science textbook [[11]].

### 19.6 Summary

- The soft sensor anatomy – indirect measurement, rare reference, validated model – appears in manufacturing, vehicles, buildings, utilities and bioprocesses.
- Event data, high-frequency vibrations, weather-driven building data and batch bioprocesses need their own features and validation units.
- On an assembly line, station times compared with standard times detect slower activities and operators within a few products; separating the causes needs the recursive estimator and activities shared between stations.
- Machine states can be recognised from a retrofitted vibration sensor; rare states need oversampling inside the training folds only.
- Edge deployment makes the rules of deployment and versioning stricter, not looser.

Next. The last chapter looks ahead: which developments are changing soft sensing, and which problems remain open.

### Review questions



1.
Why can station-time residuals detect a slower activity but not separate it from a slower operator?

2.
What are the inputs and the reference of a road-quality soft sensor?

3.
Why must a bioprocess soft sensor be validated by leaving out whole batches?

4.
What makes building data different from process historian data?

5.
Which steps of the soft sensor lifecycle are the same on an edge device as on a server?

### Exercises



1.
Detection delay. Repeat ?? 19.1 with λ=0.05 and 0.3 and with limits at 3σ. How do the detection delays and the false alarms of stations 4 and 5 change?

2.
A soft sensor charter. Write a charter (section [16.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html#a-debutanizer-from-charter-to-operation)) for a virtual flow sensor in a building’s heating system.

3.
Batch validation. Explain how BlockedTimeSplit would have to be replaced for a fermentation soft sensor, and write a grouped splitter for scikit-learn.

4.
Speed independence. Simulate a road profile and a vehicle as a mass–spring–damper system driven at two speeds, and show that spectra over spatial frequency coincide while spectra over time do not.
