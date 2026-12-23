# 2 The pysoftsensor Toolbox and the Lifecycle

> A book about soft sensors could stop at the methods. This one does not, because a soft sensor is only useful when it runs, and because modern automation systems have made it easy to run software written in Python next to a plant.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/02-the-pysoftsensor-toolbox-and-the.html

## Chapter 2
The pysoftsensor Toolbox and the Lifecycle

A book about soft sensors could stop at the methods. This one does not, because a soft sensor is only useful when it runs, and because modern automation systems have made it easy to run software written in Python next to a plant. Every method of the book is therefore implemented in an open Python package, pysoftsensor, and every number and figure of the book is computed with it. This chapter explains how the package is built and why: which part of the package serves which stage of the lifecycle, which objects carry a soft sensor from the first data to operation, and how a sensor written with the package reaches the automation system of a plant. It introduces the package through four worked examples that the later chapters build on.

By the end of the chapter, the reader will be able to install the package and find their way among its modules; build, replay and inspect a soft sensor with the SoftSensor object; exchange its model like any scikit-learn estimator; run it sample by sample as on an edge device; and explain how the package can serve as the basis of an industrial integration.

| Lifecycle stage | All stages: the tools of the lifecycle |
|---|---|
| Good practice asks | Reproducible development, a single object from training to operation, standard interfaces. |
| Question | How do the methods of the book become a soft sensor that runs in a plant? |
| Input | A historian export or a simulator, laboratory results. |
| Result | A fitted, documented sensor object that can be replayed, saved and run online. |

### 2.1 Why a package

Soft sensor projects tend to fail in the gap between the analysis and the plant. A model is developed in a notebook on an export of the historian; it looks good; and then it has to be rewritten for the advanced control package or the control system, with its preprocessing reimplemented by somebody else, its averaging window guessed from a slide and its range of validity forgotten. The model that runs is no longer the model that was validated. The “hidden technical debt” of machine learning systems lies exactly here, in the data handling, configuration and monitoring around the model [[33]].

pysoftsensor is designed to close this gap. A soft sensor is one Python object that holds everything needed to compute an estimate from raw historian data – the inputs, the averaging window, the delays, the features, the model, the prediction interval and the applicability domain – and the same object is used for development, for the replay of historical operation and for online operation. The package follows the conventions of scikit-learn [[12]], the most widely used machine learning library in Python, so that any of its models – or any model that follows its interface – can be the model of a soft sensor. It depends only on NumPy, pandas, SciPy and scikit-learn, so that it can be installed on an industrial edge computer as easily as on a laptop.

The choice of Python is deliberate. Python has become the common language of data analysis in engineering and science, and modern automation systems give programs written in it a place to run: industrial edge devices host Python applications next to the instruments, historians and control systems expose their data through OPC UA and other standard interfaces, and the monitoring and optimisation domain of the NAMUR Open Architecture is open to such software by design (section [1.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#how-soft-sensors-are-built-into-a-plant)). A method that is available as a tested Python function can be evaluated on a plant’s own data in an afternoon and built into its automation in weeks rather than months. The package is meant to serve as the basis of such integrations: its code is open under the MIT licence, its behaviour is documented in this book, and its examples show the complete path from data to operation.

### 2.2 How the package is built

![Figure 2.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/02-package.png)

Figure 2.1. The structure of pysoftsensor. The modules are grouped by the stage of the lifecycle they serve; the SoftSensor object assembles the result of the development stages into one deployable sensor, and the lifecycle module records its released versions.

The modules of the package follow the lifecycle of fig. [1.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#the-lifecycle-of-a-soft-sensor-followed-in-this-book-development-parts-ii-and-iii-ends-with-a-release-check-in-operation-part-iv-monitoring-compares-the-estimate-with-laboratory-results-and-with-the-conditions-the-model-was-trained-on-and-adaptation-ranges-from-a-bias-update-to-retraining) (fig. [2.1]).

Data. datasets provides the simulated plants of this book, each returning the data a plant engineer would see – historian, laboratory table, analyser readings – together with the true quality and the planted events, as well as loaders for classic open benchmarks. prep cleans historian data, estimates delays, aligns each laboratory result with the process state of its sample, detects steady states and operating regimes, and preprocesses spectra (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table)).

Model and inputs. models contains the regression models of soft sensing that scikit-learn does not provide or provides in a less suitable form: PLS with automatic choice of components, locally weighted and just-in-time models, dynamic models with lagged inputs, hybrid models with a mixing structure (chapters [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning) and [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models)). estimation contains recursive estimators – recursive least squares with constraints, Kalman filters and the extended Kalman filter (chapter [6](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#recursive-and-constrained-estimation)). select ranks and selects inputs and places sensors (chapters [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs) and [9](https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html#where-to-measure-sensor-placement)).

Validation and trust. reconcile reconciles measurements with balances and fuses estimates (chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion)); validate provides time-ordered splits, error measures, conformal prediction intervals and the tools of continuous validation (chapters [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) and [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)); explain computes contributions, importances and Shapley values (chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors)).

Operation. deploy saves and loads sensors and runs them sample by sample (chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration)); monitor implements the applicability domain, control charts and drift tests (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)); adapt implements bias updates, recursive and moving-window adaptation and retraining rules (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)); lifecycle keeps the soft sensor card and a model registry (chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice)).

Two objects connect the modules. ProcessData holds the data of a plant: the historian as a time-indexed table, the laboratory table with sampling and reporting times, the analyser readings and, for simulated plants, the truth and the events. SoftSensor is the soft sensor itself. A third function, simulate_operation, replays a period of operation with a fitted sensor: it computes the estimate as it would have been computed online, feeds back each laboratory result at the moment it was reported, monitors the sensor and adapts it according to a chosen strategy. Because the simulated plants know the truth, a replay measures the true error of a sensor over months of operation.

### 2.3 From data to a running sensor



Example 2.1 A soft sensor in a dozen lines

Task. Build a soft sensor for the butane content of the simulated debutanizer of section [1.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#a-first-soft-sensor-and-why-it-is-not-enough), and replay four months of operation with the laboratory results fed back.

What we compute. We remove gross errors from the laboratory table, model the logarithm of the butane content with PLS – the logarithm keeps the estimate positive and makes the relation with the temperatures more linear – and fit the sensor. Fitting aligns every laboratory result with the 30-minute input average before its sampling time, trains the model, calibrates a prediction interval on the most recent part of the data and builds the applicability domain. The replay uses a filtered bias update with every new laboratory result.

```
data = pss.datasets.make_column()  # simulated debutanizer
dev, ops = data.split("2026-05-01")  # develop | operate
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]  # drop gross lab errors
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(
    model,
    inputs=["T_tray6", "T_tray12", "T_bottom", "P_top"],
    window="30min",
    name="DC-C4",
    target="C4_bottom",
    unit="mol %",
)
sensor.fit(dev.process, lab)  # align, fit, calibrate
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
print(run.summary(ops.truth["C4_bottom"], ops.truth["running"]).round(3))

```

Example 02_toolbox/plot_02_toolbox:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/02_toolbox/plot_02_toolbox.ipynb)

What we see. Over four months of operation, the estimate has an RMSE of 0.062 mol % and a bias of −0.008 mol % against the true composition – four times better than the naive sensor of ?? 1.3 in its last month. Three changes made the difference: the gross laboratory errors no longer distort the model, the logarithmic target suits the physics, and the bias update corrects the slow drift with every laboratory result.

Lesson. With the right object, the whole path from data to operation is a few lines of code, and every step of it is explicit and repeatable. Each of the three improvements is the subject of a later chapter. 

Example 2.2 What the sensor object keeps

Task. Look inside the fitted sensor: what does it know about itself, and what does it return?

What we compute. We print the attributes that the fit has stored and ask for the estimates of twenty minutes of operation.

```
print(
    f"trained on {sensor.n_train_} laboratory results, {sensor.period_[0]:%Y-%m-%d} "
    f"to {sensor.period_[1]:%Y-%m-%d}"
)
print(f"90 % interval half-width q = {sensor.q_:.3f} mol %")
print(
    "input ranges:",
    {k: tuple(round(v, 1) for v in r) for k, r in sensor.ranges_.items()},
)
estimate = sensor.predict(ops.process.loc["2026-05-03 06:00":"2026-05-03 06:20"])
print(estimate.round(3))

```

Example 02_toolbox/plot_02_toolbox:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/02_toolbox/plot_02_toolbox.ipynb)

Table 2.1. What the fitted soft sensor of ?? 2.1 keeps about itself: its training data, its prediction interval, its inputs and preprocessing, and the model of its applicability domain.

|  | value |
|---|---|
| laboratory results used | 332 |
| training period | 2026-01-01 to 2026-04-30 |
| interval half-width q [mol %] | 0.066 |
| inputs | T_tray6, T_tray12, T_bottom, P_top |
| averaging window | 30min |
| applicability domain | PCA model of the training inputs (T2, SPE) |

What we see. The sensor knows how many laboratory results it was trained on and from which period, the half-width of its 90 % prediction interval (0.066 mol %), the range of each input and a model of the input region it has seen (table [2.1]). Each estimate comes with its interval and with two statistics, T2_ratio and SPE_ratio, that say how far the current inputs are from the training data; inside is false when either exceeds its limit.

Lesson. A soft sensor is more than a regression model. It carries its preprocessing, its uncertainty and the limits of its validity, and these travel with it from development into operation. The soft sensor card of chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) is generated from exactly these attributes.

### 2.4 The model is a replaceable part

Because the sensor accepts any estimator with the scikit-learn interface – an object with fit and predict methods – the model can be exchanged without touching the rest. This matters in development, where model families are compared on the same footing, and in operation, where a model may be replaced by a better one without changing the data handling around it. 

Example 2.3 Exchanging the model

Task. Compare the PLS sensor with a random forest, everything else being equal.

What we compute. The same inputs, window, laboratory data and bias update are used; only the model changes. Each sensor is replayed over the four months of operation.

```
candidates = {
    "PLS on ln C4": model,
    "random forest": RandomForestRegressor(200, min_samples_leaf=5, random_state=0),
}
rows = {}
for name, m in candidates.items():
    s = pss.SoftSensor(m, sensor.inputs, window="30min").fit(dev.process, lab)
    r = pss.simulate_operation(s, ops.process, ops.lab, adapt="bias")
    rows[name] = r.summary(ops.truth["C4_bottom"], ops.truth["running"])[
        ["RMSE", "bias", "R2"]
    ]

```

Example 02_toolbox/plot_02_toolbox:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/02_toolbox/plot_02_toolbox.ipynb)

Table 2.2. The same soft sensor with two different models, replayed over four months of operation with bias update: error against the true composition [mol %].

|  | RMSE | bias | R2 |
|---|---|---|---|
| PLS on ln C4 | 0.062 | -0.008 | 0.988 |
| random forest | 0.128 | -0.017 | 0.948 |

What we see. The random forest is twice as far from the truth as PLS (RMSE 0.128 against 0.062 mol %; table [2.2]). The reason is not that forests are poor models, but that operation leaves the range of the training data – a new feed, a fouling reboiler – and a forest cannot extrapolate: outside its training region it repeats the values of its outermost leaves, while the linear PLS model follows the temperatures.

Lesson. Model families must be compared on the conditions of operation, not only on the development data; chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning) explains why, and chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) how.

### 2.5 Running online and integrating into a plant

In a plant, the sensor does not receive months of data at once. It receives the newest values of its input tags every minute or every few seconds, and a laboratory result whenever one is reported. deploy.OnlineRunner runs a fitted sensor in this way: it keeps a buffer long enough for the averaging window and the delays, returns an estimate with its interval and its applicability flag at each step, and applies the bias update when a laboratory result is fed back with its sampling time. 

Example 2.4 One sample at a time, as on an edge device

Task. Run the sensor online for two days of operation, feeding back the laboratory results when they are reported.

What we compute. A loop stands in for the plant interface: it passes the input tags to the runner every five minutes and, when a laboratory result is reported, passes it back with its sampling time. In a plant, the same loop reads the tags from OPC UA or from the historian and writes the returned estimate, its interval and its flag back as tags.

```
runner = pss.deploy.OnlineRunner(sensor, gain=0.3)
day = ops.process.loc["2026-05-10":"2026-05-11", sensor.inputs]
reports = ops.lab[
    (ops.lab.result_time >= day.index[0]) & (ops.lab.result_time <= day.index[-1])
]
pending = reports.sort_values("result_time").itertuples()
nxt = next(pending, None)
for t, row in day.iterrows():
    out = runner.step(t, row.to_dict())  # estimate written back as a tag
    while nxt is not None and nxt.result_time <= t:  # a laboratory result is reported
        runner.lab(nxt.sample_time, nxt.value)
        nxt = next(pending, None)
history = runner.history()

```

Example 02_toolbox/plot_02_toolbox:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/02_toolbox/plot_02_toolbox.ipynb)

![Figure 2.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/02_toolbox/plot_02_toolbox_1.png)

Figure 2.2. Two days of online operation of the soft sensor (simulated plant). The estimate and its 90 % interval follow the true butane content; each laboratory result is drawn at its sampling time, with an arrow to the time it was reported and fed back to the sensor.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/02_toolbox/plot_02_toolbox.ipynb)[Example `plot_02_toolbox.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/02_toolbox/plot_02_toolbox.html)

What we see. The online estimate follows the true composition within its interval (fig. [2.2]). Each laboratory result arrives hours after its sample was taken; the runner compares it with the estimate it had made at the sampling time, not with the current one, and corrects its bias by a fraction of the difference. The five results of these two days moved the bias to −0.024 mol %.

Lesson. The online runner and the replay of ?? 2.1 give the same estimates, because they use the same sensor object. What remains for a real installation is the connection to the plant’s interfaces and the organisation around it, treated in chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration).

A sensor can be saved with deploy.save and loaded with deploy.load on the target machine; deploy.make_api wraps it in a small web service for systems that prefer to call a model over HTTP; and deploy.to_onnx exports suitable models to the ONNX format for runtimes that cannot run Python. The edge–cloud framework of section [12.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#an-edge-framework-for-development-and-operation) and the compact open-source monitoring stack ObServML [[35]] show two complete industrial integrations built on the same principles.

The method in brief

Building and running a soft sensor with pysoftsensor. (1) Load the historian and the laboratory table into a ProcessData object, or use a simulator. (2) Prepare the data: clean, estimate delays, align every laboratory result with the input history before its sampling time. (3) Choose a model and inputs; validate in time order and calibrate the prediction interval. (4) Wrap everything in a SoftSensor and fit it. (5) Replay operation with simulate_operation – estimate, monitoring, adaptation – and release the sensor with its card. (6) Deploy the saved sensor with the online runner, a web service or an exported model, connected to the plant through its standard interfaces.

### 2.6 Summary

- Soft sensor projects often fail between the analysis and the plant; pysoftsensor keeps the whole sensor – preprocessing, model, interval and validity – in one object used from development to operation.
- Its modules follow the lifecycle: data, model and inputs, validation and trust, operation; it builds on NumPy, pandas, SciPy and scikit-learn and accepts any scikit-learn model.
- simulate_operation replays months of operation with laboratory feedback, monitoring and adaptation; with simulated plants it measures the true error.
- The online runner computes estimates sample by sample, as on an edge device, and applies the laboratory feedback at the sampling time of each result.
- Python and standard interfaces such as OPC UA make the package a practical basis for industrial integration.

Next. Part II begins with the data: chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table) explains how the historian and the laboratory record a process, what makes their data difficult, and how they are cleaned and aligned before any model is fitted.

### Exercises



1.
Without the logarithm. Repeat ?? 2.1 with a plain PLS model on the butane content. How do the error and the interval change?

2.
A third model. Add a Gaussian process regressor (sklearn.gaussian_process) to ?? 2.3. How does it behave outside the training range?

3.
Online without feedback. Run ?? 2.4 without passing the laboratory results to the runner and compare the two estimates over a month.

4.
Save and load. Save the sensor, load it in a new Python session and check that it returns the same estimates.
