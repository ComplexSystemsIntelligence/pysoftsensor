# 12 Deployment and Industrial Integration

> A validated soft sensor in a notebook helps nobody until it runs next to the process, every few minutes, for years, without its developer.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html

## Chapter 12
Deployment and Industrial Integration

A validated soft sensor in a notebook helps nobody until it runs next to the process, every few minutes, for years, without its developer. This chapter covers what changes on the way: the deployment architectures (inside a vendor system, on a server, at the edge), the single most common deployment error – features computed differently online than in training – and how to avoid it with one object for development and operation, the integration with the automation system – open architectures, standard interfaces, Python in the control environment – fail-safe behaviour, and the commissioning steps from shadow mode to release.

By the end of the chapter, the reader will be able to choose a deployment architecture for a soft sensor; explain and prevent training–serving skew; save, load and run a SoftSensor sample by sample on an edge device; describe interfaces such as OPC UA, MQTT and REST and their roles; design fail-safe behaviour; and plan the commissioning of a soft sensor.

| Lifecycle stage | Deployment |
|---|---|
| Good practice asks | Controlled transfer to the plant with versioning, fail-safe behaviour and commissioning. |
| Question | Where and how does the soft sensor run, and what happens when its inputs fail? |
| Input | A released model, the plant’s control and IT architecture. |
| Result | A running soft sensor on the edge or in the cloud with defined interfaces and fallbacks. |

### 12.1 What changes in operation

In development, a soft sensor is a function applied to a table. In operation it is a service with requirements that the table never had:

- Real time. The estimate must be computed every cycle from the data available now – with the latest samples possibly missing, delayed or flagged as bad by the control system.
- Reliability. A crashed soft sensor that an advanced controller depends on is a process upset. The service needs watchdogs, defined behaviour on bad inputs and a way to fail safely.
- Interfaces. Inputs come from the control system, laboratory results from the LIMS; outputs go back to the control system, the historian and the operator displays.
- Ownership. Someone must be responsible for the sensor: for its alarms, its updates and its retirement (chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice)).

### 12.2 Deployment architectures

Three architectures are common (fig. [12.1]):

- Inside the automation vendor’s environment. Advanced process control suites include soft sensor (inferential) modules – among others Aspen IQ, Honeywell’s Profit Sensor Pro, Yokogawa’s Exarqe quality estimator, and Emerson’s DeltaV Neural, which runs a neural network as a function block in the controller itself. The model is rebuilt or imported in the vendor tool; integration with the controller and the historian is native; the modelling options are those of the tool.
- On a server. The soft sensor runs as a service on a server in the plant or business network, reading and writing tags through standard interfaces. Any model can be deployed; integration and reliability are the deployer’s responsibility.
- At the edge. The soft sensor runs on an industrial computer close to the process, with direct access to the field data and minimal latency, often in a container; the edge device synchronises models and logs with central systems [[105]]. [[32]] developed an edge-computing and machine-learning-based framework for software sensor development built on a CRISP-ML-based lifecycle, covering data collection, model building and deployment on edge devices.

![Figure 12.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/10-deployment.png)

Figure 12.1. A soft sensor deployed at the edge. The online runner reads live tags from the control system, computes the estimate with its interval and applicability flag, and passes it through fail-safe logic to the operator displays and the advanced controller; laboratory results return for monitoring and adaptation; approved versions come from the model registry.

### 12.3 An edge framework for development and operation

Where should the lifecycle of a soft sensor live? Our answer, developed and run with the laboratory of a refining company, splits it between the factory and the cloud [[32]]. This section follows its implementation in some detail, because most of its decisions carry over to any plant.

Architecture. The framework has two parts, the factory and the cloud, and three functions: laboratory, reporting and development (fig. [12.2]). In the factory, the process instruments are read by the control system, and the laboratory produces two kinds of results: classical reference analyses, entered by hand, and rapid measurements – in the case study, FT-IR spectra – whose samples are identified by a QR code reader, so that every spectrum is automatically paired with the sample, the instrument and its settings. An edge device connects the field devices over the local network, runs the released models next to the instruments and transmits the data to the cloud. In the case study it was a compact industrial computer (a MOXA-8200), chosen for its operating range of −40 to 85∘C; it handled a few models well but struggled when many models had to run on it, which is a sizing question for every edge deployment. The cloud holds the data market that joins laboratory, process and ERP data, the model development environment, a virtual test unit and the dashboards, which are read on a PC, in a browser or on a phone.

![Figure 12.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/12-edge.png)

Figure 12.2. The edge–cloud framework for soft sensor development and operation. The edge device collects data and runs released models; the cloud develops, tests and registers new models and reports their performance; operators and laboratory staff receive validation requests when the estimates drift.

Data flow. Data move up a pyramid of processing levels: secure collection, cleaning and reporting, aggregation, and finally predictive analysis and learning. Only the lower levels run on the edge device; the upper ones run in the cloud. Models travel the other way: they are developed and tested in the cloud and deployed to the edge.

Development by CRISP-ML. The development follows the CRISP-ML process (section [15.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-lifecycle-crispmlq-for-soft-sensors)). In business understanding the success criteria are fixed by the accuracy, reliability and repeatability of the conventional laboratory method that the soft sensor complements, and a machine learning canvas and a cause-and-effect (Ishikawa) diagram list the factors that may influence the target – sample handling, instrument, environment, operator. Data understanding checks data quality and feasibility; targets with a strongly skewed distribution need particular care in testing. Model development iterates tuning, outlier detection and ten-fold cross-validation, with a separate performance data set.

Packaging and release. The released model is exported in the Predictive Model Markup Language (PMML), an XML standard that the edge device can execute without the code that trained the model. The PMML file carries, besides the model, a data dictionary, the version number, the settings, the licence and the release numbers of the software packages; the metadata store adds the instrument, its settings, the hyperparameters and the data splits. This is the information of the soft sensor card of section [15.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#the-soft-sensor-card), attached to the model itself. A candidate model is first run in the virtual test unit, which replays recent samples as if they came from the live laboratory; an expert approves it, and only then is the update pushed to the edge device, if needed as a staged or A/B rollout (fig. [12.3]).

![Figure 12.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/12-workflow.png)

Figure 12.3. The release and operation workflow of the edge framework. A model passes the virtual test unit and an expert before it is packaged and sent to the edge; in operation, every new reference result is compared with the estimate, and repeated deviations beyond the reproducibility limit raise a validation request that leads back to development.

Operation: judging models by the reproducibility of the reference. A soft sensor of a laboratory quantity is good enough when it agrees with the laboratory as well as two laboratories agree with each other. The yardstick is the reproducibility limit of the reference method, R=2.8sR, where sR is its reproducibility standard deviation; two results from different laboratories differ by more than R in only about 5 % of the cases [[92]]. Every new reference result whose deviation from the estimate exceeds R is an indication. The framework ranks all deployed models by the share of indications – the worst at the top of the dashboard, where it calls for intervention – and, when a model has collected ten indications, requests a validation measurement from the laboratory [[32]]. pss.validate.ModelBoard implements this logic. 

Example 12.1 A model board for the column

Task. Four estimators of the bottom butane content run side by side: a random forest, a PLS model with and without bias update, and the online analyser. Which one needs attention after four months?

What we compute. ModelBoard counts the indications of each estimator against the laboratory, with a reproducibility standard deviation assumed to be 1.3 times the repeatability, which gives R=0.18 mol %; ten indications raise a validation request.

```
board = pss.validate.ModelBoard(n_request=10, window=60)
R = pss.validate.reproducibility_limit(s_R)  # R = 2.8 s_R of the laboratory
for name in candidates:
    board.register(name, R)
for t, ref in lab_ok.set_index("sample_time").value.items():
    for name, est in candidates.items():
        e = est.asof(t)
        if np.isfinite(e):
            board.add(name, t, e, ref)
print(board.ranking())

```

Example 12_deployment/plot_12_deployment:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/12_deployment/plot_12_deployment.ipynb)

Table 12.1. The model board of the simulated column after four months of operation: four estimators of the bottom butane content judged against the laboratory with a reproducibility limit of 0.18 mol %, ranked by the share of indications among the last 60 results.

|  | R | results | overshoot [%] | mean \|deviation\| / R | pending indications | validation requests |
|---|---|---|---|---|---|---|
| random forest | 0.18 | 60 | 28.3 | 1.12 | 7 | 6 |
| PLS, no update | 0.18 | 60 | 21.7 | 0.98 | 7 | 3 |
| PLS, bias update | 0.18 | 60 | 10 | 0.52 | 5 | 1 |
| online analyser | 0.18 | 60 | 8.33 | 0.4 | 9 | 3 |

![Figure 12.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/12_deployment/plot_12_deployment_1.png)

Figure 12.4. Cumulative indications of the four estimators of the column; open circles mark validation requests. The analyser collects its indications during its calibration drift in June and July, the unadapted PLS model and the random forest steadily after the feed change.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/12_deployment/plot_12_deployment.ipynb)[Example `plot_12_deployment.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)

What we see. Over the last 60 laboratory results, the random forest exceeds R in 28 % of the cases and the PLS model without adaptation in 22 %; the PLS model with bias update stays at 10 % and the analyser, recalibrated in July, at 8 %. The random forest raised six validation requests in four months (table [12.1], fig. [12.4]).

Lesson. The random forest should not have been released for a process that left its training range. The ranking, not any single statistic, is what the plant needs: it shows where the limited time of the laboratory and the data scientist is best spent.

The case study and the effort. The framework was applied to the nitrogen content of lubricants, whose reference method is the Kjeldahl analysis, and to the quartz content of rock samples, measured by X-ray diffraction, both estimated from FT-IR spectra. Partial least squares, random forest and gradient-boosted tree regressions were compared; the gradient-boosted trees overfitted despite tuning, PLS gave balanced results and the random forest performed best. The economic argument is in the effort. The first models took about 150 working hours of three people – a laboratory technician, a data scientist and a technologist – and the introduction of the first machine learning model about 60 hours of a data scientist and a data engineer. Once the framework was in place, a new soft sensor model required on average about 2.5 hours to build, 1.5 hours to test and commission and 0.5 hours to evaluate [[32]]. The same infrastructure carries the fusion of spectroscopic and process data [[85]] (chapter [17](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#spectroscopic-soft-sensors)).

A compact open-source stack. Large MLOps platforms built on Kubernetes are often too heavy for a single plant or a small company. ObServML, developed in our group, is a compact alternative for monitoring applications [[35]]. It runs as a set of Docker containers: data for training and prediction arrive through RabbitMQ message queues, an experiment hub exposes a REST interface, MLflow stores and versions the models, a Streamlit front end shows the monitoring plots, and experiments are defined in YAML configuration files rather than in code. Models only have to follow the scikit-learn estimator interface – as pss.SoftSensor does – so the soft sensors of this book can be trained, versioned and served through it.

### 12.4 One object for development and operation

The most frequent deployment error is training–serving skew: the features are computed differently online than they were in training – a different averaging window, a missing delay, a pressure compensation forgotten in the online code, a filter applied to the training data but not to the live signal. The model is correct; its inputs are not. Such errors are silent: the estimate looks plausible but is biased or noisy.

pysoftsensor avoids the problem by construction. A SoftSensor object holds the whole input definition – tags, window, delays, the feature function – together with the model, the interval and the applicability domain, and the same object computes the training table (dataset), the batch estimates (predict) and the online estimates (deploy.OnlineRunner). It is saved and loaded as one artefact, together with its card. 

Example 12.2 From the notebook to the edge, without skew

Task. Save the column sensor, load it as an edge device would, and check that it computes online exactly what it computed in development.

What we compute. The fitted SoftSensor is saved as one artefact with its card; the loaded copy is wrapped in an OnlineRunner, which receives the newest values of the input tags at every cycle, keeps a buffer long enough for the window and the delays, and returns the estimate with its interval and applicability flag. One day of operation is replayed sample by sample and compared with the batch estimate of the original object.

```
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
folder = Path(tempfile.mkdtemp())
path = pss.deploy.save(sensor, folder / "dc-c4.joblib")
print(sorted(p.name for p in folder.iterdir()))

```

Example 12_deployment/plot_12_deployment:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/12_deployment/plot_12_deployment.ipynb)

```
runner = pss.deploy.OnlineRunner(pss.deploy.load(path))  # on the edge device
day = ops.process.loc["2026-05-03", INPUTS]
online = pd.DataFrame(
    [runner.step(t, row.to_dict()) for t, row in day.iterrows()]
).set_index("time")
batch = sensor.predict(ops.process.loc[:"2026-05-03 23:59", INPUTS]).loc["2026-05-03"]
diff = (online.yhat - batch.yhat).abs()  # identical after the warm-up

```

Example 12_deployment/plot_12_deployment:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/12_deployment/plot_12_deployment.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/12_deployment/plot_12_deployment.ipynb)

Table 12.2. Consistency test of deployment: one day of the operation period replayed sample by sample through the loaded sensor on an online runner, compared with the batch estimate of the original object.

|  | value |
|---|---|
| samples | 288 |
| max \|online − batch\| [mol %] | 4.77e-15 |
| estimates inside domain | 1 |

What we see. After the warm-up the online and batch estimates of all 288 samples agree to within 5⋅10−15 mol % – rounding error – and all estimates are inside the applicability domain (table [12.2]).

Lesson. The replay test should be part of every deployment. The first few samples of a fresh runner differ because its buffer does not yet span the averaging window: a restarted soft sensor needs a warm-up period, during which its output should be flagged.

### 12.5 Integration with the automation system

Until recently, integrating a soft sensor meant reimplementing it inside the distributed control system, with the modelling options of the vendor tool. Three developments have changed this, and they are the reason why the Python-based methods of this book can serve as a basis for industrial integration. The NAMUR Open Architecture (NE 175) places a monitoring and optimisation domain beside the core process control, connected through a secure, one-way data path, so that analytics such as soft sensors can be added without touching the safety-critical control [[8]] (section [1.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#how-soft-sensors-are-built-into-a-plant)). The Module Type Package describes the services and data of modular plant units in a vendor-neutral way, so that a soft sensor can be attached to a module like any other service [[10]]. And many control systems and edge platforms now run Python or containers directly, so that the validated object itself, not a translation of it, can run in the plant. Whatever the route, the sensor talks to the plant through a few standard interfaces.

- OPC UA (IEC 62541, [[9]]) is the standard interface for reading and writing tags of control systems and historians, with data types, quality flags and time stamps. A soft sensor should read the quality flag with every value and treat bad or uncertain values as missing.
- MQTT is a lightweight publish–subscribe protocol widely used for edge and Internet-of-Things devices; it moves data efficiently but leaves the semantics to the application.
- REST services expose the sensor to other applications. pss.deploy.make_api(sensor) builds a FastAPI application with a /predict endpoint for recent input histories and a /card endpoint returning the soft sensor card.
- ONNX is a portable model format; pss.deploy.to_onnx exports the model part of a scikit-learn-based sensor so that it can run in environments without Python, for example inside some vendor platforms. The feature computations must then be reimplemented – and tested for skew.

### 12.6 Fail-safe behaviour

A soft sensor must have a defined behaviour for every abnormal situation, agreed with the users before commissioning:



Table 12.3: Fail-safe behaviour of a deployed soft sensor.
|  |
|---|
| Situation | Typical behaviour |
|  |
|  |  |
| an input is bad, missing or frozen | hold the last good estimate for a limited time, flag it; then mark the output bad |
| inputs outside the applicability domain | compute the estimate, flag it as unvalidated; widen the displayed interval |
| estimate outside physical limits | clip to the limits and flag; never write an impossible value to a controller |
| analyser available | use the analyser, keep the soft sensor as back-up and comparison |
| service crash or restart | the controller falls back to its safe mode on the bad-quality output; warm-up before the output is good again |
| laboratory result in conflict | record; adapt only on confirmed shifts (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)) |
|  |

The most important rule is that a bad estimate must look bad. Every output carries a quality flag that downstream systems – the controller, the display, the historian – understand.

### 12.7 Commissioning

A soft sensor goes into service in stages:

1.
Shadow mode. The sensor runs online, its output archived but not displayed or used. Weeks of shadow operation reveal skew, data-quality problems and the behaviour in operating conditions the validation did not cover, with no risk.

2.
Comparison. The online estimates are compared with laboratory results and, where available, the analyser, using the SPC tools of section [10.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validating-online-analysers).

3.
Operator display. The estimate is shown to operators with its interval and flags; operator feedback is collected.

4.
Use in control. Only after the previous stages, and with the control engineer’s approval, is the estimate used by an advanced controller – initially with conservative tuning and limits.

5.
Release. The release check of the soft sensor card is completed and the version promoted to production in the registry (chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice)).

The method in brief

Deploying a soft sensor.

1.
Choose the architecture: vendor environment, server or edge, according to the model, the integration and the reliability requirements.

2.
Package the whole input definition with the model in one object; test online-versus-batch consistency on replayed data.

3.
Read values with their quality flags; define the behaviour for bad inputs, domain violations, physical limits, restarts and conflicts; make bad estimates look bad.

4.
Commission in stages: shadow mode, comparison, operator display, use in control, release.

Sample prompts for an AI assistant

- “Write a Python loop that reads the tags [list] from an OPC UA server every minute with the asyncua package, passes them with their quality flags to a pysoftsensor OnlineRunner, and writes the estimate and a quality flag back. Treat bad-quality values as missing and add a watchdog.”
- “List the failure modes of a soft sensor used by a model predictive controller and propose a fail-safe behaviour for each. Ask me about the controller’s fallback modes if you need to.”

The chapters [Reconciliation in operation](https://complexsystemsintelligence.github.io/datareconciliation/book/13-reconciliation-in-operation.html) and [Deployment and a complete case](https://complexsystemsintelligence.github.io/datareconciliation/book/19-deployment-and-a-complete-case.html) of the data reconciliation book [[13]] follow a reconciliation-based soft sensor to the plant; [[33]] analyse the hidden technical debt of machine learning systems, including training–serving skew.

### 12.8 Summary

- Operation adds real-time computation, reliability, interfaces and ownership to the model.
- Soft sensors run inside vendor APC environments, on servers or at the edge; the choice depends on the model, the integration and the reliability needed.
- Training–serving skew – features computed differently online – is the most common deployment error; one object that holds the input definition and the model prevents it, and a replay test proves it.
- OPC UA, MQTT, REST and ONNX connect the sensor to the plant; quality flags travel with every value.
- Fail-safe behaviour must be defined for every abnormal situation; a bad estimate must look bad.
- Commissioning proceeds from shadow mode through comparison and display to use in control.

Next. Once the sensor runs, the question becomes whether it still works. Chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation) builds its monitoring and the continuous validation of all measurement systems of a quality.

### Review questions



1.
What is training–serving skew, and why is it hard to notice?

2.
What are the advantages of deploying a soft sensor inside a vendor APC environment, and what are the limitations?

3.
Why does a restarted online runner need a warm-up period?

4.
What should a soft sensor do when one of its inputs is frozen?

5.
What is learnt in shadow mode that validation cannot show?

### Exercises



1.
Skew experiment. Deploy the column sensor with a 15-minute window online while it was trained with 30 minutes. How large is the resulting error, and would the residual chart detect it?

2.
Fail-safe logic. Extend the OnlineRunner with a hold-last-good-value rule for missing inputs (maximum 30 minutes) and a quality flag in its output. Test it on the historian gap of the column.

3.
REST service. If FastAPI is installed, start pss.deploy.make_api(sensor) with uvicorn and send it the last hour of the operation data.

4.
Shadow mode plan. Write a two-page shadow-mode plan for the column sensor: duration, data collected, comparisons, criteria to move to operator display.
