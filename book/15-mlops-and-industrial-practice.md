# 15 MLOps and Industrial Practice

> The previous chapters built, validated, deployed, monitored and adapted one soft sensor. A plant runs dozens of them, for years, while people, instruments and software change, and every one of them must earn its keep.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html

## Chapter 15
MLOps and Industrial Practice

The previous chapters built, validated, deployed, monitored and adapted one soft sensor. A plant runs dozens of them, for years, while people, instruments and software change, and every one of them must earn its keep. This chapter puts the pieces together into a lifecycle methodology and places it in industrial practice. The first half organises the lifecycle: the CRISP-ML(Q) process model adapted to soft sensors [[7]], the soft sensor card that documents each version, the model registry that keeps the versions and their stages, and the release process with automated checks – the practices that the machine learning community calls MLOps [[34]]. The second half asks what makes soft sensor projects succeed in industry: where the value comes from and how to estimate it before a project starts, how vendor tools and open-source development fit together, which people and roles a soft sensor needs, which governance requirements apply, and which mistakes recur. A checklist for starting a soft sensor programme closes the chapter, and with it the methodological core of the book; the applications of Part V follow it step by step.

By the end of the chapter, the reader will be able to describe the lifecycle of a soft sensor with the phases of CRISP-ML(Q) and their deliverables; write a soft sensor card; keep sensor versions in a registry and promote them through stages; set up an automated release check; estimate the economic value of a soft sensor from the reduction of quality variability; weigh vendor and open-source tools; define the roles in a soft sensor team; judge which governance requirements apply; and recognise common failure patterns of industrial projects.

| Lifecycle stage | The whole lifecycle |
|---|---|
| Good practice asks | Traceable models, data and decisions; a business case; roles and governance. |
| Question | How is the lifecycle organised so that it still works, and still pays, in five years? |
| Input | Models, data, monitoring results, plant economics and the organisation of the plant. |
| Result | A model card, a registry, release rules, a benefit estimate and assigned responsibilities. |

### 15.1 Why soft sensors need MLOps

Machine learning in production fails less often because of the model than because of everything around it. [[33]] called this the hidden technical debt of machine learning systems: data dependencies nobody documented, glue code, configuration scattered over systems, feedback loops, models nobody can rebuild. Soft sensors have all of these problems, and two more. They live for a long time – ten years is not unusual – much longer than the people who built them stay in their roles; and they sit inside control loops, where a silent failure costs product quality or safety.

MLOps – machine learning operations – is the set of practices that make machine learning systems reproducible, deployable, monitored and maintainable: versioned data and models, automated pipelines, continuous integration and delivery, monitoring and feedback [[34]]. Its ideas were developed for web-scale applications, but they map naturally to soft sensors, and recent work applies them to process industry soft sensors with drift-triggered retraining [[110]] and edge deployment [[32]]. What a soft sensor needs is a lightweight version: a few clear artefacts and rules, not a platform.

### 15.2 The lifecycle: CRISP-ML(Q) for soft sensors

CRISP-ML(Q) extends the classic CRISP-DM data mining process with the deployment and maintenance phases and with quality assurance in every phase: for each phase it lists the requirements, the risks that threaten them and the measures that address the risks [[7]]. [[32]] based their edge-computing framework for soft sensor development on it. Adapted to soft sensors, the six phases and their deliverables are shown in fig. [15.1].

![Figure 15.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/13-mlops.png)

Figure 15.1. The lifecycle of a soft sensor after CRISP-ML(Q). Each phase ends with a deliverable; the model evaluation decides whether the sensor is deployed or the earlier phases are revisited; monitoring and maintenance return to data and model engineering when retraining is needed, and end with retirement.



Table 15.1: The lifecycle of a soft sensor: phases, questions, deliverables and the chapters that treat them.
|  |
|---|
| Phase | Key questions | Deliverable | Chapter |
|  |
|  |  |  |  |
| 1 Business and data understanding | What is the sensor for? Who uses it, how accurate must it be, what are the data? | project charter: role, acceptance criteria, data inventory | chapter [1](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#soft-sensors-closing-the-measurement-gap), chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table) |
| 2 Data engineering | How are process and laboratory data cleaned, aligned and turned into features? | versioned training table and its code | section [3.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#a-preparation-pipeline), chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs) |
| 3 Model engineering | Which inputs, which model, which structure? | fitted sensor and configuration | chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning), chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models), chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion) |
| 4 Model evaluation | Is it accurate on later data, with an honest interval? Is it plausible? | validation report | chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty), chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors) |
| 5 Deployment | Does it run online exactly as validated? | released version: card, registry entry | chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration) |
| 6 Monitoring and maintenance | Is it still valid? Does it need adaptation or retraining? | logs, alarms, new versions | chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation), chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance) |

The acceptance criteria written in the first phase are the most important single quality measure of the whole process. They state, before any model is built, what the sensor must achieve to be useful – for example “RMSE below 0.1 mol % and no bias above 0.05 mol % over a month of operation; 90 % intervals narrower than ±0.2 mol %” – so that the evaluation in phase 4 is a test, not a negotiation.

### 15.3 The soft sensor card

Every released version of a soft sensor needs a data sheet that tells its users and its future owners what it is, what it was validated for and where it must not be trusted. Model cards were proposed for machine learning models in general [[118]]; the soft sensor card is their counterpart for process applications. SoftSensor.card() fills the technical entries from the fitted object – inputs, window, delays, model, training period, calibration metrics, interval width, valid input ranges and applicability domain limits – and the descriptive entries are added by the developer. 

Example 15.1 The card of the column sensor

Task. Write the soft sensor card of the column sensor and check whether it is complete enough for release.

What we compute. SoftSensor.card() fills the technical entries; a release check lists the empty fields; the developer adds the descriptive entries and the forward-chaining validation.

```
model = TransformedTargetRegressor(
    pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp
)
sensor = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(dev.process, lab)
card = sensor.card(
    purpose="C4 in the bottom product of the debutaniser, for operators and the APC",
    owner="process control engineer, area 2",
)
print(card.check())

```

Example 15_mlops/plot_15_mlops:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/15_mlops/plot_15_mlops.ipynb)

What we see. The release check lists the fields that are still empty: the monitoring configuration and the approval. The validation entry so far holds only the calibration metrics on the newest training data; the evidence that counts – the forward-chaining test of chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) – is added with the rest:

```
cv = pss.validate.cross_validate(
    sensor.model,
    sensor.table_[INPUTS],
    sensor.table_["y"],
    cv=pss.validate.BlockedTimeSplit(5, gap=6),
)
card.validation["forward-chaining CV (5 folds)"] = {
    k: round(float(v), 4) for k, v in cv[["RMSE", "bias", "R2"]].mean().items()
}
card.monitoring = {
    "applicability domain": "T2 and SPE at 99 %, every cycle",
    "residual chart": "EWMA λ = 0.2, L = 2.7 on laboratory residuals",
    "adaptation": "bias update, gain 0.3, isolated residuals > 5σ rejected",
    "review": "monthly by the owner",
}
card.limitations = [
    "not validated for feeds heavier than in Jan–Apr 2026",
    "estimate invalid during start-up and shutdown",
]
card.approved_by = "process engineer, unit owner"
print(card.check())
print(print(card.to_markdown()))

```

Example 15_mlops/plot_15_mlops:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/15_mlops/plot_15_mlops.ipynb)

Lesson. The card is stored as JSON or YAML next to the model, so that machines can read it (the online runner, the registry, the monitoring dashboard) as well as people. A release check that refuses incomplete cards makes documentation a condition of operation rather than an afterthought.

### 15.4 The model registry

A registry keeps every version of every sensor with its card and its stage: staging (validated, in shadow mode), production (in use) or archived (replaced or retired). The production version is always the one the online system loads; a rollback is a promotion of the previous version. pss.ModelRegistry implements this with folders and a JSON index; the same concepts map one-to-one to the model registry of MLflow when a tracking server is available. A compact deployment of this kind, with MLflow as registry, message queues for data and YAML-defined experiments, is described in section [12.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#an-edge-framework-for-development-and-operation) [[35]]; the edge framework of the same section shows how a registry entry travels to the plant as a PMML file with its metadata. 

Example 15.2 Two versions in a registry

Task. Register the first version of the column sensor, retrain it with two more months of data, and promote the new version.

What we compute. ModelRegistry keeps both versions with their cards and stages.

```
registry = pss.ModelRegistry(Path(tempfile.mkdtemp()) / "registry")
v1 = registry.register(sensor, card, stage="staging", note="first release, shadow mode")
registry.promote("DC-C4", v1, "production")
retrained = pss.SoftSensor(
    model, INPUTS, window="30min", name="DC-C4", target="C4_bottom", unit="mol %"
).fit(
    pd.concat([dev.process, ops.process.loc[:"2026-06-30"]]),
    pd.concat([lab, ops.lab[ops.lab.sample_time < "2026-06-30"]]),
)
v2 = registry.register(
    retrained, stage="staging", note="retrained after new crude and cleaning"
)
registry.promote("DC-C4", v2, "production")
print(registry.list()[["name", "version", "stage", "note"]])

```

Example 15_mlops/plot_15_mlops:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/15_mlops/plot_15_mlops.ipynb)

What we see. The second version, retrained after the new crude and the reboiler cleaning, is in production; the first is archived.

Lesson. A rollback is a promotion of the archived version – trivial for the registry, and possible for the plant only if the online system loads whatever the registry marks as production.

### 15.5 Releasing a new version

A new version – retrained, restructured or with new inputs – goes through the same steps as the first one, but they can be largely automated. A release pipeline, run by a continuous integration service or by a scheduled job, performs:

1.
Reproduction. Rebuild the training table and the model from versioned code and data; the result must equal the candidate.

2.
Unit tests. Feature computation, physical limits, behaviour on missing and frozen inputs, the online–batch consistency test of section [12.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#one-object-for-development-and-operation).

3.
Validation against the acceptance criteria on the most recent period the candidate has not seen, and comparison with the production version on the same period: a new version must not be worse.

4.
Card check: all required fields filled, the limitations reviewed.

5.
Human approval and promotion to staging, shadow operation, then production.

The pipeline makes retraining cheap and safe; the approval keeps a person responsible. Fully automatic retraining and promotion, without a person in the loop, is possible for sensors with low consequences, but most plants keep the approval for sensors that feed controllers.

### 15.6 Where the value comes from

A soft sensor creates value in three ways:

- Tighter control of quality. A product whose quality is known continuously, rather than three times a day, can be controlled with less variability; less variability allows the operating point to move closer to the specification limit – less giveaway of expensive components, less energy, more throughput.
- Fewer losses in transients. Grade changes, start-ups and disturbances are shortened and their off-specification product reduced (table [16.6]).
- Cheaper and more reliable measurement. A soft sensor backs up or checks an analyser (table [16.4]), reduces laboratory workload, or replaces a measurement that would be too expensive to install.

The first is usually the largest and can be estimated before the project. The same-limit rule of advanced process control benefit studies states it simply: if the operating point is kept z standard deviations away from a specification limit to keep violations rare, reducing the standard deviation of the controlled quality from σ0 to σ1 allows the average to move closer to the limit by z(σ0−σ1) at the same violation rate. The value of the move follows from the plant’s economics: the price of the component given away, the energy saved per unit of quality.

### 15.7 How much better is the information?

The standard deviation of the controlled quality depends on the controller, but its lower bound is set by the information the controller has. 

Example 15.3 Information and money

Task. How much better is the information the soft sensor gives about the current butane content of the column, and what could it be worth?

What we compute. Over four months of operation, the last reported laboratory result, the last chromatograph reading and the bias-updated soft sensor are compared with the true composition. The same-limit rule then values variability reductions under assumed plant economics.

```
truth = ops.truth.C4_bottom.where(ops.truth.running)
held_lab = (
    ops.lab.drop_duplicates("result_time")
    .set_index("result_time")
    .value.sort_index()
)
sources = {
    "last laboratory result": held_lab.reindex(truth.index, method="pad"),
    "last chromatograph reading": ops.analyser.value.reindex(truth.index, method="pad"),
    "soft sensor": run.timeline.yhat,
}
mask = truth.notna()
for v in sources.values():
    mask &= v.notna()

```

Example 15_mlops/plot_15_mlops:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/15_mlops/plot_15_mlops.ipynb)

Table 15.2. Error of the information available about the current C4 content of the column’s bottom product during four months of operation: the last reported laboratory result, the last chromatograph reading, and the soft sensor (bias update), against the true composition [mol %].

|  | RMSE | bias |
|---|---|---|
| last laboratory result | 0.207 | -0.015 |
| last chromatograph reading | 0.098 | 0.035 |
| soft sensor | 0.062 | -0.008 |

```
z = stats.norm.ppf(0.99)
assume = {
    "bottom product flow [t/h]": 40,
    "operating hours per year": 8400,
    "value of 0.1 mol % C4 moved to the bottoms [€/t]": 0.6,
}
rows = {}
for s0, s1 in [(0.20, 0.10), (0.20, 0.06), (0.10, 0.06)]:
    shift = z * (s0 - s1)
    value = (
        shift
        / 0.1
        * assume["value of 0.1 mol % C4 moved to the bottoms [€/t]"]
        * assume["bottom product flow [t/h]"]
        * assume["operating hours per year"]
    )
    rows[f"σ {s0:.2f} → {s1:.2f}"] = {
        "shift of average [mol %]": shift,
        "value [k€/year]": value / 1e3,
    }

```

Example 15_mlops/plot_15_mlops:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/15_mlops/plot_15_mlops.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/15_mlops/plot_15_mlops.ipynb)

Table 15.3. Illustrative economics of the same-limit rule: the shift of the average C4 content towards the specification limit allowed by reducing the standard deviation of the controlled quality, for a 1 % violation rate (z = 2.33), and its annual value under the stated assumptions. All economic inputs are assumptions for the example, not data of a real plant.

|  | shift of average [mol %] | value [k€/year] |
|---|---|---|
| σ 0.20 → 0.10 | 0.23 | 469 |
| σ 0.20 → 0.06 | 0.33 | 657 |
| σ 0.10 → 0.06 | 0.09 | 188 |

What we see. The last laboratory result misses the present by 0.21 mol % (RMSE), the last chromatograph reading by 0.10, the soft sensor by 0.06 (table [15.2]). Under the assumed economics, a reduction of the standard deviation from 0.20 to 0.06 mol % would move the average 0.33 mol % closer to the limit, worth about 660 k€ a year (table [15.3]).

Lesson. The last laboratory result is hours old and the process has moved; the chromatograph is a sampled measurement with its own drift and outages; the soft sensor, corrected by the laboratory, is the best of the three – the reason why inferentials are installed even where analysers exist. The economic numbers are assumptions, chosen only to show the arithmetic; the structure is what matters.

A benefit study multiplies three factors – the variability reduction the better information allows, the distance to the limit that the reduction frees, and the value of that distance – and each must be checked with the plant’s own data and economics. The browser application lets the reader vary them.

Try it in the browser

The interactive app Soft sensor economics: the same-limit rule: [\fcdocs/apps/soft-sensor-economics.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/soft-sensor-economics.html)

### 15.8 Vendor tools or open source?



Table 15.4: Vendor tools and open-source development of soft sensors.
|  |
|---|
| Consideration | Vendor APC module | Open-source development (this book) |
|  |
|  |  |  |
| integration with control system | native | through OPC UA, MQTT, REST |
| modelling methods | those of the tool | any; newest methods available |
| support and liability | vendor contract | own team or service partner |
| transparency | varies | full: code, data, validation |
| lifecycle tooling | built in, tool-specific | to be built (registry, monitoring, CI) |
| cost | licences | engineering effort |
|  |

The market.

Soft sensor technology is sold in several forms: as modules of advanced process control suites (Aspen IQ, Honeywell’s Profit Sensor Pro, Yokogawa’s Exarqe, Emerson’s DeltaV Neural and others; section [12.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-architectures)), as part of industrial analytics and digital twin platforms, as engineering services, and – in pharmaceutical and food production – as chemometric software for spectroscopic analysers. Market research firms estimate the size of this market, but their figures differ widely. One report valued the soft sensor market at about USD 2.4 billion in 2025, growing at about 12 % a year to 2035 [[119]]; another valued the soft and virtual sensor market at about USD 1.2 billion in the same year, with a similar growth rate [[120]]. A factor of two between estimates is typical of a market whose boundaries are unclear: is a soft sensor inside an APC licence, a digital twin or an analyser’s software counted, and how are services valued? The agreement on growth is more informative than the level: demand rises with digitalisation, analyser costs and the pressure to run closer to limits.

The choice is rarely either–or. A common pattern is to develop and validate sensors with open tools – where methods, validation and documentation are transparent – and to deploy them in the vendor environment that runs the plant’s control, exporting the model (ONNX, coefficients) and re-implementing the features with a skew test (section [12.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#one-object-for-development-and-operation)). The open-source Python ecosystem offers general machine learning [[12]], streaming learning [[121]], conformal prediction [[99]] and chemometrics [[122]]; pysoftsensor adds what is specific to soft sensors – laboratory alignment, process-aware validation, monitoring and the lifecycle objects of this book.

### 15.9 People and roles

A soft sensor is a socio-technical system. Its lifecycle involves several roles, which in a small plant may be one person and in a large company several teams:

- the owner (usually a process or control engineer of the unit), responsible for the sensor’s fitness for purpose, its reviews and its retirement;
- the developer (data scientist or control engineer), who builds and validates versions;
- the operators, who use the estimate and report implausible behaviour;
- the laboratory, whose reference values define the sensor’s accuracy;
- instrument technicians, whose maintenance on input instruments changes the sensor’s inputs;
- IT/OT, who run the platform, the interfaces and the security.

The card names the owner; the release process names the approver; the monitoring scheme names who reacts to which alarm (section [13.11](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#from-signals-to-actions)). A sensor without an owner should not be in production.

A soft sensor project needs process knowledge, data skills and operations experience, rarely found in one person. The process or control engineer of the unit knows what the sensor is for, what the measurements mean and which data are trustworthy; the data scientist knows the methods and the pitfalls of validation; the automation engineer knows the interfaces and the control system; operators and laboratory staff know how the data were made. In the questionnaire survey of Japanese chemical companies by [[6]], model maintenance came out as the most important issue concerning soft sensors – a task that needs all of these skills, long after the developer has moved on. Training engineers in the methods and data scientists in the process, and documenting each sensor so that its successor owners can maintain it (section [15.3]), is the most durable investment of a soft sensor programme.

### 15.10 Governance and regulation

Most soft sensors in process plants are tools of operation and are governed by the plant’s management of change and its quality system. Three frameworks are worth knowing:

- Process analytical technology. In pharmaceutical manufacturing, soft sensors used for process control or release decisions fall under the regulator’s expectations for validated process analytical technology [[123]]; the validation, documentation and change control of this chapter are the minimum.
- The EU Artificial Intelligence Act [[124]] regulates AI systems according to risk. Most soft sensors are not high-risk systems, but one used as a safety component – of a product covered by the EU product legislation listed in Annex I, or in the management and operation of critical infrastructure listed in Annex III – can be. The Digital Omnibus on AI postponed the obligations for high-risk systems to 2 December 2027 for Annex III systems and 2 August 2028 for systems embedded in Annex I products [[125]]. Whether a given sensor is in scope is a legal question for the operator; the technical documentation, logging, human oversight and accuracy requirements of high-risk systems are in any case close to what this chapter recommends.
- AI management systems. ISO/IEC 42001 [[126]] specifies a management system for organisations that develop or use AI; a company with many soft sensors can use it to organise responsibilities, risk assessment and lifecycle control across sensors.

### 15.11 Recurring mistakes

Industrial experience and the literature [[3], [4], [6], [127]] point to the same failure patterns:

- Random cross-validation on time-correlated data, which makes every model look excellent (section [10.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#splitting-timeordered-data)).
- Misaligned laboratory data: results matched to the time they were reported instead of sampled (section [3.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#aligning-laboratory-results)).
- Training–serving skew: features computed differently online (section [12.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#one-object-for-development-and-operation)).
- No owner and no monitoring: the sensor degrades for months before anyone notices.
- Adaptation without diagnosis: a bias update that hides an instrument fault (section [14.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#when-adaptation-hides-a-fault)).
- Complexity without benefit: a deep network where a log-PLS model is as accurate and easier to maintain (section [4.9](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#choosing-a-model-family)).
- Value not stated: a sensor without a business case loses its sponsor at the first problem.

The method in brief

The soft sensor lifecycle and programme in brief.

1.
List candidate quality variables with their measurement situation and the value of knowing them better; start with one or two sensors where value is clear and data are good.

2.
Write the project charter: role, users, acceptance criteria, data inventory.

3.
Build the training table with versioned code; fit and validate the sensor by forward chaining against the acceptance criteria.

4.
Fill the soft sensor card: purpose, owner, inputs, model, validation, interval, valid ranges, applicability domain, monitoring, limitations, approval.

5.
Register the version; commission it through shadow mode; promote it to production. Develop transparently, deploy where the control runs, and test for skew.

6.
Monitor, adapt and review; release new versions through the same automated checks and a human approval; archive the old ones.

7.
Review the portfolio yearly: value delivered, sensors to retire, sensors to add; keep an owner for every sensor and train people both ways.

Sample prompts for an AI assistant

- “Draft a soft sensor card in YAML for a melt index sensor of a polyethylene reactor used by operators and a grade-change controller. Leave the numbers as placeholders and list the questions I must answer to fill it.”
- “Write a GitHub Actions workflow that, on a schedule, rebuilds our soft sensor from the newest data, runs the unit tests, compares it with the production version on the last month and opens a pull request with the validation report if it is better.”
- “Help me prepare a benefit estimate for a soft sensor on [unit]: which data do I need, how do I estimate the current variability of [quality], and how do I value moving the average closer to the limit? Ask me for the plant numbers rather than assuming them.”
- “Compare deploying a scikit-learn soft sensor through ONNX inside our control system with running it as a Python service connected through OPC UA. List the risks of each.”

### 15.12 Summary

- Soft sensors fail more often through their surroundings than their models; MLOps practices make them reproducible, deployable, monitored and maintainable [[33]].
- CRISP-ML(Q) structures the lifecycle into phases with deliverables and quality assurance; the acceptance criteria are fixed before modelling.
- The soft sensor card documents each version for people and machines [[118]]; the registry keeps versions and stages and makes rollback trivial; new versions go through an automated release pipeline and a human approval.
- Soft sensors create value through tighter quality control, shorter transients and cheaper, more reliable measurement; the same-limit rule turns a reduction of variability into a shift of the operating point and money.
- Vendor and open-source tools are complementary; skills and ownership matter more than tools. Every sensor needs an owner.
- Regulation – PAT guidance, the EU AI Act, ISO/IEC 42001 – applies to some sensors and is a useful reference for all.
- Recurring mistakes are known – and avoidable.

Next. Part V applies the methodology to industrial problems, starting in chapter [16](https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html#product-quality-in-the-process-industries) with the oldest and most common use of soft sensors: estimating product quality in the process industries.

### Review questions



1.
What is hidden technical debt in a machine learning system, and how does it show in a soft sensor?

2.
Why should the acceptance criteria be fixed before the model is built?

3.
What belongs in a soft sensor card, and who reads it?

4.
What is the difference between the staging and production stages of a registry?

5.
Which steps of a release can be automated, and which should not be?

6.
When could a soft sensor be a high-risk AI system under the EU AI Act?

7.
Explain the same-limit rule and the assumptions behind it.

8.
Why is the last laboratory result a poor estimate of the current quality?

9.
Why do estimates of the soft sensor market differ so much?

10.
What are the advantages of developing with open tools and deploying in a vendor environment?

11.
Which skills does a soft sensor team need, and why are they rarely found in one person?

### Exercises



1.
Acceptance criteria. Write acceptance criteria for the column sensor from its role in the column’s control (section [16.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html#a-debutanizer-from-charter-to-operation)). Does the released version meet them over the operation period?

2.
Release pipeline. Write a function release(candidate, production, period) that compares two sensor versions on a period, checks the candidate’s card and returns a release decision with reasons.

3.
Rollback. Promote version 1 back to production in the registry of this chapter, and inspect the index. What would the online system need to do on a rollback?

4.
MLflow. If MLflow is installed, log the two versions of this chapter to a local tracking server with their cards as artefacts, and register them in its model registry.

5.
Benefit study. For a process you know, estimate the current variability of a quality variable and the value of halving it, stating every assumption.

6.
Violation rate. Repeat the economics table for violation rates of 0.1 % and 5 %. How does the value depend on the chosen rate?

7.
Holding the analyser. During the chromatograph outages of the column, compare the last analyser reading with the soft sensor.

8.
Mistake hunt. Take a published soft sensor case study and check it against the list of recurring mistakes. Which can you rule out from the paper, and which not?
