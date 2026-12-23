# 20 Outlook: Where Soft Sensing Is Going

> Soft sensors have been built for half a century, and the core of the craft – good data, honest validation, simple models that respect the process, careful maintenance – has changed less than the tools.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/20-outlook-where-soft-sensing-is.html

## Chapter 20
Outlook: Where Soft Sensing Is Going

Soft sensors have been built for half a century, and the core of the craft – good data, honest validation, simple models that respect the process, careful maintenance – has changed less than the tools. This closing chapter looks at the developments that are changing the tools now and asks, for each, what is genuinely new for soft sensors, which problem of the lifecycle it addresses, and what remains to be shown. It first places six developments on the lifecycle; it then discusses pretrained foundation models and transfer learning, large language models and agents, physics-informed and interpretable models, open control architectures and the edge, and the industrialisation of machine learning operations. Two open problems – how few laboratory results are enough, and how the laboratory should sample – are made concrete with computed examples. The chapter, and the book, end with a list of research questions and a procedure for judging new methods.

By the end of the chapter, the reader will be able to place new methods on the soft sensor lifecycle; judge the promise and the limits of foundation models, large language models, physics-informed learning and interpretable networks for soft sensors; explain how open control architectures change the implementation of soft sensors; quantify the small-data and sampling-design problems on a simulated plant; and evaluate a new method with the discipline of the preceding chapters.

| Lifecycle stage | The next generation |
|---|---|
| Good practice asks | Critical use of new methods with the same validation discipline. |
| Question | Which developments will change soft sensors in the coming years, and what must they prove? |
| Input | Current research and industrial trends; the methods of this book as baselines. |
| Result | An informed view of the field, two quantified open problems and a procedure for evaluating new methods. |

### 20.1 What changes and what does not

Every chapter of this book has returned to the same few facts. The reference is rare, noisy and late (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table)). Process data are correlated, drifting and shaped by control. A soft sensor is only as good as the validation that shows it works on later data (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)), and in operation it needs monitoring, adaptation and an owner (chapters 13 to 15). No model architecture removes these facts, and recent reviews of industrial machine learning for sensing and control reach the same conclusion: the gap between the research literature and industrial use lies less in modelling power than in data, validation and maintenance [[3], [4], [27]].

What does change is the set of tools for each stage of the lifecycle. Figure [20.1] places six developments on the stages they affect most. Two observations follow from the map. Most developments concentrate on the model, the stage that is already the best understood; and the stages where soft sensors fail most often in practice – operation and the data that feed it – are addressed mainly by the least spectacular developments: open architectures, MLOps, and better sampling and uncertainty methods. The rest of the chapter takes the developments in turn.

![Figure 20.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/20-trends.png)

Figure 20.1. Six developments that are changing soft sensing, and the stages of the lifecycle they affect most (filled) or partly (open). Most new modelling methods act on the model; the operational stages, where soft sensors usually fail, are served by architectures, MLOps and sampling design.

### 20.2 Pretrained models and the small-data problem

Foundation models are large models pretrained on broad data and adapted to many tasks [[146]]. For time series, several such models have appeared in quick succession. Chronos tokenises numerical series and trains language-model architectures on large collections of public and synthetic series [[147]]; TimesFM is a decoder-only model pretrained on a large corpus of real and synthetic series [[148]]; Moirai trains a single transformer on series of different frequencies and numbers of variables [[149]]. All three can forecast series they have never seen without task-specific training, which is new.

For soft sensors, two uses are plausible. The first is representation: features extracted by a pretrained model from process signals could replace hand-made window averages and reduce the number of laboratory results needed. The second is transfer: knowledge from many units, or from a simulator, could be carried to a new unit with few laboratory results – the classic setting of transfer learning [[150]], which in soft sensing appears as model transfer between similar units, between product grades, and between instruments in spectroscopy (chapter [17](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#spectroscopic-soft-sensors)). The challenge for both is the same, and it is not forecasting. A soft sensor maps inputs to a quality that the pretraining data never contained, its reference is a few hundred delayed laboratory values, and its validation must be time-ordered. How few laboratory results are enough is therefore the decisive question for any method that promises to reduce them. 

Example 20.1 How many laboratory results does a soft sensor need?

Task. Measure how the error of a column soft sensor on later data depends on the number of laboratory results it was trained on, for a knowledge-based sensor, a data-driven sensor with all candidates, and a flexible model.

What we compute. Training sets of 10 to 160 consecutive laboratory results are drawn twenty times each from the first 70 % of the development period; every model is tested on the last 30 % against the true composition, and the median error is reported.

```
P = compensate(dev.process)
KNOW = ["T_tray6_pc", "T_tray12_pc", "T_bottom_pc"]
ALL = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump"
] + KNOW
table = pss.prep.align_lab(P, lab, inputs=ALL)
truth = pss.prep.align_lab(P, lab, inputs=ALL, value_col="true").y
split = int(0.7 * len(table))  # last 30 % of the period is the test set
test, true_test = table.iloc[split:], truth.iloc[split:]
candidates = {
    "PLS, 3 compensated temperatures": (pss.models.PLSRegressor(n_components=2), KNOW),
    "PLS, all 14 candidates": (pss.models.PLSRegressor(), ALL),
    "random forest, all 14 candidates": (
        RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
        ALL,
    ),
}
rng = np.random.default_rng(0)
rows = 
for n in [10, 20, 40, 80, 160]:
    for rep in range(20):  # 20 random contiguous training blocks of n results
        start = rng.integers(0, split - n + 1)
        train = table.iloc[start : start + n]
        for name, (est, inp) in candidates.items():
            m = pss.models.logged(est).fit(train[inp], train.y)
            rows.append(
                (n, name, pss.validate.metrics(true_test, m.predict(test[inp]))["RMSE"])
            )
curve = (
    pd.DataFrame(rows, columns=["n", "model", "RMSE"])
    .groupby(["n", "model"])
    .RMSE.median()
    .unstack()
)
print(curve.round(3))

```

Example 20_outlook/plot_20_outlook:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/20_outlook/plot_20_outlook.ipynb)

![Figure 20.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/20_outlook/plot_20_outlook_1.png)

Figure 20.2. Error on later data of three soft sensors of the simulated column as a function of the number of consecutive laboratory results used for training (median of 20 draws, logarithmic axes). The knowledge-based sensor needs about 40 results; a sensor with all 14 candidate inputs needs four times as many to approach it; the random forest stays an order of magnitude worse.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/20_outlook/plot_20_outlook.ipynb)[Example `plot_20_outlook.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)

What we see. With ten laboratory results – about three days of sampling – the PLS sensor on the three pressure-compensated temperatures already reaches 0.056 mol %; with forty it reaches 0.026 and then levels off. The PLS sensor on all fourteen candidates needs 160 results to reach 0.030. The random forest improves steadily but is still at 0.22 with 160 results, because the test period lies partly outside the range of the training block (fig. [20.2]).

Lesson. Prior knowledge, encoded in the inputs and the target transformation, is worth more laboratory results than any amount of flexibility. A pretrained or transferred model has to beat this baseline – forty results and three well-chosen inputs – to be useful, and it has to do so under time-ordered validation.

### 20.3 Large language models and agents

Large language models enter soft sensor work in three roles. As assistants, they already change how sensors are built: they write data preparation and validation code, draft cards and reports, explain methods and review designs. The sample prompts of every chapter are written for this role, and this book was itself drafted with such an assistant under the direction of its authors. Their output must be checked like a junior colleague’s: code tested, numbers recomputed, references verified.

As models, language models are being explored for soft sensing itself. [[151]] proposed embedding textual process knowledge – descriptions of units, variables and their relations – with a large language model to build soft sensors for general industrial tasks. The idea addresses a real gap: process knowledge, which the chapters on inputs and hybrid models showed to be decisive, is usually written in text, not in equations. Whether such approaches are competitive with simpler models on real plant data, and how they can be validated, monitored and explained to operators, are open questions.

As agents, language models can act: query the historian, run an example script, compare a candidate with the production version, draft the release report and open a change request. Much of the lifecycle of chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) is a sequence of such well-defined steps, and automating them is attractive where many sensors must be maintained by few people. The release and approval steps, however, stay with people: an agent can prepare a release, but the owner of the sensor decides it (section [15.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#releasing-a-new-version)). The records of the lifecycle – cards, registry, monitoring logs – are what make agentic maintenance auditable.

### 20.4 Physics and interpretability

Physics-informed machine learning integrates differential equations, conservation laws and symmetries into learning [[62], [63]]. For soft sensors its value lies where the hybrid models of chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) already showed it: physics provides structure that holds outside the training data, and data provide what the physics does not know [[30]]. The melt index sensor showed the effect with a simple mixing filter, and ?? 20.1 showed how much a few physically motivated inputs save. Richer process models – reaction kinetics, column hydraulics, heat transfer in fouling exchangers – can be embedded in the same way. The practical challenges are the effort of writing the physics, the identifiability of its parameters from routine data and the maintenance of models with many parts; the constrained recursive estimation of chapter [6](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#recursive-and-constrained-estimation) is one answer to the second.

Kolmogorov–Arnold networks replace the fixed activation functions of neural networks by learnable univariate functions on the edges, which can be plotted and sometimes replaced by symbolic expressions [[53]]. For soft sensors this revives the idea of additive, inspectable models (section [4.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#additive-models)) with more flexibility; [[54]] compared them with deep networks for explainable industrial product quality prediction. Interpretable architectures matter because operators and engineers must trust a sensor and recognise when it is wrong (chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors)). Interpretability of the model, however, is no substitute for validation of its estimates: a readable model can still extrapolate badly.

### 20.5 Open architectures and the edge

The way soft sensors reach the plant is changing faster than the way they are built. For decades, a soft sensor had to be reimplemented in the proprietary environment of the distributed control system, which separated the data scientist’s model from the running sensor and invited training–serving skew (chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration)). Open architectures remove much of this gap. The NAMUR Open Architecture adds a monitoring and optimisation domain beside the core control system, with a secure, one-way path for process data [[8]]; OPC UA provides standard access to those data [[9]]; the Module Type Package describes modular plant units and their services [[10]]; and edge devices run Python next to the process. Our edge framework for soft sensors [[32]] and the open MLOps platform ObServML [[35]] show what this enables: the object that was validated in development is the object that runs in operation, with its monitoring and records.

Two consequences follow. Soft sensors become services of a plant module that can be versioned, monitored and replaced like other software, and the boundary between a soft sensor and the digital twin of a unit blurs: the same models estimate qualities, check analysers and evaluate energy performance (chapter [18](https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html#energy-monitoring-with-soft-sensors)). And because the monitoring domain is separated from the core control, a soft sensor can be introduced, tested in shadow mode and improved without touching the safety-critical control – a lower barrier for industrial adoption.

### 20.6 Industrialised MLOps and regulation

The largest change in the coming years is likely to be the least spectacular: soft sensors will be managed like other software. Registries, automated validation and release, monitoring dashboards and audit trails – the lifecycle of chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) – are becoming standard in industrial analytics platforms, pushed by the number of models in operation and by experience with advanced control, whose benefit erodes without systematic maintenance [[114]]. Regulation adds weight: the EU AI Act sets requirements for systems in its scope [[124], [125]], and ISO/IEC 42001 describes a management system for organisations that develop or use AI [[126]]. Most process soft sensors will not be high-risk systems, but the documentation, validation and monitoring habits that the regulations require are those of a well-run soft sensor programme. For the practitioner, these habits will increasingly be expected rather than optional.

### 20.7 Sampling design and uncertainty in operation

The laboratory is the most expensive input of a soft sensor and the least designed. Samples are usually taken on a fixed schedule set long before any soft sensor existed. Yet the laboratory has three jobs in the lifecycle – training data, validation reference and adaptation signal – and its value for the last depends directly on how often it samples. 

Example 20.2 How often should the laboratory sample?

Task. How does the laboratory sampling frequency limit the accuracy of the column soft sensor in four months of operation?

What we compute. The released sensor is replayed through the operation period with every laboratory result, every second, third, sixth and twelfth result – from three samples a day to one every four days – with and without the bias update; errors are measured against the true composition while the column runs.

```
sensor = pss.SoftSensor(
    pss.models.logged(pss.models.PLSRegressor()),
    ["T_tray6", "T_tray12", "T_bottom", "P_top"],
    window="30min",
).fit(dev.process, lab)
mask = ops.truth.running
rows = 
for every, label in [
    (1, "3 per day"),
    (2, "1.5 per day"),
    (3, "1 per day"),
    (6, "1 per 2 days"),
    (12, "1 per 4 days"),
]:
    sub = ops.lab.iloc[::every]
    for adapt in ["none", "bias"]:
        run = pss.simulate_operation(sensor, ops.process, sub, adapt=adapt)
        rows.append(
            (label, len(sub), adapt, run.score(ops.truth.C4_bottom, mask=mask)["RMSE"])
        )
sampling = pd.DataFrame(
    rows, columns=["laboratory sampling", "results", "adaptation", "RMSE"]
).pivot_table(
    index=["laboratory sampling", "results"],
    columns="adaptation",
    values="RMSE",
    sort=False,
)
sampling = sampling.rename(
    columns={"none": "RMSE, no adaptation", "bias": "RMSE, bias update"}
)
sampling = sampling[["RMSE, no adaptation", "RMSE, bias update"]]

```

Example 20_outlook/plot_20_outlook:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/20_outlook/plot_20_outlook.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/20_outlook/plot_20_outlook.ipynb)

Table 20.1. Error of the simulated column soft sensor over four months of operation for different laboratory sampling frequencies, without adaptation and with the bias update (RMSE against the true composition, mol %).

| laboratory sampling | results | RMSE, no adaptation | RMSE, bias update |
|---|---|---|---|
| 3 per day | 335 | 0.156 | 0.062 |
| 1.5 per day | 168 | 0.156 | 0.077 |
| 1 per day | 112 | 0.156 | 0.098 |
| 1 per 2 days | 56 | 0.156 | 0.113 |
| 1 per 4 days | 28 | 0.156 | 0.119 |

What we see. Without adaptation the error is 0.156 mol % whatever the laboratory does, because the results are not used. With the bias update and three samples a day it is 0.062; with one sample a day 0.098; with one every four days 0.119 (table [20.1]).

Lesson. The laboratory sampling frequency sets a floor under the accuracy of an adaptive soft sensor: two thirds of the benefit of adaptation remain with daily sampling, a quarter with sampling every four days. Sampling is therefore a design variable of the soft sensor, not a given. Sampling more often when the sensor is least certain – in transitions, outside the applicability domain, after a residual alarm – is a natural idea that the methods of chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation) make possible but that has hardly been studied for soft sensors.

A related problem is uncertainty in operation. Conformal prediction gives intervals with guaranteed coverage when the future resembles the calibration data [[95]], and the rolling intervals of chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) adapt to slow change. Under drift, laboratory error and adaptation, however, the coverage of the intervals is no longer guaranteed, as the coverage problems of chapter [16](https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html#product-quality-in-the-process-industries) showed. Intervals that remain calibrated while the sensor adapts, and that widen before an error rather than after it, would make soft sensors much safer to use in control.

### 20.8 Open questions

The developments of this chapter leave a set of research questions on which progress would change practice. Small data: how can prior knowledge, pretrained representations and data from similar units be combined so that a reliable sensor needs fewer laboratory results than the forty of ?? 20.1, and how can the saving be validated? Sampling design: when and where should laboratory samples be taken so that they are most informative for validation and adaptation? Uncertainty under drift: how can prediction intervals stay calibrated while the sensor adapts? Adaptation with diagnosis: how can an adaptive sensor tell a process change from an instrument fault automatically, instead of compensating the fault (section [14.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#when-adaptation-hides-a-fault))? Transfer: how can a sensor developed on one unit be carried to a similar unit, or a spectroscopic calibration to another instrument, with a minimum of new data? Benchmarks: which open, realistic benchmarks with known truth allow methods to be compared fairly, under time-ordered validation and with operating changes – the role the simulated plants of this book try to play (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases))?

The method in brief

Evaluating a new method for soft sensors.

1.
State which problem of the lifecycle it addresses: small data, nonlinearity, drift, interpretability, uncertainty, deployment, maintenance.

2.
Compare it with the simple baselines of this book – PLS on physically motivated inputs and targets, with a bias update – by forward chaining on data with known operating changes.

3.
Report the number of laboratory results it needs, its behaviour outside the training range and the calibration of its intervals.

4.
Check what it requires in operation: computation, monitoring, explanation, maintenance, documentation.

5.
Adopt it where it improves the lifecycle, not only the validation error.

Sample prompts for an AI assistant

- “Summarise the evidence, with references I can check, on time-series foundation models for soft sensor or process quality prediction tasks. Separate peer-reviewed results from preprints and mark what you are unsure of.”
- “Design a forward-chaining comparison of a pretrained time-series model and a log-PLS soft sensor on our data, including the alignment of laboratory results and the metrics I should report.”

Recent collections of work on learning-based soft sensing are a good entry point to the current literature [[19], [152]].

### 20.9 Summary

- The core facts of soft sensing – rare references, correlated drifting data, validation on later data, maintenance – do not change with new methods; most new methods act on the model, while soft sensors usually fail in operation.
- Foundation models and transfer learning promise to reduce the laboratory data a sensor needs; they must beat knowledge-based baselines that already need only a few dozen results.
- Large language models serve as assistants, candidate models and agents; their output must be checked, and release decisions stay with people.
- Physics-informed learning and interpretable networks continue the ideas of hybrid and additive models.
- Open control architectures and edge platforms let the validated object run in operation; MLOps practices and regulation make the lifecycle of this book the expected standard.
- The laboratory sampling frequency sets a floor under the accuracy of an adaptive sensor; sampling design and uncertainty under drift are open problems, together with diagnosis, transfer and benchmarks.

Next. This is the end of the main text. The appendices summarise the interface of pysoftsensor (chapter [A](https://complexsystemsintelligence.github.io/pysoftsensor/book/a-api-reference.html#api-reference)), list the example scripts (chapter [B](https://complexsystemsintelligence.github.io/pysoftsensor/book/b-the-example-gallery.html#the-example-gallery)), describe the simulated plants and public benchmarks (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)) and collect the mathematical background (chapter [D](https://complexsystemsintelligence.github.io/pysoftsensor/book/d-mathematical-summary.html#mathematical-summary)).

### Review questions



1.
Which stages of the lifecycle do most new modelling methods address, and where do soft sensors usually fail?

2.
Which problems of soft sensor development could pretrained models help with, and which not?

3.
What are the three roles of large language models in soft sensor work, and which decisions should stay with people?

4.
Why is physics-informed learning attractive for soft sensors, and what makes it hard in practice?

5.
How do open control architectures change the deployment of soft sensors?

6.
Why does the laboratory sampling frequency limit an adaptive soft sensor?

### Exercises



1.
Learning curves. Repeat ?? 20.1 with the training blocks taken from the summer specification only. How many results does each sensor need now?

2.
Targeted sampling. Modify ?? 20.2 so that the laboratory samples once a day, plus an extra sample whenever the applicability domain flags the inputs. Compare the error and the number of samples with fixed sampling.

3.
Baseline comparison. Choose a recent paper proposing a new soft sensor method and check whether it is compared with a well-tuned linear baseline under forward-chaining validation.

4.
A research proposal. Pick one of the open questions and write a one-page research plan: hypothesis, data, method, validation and expected contribution.
