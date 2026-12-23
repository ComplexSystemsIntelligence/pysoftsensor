# 1 Soft Sensors: Closing the Measurement Gap

> Every production plant has quantities that matter most and are measured worst. The composition of a product, the melt index of a polymer, the concentration of an impurity or the activity of a catalyst decide whether the product…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html

## Chapter 1
Soft Sensors: Closing the Measurement Gap

Every production plant has quantities that matter most and are measured worst. The composition of a product, the melt index of a polymer, the concentration of an impurity or the activity of a catalyst decide whether the product can be sold, yet they are measured a few times a day in a laboratory, or by analysers that are expensive and often out of service. Between two such measurements, the people who run the plant steer by temperatures, pressures and flows that the control system records every second. This chapter tells how this measurement gap arises, what it costs, and how a soft sensor – a model that turns the routine measurements into a continuous estimate of the quantity that matters – closes it. It describes the roles soft sensors play in industry, the types of models they are built on, how they are built into the automation systems of real plants, and the lifecycle that the rest of the book follows. It ends with a first, deliberately naive soft sensor whose shortcomings set the agenda for the following chapters.

By the end of the chapter, the reader will be able to explain the measurement gap and its economic consequences; recognise a soft sensor problem; distinguish first-principles, data-driven and hybrid soft sensors and their static and dynamic forms; describe where a soft sensor runs in a plant’s automation architecture and which interfaces it uses; describe the stages of the soft sensor lifecycle; and explain why a good fit on historical data is not yet a good soft sensor.

| Lifecycle stage | Purpose: deciding whether a soft sensor is the right answer |
|---|---|
| Good practice asks | A defined measurement task with a named user, a required accuracy and a known value. |
| Question | What should be estimated, for whom, how often and how well? |
| Input | The quality variable, its current measurements and how they are used. |
| Result | A purpose statement and a first, honest baseline model. |

### 1.1 A soft sensor everybody knows

Before we enter a plant, consider a device most readers carry with them: the range display of a car. No instrument measures how many kilometres a car can still drive. The car measures something else – the fuel level in the tank, with a float sensor that is disturbed by every bend and every bump, and the distance driven – and a small program combines the two with a model: the remaining range is the fuel left divided by the recent consumption per kilometre. The display is a soft sensor. It estimates a quantity that cannot be measured directly from quantities that can, it depends on a model whose assumptions are only approximately true (the consumption of the next hundred kilometres will resemble that of the last hundred), and it has to decide how much of the past to trust. 

Example 1.1 The range display of a car

Task. Estimate the remaining range of a car with a 50-litre tank along a 600 km trip on a motorway, through a city and on country roads, from a noisy fuel gauge read once per kilometre.

What we compute. The consumption is estimated as the slope of a straight line fitted to the gauge readings over the last stretch of road, the current fuel level as the fitted line’s value now; the range is their ratio. We compare a short memory (the last 20 km) with a long one (the last 100 km). The data are simulated, so the true range is known.

```
rng = np.random.default_rng(1)
km = np.arange(0, 600, 1.0)  # one reading per kilometre
road = np.where(km < 200, 5.5, np.where(km < 380, 8.5, 6.5))  # motorway, city, country
consumption = road * rng.lognormal(0, 0.15, km.size) / 100  # true litres per km
fuel = 50 - np.cumsum(consumption)  # true fuel in the tank
gauge = np.round(fuel + rng.normal(0, 0.4, km.size), 1)  # what the sensor reports


def range_display(gauge, window_km):
    """Remaining range = smoothed fuel / consumption, both fitted over the last window."""
    g, d = pd.Series(gauge), pd.Series(km)
    slope = (
        g.rolling(window_km).cov(d) / d.rolling(window_km).var()
    )  # litres per km (< 0)
    level = (
        g.rolling(window_km).mean() + slope * (window_km - 1) / 2
    )  # fuel now, smoothed
    return (level / -slope).where(slope < 0)


true_range = fuel / pd.Series(road / 100)  # at the current road type
short, long_ = range_display(gauge, 20), range_display(gauge, 100)

```

Example 01_introduction/plot_01_introduction:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/01_introduction/plot_01_introduction.ipynb)

![Figure 1.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/01_introduction/plot_01_introduction_1.png)

Figure 1.1. The range display of a car as a soft sensor (simulated trip). Top: the true fuel in the tank and the noisy gauge readings. Bottom: the true remaining range and two estimates; grey lines mark the change from motorway to city at 200 km and to country roads at 380 km. The short memory follows the road quickly but amplifies the gauge noise; the long memory is calm but lags behind the change at 200 km.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/01_introduction/plot_01_introduction.ipynb)[Example `plot_01_introduction.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)

What we see. With a 20 km memory the estimate swings by hundreds of kilometres, because the fuel used over 20 km is not much larger than the noise of the gauge; its mean absolute error over the trip is 122 km. The 100 km memory gives a smooth and much more accurate estimate (39 km), but after entering the city at 200 km it keeps promising the motorway range for a while.

Lesson. Every soft sensor balances two errors: noise, when it relies on too little data, and lag, when it relies on old data that no longer describe the present. The model – here a straight line and a ratio – matters, but so do the memory and the quality of the measurements. All of these return, in an industrial setting, in the chapters of this book.

Two features of the example deserve attention because they recur in every industrial application. First, the true range was available only because the trip was simulated. In a real car – and in a real plant – the quantity we estimate is never known exactly; we judge the soft sensor against occasional, imperfect references, like a full tank at the next fuel station. Second, the best memory depends on the situation: a long memory is right on a long motorway journey and wrong when the driving changes. A soft sensor that is to work for years must be able to detect such changes and adapt to them.

### 1.2 The measurement gap in industry

A modern process plant is measured densely. Its control system records hundreds or thousands of signals – temperatures, pressures, flows, levels, valve positions, motor currents – every second or every few seconds and keeps them for years in a process historian. These measurements are cheap, reliable and fast, because the instruments that produce them are simple and robust: a thermocouple, a pressure transmitter, an orifice plate. They are the senses of the control system, and they serve it well.

What the customer pays for, however, is rarely a temperature. The value of a distillation product depends on its composition, that of a polymer on its melt index, density or molecular weight distribution, that of a fermentation on the titre of the product. Such quality variables are measured in one of two ways, both of them slow or expensive (fig. [1.2]).

Laboratory analysis. An operator takes a sample, carries it to the laboratory, where it waits for the analyst, is analysed and its result is entered into the laboratory information management system (LIMS). Typical plants sample a few times per shift or per day, and the result arrives one to several hours after the sample was taken. Laboratory methods are usually accurate and are the legal reference for product certificates, but every step adds a chance of error: a sample taken at the wrong time or point, a mislabelled bottle, a contaminated vessel, a mistyped number. The laboratory is the primary test method, but it is neither fast nor infallible.

Online analysers. Gas chromatographs, near-infrared and Raman spectrometers, viscometers and other process analysers measure quality directly in the process stream, every few minutes. They close much of the time gap, but they are among the most expensive instruments of a plant to buy, to house and to maintain; they need carrier gases, sample conditioning systems and regular calibration against the laboratory, they drift between calibrations, and they are out of service far more often than a thermocouple. Many plants cannot justify an analyser for every quality variable, and those that have one need a fallback when it fails.

![Figure 1.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/01-measurement-gap.png)

Figure 1.2. The measurement gap. Routine measurements are available every few minutes; laboratory results are rare and arrive hours after sampling; the online analyser is frequent but fails and drifts. A soft sensor provides a continuous estimate with its uncertainty, which the laboratory results check and update.

Between two quality measurements the operator steers by the routine signals, using experience of how they relate to quality. How much does the gap cost? Its first consequence is simply that the plant does not know its own state. The next example measures how quickly the information carried by a laboratory result ages. 

Example 1.2 How old is the information about quality?

Task. In a debutanizer – a distillation column that removes butane from gasoline – the butane content of the bottom product is measured three times a day in the laboratory and four times an hour by a gas chromatograph. How wrong is the operator’s picture of the current butane content if it rests on the last reported result?

What we compute. We use the simulated column of this book (section [1.8]), whose true composition is known at every minute. For every minute we take the last laboratory result that had been reported by then, measure its distance from the true composition, and group the errors by the age of the sample.

```
truth = column.truth.C4_bottom.where(column.truth.running)
reported = (
    column.lab.drop_duplicates("result_time")
    .set_index("result_time")
    .sort_index()
)
last_value = reported.value.reindex(truth.index, method="pad")
sampled_at = pd.Series(reported.sample_time.to_numpy(), index=reported.index).reindex(
    truth.index, method="pad"
)
age_h = (truth.index - pd.DatetimeIndex(sampled_at)) / pd.Timedelta("1h")
error = (last_value - truth).abs()
by_age = error.groupby(pd.cut(age_h, [0, 4, 8, 12, 16, 24])).mean()
gc_error = (column.analyser.value.reindex(truth.index, method="pad") - truth).abs()

```

Example 01_introduction/plot_01_introduction:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/01_introduction/plot_01_introduction.ipynb)

![Figure 1.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/01_introduction/plot_01_introduction_3.png)

Figure 1.3. The age of the information about quality in the simulated debutanizer: the mean absolute error of the last reported laboratory result as a function of the time since its sample was taken, and the mean error of the last analyser reading. A result that is already four hours old when it arrives grows less informative with every hour that follows.

What we see. A laboratory result is never fresh: it reaches the operator hours after the sample, and its mean absolute error relative to the present composition grows from 0.12 mol % for samples less than four hours old to 0.22 mol % after sixteen hours. The last analyser reading is three times better on average (0.05 mol %), but only while the analyser works and is calibrated.

Lesson. The value of a quality measurement decays with its age. A continuous estimate – if it is good – is worth more than an accurate measurement that arrives late.

What the plant does with poor information is where the money goes. A product with a specification limit – at most a given butane content in gasoline, at least a given purity of a polymer grade – is not run at the limit but at a safe distance from it, and the distance grows with the uncertainty about the current quality. The difference between the actual quality and the limit is giveaway: valuable components sold at the price of cheaper ones, energy spent on a separation sharper than required, throughput lost. When the uncertainty is too large, the plant also produces off-specification material, especially in transients such as grade changes, start-ups and disturbances. And a quality variable that is known only every eight hours cannot be controlled automatically at all; it can only be corrected, too late, by hand. The economics of closing the gap are developed in section [15.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#where-the-value-comes-from); for now it is enough to see that the measurement gap is not a technicality but a direct cost of production.

### 1.3 What a soft sensor is

A soft sensor – also called an inferential sensor, virtual sensor or virtual analyser – is a model that estimates a variable that is difficult, expensive, rare or slow to measure from variables that are measured continuously [[3], [14]]. The word soft refers to the fact that the sensor is software; the word sensor is a commitment. A soft sensor is used like a measurement – displayed to operators, archived in the historian, used in control loops – and it has to be engineered, validated and maintained like one: it needs a data sheet, a known range of validity, a calibration procedure and someone responsible for it.

The idea is older than the name. [[1]] formulated inferential control, the control of an unmeasured product quality through an estimator built from secondary measurements. [[15]] showed that the product compositions of a distillation column can be estimated from several tray temperatures, and [[16]] that partial least squares (PLS) regression builds such estimators from the collinear data of a plant. [[2]] used the term soft-sensors for process estimation and inferential control, and the books and reviews of the following decades established the field [[3], [5], [14], [17], [18]]. A recent survey of machine learning in the process industries found soft sensing to be the most widespread industrial application of statistical and machine learning methods [[4]]. Recent books treat the methods [[19]] and their place among machine learning methods for process systems [[20]].

### 1.4 What soft sensors are used for

The requirements a soft sensor must meet depend on what it is used for. [[14]] orders the uses from the simplest to the most demanding, and the order is still useful because each step adds a responsibility.

1.
Filling the gaps between laboratory results. The estimate is displayed to operators and archived; decisions remain with people. The soft sensor must show trends correctly and early. This is the most common role and the entry point of most projects.

2.
Back-up of an online analyser. When the analyser fails or is calibrated, the soft sensor takes over; when both are available, their disagreement is a diagnostic signal. The soft sensor must work exactly when the process may be in an unusual state – which is often why the analyser failed.

3.
Replacement of an analyser. An analyser that is too expensive, too slow or impossible to install is replaced by a model validated against the laboratory. The soft sensor becomes the only continuous measurement and must carry a documented accuracy.

4.
Inferential control. The estimate is the controlled variable of a control loop or an input of a model predictive controller. Errors of the soft sensor become errors of the product, and the dynamics of the estimate affect the stability of the loop. Long-term industrial experience shows both the benefit and the maintenance burden of such applications [[21]].

5.
What-if analysis and sensor validation. The model predicts the effect of changes or checks other instruments; a large deviation between a physical sensor and its soft counterpart points to a fault [[22]].

Digitalisation has added further uses. Soft sensors are building blocks of digital twins, where they estimate unmeasured states of a process model in real time. The energy target of a unit – the energy a well-run unit would need in the current conditions – is a soft sensor of a quantity no meter can measure (chapter [18](https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html#energy-monitoring-with-soft-sensors)). And the idea has spread beyond process plants: activity times on assembly lines [[23]], the operating state of machine tools from a retrofitted vibration sensor [[24]] and road quality from vehicle vibrations [[25]] are estimated in the same way, with an expert’s assessment or a rare reference measurement in the role of the laboratory (chapter [19](https://complexsystemsintelligence.github.io/pysoftsensor/book/19-manufacturing-and-beyond.html#manufacturing-and-beyond)).

### 1.5 Types of soft sensors

Soft sensors are classified first by the knowledge they are built from (fig. [1.4]).

![Figure 1.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/01-types.png)

Figure 1.4. Three kinds of soft sensors. A first-principles model computes the estimate from balances and kinetics; a data-driven model learns the relation from historical data; a hybrid model combines the two, either serially – a data-driven model supplies an unknown parameter of a physical model – or in parallel – a data-driven model learns the error of the physical model.

First-principles (model-driven) soft sensors use mass, energy and momentum balances, thermodynamics and kinetics. The classical form is a state observer – a Luenberger observer or a Kalman filter – that runs a dynamic process model in parallel with the plant and corrects its states with the available measurements. First-principles models extrapolate well and their parameters have physical meaning, but they are expensive to build, they need parameters that are themselves uncertain – kinetic constants, heat transfer coefficients, the activity of a catalyst – and they are often developed for the design of a plant rather than for its everyday, imperfect operation [[3]].

Data-driven soft sensors learn the relation between the inputs and the target from historical data. Linear latent-variable methods – principal component regression and partial least squares – dominate industrial practice, because the measurements of a plant are strongly correlated with each other [[16], [26]]. Nonlinear regression methods – neural networks, kernel methods, Gaussian processes, tree ensembles – and local learning methods are used where the relations are markedly nonlinear or the process runs in several regimes [[17], [27]]. Data-driven models are quick to build, but they know only the conditions they have seen.

Hybrid (grey-box, semi-mechanistic) soft sensors combine the two: a simplified physical structure carries what is known with certainty – conservation laws, the form of a kinetic expression, the mixing behaviour of a reactor – and data-driven components estimate what is not known [[28], [29], [30]]. Two arrangements are common. In a serial hybrid model the data-driven part supplies a parameter that the physical model needs but that cannot be computed from first principles, for example a reaction rate as a function of temperature and composition. In a parallel hybrid model the physical model makes the prediction and a data-driven model learns its systematic error. A concrete example from our own work is the melt index of a polyethylene reactor [[31]]: the polymer leaving the reactor is a mixture of everything produced during the last hours, which a simple mixing (residence-time) model describes exactly, while the melt index of the polymer produced at each moment depends on the gas composition and temperature through a correlation whose coefficients are fitted to data. The physical part brings the dynamics of grade transitions, which a purely data-driven model would have to learn from few examples; the data-driven part brings the catalyst-dependent kinetics, which nobody can write down exactly. chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) develops this sensor in full.

A second classification concerns time. Static soft sensors map the current, or suitably averaged, inputs to the current target; dynamic soft sensors use the input history as well, because the target responds to the inputs with delays and time constants. Whether a static model suffices depends on the ratio of the process dynamics to the sampling interval of the target: with laboratory samples every eight hours and a process time constant of half an hour, a static model on averaged inputs is often enough; with an analyser every few minutes, dynamics matter. A third distinction is the kind of target: most soft sensors estimate a continuous quantity, but a soft sensor can also estimate a class – the operating state of a machine (section [19.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/19-manufacturing-and-beyond.html#machine-states-from-a-retrofitted-vibration-sensor)) – or a reference value such as an energy target.

### 1.6 How soft sensors are built into a plant

A soft sensor is useful only if its estimate reaches the people and systems that act on it, at the right time and with a known quality. Where it runs, and how it talks to the rest of the plant, is therefore part of its design (fig. [1.5]).

![Figure 1.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/01-implementation.png)

Figure 1.5. Where a soft sensor runs. The core process control – instruments, control system, advanced control, historian and operator screens – runs the plant. The soft sensor belongs to the monitoring and optimisation side: it reads process data and laboratory results through standard interfaces, runs its model on an edge device or a server, and writes its estimate back as a tag that operators and the advanced controller can use.

The automation of a process plant is traditionally drawn as a pyramid: field instruments at the bottom, the distributed control system (DCS) with its control loops above them, advanced process control and the historian above that, and the business systems at the top. Soft sensors have lived at several levels of this pyramid. The simplest are calculation blocks inside the DCS – a few lines that combine temperatures and pressures into a compensated temperature or a simple regression. Commercial advanced process control packages contain soft sensor modules that build PLS or neural network models from historian data and serve them to the model predictive controller (section [12.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-architectures)). Historian platforms offer calculation engines in which models run next to the data.

The NAMUR Open Architecture, the reference architecture that the user association of process automation published in 2020, gives this picture a clearer shape [[8]]. It separates the core process control – everything that must run the plant safely and deterministically, even if all other systems fail – from a monitoring and optimisation domain that receives the data of the plant through a secure second channel and returns results without interfering with the core. A soft sensor used for display, monitoring or analyser back-up belongs naturally to the second domain: it can be developed, updated and replaced with the speed and the tools of information technology, while the control system keeps its certified, slowly changing software. Only when its estimate is used in a control loop does it enter the core, and then with the testing and change management that the core requires.

The interfaces have become standard as well. OPC Unified Architecture (OPC UA), standardised as IEC 62541, gives vendor-independent, secure access to the tags of control systems and historians [[9]]; message brokers such as MQTT carry data to edge devices and cloud services; and the modular plant concept of the Module Type Package describes the functions and interfaces of process modules so that they can be integrated into an orchestration layer without custom engineering [[10]]. In practice this means that a soft sensor written in Python can read the data it needs, publish its estimate and its uncertainty as ordinary tags, and run on an industrial edge computer next to the instruments or on a server in the plant’s network. This is the reason why this book is written around an open Python package. The methods it describes are not only to be understood; they can be implemented, tested on the plant’s own data and built into its automation systems with the same tools. chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration) follows this path to the plant in detail, including an edge framework that we developed and run with an industrial partner [[32]].

### 1.7 The lifecycle of a soft sensor

Most of the literature on soft sensors is about the model. Most of the effort in industrial practice is not. The survey of soft sensor development in the process industry by [[3]] found that the characteristic problems of process data – missing values, outliers, drift, collinearity, different sampling rates and delays – and the maintenance of the models consume far more time than the choice of the regression method. The machine learning community reached the same conclusion for machine learning systems in general: the “hidden technical debt” of data dependencies, configuration and monitoring dwarfs the model code [[33]], and MLOps – machine learning operations – has emerged as the discipline that manages it [[34]].

This book follows the lifecycle of fig. [1.6], an adaptation of the CRISP-ML(Q) process model [[7]] to soft sensors. CRISP-ML(Q) extends the classic CRISP-DM process of data mining with quality assurance at every stage and with the monitoring and maintenance of the deployed model. A soft sensor project walks through it as follows.

![Figure 1.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/01-lifecycle.png)

Figure 1.6. The lifecycle of a soft sensor followed in this book. Development (Parts II and III) ends with a release check; in operation (Part IV), monitoring compares the estimate with laboratory results and with the conditions the model was trained on, and adaptation ranges from a bias update to retraining.

Purpose. The project starts with a question, not with data: what is to be estimated, for whom, how often, how accurately, and what is it worth? A soft sensor that fills the gaps between laboratory results for operators needs a different accuracy and reliability than one that closes a control loop. Data. The historian, the laboratory and the analysers are explored, cleaned and aligned in time; every laboratory result is matched with the process state of its sample (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table)). Model and inputs. A model family is chosen – data-driven, first-principles or hybrid, static or dynamic – and its inputs are selected (chapters 4 to 7). Validation. The model is tested on data it has not seen, in time order, against the error of the laboratory itself, and its uncertainty is quantified (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)). A release check separates development from operation: a soft sensor is released only with a completed soft sensor card, a data sheet stating its purpose, inputs, valid range, accuracy, monitoring rules and responsible owner. In operation, the sensor is deployed into the automation system (chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration)), monitored – its residuals against new laboratory results, its inputs against the conditions it was trained on (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)) – and adapted: a small bias is corrected online, a lasting change triggers retraining (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)), and a sensor that can no longer be maintained is retired with documentation. Three features make this lifecycle specific to soft sensors: the laboratory is part of the loop as a rare, delayed and occasionally wrong reference; development and operation are separated by an explicit release; and adaptation has levels. chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) shows how the lifecycle is organised, with its roles and records.

### 1.8 A first soft sensor – and why it is not enough

How far does the obvious approach take us? To answer the question, and to introduce the kind of data the book works with, we build a first soft sensor for the debutanizer of ?? 1.2.

The data come from a simulated plant, the Pannon Column, generated by the companion package. All plants called “Pannon” in this book are simulations, built to resemble published industrial applications but not copies of any real plant. We use simulations for one reason: a real plant never reveals the true value of its quality variable between laboratory samples, and without it we can never tell whether an apparent error belongs to the model or to the laboratory. The simulators return, besides the data a plant engineer would see – the historian, the laboratory table, the analyser readings – the true quality at every time step and a list of the faults and changes planted in the data. Real industrial applications, from our own projects and from the literature, are discussed throughout the book alongside the simulated examples; chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases) documents the simulators.

![Figure 1.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/01-column.png)

Figure 1.7. The Pannon Column debutanizer (simulated) with its measured tags. The tray-6 temperature controller manipulates the reboiler duty; the butane content of the bottom product is measured three times a day in the laboratory and four times an hour by a gas chromatograph.

The debutanizer separates a light naphtha feed into liquefied petroleum gas, taken off at the top, and stabilised gasoline, taken from the bottom (fig. [1.7]). The quality variable is the butane content of the bottom product, which must stay below a specification that is stricter in summer than in winter. A temperature controller holds the temperature of tray 6 by adjusting the heat duty of the reboiler. Because the tray temperature also depends on the unmeasured feed composition and on the column pressure, holding the temperature does not hold the composition – the classic motivation for a soft sensor [[14], [15]].

```
column = pss.datasets.make_column()  # eight months of a simulated debutanizer
print(column)
print(column.tags())

```

Example 01_introduction/plot_01_introduction:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/01_introduction/plot_01_introduction.ipynb)

![Figure 1.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/01_introduction/plot_01_introduction_2.png)

Figure 1.8. Two weeks of the simulated Pannon Column. Top: the true butane content, the laboratory results at their sampling times and the gas chromatograph readings. Bottom: the bottom and tray-6 temperatures; the controller keeps the tray-6 temperature near its set point while the bottom temperature mirrors the composition.

fig. [1.8] shows two weeks of operation. The bottom temperature follows the butane content in mirror image – a higher butane content lowers the boiling point of the bottom mixture – while the controlled tray-6 temperature hardly moves. The laboratory results scatter around the true composition; the analyser is frequent but has a gap. 

Example 1.3 A first soft sensor for the column

Task. Build a soft sensor for the butane content from the four temperatures and the pressure of the column, using the first four months of data, and judge how well it works.

What we compute. Every laboratory result is matched with the 30-minute average of the inputs before its sampling time, and a PLS model is fitted to the 349 pairs. We judge the model in three ways: by random five-fold cross-validation, the usual way of judging a regression model; by time-ordered cross-validation, which always trains on the past and tests on the future; and by running it, unchanged, over the following four months of operation, where the simulator gives the true composition.

```
dev, ops = column.split("2026-05-01")  # develop on four months, operate four
inputs = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
table = pss.prep.align_lab(dev.process, dev.lab, window="30min", inputs=inputs)
model = pss.models.PLSRegressor().fit(table[inputs], table.y)
print(f"{len(table)} laboratory samples, {model.n_components_} latent variables")

```

Example 01_introduction/plot_01_introduction:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/01_introduction/plot_01_introduction.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/01_introduction/plot_01_introduction.ipynb)

Table 1.1. The same PLS soft sensor judged in three ways: random five-fold and time-ordered cross-validation on the development data (against laboratory results), and the error against the true composition in each month of operation. RMSE and bias in mol %.

|  | RMSE | bias | R2 |
|---|---|---|---|
| random 5-fold cross-validation (lab) | 0.288 | -0.001 | 0.704 |
| time-ordered cross-validation (lab) | 0.375 | -0.054 | 0.526 |
| operation, month 1 (truth) | 0.085 | -0.03 | 0.88 |
| operation, month 2 (truth) | 0.049 | -0.03 | 0.857 |
| operation, month 3 (truth) | 0.213 | -0.132 | 0.886 |
| operation, month 4 (truth) | 0.266 | -0.21 | -0.112 |

What we see. The numbers describe the same model, but they differ because they answer different questions (table [1.1]). Random cross-validation reports an RMSE of 0.29 mol %, time-ordered cross-validation 0.38 mol %. In operation, against the truth, the sensor starts much better than both suggest – 0.09 and 0.05 mol % in the first two months – because the laboratory error no longer inflates the comparison; but then its bias grows from −0.03 to −0.21 mol %, and in the fourth month it explains nothing of the variation of the composition.

Lesson. Random cross-validation is optimistic, because it mixes past and future and lets neighbouring, strongly correlated samples appear in both training and test sets. Validation against the laboratory is blurred by the laboratory’s own error. And no validation on historical data foresees the changes of operation: the feed changes, the reboiler fouls, a thermocouple drifts, and nothing in the model can correct it.

The rest of the book is about closing these gaps: careful data preparation (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table)), model structures and inputs that carry physical meaning (chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning), chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models), chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs)), honest validation and uncertainty (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)), and, above all, monitoring and adaptation in operation (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation), chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)). Before that, chapter [2](https://complexsystemsintelligence.github.io/pysoftsensor/book/02-the-pysoftsensor-toolbox-and-the.html#the-pysoftsensor-toolbox-and-the-lifecycle) introduces the Python package with which all of it is done.

Sample prompts for an AI assistant

- “I am considering a soft sensor for [quality variable] in a [unit]. List the questions I should answer about the purpose, required accuracy, value and available data before choosing a model. Mark the points where you are unsure, and do not cite sources you cannot name precisely.”
- “Here is the tag list of our historian export [paste]. Which tags are likely to carry information about [target], and which are controller outputs or set points that could mislead a data-driven model? Explain your reasoning for each.”

### 1.9 Summary

- Quality variables are measured rarely, late or expensively; routine process measurements are frequent and cheap. The information carried by a quality measurement ages quickly, and the uncertainty costs giveaway, off-specification product and lost control.
- A soft sensor is a model that estimates the quality variable continuously from routine measurements; it is used, and must be engineered, like a measurement.
- Soft sensors fill gaps between laboratory results, back up or replace analysers, close control loops and support what-if analysis; the requirements grow with the role.
- They are first-principles, data-driven or hybrid, static or dynamic. Hybrid models combine a physical structure with data-driven parts, serially or in parallel.
- In a modern plant a soft sensor typically runs in the monitoring and optimisation domain, reads data through standard interfaces such as OPC UA and writes its estimate back as a tag; Python makes such implementations straightforward.
- Most of the effort lies outside the model: data, validation, monitoring and maintenance. The book follows a lifecycle adapted from CRISP-ML(Q).
- Random cross-validation overstates the accuracy of a soft sensor; time-ordered validation and, ultimately, operation tell the truth.

Next. chapter [2](https://complexsystemsintelligence.github.io/pysoftsensor/book/02-the-pysoftsensor-toolbox-and-the.html#the-pysoftsensor-toolbox-and-the-lifecycle) introduces the pysoftsensor package: how it is built, how its parts follow the lifecycle, and how a soft sensor written with it reaches the automation system of a plant.

### Review questions



1.
Why are product quality variables usually measured less often than temperatures or flows?

2.
What is giveaway, and why does it grow with the uncertainty about product quality?

3.
Name the five roles of soft sensors described by Fortuna et al. How do the requirements change from the first to the fourth?

4.
What are the strengths and weaknesses of first-principles and of data-driven soft sensors? What does a serial and what does a parallel hybrid model take from each?

5.
Why does the NAMUR Open Architecture separate core process control from monitoring and optimisation, and where does a soft sensor belong?

6.
Why does holding the tray-6 temperature of the column constant not hold the bottom composition constant?

7.
Why does random K-fold cross-validation give an optimistic estimate of a soft sensor’s error?

### Exercises



1.
Memory of the range display. Repeat ?? 1.1 with memories of 10, 50 and 200 km and plot the mean absolute error against the memory. Where is the optimum, and why does it move if the gauge noise is halved?

2.
Explore the column. Plot the full eight months of the true butane content, the laboratory results and the analyser readings, and shade the planted events (column.events, pss.plotting.shade_events). Which events can you recognise in the data without the list?

3.
Laboratory versus truth. Compute the difference between the laboratory results and the true composition at the sampling times. Estimate the repeatability of the laboratory. Which results are gross errors?

4.
Inputs of the first sensor. Repeat ?? 1.3 with all historian tags as inputs. Does random cross-validation improve? Does the error in operation? Explain the difference.
