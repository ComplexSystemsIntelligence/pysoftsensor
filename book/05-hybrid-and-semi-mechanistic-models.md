# 5 Hybrid and Semi-Mechanistic Models

> Purely data-driven soft sensors know only the conditions they have seen; first-principles models are expensive and need parameters that are themselves uncertain.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html

## Chapter 5
Hybrid and Semi-Mechanistic Models

Purely data-driven soft sensors know only the conditions they have seen; first-principles models are expensive and need parameters that are themselves uncertain. Hybrid models combine the two: physics provides the structure that holds everywhere, data provide the parameters and the corrections. This chapter introduces the main hybrid structures, develops a semi-mechanistic soft sensor for the melt index of a simulated polyethylene reactor – where physics turns three recipe variables into inputs that a linear model can use, and the fitted coefficients become kinetic parameters – and connects hybrid soft sensors with state estimation and physics-informed machine learning.

By the end of the chapter, the reader will be able to distinguish parallel, serial and semi-mechanistic hybrid structures; derive the residence-time mixing model of a well-mixed reactor and use it as a feature transformation; fit a hybrid soft sensor whose parameters have physical meaning; compare hybrid and data-driven soft sensors in extrapolation and in operation; and place hybrid soft sensors in the context of state observers and physics-informed learning.

| Lifecycle stage | Model development: process knowledge |
|---|---|
| Good practice asks | Physical consistency, extrapolation where the data are sparse. |
| Question | Which parts of the process are known from first principles, and which must be learned? |
| Input | Balances, kinetics or residence-time models; plant data. |
| Result | A hybrid or semi-mechanistic model and its comparison with black-box models. |

### 5.1 Why hybrid models

Every process engineer knows more about a process than its data show: mass and energy balances, the form of a rate expression, the mixing behaviour of a vessel, the direction of an effect. A purely data-driven model ignores this knowledge and has to rediscover it from a few hundred laboratory results – which it can do only within the conditions the results cover. A full first-principles model uses the knowledge but also needs everything that is not known: kinetic constants, catalyst activity, heat transfer coefficients, impurities. Hybrid (grey-box, semi-parametric) models take what is certain from physics and what is uncertain from data [[28], [29], [30]].

Three structures cover most applications (fig. [5.1]):

- Parallel. A first-principles model f(𝐱) makes a prediction; a data-driven model g(𝐱) learns its residual, ŷ=f(𝐱)+g(𝐱) (or multiplicatively, or in logarithms). The physics carries the extrapolation, the data correct its systematic errors.
- Serial. A data-driven model estimates the uncertain parameters 𝜃 of a first-principles model, ŷ=f(𝐱;g(𝐱)) – for example a neural network that estimates a reaction rate inside balance equations [[28]].
- Semi-mechanistic. Physics transforms the inputs, 𝛟(𝐱), and a simple – often linear – model is fitted on the transformed inputs. When the structure is right, the fitted coefficients are physical parameters.

![Figure 5.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/06-structures.png)

Figure 5.1. Three hybrid model structures. (a) A data-driven model corrects a first-principles model; (b) a data-driven model provides the parameters of a first-principles model; (c) physics transforms the inputs and a simple model estimates the parameters.

### 5.2 The melt index of a polyethylene reactor

The melt index (MI) – the mass of polymer extruded through a standard die in ten minutes under a standard load – is the main quality specification of polyethylene grades and is inversely related to the molecular weight. In a gas-phase fluidised-bed reactor it is controlled through the hydrogen/ethylene ratio (hydrogen terminates chains), the comonomer ratio and the bed temperature, and measured in the laboratory every few hours. [[59]] developed a soft sensor for an industrial reactor whose structure we follow. Figure [5.2] shows the simulated reactor used in this book with its measurements.

![Figure 5.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/05-reactor.png)

Figure 5.2. The simulated gas-phase polyethylene reactor with its measured tags. Ethylene, hydrogen and comonomer enter with the recycle gas, whose composition is measured by a gas analyser; the bed temperature, the bed mass and the production rate are measured continuously; the melt index of the product is measured in the laboratory every four hours.

Instantaneous melt index. The polymer produced at time t has a melt index that depends on the current conditions through a log-linear kinetic relation:

| ln⁡MIi(t)=a0+a1ln⁡[H2][C2]+a2[C4][C2]+a3(T−T0), | (5.1) |
|---|---|

where the constants depend on the catalyst and drift with its activity.

Mixing in the bed. The fluidised bed is well mixed. The product leaving the reactor is a mixture of polymer produced over the last hours, with a residence time τ=Mbed∕Fprod (bed mass over production rate). For a perfectly mixed vessel, the logarithm of the melt index of the bed (to a good approximation for the usual mixing rules) obeys a first-order equation:

| τ(t)dln⁡MI(t)dt=ln⁡MIi(t)−ln⁡MI(t). | (5.2) |
|---|---|

Equations eq. ([5.1]) and eq. ([5.2]) are the semi-mechanistic structure: a known dynamic filter with a time-varying, measured time constant, applied to a kinetic expression whose form is known but whose constants are not. The effect of catalyst activity on the operation of an industrial polymerisation reactor was studied by [[60]]. The polymer reactor simulator of the package follows this structure, with a slow decline of catalyst activity and a catalyst batch change that shifts the constants (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)).

### 5.3 A semi-mechanistic soft sensor

Because the mixing filter eq. ([5.2]) is linear in ln⁡MI, it can be applied to each term of eq. ([5.1]) separately. Filtering each recipe variable with the measured residence time,

| τϕ˙j=uj−ϕj,u∈{ln⁡[H2][C2],[C4][C2],T}, | (5.3) |
|---|---|

gives three mixed inputs ϕj, and the logarithm of the product melt index is linear in them, with the kinetic constants as coefficients: ln⁡MI=a0+a1ϕ1+a2ϕ2+a3(ϕ3−T0). The physics turned a nonlinear dynamic problem into a static linear regression. pss.prep.mixing_filter implements eq. ([5.3]) with a time-varying time constant; the transformation is passed to the SoftSensor as a feature function, so it is applied identically in training and operation. 

Example 5.1 A semi-mechanistic melt index sensor

Task. Build the semi-mechanistic soft sensor of the simulated polyethylene reactor and compare its coefficients with the kinetic constants of the simulator.

What we compute. The three recipe variables are filtered with the measured residence time; ordinary least squares fits ln MI on the mixed inputs at the laboratory sampling times of the development period.

```
def mixed_inputs(df):
    df = df.copy()
    df["lnH2"] = np.log(df.H2_C2)
    tau = (
        (df.bed_mass / df.prod_rate.clip(lower=1)).rolling("1h").mean()
    )  # residence time [h]
    for c in ["lnH2", "C4_C2", "T_reactor"]:
        df[c + "_mix"] = pss.prep.mixing_filter(df[c], tau)
    return df


MIXED = ["lnH2_mix", "C4_C2_mix", "T_reactor_mix"]
STATIC = ["lnH2", "C4_C2", "T_reactor"]
PR = mixed_inputs(pdev.process)
table = pss.prep.align_lab(PR, pdev.lab, inputs=MIXED + STATIC, window="10min")
truth = pss.prep.align_lab(
    PR, pdev.lab, inputs=MIXED + STATIC, window="10min", value_col="true"
).y
hyb = LinearRegression().fit(table[MIXED], np.log(table.y))

```

Example 05_hybrid/plot_05_hybrid:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/05_hybrid/plot_05_hybrid.ipynb)

Table 5.1. Coefficients of the semi-mechanistic soft sensor (least squares on the mixed inputs, development period) and the kinetic constants of the simulator. The hydrogen exponent and the temperature coefficient are recovered closely; the comonomer coefficient is less certain because the comonomer ratio varies little.

|  | estimated | simulator |
|---|---|---|
| a1: ln(H2/C2) | 1.08 | 1.05 |
| a2: C4/C2 | 2.74 | 3.5 |
| a3: T | 0.037 | 0.045 |

What we see. The hydrogen exponent is estimated as 1.08 (simulator: 1.05) and the temperature coefficient as 0.037 (0.045); the comonomer coefficient comes out at 2.74 against 3.5 (table [5.1]).

Lesson. The comonomer ratio varies over a narrow range in the development period, so the data contain little information about its coefficient. This is a strength of the semi-mechanistic form, not a weakness: the poorly determined parameter is visible, and an engineer can fix it from laboratory kinetics or plant tests instead of letting the model guess – a comparison that is impossible for a black-box model.

### 5.4 Comparison with data-driven soft sensors

A semi-mechanistic model should be judged by the same standard as any other: time-ordered validation and, above all, behaviour outside the training data. The most demanding test for a polymer sensor is a product grade it has never seen. 

Example 5.2 Forward chaining and an unseen grade

Task. Compare the semi-mechanistic sensor with a static PLS model and a random forest on the recipe variables, under forward chaining and on a grade that was left out of training.

What we compute. Forward-chaining validation on the development period; then each model is trained without grade D – the highest-melt-index grade – and tested on the grade-D samples. Errors are measured against the true melt index.

```
grade = pdev.process.grade.reindex(
    pd.DatetimeIndex(table.sample_time), method="pad"
).to_numpy()
seen, unseen = grade != "D", grade == "D"
candidates = {
    "static PLS (recipe)": (STATIC, logged(pss.models.PLSRegressor())),
    "random forest (recipe)": (
        STATIC,
        logged(RandomForestRegressor(300, min_samples_leaf=3, random_state=0)),
    ),
    "semi-mechanistic (mixed inputs)": (MIXED, logged(LinearRegression())),
}
rows = 
for name, (inp, m) in candidates.items():
    p = pss.validate.cross_val_predictions(m, table[inp], table.y)
    fc = pss.validate.metrics(truth, p)["RMSE"]
    f = m.fit(table[inp][seen], table.y[seen])
    ex = pss.validate.metrics(truth[unseen], f.predict(table[inp][unseen]))["RMSE"]
    rows.append((name, fc, ex))

```

Example 05_hybrid/plot_05_hybrid:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/05_hybrid/plot_05_hybrid.ipynb)

Table 5.2. Melt index soft sensors of the simulated polyethylene reactor: forward-chaining validation on the development period, and extrapolation to an unseen grade (trained without grade D, tested on grade D). RMSE against the true MI [g/10 min].

| model | forward-chaining | unseen grade D |
|---|---|---|
| static PLS (recipe) | 0.448 | 0.623 |
| random forest (recipe) | 1 | 0.796 |
| semi-mechanistic (mixed inputs) | 0.303 | 0.46 |

What we see. The semi-mechanistic model is the most accurate in both tests (0.30 and 0.46 g/10 min), with three parameters; the static PLS model follows (0.45 and 0.62), and the random forest is the least accurate (1.0 and 0.80) (table [5.2]).

Lesson. The mixing structure and the log-linear kinetics hold for grade D as for the others, so only the range of the inputs is new to the semi-mechanistic model. A model that has to learn the dynamics and the nonlinearity from data has nothing to carry it into the new grade.

The decisive test is operation, which brings grade transitions and a change of catalyst batch that the development data did not contain. 

Example 5.3 Two months of operation

Task. Replay the two months after the development period through the static and the semi-mechanistic sensors, including a catalyst batch change that shifts the kinetic constant a0.

What we compute. simulate_operation with and without a bias update after each laboratory result (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)).

```
sensors = {
    "static PLS": pss.SoftSensor(
        logged(pss.models.PLSRegressor()), STATIC, window="30min", features=mixed_inputs
    ).fit(pdev.process, pdev.lab),
    "semi-mechanistic": pss.SoftSensor(
        logged(LinearRegression()), MIXED, window="10min", features=mixed_inputs
    ).fit(pdev.process, pdev.lab),
}
runs = {
    k: pss.simulate_operation(s, pops.process, pops.lab, adapt="bias")
    for k, s in sensors.items()
}

```

Example 05_hybrid/plot_05_hybrid:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/05_hybrid/plot_05_hybrid.ipynb)

![Figure 5.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/05_hybrid/plot_05_hybrid_1.png)

Figure 5.3. Operation of melt index soft sensors of the simulated reactor over two grade transitions (bias update after each laboratory result). The semi-mechanistic model follows the residence-time mixing of the reactor; the static model jumps with the recipe and lags behind the product.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/05_hybrid/plot_05_hybrid.ipynb)[Example `plot_05_hybrid.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/05_hybrid/plot_05_hybrid.html)

Table 5.3. Two months of operation of the melt index soft sensors after the development period, without and with the bias update, error against the true MI.

|  |  | RMSE | bias | R2 |
|---|---|---|---|---|
| static PLS | none | 0.387 | -0.143 | 0.964 |
| static PLS | bias | 0.272 | 0.005 | 0.982 |
| semi-mechanistic | none | 0.292 | -0.152 | 0.979 |
| semi-mechanistic | bias | 0.102 | 0.007 | 0.997 |

What we see. Without adaptation both sensors are biased by the catalyst change (−0.14 and −0.15 g/10 min). With the bias update the semi-mechanistic sensor reaches an RMSE of 0.10 g/10 min, the static model 0.27; in the transitions the static estimate jumps with the recipe while the product follows with the residence time (fig. [5.3], table [5.3]).

Lesson. The bias update removes what the catalyst change shifted; the structure decides whether the dynamics are right. Physics and adaptation are complementary: physics carries the transitions, adaptation the slow changes that physics does not model.

### 5.5 Observers and physics-informed learning

The semi-mechanistic soft sensor above is an open-loop simulation of the mixing, corrected by a bias. A state observer closes the loop: it runs a dynamic model in parallel with the process and corrects its states with every new measurement, in proportion to the confidence in the model and in the measurement. The Kalman filter is the optimal linear observer under Gaussian noise; its extensions (extended and unscented Kalman filters, moving horizon estimation) handle nonlinear models and constraints. For soft sensors, the “measurement” that corrects the model is often the laboratory result, arriving rarely and late; the observer must then update a state in the past and propagate the correction to the present.

Observers and soft sensors meet in two ways. A soft sensor can be an observer of a hybrid model – the semi-mechanistic melt index model of [[31]] combined a first-principles reactor model with data-driven components and state estimation. And observers can estimate unmeasured inputs – for example the composition of a feed from blending and mixing measurements, under the constraints of mass balances [[61]]. The tools of chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion), which reconcile measurements with balance equations, are the steady-state counterpart of such estimators.

The machine learning community has rediscovered hybrid modelling under the name of physics-informed machine learning [[62]]. Physics enters through the data (simulated samples augment the measured ones), through the architecture (layers that respect conservation laws, symmetries or monotonicity) or through the loss function (physics-informed neural networks penalise the residual of the governing equations, [[63]]). For soft sensors the simplest forms are often the most useful: transformations of inputs and targets that follow the physics (section [3.10](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#features-from-process-knowledge)), known dynamic filters (this chapter), monotonicity constraints on additive models (chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors)) and penalties that keep the estimate consistent with balances (chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion)).

The method in brief

Building a semi-mechanistic soft sensor.

1.
Write down what is certain: balances, the form of rate expressions, mixing and transport (residence times, delays), thermodynamic relations.

2.
Choose the structure: parallel (physics + correction), serial (data → parameters) or semi-mechanistic (physics → transformed inputs → simple model).

3.
Implement the physical part as a feature function and apply it identically in training and operation.

4.
Fit the data-driven part with few parameters; compare the fitted parameters with physical expectations and fix poorly determined ones from other knowledge.

5.
Test extrapolation explicitly: unseen grades, operating regions or seasons.

Sample prompts for an AI assistant

- “Our reactor is a [type]. Derive the residence-time distribution and the first-order mixing equation for a product property, and state the assumptions under which the logarithm of the property can be mixed linearly. Point out where the assumption may fail.”
- “Propose a hybrid structure for a soft sensor of [target] given that we know [physics] but not [unknowns]. Compare a parallel and a semi-mechanistic version.”

Try it in the browser

The interactive app Residence-time mixing: why the product lags behind the recipe: [\fcdocs/apps/hybrid-mixing.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/hybrid-mixing.html)

The chapters [Hybrid soft sensors](https://complexsystemsintelligence.github.io/datareconciliation/book/16-hybrid-soft-sensors.html) and [Reconciliation and parameter estimation](https://complexsystemsintelligence.github.io/datareconciliation/book/10-reconciliation-and-parameter-estimation.html) of the data reconciliation book [[13]] combine balances, first-principles models and data in the same spirit.

### 5.6 Summary

- Hybrid models take what is certain from physics and what is uncertain from data; the main structures are parallel, serial and semi-mechanistic.
- The melt index of a fluidised-bed reactor follows log-linear kinetics filtered by the residence time of the bed; filtering each recipe variable with the measured residence time makes the logarithm of the melt index linear in the mixed inputs.
- The coefficients of a semi-mechanistic model are physical parameters; poorly determined ones are visible and can be fixed from other knowledge.
- The semi-mechanistic soft sensor is more accurate with fewer parameters, extrapolates to unseen grades and follows grade transitions that static models miss.
- State observers close the loop between a dynamic model and measurements; physics-informed machine learning generalises hybrid modelling.

Next. The semi-mechanistic sensor corrects its intercept with a simple bias update. Chapter [6](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#recursive-and-constrained-estimation) treats the estimation of slowly changing parameters and unmeasured inputs systematically, with recursive estimators that use prior knowledge as constraints.

### Review questions



1.
What are the parallel, serial and semi-mechanistic hybrid structures, and when is each appropriate?

2.
Why does the product of a fluidised-bed reactor lag behind changes in the recipe?

3.
Why can the mixing filter be applied to each recipe variable separately?

4.
What does it mean that the comonomer coefficient of table [5.1] is poorly determined, and what would you do about it?

5.
Why does the semi-mechanistic model extrapolate better to an unseen grade than a random forest?

6.
How does a state observer differ from an open-loop hybrid model with a bias update?

### Exercises



1.
Parallel hybrid. Implement the instantaneous kinetics eq. ([5.1]) with nominal constants and the mixing filter as a first-principles model, and fit a pss.models.HybridRegressor with a ridge correction in log space on the static recipe inputs. Compare it with the semi-mechanistic model.

2.
Wrong residence time. Replace the measured residence time by a constant of 2, 4 and 8 hours. How sensitive is the soft sensor to the residence time?

3.
Catalyst change. Fit the semi-mechanistic model separately before and after the catalyst batch change and compare the intercepts. What would a recursive estimator of a0 look like?

4.
Fixing a parameter. Fix the comonomer coefficient at the simulator value and refit the others. Does the forward-chaining error change?
