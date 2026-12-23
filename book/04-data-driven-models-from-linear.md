# 4 Data-Driven Models: From Linear Regression to Local Learning

> A soft sensor model maps a few input summaries to an estimate of the quality. This chapter builds the model families used for that purpose from the simplest upwards, and at every step asks what the more complex model buys and…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html

## Chapter 4
Data-Driven Models: From Linear Regression to Local Learning

A soft sensor model maps a few input summaries to an estimate of the quality. This chapter builds the model families used for that purpose from the simplest upwards, and at every step asks what the more complex model buys and what it costs on process data. It starts with linear regression and the problem that breaks it on plant data – correlated inputs; it introduces ridge regression and partial least squares (PLS), which dominate industrial practice, and dynamic extensions for slowly responding qualities; it then turns to nonlinear global models (Gaussian processes, tree ensembles, neural networks), to local and just-in-time models and to additive models. A comparison on the simulated plants with interpolating and extrapolating validation closes the chapter and leads to its practical conclusion: on process data the ability to extrapolate sensibly matters more than flexibility. The choice of the inputs themselves follows in chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs); models that build on physical knowledge follow in chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models).

By the end of the chapter, the reader will be able to explain why least squares fails with correlated inputs and how ridge regression and PLS repair it; choose the number of PLS latent variables; build a dynamic (FIR) soft sensor from lagged inputs; describe the behaviour of nonlinear, local and additive models inside and outside the training data; compare model families with time-ordered validation; and choose a model family for a given soft sensor task.

| Lifecycle stage | Model development: model family |
|---|---|
| Good practice asks | The simplest model that meets the requirement, compared fairly with alternatives. |
| Question | Which model family suits the data, the nonlinearity and the dynamics of the task? |
| Input | Aligned training table (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table)). |
| Result | A compared set of models with time-ordered validation errors and a justified choice. |

### 4.1 What a soft sensor model has to do

A soft sensor model maps a vector of input summaries 𝐱 – window averages of temperatures, pressures and flows, possibly transformed as in section [3.10](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#features-from-process-knowledge) – to an estimate ŷ of the quality. In a machine learning course this is a standard regression problem. The data it learns from, however, have the properties of chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table): a few hundred labelled samples, strongly correlated inputs, noise in the target, nonlinear but smooth relations, slow drifts and – decisively – a future that will visit conditions the past did not contain. A useful soft sensor model therefore has to

- cope with correlated inputs without producing unstable coefficients;
- use few parameters relative to the number of laboratory results;
- extrapolate sensibly, degrading gracefully rather than abruptly when the inputs leave the training range;
- be maintainable: cheap to retrain, easy to check, possible to explain to the engineers who rely on it.

Flexibility – the ability to represent arbitrary nonlinear relations – is the property that machine learning research optimises. It is valuable when the data cover the operating space densely, which for soft sensors is the exception. Reviews of the field confirm the pattern: linear latent-variable models have been the workhorse of industrial soft sensors for three decades, while the much larger body of research on neural and deep models has reached industry far more slowly [[3], [4], [17], [27]]. The chapter therefore climbs the ladder of complexity one rung at a time.

Throughout the chapter, the simulated debutanizer column of section [1.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#a-first-soft-sensor-and-why-it-is-not-enough) (bottom butane content, inputs: two tray temperatures, the bottom temperature and the top pressure, target transformed to its logarithm as in ?? 3.11) and the simulated polyethylene reactor described in chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases) (melt index of the product) serve as test beds. Both are simulations whose true quality is known at every instant, so every error can be measured against the truth rather than against noisy laboratory values.

### 4.2 Linear regression and correlated inputs

The simplest soft sensor is a linear combination of the inputs,

| ŷ=b0+∑j=1mbjxj=b0+𝐱⊤𝐛, | (4.1) |
|---|---|

whose coefficients are estimated by ordinary least squares (OLS) from the n rows of the training table, collected in the matrix 𝐗 (n×m, inputs centred) and the vector 𝐲:

| 𝐛^=(𝐗⊤𝐗)−1𝐗⊤𝐲,Cov(𝐛^)=σ2(𝐗⊤𝐗)−1. | (4.2) |
|---|---|

The second expression is the source of the trouble. When two inputs carry nearly the same information, 𝐗⊤𝐗 is nearly singular: one of its eigenvalues is close to zero, and the variance of the coefficients along the corresponding direction – the difference of the two coefficients – becomes huge. The model still predicts well inside the data, because errors in the two coefficients cancel, but the coefficients themselves are meaningless and the predictions become erratic as soon as the two inputs stop moving together, for example when one of the sensors drifts. 

Example 4.1 Correlated inputs make least squares unstable

Task. Two thermocouples in the bottom of the column measure almost the same temperature. What happens to the coefficients of a linear soft sensor that uses both?

What we compute. We add a second bottom temperature – the first plus 0.05 K of independent noise – to the tray-12 temperature, fit ln C4 by least squares, ridge regression and a one-component PLS model on 200 bootstrap resamples of the training table, and look at the spread of the two bottom-temperature coefficients.

```
from sklearn.linear_model import LinearRegression, Ridge

rng = np.random.default_rng(3)
X2 = table[["T_tray12", "T_bottom"]].copy()
X2["T_bottom_2"] = X2.T_bottom + rng.normal(
    0, 0.05, len(X2)
)  # a second, redundant sensor
ylog = np.log(table.y)
coefs = {"least squares": , "ridge": , "PLS (1 latent variable)": }
for b in range(200):  # bootstrap resamples
    i = rng.integers(0, len(X2), len(X2))
    coefs["least squares"].append(
        LinearRegression().fit(X2.iloc[i], ylog.iloc[i]).coef_
    )
    coefs["ridge"].append(
        make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        .fit(X2.iloc[i], ylog.iloc[i])[-1]
        .coef_
        / X2.std().to_numpy()
    )
    coefs["PLS (1 latent variable)"].append(
        pss.models.PLSRegressor(1).fit(X2.iloc[i], ylog.iloc[i]).coef_
    )

```

Example 04_models/plot_04_models:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/04_models/plot_04_models.ipynb)

![Figure 4.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/04_models/plot_04_models_1.png)

Figure 4.1. Coefficients of two nearly identical bottom temperatures in 200 bootstrap fits of a linear soft sensor of the simulated column. Least squares (left) gives coefficients of opposite sign that change from resample to resample; ridge regression and PLS share the effect equally between the two sensors and give almost the same coefficients every time.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/04_models/plot_04_models.ipynb)[Example `plot_04_models.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)

What we see. The two temperatures correlate with r=0.9999. The least-squares coefficient of the first varies around −0.50K−1 with a bootstrap standard deviation of 0.15, the second around +0.04 with the same spread; individual fits even give the second sensor the larger weight. Ridge regression gives both sensors −0.088±0.004, PLS −0.050±0.001 (fig. [4.1]).

Lesson. Least squares divides the effect between redundant inputs arbitrarily, and the division changes with every new data set. A model whose coefficients flip with each retraining cannot be checked by an engineer and fails when one sensor drifts. Regularised and latent-variable models spread the effect over correlated inputs and give stable, interpretable coefficients.

Two classic remedies follow from eq. ([4.2]). Ridge regression adds a penalty λ∥𝐛∥2 to the least-squares criterion, which replaces (𝐗⊤𝐗)−1 by (𝐗⊤𝐗+λ𝐈)−1: directions with small input variance are shrunk, those with large variance are almost untouched. Principal component regression (PCR) regresses the target on the first a principal components of the inputs – the directions of largest input variance – and discards the rest [[45]]. Both trade a small bias for a large reduction in variance [[46]]. Their common weakness is that they decide which directions to keep from the inputs alone, regardless of whether those directions matter for the target.

### 4.3 Partial least squares

Partial least squares (PLS) regression also projects the inputs onto a few latent variables, but chooses the projection directions by their covariance with the target [[26], [47]]. The algorithm proceeds one latent variable at a time (fig. [4.2]). It finds the weight vector 𝐰a whose score 𝐭a=𝐗a𝐰a has the largest covariance with the target, removes from the inputs what this score explains (deflation), and repeats with the residual inputs:

| 𝐰a=arg⁡max∥𝐰∥=1cov(𝐗a𝐰,𝐲)2,𝐭a=𝐗a𝐰a,𝐗a+1=𝐗a−𝐭a𝐩a⊤. | (4.3) |
|---|---|

Here 𝐗1 is the autoscaled input matrix and 𝐩a=𝐗a⊤𝐭a∕𝐭a⊤𝐭a the loading vector of the a-th latent variable. The target is regressed on the scores, and the result can be written back as an ordinary linear model of the inputs, eq. ([4.1]). With one latent variable, PLS gives every input a weight proportional to its covariance with the target – which is why, in ?? 4.1, the two redundant sensors receive identical coefficients.

![Figure 4.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/05-pls.png)

Figure 4.2. PLS regression. Each latent variable is a weighted combination of the autoscaled inputs; the weights maximise its covariance with the target. After each component the explained part is removed from the inputs (deflation); the target is regressed on the scores.

PLS became the standard method of industrial soft sensors because it handles correlated inputs, works even with fewer samples than inputs, produces scores and loadings that engineers can inspect, and shares its latent space with multivariate statistical process monitoring, so that the same model both estimates the quality and checks whether the inputs are still normal (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)) [[16], [48]]. Its one hyperparameter is the number of latent variables a. Too few leave information unused; too many fit the noise of the laboratory results. pss.models.PLSRegressor autoscales the inputs, estimates the error for each a by time-ordered (forward-chaining) cross-validation, and applies the one-standard-error rule: it takes the smallest model whose error is within one standard error of the best [[46]]. 

Example 4.2 How many latent variables?

Task. Choose the number of latent variables of the PLS model of ln C4 on the four inputs of the column.

What we compute. The cross-validation curve of PLSRegressor for one to four latent variables.

```
pls = pss.models.PLSRegressor(max_components=4).fit(table[INPUTS], np.log(table.y))
cc = pls.cv_curve_  # time-ordered CV error for 1..4 latent variables
print(cc.round(4), "\nchosen:", pls.n_components_)

```

Example 04_models/plot_04_models:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/04_models/plot_04_models.ipynb)

![Figure 4.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/04_models/plot_04_models_2.png)

Figure 4.3. Choosing the number of PLS latent variables for the simulated column (target ln C4, forward-chaining cross-validation, error bars: one standard error). The error falls sharply up to three latent variables; the one-standard-error rule (dashed line) selects the smallest model close to the minimum.

What we see. One latent variable leaves a cross-validated error of 0.26 (in ln C4), two reduce it to 0.070, three to 0.058; a fourth adds nothing (fig. [4.3]). The rule selects three.

Lesson. The curve flattens at the number of independent effects in the data – here the composition, the pressure and the operating mode. A model with more latent variables than effects does not improve the estimate but makes it more sensitive to noise and drift.

Try it in the browser

The interactive app PLS: latent variables, collinearity and the bias–variance trade-off: [\fcdocs/apps/pls-components.html](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs /apps/pls-components.html)

### 4.4 Dynamic models

A static model relates the target to the current window averages of the inputs. When the target responds to the inputs with delays and time constants that are long compared with the averaging window, past inputs carry information that the current ones do not. A typical case is a well-mixed reactor: the product leaving it is a blend of everything produced during the last few residence times, so its quality depends on the history of the recipe, not on its present value.

The simplest dynamic extension is the finite impulse response (FIR) structure: the input vector is augmented with lagged copies of the inputs, and a linear model is fitted on the augmented vector [[49]]:

| ŷ(t)=b0+∑j∑ℓ=0Lbjℓx¯j(t−ℓΔ). | (4.4) |
|---|---|

Here x¯j(t−ℓΔ) is the window average of input jℓ steps of length Δ back, and the coefficients bj0,…,bjL of each input form its impulse response: how strongly an input change ℓ steps ago still affects the quality. The lagged copies of an input are strongly correlated with each other, so the FIR model is fitted with PLS. Recurrent, convolutional and attention-based neural networks generalise the idea to nonlinear dynamics [[27], [50]], at the price of many more parameters and much more data. 

Example 4.3 A dynamic soft sensor for a mixing reactor

Task. In the simulated polyethylene reactor, the melt index (MI) of the product depends on the hydrogen-to-ethylene ratio, the comonomer ratio and the temperature of the last several hours. Does a dynamic model help?

What we compute. A static PLS model of ln MI on 30-minute averages of ln(H2/C2), C4/C2 and the reactor temperature is compared with an FIR model that adds hourly means of the same variables lagged by 1, 2, 3, 4, 6 and 8 hours; both are evaluated by forward-chaining cross-validation against the true MI.

```
PR = recipe(pdev.process)
static = ["lnH2", "C4_C2", "T_reactor"]
dynamic = static + [f"{c}_lag{L}h" for L in LAGS for c in static]
rows = 
for name, inp in [("static, 30-min window", static), ("FIR, lags up to 8 h", dynamic)]:
    t = pss.prep.align_lab(PR, pdev.lab, inputs=inp)
    tt = pss.prep.align_lab(PR, pdev.lab, inputs=inp, value_col="true")
    p = pss.validate.cross_val_predictions(
        logged(pss.models.PLSRegressor()), t[inp], t.y
    )
    r = pss.validate.metrics(tt.y, p)
    rows.append((name, len(inp), r["RMSE"], r["R2"]))

```

Example 04_models/plot_04_models:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/04_models/plot_04_models.ipynb)

Table 4.1. Static versus dynamic (FIR) soft sensors for the melt index of the simulated polyethylene reactor (PLS on ln MI, forward-chaining cross-validation on the development period, error against the true MI at the sampling times). The lagged inputs approximate the residence-time mixing of the reactor.

| model | inputs | RMSE [g/10 min] | R2 |
|---|---|---|---|
| static, 30-min window | 3 | 0.443 | 0.944 |
| FIR, lags up to 8 h | 21 | 0.346 | 0.966 |

What we see. The FIR model reduces the error from 0.44 to 0.35 g/10 min and raises R2 from 0.944 to 0.966 (table [4.1]).

Lesson. The lagged inputs let the model learn the mixing of the reactor from data – with 21 correlated inputs where three would do. Chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) captures the same effect with a single input computed from a mixing model, which needs fewer data and extrapolates better.

### 4.5 Nonlinear global models

When the relation between inputs and target is markedly nonlinear and the data cover the operating space well, nonlinear regression can improve on linear models. Four families are common in the soft sensor literature.

Gaussian process regression (GPR) places a prior distribution over functions, defined by a covariance kernel that states how similar the outputs of two input points are expected to be [[51]]. Conditioning on the data gives a predictive mean and a predictive variance. With a radial-basis kernel the mean reverts to the training average far from the data, and the variance grows there – a useful warning that the model is extrapolating. GPR works well with a few hundred samples, which matches the size of laboratory data sets.

Tree ensembles – random forests [[52]] and gradient boosting – combine many regression trees, each of which partitions the input space into boxes with a constant prediction. They are robust, need little tuning and handle interactions automatically, but their predictions are piecewise constant, and outside the training range every tree returns the value of its outermost box: the ensemble is flat.

Neural networks – multilayer perceptrons and recurrent, convolutional and attention-based architectures – are universal approximators with many parameters. They dominate the research literature on soft sensors [[27]], but a recent practical survey notes their limited industrial success [[4]]: they need large data sets, careful regularisation and expertise to maintain, and their behaviour outside the data is unpredictable. Kolmogorov–Arnold networks (KAN) place learnable univariate functions on the edges of the network [[53]]; their components can be inspected and, through symbolic regression, turned into formulas. [[54]] applied them to industrial product quality prediction and analysed their interpretability.

The behaviour of these families is easiest to see in one dimension. 

Example 4.4 Inside and outside the data

Task. A smooth, saturating relation y=1.5ln⁡(1+x) is observed with noise for inputs between 0 and 6. How do four model families predict it, inside this range and beyond it, up to 9?

What we compute. A linear model, a Gaussian process, a random forest and a small neural network are fitted to 60 noisy points; their errors against the true relation are computed inside and outside the data.

```
xs = np.sort(rng.uniform(0, 6, 60))[:, None]
f_true = lambda x: 1.5 * np.log1p(x)  # noqa: E731
ys = f_true(xs).ravel() + rng.normal(0, 0.08, 60)
xg = np.linspace(0, 9, 300)[:, None]
toy = {
    "linear": LinearRegression(),
    "Gaussian process": GaussianProcessRegressor(
        ConstantKernel() * RBF(1.0) + WhiteKernel(0.01), normalize_y=True
    ),
    "random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
    "neural network": make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=5000, random_state=0
        ),
    ),
}
fits = {name: m.fit(xs, ys).predict(xg) for name, m in toy.items()}

```

Example 04_models/plot_04_models:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/04_models/plot_04_models.ipynb)

![Figure 4.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/04_models/plot_04_models_3.png)

Figure 4.4. Four model families fitted to 60 noisy samples of a saturating relation between 0 and 6 (simulated data). Inside the data the Gaussian process follows the curve; the random forest is a staircase; the linear model misses the curvature. Outside the data (shaded) the forest is flat, the neural network keeps rising, the Gaussian process bends towards the training mean.

Table 4.2. Error of the four models of fig. [4.4]against the true relation, inside (0–6) and outside (6–9) the training data.

|  | RMSE inside | RMSE outside |
|---|---|---|
| linear | 0.202 | 0.514 |
| Gaussian process | 0.049 | 0.069 |
| random forest | 0.147 | 0.391 |
| neural network | 0.117 | 0.879 |

What we see. Inside the data the Gaussian process is best (RMSE 0.049), the neural network and the random forest follow with 0.12 and 0.15, and the linear model, which cannot bend, is worst with 0.20. Outside the data the ranking changes: the Gaussian process stays good (0.069), the forest’s flat line gives 0.39, the linear model 0.51, and the neural network, which keeps the slope of its last units, 0.88 (table [4.2]).

Lesson. Fitting well inside the data says little about behaviour outside it, and each family has its characteristic way of extrapolating. Because a soft sensor will meet new operating conditions, this behaviour must be checked explicitly (section [4.8]), not inferred from the fit.

### 4.6 Local and just-in-time models

Local models take a different route to nonlinearity. Instead of one global model, they build a new simple model for every query from the training samples most similar to it. Locally weighted PLS (LW-PLS) weights all training samples by their similarity to the query and fits a weighted PLS model [[55]]; just-in-time (JIT) learning selects the k nearest samples and fits any local model to them [[56]]. The mechanics are simple (fig. [4.5]). For a query 𝐱q, every training sample receives a similarity weight, for example

| wi=exp⁡(−d(𝐱i,𝐱q)22h2), | (4.5) |
|---|---|

where d is the Euclidean or Mahalanobis distance and h a bandwidth; JIT learning keeps only the k samples with the largest weights. A weighted linear or PLS model fitted to these samples gives the estimate for 𝐱q and is then discarded. The bandwidth plays the role in input space that the forgetting factor of recursive estimation plays in time (section [6.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#recursive-least-squares-with-forgetting)): a small h follows local curvature but rests on few samples, a large h approaches the global model.

![Figure 4.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/05-jit.png)

Figure 4.5. Just-in-time and locally weighted modelling. Training samples are weighted by their similarity to the query (marker size); a local linear model built for the query follows the nonlinear relationship (dashed) that a global linear model misses.

Local models capture nonlinearity and multiple operating regimes with simple, well-understood building blocks, and they adapt naturally: a new laboratory result is simply added to the database and influences the estimates of similar future states. Long-term industrial applications of JIT-based inferential control have been reported [[21]]. Their costs are computation at prediction time, the choice of the similarity measure and the neighbourhood size, and the weakness shared by every data-driven model: a query far from all training samples has no good neighbours.

### 4.7 Additive models

A generalised additive model (GAM) writes the estimate as a sum of smooth univariate functions,

| ŷ=b0+∑j=1msj(xj), | (4.6) |
|---|---|

one shape function per input [[57]]. Each shape function can be plotted and checked against physical expectations – monotonicity, saturation, plausible slopes – which makes additive models a middle ground between linear models and black boxes [[58]]. Interactions between inputs are excluded unless added explicitly, which keeps the number of parameters moderate. pss.models.SplineGAM represents each sj with cubic B-splines and a ridge penalty chosen by cross-validation; outside the training range each spline continues with its edge slope. Chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors) uses additive models for interpretation.

### 4.8 Comparing the families

A fair comparison of model families needs the same inputs, the same target transformation and, above all, a validation scheme that matches how the soft sensor will be used. Two schemes answer different questions. RandomK-fold cross-validation mixes the samples of all periods, so every test sample has training neighbours from the same weeks: it measures interpolation. Forward-chaining validation trains on the past and tests on the next block of time, as in operation: it measures extrapolation to conditions that come later (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)). 

Example 4.5 Nine models, two validation schemes

Task. Compare nine model families on the column and the reactor.

What we compute. PLS, ridge, an additive model, a Gaussian process, a random forest, gradient boosting, a neural network, LW-PLS and JIT learning, all predicting the logarithm of the target from the same inputs, are evaluated by random five-fold and by forward-chaining cross-validation; the errors are measured against the truth.

```
res = {}
for case, (t, inp, tr) in cases.items():
    for sname, cv in schemes.items():
        res[(case, sname)] = {
            name: pss.validate.metrics(
                tr, pss.validate.cross_val_predictions(logged(m), t[inp], t.y, cv)
            )["RMSE"]
            for name, m in models.items()
        }
comparison = pd.DataFrame(res).round(3)

```

Example 04_models/plot_04_models:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/04_models/plot_04_models.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/04_models/plot_04_models.ipynb)

Table 4.3. Error (RMSE against the truth at the sampling times) of nine model families on the simulated column (C4, mol %) and the simulated polyethylene reactor (MI, g/10 min, static inputs), with random 5-fold cross-validation (interpolation) and forward-chaining validation (extrapolation to later conditions). All models predict the logarithm of the target.

|  | (’column’, ’random K-fold’) | (’column’, ’forward-chaining’) | (’polymer’, ’random K-fold’) | (’polymer’, ’forward-chaining’) |
|---|---|---|---|---|
| PLS | 0.025 | 0.027 | 0.329 | 0.462 |
| ridge | 0.026 | 0.026 | 0.307 | 0.419 |
| additive (GAM) | 0.029 | 0.083 | 0.317 | 1.84 |
| Gaussian process | 0.026 | 0.042 | 0.3 | 0.478 |
| random forest | 0.061 | 0.166 | 0.309 | 1.01 |
| gradient boosting | 0.067 | 0.157 | 0.322 | 0.934 |
| neural network (MLP) | 0.071 | 0.345 | 0.412 | 0.997 |
| LW-PLS | 0.024 | 0.048 | 0.306 | 0.49 |
| just-in-time (k = 40) | 0.03 | 0.041 | 0.299 | 0.519 |

What we see. Under random cross-validation the families differ moderately: on the reactor all lie between 0.30 and 0.41 g/10 min, and on the column the linear and local models reach 0.024–0.030 mol % while the tree ensembles and the neural network, which wiggle with the noise of a few hundred laboratory results, are two to three times worse. Under forward-chaining validation the ranking changes sharply (table [4.3]). PLS and ridge degrade least (column 0.026–0.027, reactor 0.42–0.46). The tree ensembles and the neural network degrade most: on the column their error grows to 0.16–0.35, on the reactor to 0.93–1.0; the additive model fails on the reactor (1.84). The Gaussian process and the local models lie in between.

The later folds contain operating conditions – the summer specification of the column, new grade combinations of the reactor – that lie outside the range of the earlier training data. ?? 4.6 makes the effect visible. 

Example 4.6 From winter to summer

Task. Train on the winter operation of the column only and estimate the butane content in summer, when the bottom temperature is higher.

What we compute. A linear model of ln C4, a random forest and an additive model, each on the bottom temperature alone.

![Figure 4.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/04_models/plot_04_models_4.png)

Figure 4.6. Extrapolation from winter to summer operation of the simulated column. Models of ln C4 are trained on winter laboratory results only (blue) and predict the summer (orange), whose bottom temperatures lie outside the training range. The linear model of the logarithm continues the trend; the random forest stays at the value of its last leaf; the additive model continues its edge slope.

What we see. Beyond 125 ∘C the random forest returns a constant 1.0 mol %, twice the true summer values. The linear model of the logarithm continues downwards and stays closest to the summer data, though still somewhat high; the additive model lies in between (fig. [4.6]).

Lesson. The lesson is not that flexible models are useless – the simulated plants are deliberately close to the linear-in-the-right-variables physics of real columns and reactors, and processes with strong, well-sampled nonlinearities do benefit from flexible models – but that the validation scheme decides the ranking, and the scheme that matches operation is the extrapolating one. A soft sensor should be judged by how it degrades outside its training data, not only by how well it fits inside.

### 4.9 Choosing a model family

Table [4.4] collects the practical properties of the families, and fig. [4.7] places them on a map of flexibility against the data needed to remain reliable outside the training range.



Table 4.4: A practical comparison of model families for soft sensors.
|  |
|---|
| Family | Data needed | Outside the training range | Interpretability | Maintenance |
|  |
|  |  |  |  |  |
| PLS, PCR, ridge | small | continues linearly | coefficients, scores, loadings | cheap; recursive updates exist |
| dynamic PLS / FIR | moderate | continues linearly | impulse responses | cheap |
| hybrid (chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models)) | small | follows the physics | physical parameters | needs process knowledge |
| additive (GAM) | moderate | edge slope or constant | shape functions | cheap |
| Gaussian process | small–moderate | reverts to the mean, wide intervals | kernel, uncertainty | moderate |
| LW-PLS, just-in-time | moderate–large | nearest neighbours only | local coefficients | database grows by itself |
| tree ensembles | large | flat | importances only | cheap to retrain |
| neural networks, KAN | large | unpredictable | low (KAN: edge functions) | expensive |

![Figure 4.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/05-families.png)

Figure 4.7. A map of model families. Moving right adds flexibility; moving up increases the data needed for the model to stay reliable outside the training range. Hybrid and local models occupy the lower right: flexible, but anchored in physics or in the nearest data.

A sensible default sequence follows. Start with a linear latent-variable model on physically meaningful inputs and target transformations; add dynamics if the delays demand them; consider a hybrid structure if the physics is known (chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models)); try local models when there are several regimes with different relations; use flexible global models only when the data are rich, the relation is demonstrably nonlinear and the extrapolation behaviour has been tested. The model families used here are introduced in more depth in the [regression](https://complexsystemsintelligence.github.io/data-mining/chapters/08-regression.html) and [neural network](https://complexsystemsintelligence.github.io/data-mining/chapters/10-deep-learning.html) chapters of the Data Science textbook [[11]]; the chapter [Data-driven soft sensors](https://complexsystemsintelligence.github.io/datareconciliation/book/14-data-driven-soft-sensors.html) of the data reconciliation book [[13]] builds the same models on reconciled data; [[46]] is the standard reference for ridge regression, additive models and tree ensembles, and [[17]] review regression methods for soft sensors.

The method in brief

Choosing and fitting a soft sensor model.

1.
Fix the validation scheme first: forward-chaining (time-ordered), judged against the laboratory or, in simulation, the truth.

2.
Fit a linear latent-variable model (PLS) on the selected inputs, with the target in the variable in which the physics is simple; choose the number of latent variables with the one-standard-error rule.

3.
If the target responds slowly, add lagged inputs (FIR) or a mixing model.

4.
Compare with a small set of alternatives – hybrid, local, Gaussian process, a tree ensemble – under the same scheme, and look at their behaviour outside the training range.

5.
Prefer the simplest model whose extrapolating error is within one standard error of the best.

Sample prompts for an AI assistant

- “I have 400 laboratory results and 6 correlated inputs for a soft sensor. Compare PLS, Gaussian process regression and gradient boosting for this setting, focusing on behaviour outside the training range. Do not invent benchmark numbers.”
- “Write scikit-learn code that compares several regressors with forward-chaining (expanding window) validation and reports RMSE and bias per fold.”

### 4.10 Summary

- A soft sensor model must cope with correlated inputs, use few parameters, extrapolate sensibly and be maintainable; flexibility is secondary.
- Least squares divides the effect of correlated inputs arbitrarily; ridge regression and PCR shrink or drop low-variance directions, PLS chooses latent variables by their covariance with the target.
- The number of PLS latent variables is chosen by time-ordered validation and the one-standard-error rule.
- Dynamic (FIR) models use lagged inputs when the target responds slowly.
- Gaussian processes, tree ensembles and neural networks capture nonlinearity but need dense data; trees are flat and networks unpredictable outside the training range, Gaussian processes revert to the mean and widen their intervals.
- Local (LW-PLS, JIT) models handle regimes and adapt by adding data; additive models are interpretable nonlinear models.
- Random cross-validation hides the differences between families; forward-chaining validation reveals them and favours models that extrapolate along the physics.

Next. The best-extrapolating models of this chapter owe their success to inputs and targets chosen with physical insight. Chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) makes this insight explicit: it builds models from first principles and combines them with data.

### Review questions



1.
Why do correlated inputs make least-squares coefficients unstable, even when the predictions remain good?

2.
How do ridge regression, PCR and PLS deal with correlated inputs differently?

3.
What does the one-standard-error rule do, and why is it useful with noisy laboratory data?

4.
When does a soft sensor need a dynamic model?

5.
Why do tree ensembles predict a constant outside the range of the training data?

6.
What are the costs of just-in-time models?

7.
Why does random cross-validation fail to distinguish the model families in table [4.3]?

### Exercises



1.
A drifting twin. In ?? 4.1, add a slow drift of 1 K to the second bottom temperature in the operation period and compare the predictions of the least-squares, ridge and PLS models.

2.
PCR versus PLS. Implement principal component regression with scikit-learn and compare its cross-validation curve with that of PLS on the column. How many components does each need?

3.
LW-PLS locality. Vary the locality parameter of LW-PLS from 0.1 to 10 on the reactor. Plot the forward-chaining error against it and explain the shape.

4.
Gaussian process intervals. Fit a Gaussian process on winter data and plot its predictive standard deviation along the bottom temperature. Does the interval widen where the model is wrong?

5.
A recurrent network. If PyTorch is available, train a small LSTM on the reactor data with the hourly recipe history as input sequence and compare it with the FIR model of ?? 4.3.
