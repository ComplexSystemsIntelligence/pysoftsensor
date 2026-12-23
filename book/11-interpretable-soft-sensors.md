# 11 Interpretable Soft Sensors

> An operator who sees a soft sensor jump will ask why; an engineer who inherits it will ask what it depends on; an auditor will ask whether it behaves as the physics says.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html

## Chapter 11
Interpretable Soft Sensors

An operator who sees a soft sensor jump will ask why; an engineer who inherits it will ask what it depends on; an auditor will ask whether it behaves as the physics says. This chapter treats interpretability as a design requirement of soft sensors. It distinguishes models that are interpretable by construction from post-hoc explanations of black boxes, shows how to decompose an estimate into input contributions, how to read importance and dependence plots and where they mislead, and how to check a model against physical expectations before release.

By the end of the chapter, the reader will be able to compute and display the input contributions of a linear soft sensor; read the shape functions of an additive model; use permutation importance and partial dependence with awareness of correlated inputs; check the signs and monotonicity of a model against process knowledge; and present a soft sensor’s behaviour to operators.

| Lifecycle stage | Evaluation: trust |
|---|---|
| Good practice asks | Explanations that engineers and operators can check against process knowledge. |
| Question | Does the model use the inputs for the right reasons? |
| Input | A validated model and its training data. |
| Result | Coefficient and importance checks, explanations of individual estimates. |

### 11.1 Why interpretability matters for soft sensors

A soft sensor that operators do not trust is switched off, whatever its validation error. Trust grows when the estimate moves for reasons people recognise – “the bottom temperature dropped, so there is more butane in the gasoline” – and when the sensor’s mistakes can be traced to a cause. Three groups need explanations: operators, who need to know what drives the estimate now; engineers, who need to know what the model depends on and whether that will hold after the next change; and reviewers – process safety, quality assurance, regulators – who need evidence that the model respects the physics and fails safely.

[[100]] argues that for high-stakes decisions one should use models that are interpretable by design instead of explaining black boxes after the fact, because post-hoc explanations are approximations that can be wrong exactly where it matters. For soft sensors the argument is strong: chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning) showed that transparent models on physically chosen inputs are also the most robust, so interpretability often costs nothing.

### 11.2 Interpretable by construction

Four kinds of models explain themselves: linear models, latent-variable models, additive models and semi-mechanistic models.

Linear models and contributions. The estimate of a linear model is a sum of input contributions. With coefficients bj and a reference point 𝐱¯ (the training mean, or a recent normal state),

| ŷ−ŷ(𝐱¯)=∑jbj(xj−x¯j), | (11.1) |
|---|---|

and each term says how much input j moves the estimate away from the reference. Contributions are exact – not approximations – and they are in the units of the target. For a model of ln⁡y, the contributions are relative changes. pss.explain.linear_contributions computes them for PLS and other linear models. 

Example 11.1 Why did the estimate rise?

Task. Over three days in February the butane content of the column rose. Which inputs moved the estimate of the PLS sensor?

What we compute. The contributions eq. ([11.1]) of the four inputs, relative to the training mean, every 30 minutes.

```
pls = pss.models.PLSRegressor().fit(X, ylog)
sensor = pss.SoftSensor(pss.models.PLSRegressor(), INPUTS).fit(
    table=table.assign(y=ylog)
)
F = (
    sensor.features_frame(dev.process)
    .loc["2026-02-12":"2026-02-15"]
    .resample("30min")
    .mean()
)
C = pss.explain.linear_contributions(pls, F, reference=X)  # exact, in units of ln C4

```

Example 11_interpretability/plot_11_interpretability:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/11_interpretability/plot_11_interpretability.ipynb)

![Figure 11.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/11_interpretability/plot_11_interpretability_1.png)

Figure 11.1. Input contributions to the simulated column soft sensor (PLS on ln C4) over three days, relative to the training mean. The estimate (black) is the sum of the contributions; the rise of the butane content is attributed mainly to the bottom temperature.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/11_interpretability/plot_11_interpretability.ipynb)[Example `plot_11_interpretability.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)

What we see. The bottom temperature carries most of the change, with a smaller, consistent contribution from the tray-12 temperature; the bars add up exactly to the change of the estimate (fig. [11.1]).

Lesson. Contributions translate the estimate into the language of the operators: “the bottom temperature dropped, so there is more butane”. Because they are exact, they can be displayed next to the estimate without caveats.

Latent variables. PLS adds a second level of interpretation: the loadings show which inputs move together in each latent variable, and the VIP scores (section [7.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#filter-methods-ranking-inputs)) summarise each input’s importance. The same latent space supports monitoring (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)): an estimate based on inputs far from the latent space of the training data is flagged before it is trusted.

Additive models. A generalised additive model is a sum of univariate shape functions (section [4.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#additive-models)) [[57]]. Each can be plotted and compared with expectations – is the effect monotone, does it saturate, is the slope plausible? – which is why intelligible additive models have proved valuable where decisions matter [[58]]. 

Example 11.2 Shape functions of an additive sensor

Task. Do the shape functions of an additive model of the column agree with the physics?

What we compute. A spline GAM of ln C4 on the four inputs, development period; one shape function per input.

```
gam = pss.models.SplineGAM().fit(X, ylog)
shapes = gam.shape_functions()  # one curve per input

```

Example 11_interpretability/plot_11_interpretability:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/11_interpretability/plot_11_interpretability.ipynb)

![Figure 11.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/11_interpretability/plot_11_interpretability_2.png)

Figure 11.2. Shape functions of an additive soft sensor of the simulated column (spline GAM on ln C4, development period). The bottom temperature has the expected strong negative, nearly linear effect; the effects of the other inputs, which are correlated with it, are small and less certain.

What we see. The bottom temperature has a strong, almost linear negative effect on ln C4, as the boiling-point relation predicts; the effects of the other inputs are small (fig. [11.2]).

Lesson. A shape function can be checked by anyone who knows the process. When inputs are correlated, the split of the effect among them is uncertain, and small shape functions of correlated inputs should not be over-interpreted.

Semi-mechanistic models. The most interpretable soft sensors are those whose parameters are physical constants, like the kinetic constants of the melt index model of chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models). A reviewer can compare them with independent knowledge, and a change in them – a catalyst batch, a fouling heat exchanger – has a physical meaning. Kolmogorov–Arnold networks aim at a similar goal from the machine learning side: their learned univariate edge functions can be inspected and replaced by symbolic formulas; [[54]] analysed this interpretability on an industrial soft sensor [[53]].

### 11.3 Post-hoc explanations

When a model is not interpretable by construction – a random forest, a neural network – post-hoc methods explain its behaviour:

- Permutation importance: the increase of the validation error when one input is randomly shuffled.
- Partial dependence: the average estimate as one input varies over a grid, with the others fixed at their observed values.
- SHAP values [[101]]: additive attributions of each estimate to the inputs, based on Shapley values from cooperative game theory.

All three have the same weakness on process data: correlated inputs. Shuffling one of two strongly correlated temperatures creates combinations that never occur in the process; partial dependence averages over such impossible combinations; and SHAP values split the credit between correlated inputs in ways that depend on the method’s assumptions. 

Example 11.3 Two models, two importance rankings

Task. Rank the inputs of the column by permutation importance for a PLS model and a random forest trained on the same data.

What we compute. Both models are trained on the first two thirds of the development data; the increase of the RMSE of ln C4 on the last third is measured when each input is shuffled.

```
n = len(X)
tr, te = slice(0, 2 * n // 3), slice(2 * n // 3, n)
rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=0).fit(
    X.iloc[tr], ylog.iloc[tr]
)
pl = pss.models.PLSRegressor().fit(X.iloc[tr], ylog.iloc[tr])
imp = pd.DataFrame(
    {
        "PLS": pss.explain.importance(pl, X.iloc[te], ylog.iloc[te]).importance,
        "random forest": pss.explain.importance(
            rf, X.iloc[te], ylog.iloc[te]
        ).importance,
    }
)

```

Example 11_interpretability/plot_11_interpretability:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/11_interpretability/plot_11_interpretability.ipynb)

Table 11.1. Permutation importance (increase of RMSE in ln C4 when the input is shuffled, last third of the development data) for PLS and a random forest trained on the first two thirds. The two models distribute the importance differently among the correlated temperatures.

|  | PLS | random forest |
|---|---|---|
| T_bottom | 0.162 | 0.012 |
| P_top | 0.115 | 0.007 |
| T_tray12 | 0.101 | 0.002 |
| T_tray6 | 0.009 | -0 |

What we see. For PLS, the bottom temperature (0.16), the pressure (0.12) and the tray-12 temperature (0.10) matter; for the random forest all importances are an order of magnitude smaller, and the tray-6 temperature has none (table [11.1]).

Lesson. The test period lies at the edge of the training range, where the forest returns nearly constant values whatever the inputs; shuffling an input then hardly matters. Importance measures describe a model on a data set, not the process, and with correlated inputs and extrapolation they can differ completely between equally accurate models.

### 11.4 Shapley values

Of the three post-hoc methods, Shapley values deserve a closer look, because they generalise the exact contributions of linear models ([11.1]) to any model. They come from cooperative game theory [[102]]: a group of players – here the inputs – produce a joint gain – here the deviation of the estimate from a reference – and the question is how to share the gain fairly. The value of a coalition S of inputs is the estimate the model gives when the inputs in S take the values of the case being explained and the others are drawn from reference data 𝐛, typically the training set,

| v(S)=𝔼𝐛f(𝐱S,𝐛S¯), | (11.2) |
|---|---|

so that v(∅) is the average estimate ȳ and v(N)=f(𝐱) the estimate itself. The Shapley value of input j is the average of its marginal contributions v(S∪{j})−v(S) over all orders in which the inputs can join:

| ϕj=∑S⊆N∖{j}\|S\|!(p−\|S\|−1)!p![v(S∪{j})−v(S)]. | (11.3) |
|---|---|

The weights count how many of the p! orderings pass through each coalition (fig. [11.3]). Shapley values are the only attribution that adds up exactly, ∑jϕj=f(𝐱)−ȳ, gives the same credit to inputs that act identically, and gives none to an input that changes nothing. For a linear model with the training data as reference they coincide with the contributions ([11.1]). The SHAP method of [[101]] made them popular by fast approximations for tree ensembles and neural networks; for a soft sensor with a handful of inputs, pss.explain.shapley_values simply evaluates all 2p coalitions, and switches to sampling random orderings for larger p [[103]].

![Figure 11.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/11-shapley.png)

Figure 11.3. Shapley values for three inputs of the column soft sensor. Each node is a coalition of inputs whose values are taken from the case explained; the Shapley value of the bottom temperature averages its four marginal contributions (vermilion edges), weighted by the share of input orderings that pass through each edge.



Example 11.4 Explaining two estimates

Task. Explain two estimates from the last third of the development data with Shapley values, for the random forest and the PLS model of ?? 11.3.

What we compute. pss.explain.shapley_values with the training data as reference, evaluating all 24 coalitions.

```
rows = X.iloc[te].iloc[[20, 90]]  # two estimates to explain
background = X.iloc[tr]  # the reference: training data
phi_rf = pss.explain.shapley_values(rf, rows, background, max_background=100)
phi_pls = pss.explain.shapley_values(pl, rows, background, max_background=100)

```

Example 11_interpretability/plot_11_interpretability:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/11_interpretability/plot_11_interpretability.ipynb)

Table 11.2. Shapley values (contributions to ln C4) of two estimates from the last third of the development data, for the random forest and the PLS model of table [11.1], with the reference value (average estimate over the training data) and the estimate. They add up: base value plus contributions gives the estimate.

|  | T_tray6 | T_tray12 | T_bottom | P_top | base | estimate |
|---|---|---|---|---|---|---|
| random forest, estimate 1 | -0.014 | -0.198 | -0.631 | 0.076 | 0.228 | -0.539 |
| random forest, estimate 2 | -0.014 | -0.194 | -0.629 | 0.069 | 0.228 | -0.539 |
| PLS, estimate 1 | 0.143 | -0.479 | -0.627 | 0.295 | 0.232 | -0.436 |
| PLS, estimate 2 | 0.141 | -0.525 | -0.734 | 0.23 | 0.232 | -0.656 |

![Figure 11.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/11_interpretability/plot_11_interpretability_3.png)

Figure 11.4. The first estimate of table [11.2]explained: starting from the base value (dashed), each input moves the estimate (solid line). The random forest attributes most of the deviation to the bottom temperature; PLS, extrapolating linearly, distributes it among all four inputs, with partly cancelling contributions.

What we see. The two estimates of the random forest are almost identical (−0.539), and so are their explanations, dominated by the bottom temperature (−0.63). PLS gives two different estimates (−0.436 and −0.656) with attributions spread over all four inputs, partly cancelling (table [11.2], fig. [11.4]).

Lesson. The last third of the development data lies at the edge of the training range, where a forest can only repeat its outermost leaves; PLS extrapolates along its coefficients. An explanation does not tell which model is right – the applicability domain and the residuals do (section [13.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#the-applicability-domain)) – but it makes the difference in behaviour visible in a few numbers.

The definition of v(S) above draws the missing inputs independently of the present ones (an interventional reference). With correlated temperatures this again creates combinations that the column never visits; conditional versions avoid this at the price of a model of the input distribution [[104]]. Shapley values of a soft sensor should therefore be read with the correlation of its inputs in mind.

Importance measures and model interpretation in general are introduced in the [model evaluation](https://complexsystemsintelligence.github.io/data-mining/chapters/07-model-evaluation.html) and [regression](https://complexsystemsintelligence.github.io/data-mining/chapters/08-regression.html) chapters of the Data Science textbook [[11]]; the [Data-driven soft sensors](https://complexsystemsintelligence.github.io/datareconciliation/book/14-data-driven-soft-sensors.html) chapter of the data reconciliation book [[13]] discusses the same model families from the reconciliation side.

Post-hoc explanations are useful for debugging – finding that a model relies on a tag it should not – and for communication, if their assumptions are stated. They are not a substitute for a model whose structure is understood.

### 11.5 Checking a model against physics

Before release, a soft sensor should pass a short plausibility check against process knowledge:

1.
Signs. For each input, the expected direction of its effect (from physics or experience) and the model’s direction. A wrong sign usually means collinearity, a confounded relation or a leaked variable.

2.
Monotonicity. Partial dependence or shape functions should be monotone where the physics is.

3.
Magnitudes. Sensitivities should be of plausible size – a 1 ∘C change of a tray temperature should not change the composition by a factor of ten.

4.
Extremes. Estimates at the edges of and slightly beyond the training range should remain physically possible (positive compositions, bounded fractions).



Example 11.5 A sign check of the column sensor

Task. Do the coefficients of the PLS sensor of the column have the signs the physics expects?

What we compute. For the column, higher temperatures at fixed pressure mean less butane, and higher pressure at fixed temperatures means more butane (the same temperature corresponds to a lighter mixture at higher pressure). The signs and sizes of the coefficients are compared with these expectations.

```
expected = {"T_tray6": "−", "T_tray12": "−", "T_bottom": "−", "P_top": "+"}
coef = pd.Series(pls.coef_, index=INPUTS)

```

Example 11_interpretability/plot_11_interpretability:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/11_interpretability/plot_11_interpretability.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/11_interpretability/plot_11_interpretability.ipynb)

Table 11.3. Sign check of the simulated column soft sensor (PLS on ln C4): expected sign of the effect of each input on the butane content at constant other inputs, the sign of the model coefficient, and the sensitivity in ln C4 per unit change of the input.

|  | expected | model | sensitivity [ln C4 per unit] |
|---|---|---|---|
| T_tray6 | − | + | 0.022 |
| T_tray12 | − | − | -0.096 |
| T_bottom | − | − | -0.12 |
| P_top | + | + | 0.647 |

What we see. Three of the four signs agree; the tray-6 temperature has a small positive coefficient (0.022) where a negative one is expected (table [11.3]).

Lesson. Individual coefficients of a multivariate model can show unexpected signs when inputs are strongly correlated: here the model combines the tray-6 temperature with the others into a difference. A wrong sign is a reason to look closer – at the latent variables, at the shape functions, at a model with fewer inputs – not automatically an error. The checks and their outcome belong in the soft sensor card.

### 11.6 Explaining the soft sensor to operators

For operators the most useful explanation is usually not a plot of coefficients but answers to three practical questions, displayed next to the estimate:

- Why did the estimate change? The two or three largest contributions over the last hours, in process terms (“bottom temperature −1.2 ∘C”).
- Can I trust it now? The prediction interval and the applicability-domain flag (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)); a clear visual distinction between a normal estimate and one outside the validated range.
- What happens if I change something? A what-if calculation for the main manipulated variables, with the warning that a data-driven model describes correlations, not necessarily causes.

The method in brief

Making a soft sensor interpretable.

1.
Prefer models that are interpretable by construction: linear models on physical features, additive models, semi-mechanistic models.

2.
Decompose estimates into input contributions; display the main contributions to operators.

3.
Use permutation importance, partial dependence and SHAP for debugging, with the correlation of inputs in mind.

4.
Run a plausibility check – signs, monotonicity, magnitudes, extremes – and document it in the card.

5.
Show the interval and the applicability-domain flag with every estimate.

Sample prompts for an AI assistant

- “Here are the coefficients of our PLS soft sensor with their input descriptions [paste]. Which signs agree with the process physics, which are suspicious, and why could a correlated input have an unexpected sign?”
- “Write a short explanation for operators of why the soft sensor estimate rose over the last four hours, given these input contributions [paste]. Use plain process language.”

### 11.7 Summary

- Interpretability is a design requirement: operators, engineers and reviewers need different explanations.
- Linear models give exact input contributions; PLS adds loadings and VIP; additive models show shape functions; semi-mechanistic models have physical parameters.
- Permutation importance, partial dependence and SHAP explain black boxes but are distorted by correlated inputs; use them for debugging and with stated assumptions.
- A plausibility check of signs, monotonicity, magnitudes and extremes belongs to every release.
- Operators need to know why the estimate changed, whether it can be trusted now, and what a change would do.

Next. A validated, explainable soft sensor is ready to leave the notebook. Chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration) shows how it is deployed in the plant and integrated with the automation system.

### Review questions



1.
Why are the contributions of a linear model exact, while SHAP values of a random forest are not unique?

2.
What does a contribution mean when the model predicts the logarithm of the target?

3.
Why can permutation importance mislead when inputs are correlated?

4.
Give two reasons why a coefficient of a multivariate model can have an unexpected sign.

5.
What information should accompany a soft sensor estimate on the operator display?

### Exercises



1.
Contributions in operation. Compute the contributions of the column soft sensor during the thermocouple drift in the operation period. Which input do they blame?

2.
Monotone additive model. Fit the additive model with only the pressure-compensated bottom temperature and check that its shape function is monotone over the whole range.

3.
Shapley values. Compute pss.explain.shapley_valuesfor twenty estimates of the random forest of table [11.1], once with the training data and once with a recent normal week as reference. How do the attributions change, and why?

4.
Sign check with fewer inputs. Refit the model with the pressure-compensated temperatures only. Do all signs now agree with expectations?
