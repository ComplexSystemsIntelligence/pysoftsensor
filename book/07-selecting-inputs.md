# 7 Selecting Inputs

> A historian offers hundreds of candidate inputs; a good soft sensor uses a handful.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html

## Chapter 7
Selecting Inputs

A historian offers hundreds of candidate inputs; a good soft sensor uses a handful. The models of chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning) work with whatever inputs they are given, and with correlated, noisy process data the choice of the inputs often matters more than the choice of the model. This chapter first shows why fewer inputs usually mean a better and more maintainable soft sensor, then gives a map of the selection methods – process knowledge, filter, wrapper and embedded methods, stability analysis and projection – and works through each on the simulated debutanizer column. It closes with the test that matters: do the selected inputs still work months later, when the process has changed? Where to install new measurements is a related but different question, treated in chapter [9](https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html#where-to-measure-sensor-placement) after the data reconciliation methods it builds on.

By the end of the chapter, the reader will be able to explain the statistical and practical cost of irrelevant inputs; screen candidates with process knowledge; rank inputs by correlation, mutual information, VIP scores and Lasso coefficients and recognise the redundancy trap of filter methods; run a time-ordered forward selection and an orthogonal least squares ranking; read a Lasso path; assess the stability of a selection; and compare candidate input sets on later operating data.

| Lifecycle stage | Model development: inputs |
|---|---|
| Good practice asks | Inputs justified by process knowledge and by data, stable across periods and operating regimes. |
| Question | Which measurements carry information about the target that will remain valid in future operation? |
| Input | Candidate tags, process knowledge, aligned training table. |
| Result | A small, physically plausible input set with evidence of its stability. |

### 7.1 Why fewer inputs

Every input of a soft sensor is an instrument that can fail, drift or be replaced, a tag that can be renamed in the historian, a signal whose behaviour changes when a controller is retuned. Each additional input therefore adds a maintenance obligation as well as information. Statistically, inputs that carry little information about the target increase the variance of the model without reducing its bias; with a few hundred laboratory results, a model with dozens of inputs starts to fit noise. Practically, a soft sensor with five well-understood inputs can be explained to operators and checked by an engineer; one with fifty cannot. 

Example 7.1 The price of irrelevant inputs

Task. How much accuracy do irrelevant inputs cost a soft sensor of the column?

What we compute. To the four informative inputs of the column (two tray temperatures, the bottom temperature, the top pressure) we add 5 to 80 inputs of pure random noise – stand-ins for tags that have nothing to do with the bottom composition – and evaluate a least-squares model and a PLS model of ln C4 by forward-chaining cross-validation against the true composition.

```
rng = np.random.default_rng(1)
GOOD = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
rows = 
for k in [0, 5, 10, 20, 40, 80]:
    Xk = table[GOOD].copy()
    for i in range(k):
        Xk[f"noise_{i}"] = rng.normal(size=len(Xk))  # tags unrelated to the target
    for name, model in [
        ("least squares", LinearRegression()),
        ("PLS", pss.models.PLSRegressor()),
    ]:
        pred = pss.validate.cross_val_predictions(pss.models.logged(model), Xk, table.y)
        rows.append((k, name, pss.validate.metrics(truth, pred)["RMSE"]))
noise = pd.DataFrame(rows, columns=["noise inputs", "model", "RMSE"]).pivot(
    index="noise inputs", columns="model", values="RMSE"
)
print(noise.round(4))

```

Example 07_inputs/plot_07_inputs:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)

![Figure 7.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/07_inputs/plot_07_inputs_1.png)

Figure 7.1. Error of linear soft sensors of the simulated column when irrelevant inputs (random noise) are added to the four informative ones (forward-chaining cross-validation, 332 laboratory results, error against the true composition).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)[Example `plot_07_inputs.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)

What we see. With the four informative inputs the error is 0.027 mol %. Ten irrelevant inputs raise it only slightly, twenty by 40 %; forty irrelevant inputs triple it for PLS and more than quadruple it for least squares; with eighty the two models are equally poor at 0.12–0.13 mol % (fig. [7.1]).

Lesson. With a few hundred laboratory results, every irrelevant input costs accuracy, and latent-variable models only delay the damage. A real historian holds hundreds of tags, most of them irrelevant for a given quality, so a selection step is not optional.

The goal of input selection is therefore not the smallest validation error at any price but the smallest set of inputs that is informative, robust and maintainable: informative about the target, robust against the changes the process will undergo, and maintainable by the people who will own the sensor. General introductions to variable and feature selection are given by [[66]] and, for regression in chemometrics, by [[67]]; [[68]] review the methods used with PLS, and [[69]] compare them on soft sensor problems. The [exploratory analysis](https://complexsystemsintelligence.github.io/data-mining/chapters/04-exploratory-analysis.html) and [regression](https://complexsystemsintelligence.github.io/data-mining/chapters/08-regression.html) chapters of the Data Science textbook [[11]] introduce correlation analysis, dimensionality reduction and regularised regression in a general setting.

### 7.2 A map of the methods

The methods differ in what question they answer (fig. [7.2]). Process knowledge asks whether there is a reason for an input to carry information. Filter methods score each input separately, without the final model, and answer whether it is informative on its own. Wrapper methods search for the subset with which a chosen model predicts best [[70]]. Embedded methods select inputs as a by-product of fitting a model with a penalty. Stability analysis checks whether a selection would come out the same on other data. Finally, projection methods such as PCA and PLS combine correlated inputs into a few latent variables instead of choosing among them; they reduce the dimension but not the number of instruments the sensor depends on.

![Figure 7.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/07-taxonomy.png)

Figure 7.2. A map of input selection methods, with the question each answers. In practice they are combined: process knowledge defines the candidates, filter and wrapper or embedded methods propose subsets, stability analysis and a test on later data decide.

The methods are complements, not competitors. A sound procedure uses process knowledge to define the candidates, one or two data-driven methods to propose subsets, and stability analysis and a test on later data to decide. The sections that follow take them in this order.

### 7.3 Candidates from process knowledge

Before any algorithm runs, process knowledge removes most candidates and adds a few new ones. Five questions are useful for every candidate.

Is there a physical path from the input to the target? Temperatures near the product draw, flows and compositions of feeds, energy inputs and reaction conditions have one. An input without a plausible path is likely to be a spurious correlation that will not survive a change of operation.

Is the input a set point or a controller output? Set points describe what the operators wanted, not what happened; controller outputs reflect the controller’s tuning as much as the process (?? 3.2). Both can be informative in historical data and misleading after a retuning or a change of control strategy, so they should be used only deliberately.

Is the input downstream of the target? A variable caused by the quality – the temperature of a downstream unit fed by the product – can be an excellent input, but it introduces delays and a dependency on the operation of that unit.

Can a combination carry the physics better than the raw tags? Pressure-compensated temperatures, temperature differences, ratios of flows, energy balances and residence times often condense several tags into one meaningful input (section [3.10](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#features-from-process-knowledge)).

Is the input reliable, and with what delay does it act? An instrument with frequent faults or a history of replacement is a poor input however informative it is. An input that acts with a delay needs a shifted window or lagged copies (sections [3.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#estimating-delays) and [4.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#dynamic-models)); the lag is part of the input’s definition and can be selected like the input itself.

For the column, the candidates are the eleven historian tags and the three pressure-compensated temperatures constructed in ?? 3.11; the target is the logarithm of the butane content. Process knowledge already tells us which inputs we expect to matter – the temperatures in the stripping section and the bottom, corrected for pressure – and which are suspect: the reboiler duty Q_reb, a controller output, and the flows and the sump level, whose relation to the composition depends on the control strategy.

### 7.4 Filter methods: ranking inputs

Filter methods score each input separately. They are fast and useful for screening hundreds of tags, but they cannot see redundancy – two inputs that carry the same information both score high – or interactions. Four scores are common.

Correlation – Pearson’s coefficient, or Spearman’s rank correlation for monotone nonlinear relations – measures linear (or rank) association with the target. Mutual information measures any statistical dependence, linear or not; for continuous variables the k-nearest-neighbour estimator of [[71]] is the usual choice. VIP scores (variable importance in projection) summarise how much each input contributes to the latent variables of a PLS model, weighted by the target variance they explain [[26], [68]]; inputs with VIP above one are usually considered important. Lasso coefficients – the absolute standardised coefficients of an L1-penalised regression, introduced in section [7.6] – are zero for inputs that the penalty removes. To counter the redundancy problem, the max-relevance, min-redundancy criterion of [[72]] ranks inputs by their mutual information with the target minus their average mutual information with the inputs already chosen. 

Example 7.2 Ranking the candidates of the column

Task. Rank the fourteen candidates of the column with four filter criteria.

What we compute. select.rank_inputs with absolute correlation, mutual information, VIP and Lasso coefficients, target ln C4, development period.

```
rank = pd.concat(
    [
        pss.select.rank_inputs(table[CAND], y_log, m)
        for m in ["corr", "mi", "vip", "lasso"]
    ],
    axis=1,
).round(3)

```

Example 07_inputs/plot_07_inputs:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)

Table 7.1. Ranking the candidate inputs of the simulated column with four filter criteria (target: ln C4, development period). The criteria agree on the top inputs – the pressure-compensated bottom and tray-12 temperatures – and differ in the middle; the Lasso keeps only one or two inputs of each correlated group.

|  | corr | mi | vip | lasso |
|---|---|---|---|---|
| T_bottom_pc | 0.993 | 1.83 | 1.4 | 0.38 |
| T_tray12_pc | 0.991 | 1.84 | 1.4 | 0.07 |
| T_tray6_pc | 0.961 | 0.912 | 1.34 | 0 |
| T_bottom | 0.955 | 1.23 | 1.33 | 0 |
| T_tray12 | 0.941 | 1.14 | 1.31 | 0 |
| T_tray6 | 0.881 | 0.801 | 1.23 | 0 |
| Q_reb | 0.798 | 0.689 | 1.11 | 0.015 |
| T_feed | 0.629 | 0.307 | 0.906 | 0.006 |
| P_top | 0.436 | 0.256 | 0.81 | 0 |
| T_top | 0.22 | 0.135 | 0.593 | 0 |
| F_bottom | 0.164 | 0.299 | 0.289 | 0.003 |
| F_reflux | 0.072 | 0.161 | 0.34 | 0 |
| F_feed | 0.033 | 0.231 | 0.186 | 0 |
| L_sump | 0.023 | 0 | 0.041 | 0.002 |

What we see. All criteria put the compensated bottom and tray-12 temperatures first (|r|=0.993 and 0.991). The next four places go to the other temperatures – all of them correlated with the first two. The reboiler duty ranks seventh on correlation and VIP, with |r|=0.80. The Lasso keeps the compensated bottom temperature with a large coefficient and gives small non-zero coefficients to five more inputs, among them Q_reb (table [7.1]).

Lesson. The ranking confirms the physics, and it also shows the two traps of filter methods. First, the top of the list is redundant: the six temperatures carry largely the same information, so choosing the top four by correlation gives four views of one effect. Second, a controller output ranks high because the controller moves it with the composition; its relation to the composition would change with a retuning.

### 7.5 Wrapper methods: selecting subsets

Wrapper methods search the space of input subsets, scoring each subset by the validated error of the model that will be used [[70]]. Exhaustive search is impossible beyond a dozen candidates, so greedy strategies are used. Forward selection starts from an empty set and adds, at each step, the input that reduces the cross-validated error most; backward elimination starts from all candidates and removes the least useful one; stepwise methods allow both moves. Metaheuristics such as genetic algorithms search more widely but multiply the risk of overfitting the validation data. Two rules are essential for soft sensors: the validation must be time-ordered, otherwise autocorrelated neighbours make every input look useful (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)); and the search must stop when the improvement is smaller than the uncertainty of the validation error, for example with the one-standard-error rule of section [4.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#partial-least-squares).

Orthogonal least squares (OLS) is a fast forward method from system identification [[73]]. At each step, the remaining candidates are orthogonalised with respect to the inputs already chosen (Gram–Schmidt), and the candidate whose orthogonal part explains the largest share of the target variance – its error reduction ratio (ERR) – is added. Because each step measures only the new information an input brings, OLS handles redundancy that filter methods miss. Chapter [18](https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html#energy-monitoring-with-soft-sensors) uses it for the root-cause analysis of energy deviations [[74]]. 

Example 7.3 Forward selection and orthogonal least squares

Task. Which inputs do the wrapper methods choose for the column?

What we compute. select.forward_selection with a three-component PLS model and forward-chaining validation, first forced to eight inputs to show the full path, then with its stopping rule; select.ols_ranking with six terms.

```
sel, path = pss.select.forward_selection(
    table[CAND], y_log, estimator=PLS3, max_features=8, tol=-1.0
)
chosen, _ = pss.select.forward_selection(
    table[CAND], y_log, estimator=PLS3
)  # stops itself
ols = pss.select.ols_ranking(table[CAND], y_log, max_terms=6)
print(path.round(4), "\nchosen with the stopping rule:", chosen)
print(ols.round(4))

```

Example 07_inputs/plot_07_inputs:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)

![Figure 7.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/07_inputs/plot_07_inputs_2.png)

Figure 7.3. Forward selection on the simulated column (PLS with up to three latent variables, target ln C4, forward-chaining cross-validation). After the first input the error changes by less than 3 %: further inputs fit the peculiarities of the period, and the differences are within the uncertainty of the validation.

Table 7.2. Orthogonal least squares ranking for ln C4 on the simulated column: error reduction ratio (ERR, the share of target variance explained by the new information of each input) and its cumulative sum.

| variable | ERR | cumulative |
|---|---|---|
| T_bottom_pc | 0.986 | 0.986 |
| Q_reb | 0.0005 | 0.987 |
| F_bottom | 0.0003 | 0.987 |
| T_feed | 0.0002 | 0.987 |
| T_tray6_pc | 0.0001 | 0.987 |
| T_tray12_pc | 0.0001 | 0.987 |

What we see. Both methods choose the compensated bottom temperature first; it alone explains 98.6 % of the variance of ln C4 (table [7.2]). The next inputs – Q_reb, T_feed, F_bottom – each add less than 0.05 %, and the forward-selection error moves between 0.0554 and 0.0570 without a clear trend (fig. [7.3]). The stopping rule keeps three inputs: the compensated bottom temperature, Q_reb and T_feed.

Lesson. Once the dominant input is in, the wrapper chooses among inputs whose contributions are smaller than the noise of the validation. Its choices there are driven by the particular period, and two of the three chosen inputs are exactly those that process knowledge flagged as suspect.

### 7.6 Embedded methods: selection by penalty

Embedded methods select inputs while fitting the model. The Lasso adds an L1 penalty to the least-squares criterion [[75]],

| 𝐛^=arg⁡min𝐛12n∥𝐲−𝐗𝐛∥2+λ∥𝐛∥1, | (7.1) |
|---|---|

where the inputs are standardised so that the penalty treats them equally. Unlike the ridge penalty of section [4.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#linear-regression-and-correlated-inputs), the L1 penalty sets coefficients exactly to zero, so a large λ gives a sparse model with few inputs, and decreasing λ lets inputs enter one by one. The Lasso path – the coefficients as functions of λ – shows the order of entry and the size of each effect. With correlated inputs the Lasso tends to keep one input of a group and drop the others, somewhat arbitrarily; the elastic net combines the L1 and L2 penalties and keeps correlated inputs together [[76]]. Tree ensembles provide another embedded measure, the importance of each input in the splits, but it is biased towards inputs with many distinct values and is unreliable with correlated inputs; chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors) discusses better ways of measuring the contribution of an input. 

Example 7.4 The Lasso path of the column

Task. In which order do the candidates enter a Lasso model of ln C4, and how large do their coefficients grow?

What we compute. sklearn.linear_model.lasso_path on the standardised candidates, for 80 penalties spanning four decades.

```
Z = StandardScaler().fit_transform(table[CAND])
alphas, coefs, _ = lasso_path(Z, y_log - y_log.mean(), n_alphas=80, eps=1e-4)
entry = {
    c: alphas[np.argmax(np.abs(coefs[j]) > 1e-8)]
    if np.any(np.abs(coefs[j]) > 1e-8)
    else 0
    for j, c in enumerate(CAND)
}
print("order of entry:", sorted(entry, key=entry.get, reverse=True)[:6])

```

Example 07_inputs/plot_07_inputs:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)

![Figure 7.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/07_inputs/plot_07_inputs_3.png)

Figure 7.4. Lasso path for ln C4 on the simulated column: standardised coefficients of the candidate inputs as the penalty decreases (left to right). The six inputs that enter first are coloured. The compensated bottom temperature dominates at every penalty; the others enter late with small coefficients.

What we see. The compensated bottom temperature enters first and carries almost the whole effect along the path. The compensated tray-12 temperature enters second; then Q_reb, F_bottom, T_feed and L_sump, all with coefficients below 0.03 in standardised units (fig. [7.4]). At the smallest penalties the coefficients of the correlated temperatures change abruptly as they trade effect among themselves.

Lesson. The path separates the one strong effect from a tail of weak ones. Where to cut the tail is the real decision, and the cross-validated penalty is a poor guide when the candidates in the tail are all equally weak.

### 7.7 Is the selection stable?

A selection is only useful if it would come out roughly the same on other data from the same process. Repeating the selection on different periods, on bootstrap samples or in different operating regimes is a cheap and underused diagnostic [[68]]. Stability selection formalises the idea [[77]]: the Lasso is fitted on many random half-samples of the data, and each input’s selection frequency – the share of fits in which its coefficient is non-zero – is recorded. Inputs selected in a large majority of the fits are stable. For autocorrelated process data the half-samples should consist of contiguous blocks, so that neighbouring, nearly identical samples do not appear on both sides; select.stability_selection draws blocks of ten consecutive laboratory results. 

Example 7.5 How stable is the selection?

Task. Repeat the forward selection on three overlapping halves of the development period, and compute the stability-selection frequencies of the candidates.

What we compute. select.forward_selection (up to four inputs) on each half; select.stability_selection with 200 half-samples.

```
rows = 
n = len(table)
for name, (a, b) in {
    "first half": (0, 0.5),
    "middle half": (0.25, 0.75),
    "second half": (0.5, 1.0),
}.items():
    t = table.iloc[int(a * n) : int(b * n)]
    s, _ = pss.select.forward_selection(
        t[CAND], np.log(t.y), estimator=PLS3, max_features=4
    )
    rows.append((name, ", ".join(s)))
freq = pss.select.stability_selection(table[CAND], y_log, n_resamples=200)
print(freq.round(2))

```

Example 07_inputs/plot_07_inputs:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)

Table 7.3. Forward selection (up to four inputs) repeated on three overlapping halves of the development period of the simulated column. Only the first input is stable; the rest change from period to period.

| period | selected inputs (in order) |
|---|---|
| first half | T_bottom_pc, Q_reb, F_reflux, T_feed |
| middle half | T_bottom_pc |
| second half | T_bottom_pc, F_bottom, F_reflux, F_feed |

![Figure 7.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/07_inputs/plot_07_inputs_4.png)

Figure 7.5. Stability selection on the simulated column: share of 200 Lasso fits on block half-samples in which each input has a non-zero coefficient. Inputs above the threshold of 0.6 (dashed) are counted as stable.

What we see. The compensated bottom temperature is chosen first in every period; the other inputs differ completely between the periods (table [7.3]). Stability selection gives the compensated bottom temperature a frequency of 1.00, but it also gives high frequencies to Q_reb (0.92), T_feed (0.91) and L_sump (0.82), while the compensated tray-12 temperature, physically the second-best input, reaches only 0.59 (fig. [7.5]).

Lesson. Unstable wrapper selections are a warning that the later inputs owe their place to the period, not to the process. Stability selection is more informative, but it measures reproducibility within the development data, not validity under future conditions: an input that consistently correlates with the target because of the control strategy is stably selected and still unreliable. The Lasso’s preference for one input of a correlated group also lowers the frequency of the tray-12 temperature, which is redundant with the bottom temperature rather than uninformative.

### 7.8 Do the selected inputs survive later operation?

The decisive test of an input set is the one the soft sensor will face: training on the development period and estimating in later operation, when the process has changed. In the simulated column, the operation period after May contains a feed change that the development period never saw. 

Example 7.6 Six input sets in later operation

Task. Compare the input sets proposed in this chapter on the development period and in later operation.

What we compute. For each set – all candidates, the top four by correlation, the forward selection with its stopping rule, the non-zero Lasso coefficients, the stable inputs of stability selection, and the three compensated temperatures chosen by process knowledge – a PLS model of ln C4 is evaluated by forward-chaining validation on the development period and, trained on the whole development period, on the operation period. Errors are measured against the true composition.

```
Pops = compensate(ops.process)
sets = {
    "all 14 candidates": CAND,
    "top 4 by correlation": rank["corr"]
    .sort_values(ascending=False)
    .index[:4]
    .tolist(),
    "forward selection (stopping rule)": chosen,
    "Lasso (non-zero)": rank.index[rank["lasso"] > 0].tolist(),
    "stability selection (freq. >= 0.6)": freq.index[freq >= 0.6].tolist(),
    "knowledge: 3 compensated temperatures": [
        "T_tray6_pc",
        "T_tray12_pc",
        "T_bottom_pc",
    ],
}
rows = 
for name, inp in sets.items():
    cv = pss.validate.cross_val_predictions(
        pss.models.logged(pss.models.PLSRegressor()), table[inp], table.y
    )
    model = pss.models.logged(pss.models.PLSRegressor()).fit(table[inp], table.y)
    to = pss.prep.align_lab(Pops, ops.lab, inputs=inp, value_col="true")
    rows.append(
        (
            name,
            len(inp),
            pss.validate.metrics(truth, cv)["RMSE"],
            pss.validate.metrics(to.y, model.predict(to[inp]))["RMSE"],
        )
    )
sets_tab = pd.DataFrame(
    rows, columns=["input set", "inputs", "RMSE development (CV)", "RMSE operation"]
).set_index("input set")

```

Example 07_inputs/plot_07_inputs:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/07_inputs/plot_07_inputs.ipynb)

Table 7.4. Input sets for the simulated column, compared by their error on the development period (forward-chaining cross-validation) and in later operation after a feed change (model trained on the whole development period). Errors against the true composition in mol %.

| input set | inputs | RMSE development (CV) | RMSE operation |
|---|---|---|---|
| all 14 candidates | 14 | 0.037 | 0.165 |
| top 4 by correlation | 4 | 0.032 | 0.153 |
| forward selection (stopping rule) | 3 | 0.024 | 0.203 |
| Lasso (non-zero) | 6 | 0.028 | 0.158 |
| stability selection (freq. >= 0.6) | 5 | 0.022 | 0.2 |
| knowledge: 3 compensated temperatures | 3 | 0.024 | 0.154 |

What we see. On the development period the data-driven sets look best: stability selection reaches 0.022 mol %, the forward selection and the knowledge set 0.024, all candidates 0.037. In operation every set degrades – the feed change is a new condition – but the ranking reverses. The three compensated temperatures (0.154) and the top four temperatures by correlation (0.153) degrade least; the sets that contain the controller output Q_reb and the feed temperature degrade most: forward selection 0.203, stability selection 0.200 (table [7.4]).

Lesson. The inputs that won on the development data by a small margin lost in operation by a large one, because their relation to the composition belonged to the operating conditions of the development period. The knowledge-based set, which no data-driven method chose, is the most robust. Data-driven selection is a powerful screen, but the final choice must pass the test of physics and of later data. Chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance) shows how the remaining error of the feed change is removed by adaptation.

A last practical point: a small redundant set, such as the three compensated temperatures, is preferable to a single input even when the single input is as accurate, because the sensor then survives the failure of one thermocouple, and the disagreement between redundant inputs is itself a monitoring signal (chapter [13](https://complexsystemsintelligence.github.io/pysoftsensor/book/13-monitoring-and-continuous-validation.html#monitoring-and-continuous-validation)).

The method in brief

Selecting the inputs of a soft sensor.

1.
List candidates with process knowledge; remove inputs without a physical path, flag set points and controller outputs, add physically motivated combinations and the delays with which inputs act.

2.
Rank the candidates with several filter criteria and look for agreement; remember that the top of a ranking is often redundant.

3.
Propose subsets with a wrapper method (time-ordered validation, one-standard-error stopping) or an orthogonal least squares ranking, and with the Lasso path.

4.
Check the stability of the selection over periods, regimes and block half-samples.

5.
Test the candidate sets on a later period of operation; prefer the physically justified set when the data-driven alternatives win only by a small margin.

6.
Prefer a small redundant set to a single input when the sensor must survive instrument faults.

Sample prompts for an AI assistant

- “Here are the candidate inputs of our soft sensor with their descriptions [paste]. For each, say whether it is a measured process variable, a set point, a controller output or a calculated value, and whether you see a physical path to [target]. Mark uncertain cases.”
- “Our forward selection picks different inputs in different years. Suggest ways to make the selection more stable and explain the trade-offs. Cite only methods you are sure exist.”

### 7.9 Summary

- Every irrelevant input costs accuracy and maintenance; with a few hundred laboratory results the cost is large.
- Process knowledge defines the candidates: physical paths, flagged set points and controller outputs, physically motivated combinations, delays.
- Filter methods (correlation, mutual information, VIP, Lasso coefficients) screen quickly but miss redundancy; max-relevance, min-redundancy criteria address it.
- Wrapper methods (forward, backward, stepwise, orthogonal least squares) select subsets for a given model; they need time-ordered validation and a stopping rule.
- Embedded methods (Lasso, elastic net) select by penalty; the Lasso path shows the order of entry and the size of the effects.
- Selections beyond the dominant inputs are often unstable; stability selection measures reproducibility, but not validity under future conditions.
- The decisive test is later operation, where physically justified inputs often beat inputs that won on the development data.

Next. The inputs chosen here are measurements, and measurements contain errors that balances can reveal. Chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion) shows how data reconciliation and data fusion improve and check the inputs and estimates of a soft sensor.

### Review questions



1.
Why do irrelevant inputs harm a model fitted to a few hundred laboratory results?

2.
Why should controller outputs and set points be used as inputs only deliberately?

3.
What is the redundancy trap of filter methods, and how does orthogonal least squares avoid it?

4.
Why must wrapper selection use time-ordered validation?

5.
How does the Lasso differ from ridge regression, and why does it select inputs?

6.
What does stability selection measure, and what does it not measure?

7.
Why can an input set that wins on the development data lose in operation?

### Exercises



1.
Fewer laboratory results. Repeat ?? 7.1 with only every third laboratory result. How many irrelevant inputs does it take to double the error?

2.
Elastic net. Replace the Lasso in ?? 7.4 with ElasticNetCV and compare the inputs it keeps. Does it keep the correlated temperatures together?

3.
Max-relevance, min-redundancy. Implement a greedy mRMR ranking with mutual_info_regression and compare its first five inputs with those of table [7.1].

4.
Regimes. Run stability selection separately on the summer and winter specifications. Which inputs are stable in both?

5.
Lagged inputs. Add the feed flow and the reboiler duty with delays of 15, 30 and 60 minutes to the candidates and repeat ?? 7.6. Do any lagged inputs survive?
