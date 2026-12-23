# 9 Where to Measure: Sensor Placement

> The previous chapters took the measurements as given and asked how to use them. Sometimes the measurements themselves can still be chosen: in the design of a new plant, in a revamp, when an analyser is to be installed, or when a…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html

## Chapter 9
Where to Measure: Sensor Placement

The previous chapters took the measurements as given and asked how to use them. Sometimes the measurements themselves can still be chosen: in the design of a new plant, in a revamp, when an analyser is to be installed, or when a soft sensor project reveals that the existing instruments do not carry enough information about the quality. This chapter treats the choice of measurement locations as an estimation problem. It starts with a question everybody can picture – where to hang a few thermometers to know the average temperature of a corridor – to introduce the criterion: the variance of the best estimate of the target given the chosen measurements. It then explains the greedy algorithm and why it works well, applies it to the simulated debutanizer column, and extends it to the two complications of real plants: several operating regimes, and sensors that fail. When cost, accuracy and fault tolerance compete, all designs are compared at once on their Pareto front. A discussion of redundancy, which links placement with the data reconciliation of chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion), and of where the covariance comes from closes the chapter.

By the end of the chapter, the reader will be able to formulate sensor placement as the minimisation of a conditional variance; compute this variance from a covariance matrix and the measurement noise; run greedy placement and explain its strengths and limits; recognise why the individually best sensors are rarely the best set; design placements that cover several operating regimes and tolerate the loss of a sensor; and explain when redundancy is worth paying for.

| Lifecycle stage | Design: instrumentation |
|---|---|
| Good practice asks | Measurement locations chosen for estimability, robustness and cost, with the residual uncertainty documented. |
| Question | Where should new sensors go so that the target can be estimated reliably in all expected conditions? |
| Input | Covariance of candidate measurements and target (historian or process model), sensor noise and cost, operating regimes. |
| Result | An ordered list of sensors with the remaining uncertainty after each, checked over regimes and sensor failures. |

### 9.1 Measuring to estimate

Instrumentation is usually designed for control and safety: each loop needs its measurement, each hazard its trip. Measurements for estimation follow a different logic. A soft sensor does not need a measurement of the target – that is what it replaces – but measurements that together carry as much information about the target as possible. Whether a location is informative depends on what else is measured: a second thermocouple next to the first adds almost nothing, while a pressure transmitter, which explains why the temperature moves without a change of composition, can add a lot.

The classical formulation of the sensor placement problem is to choose, among candidate locations, the set that gives the most accurate estimate of the variables of interest at an acceptable cost [[86]]. In process systems engineering the problem has been studied mostly for observability and redundancy in networks of flows – whether each flow can be computed from the measured ones, and whether gross errors can be detected – which the data reconciliation book develops in its chapter [Designing measurement networks](https://complexsystemsintelligence.github.io/datareconciliation/book/09-designing-measurement-networks.html) [[13]]. For soft sensors, the natural criterion is statistical: how uncertain does the estimate of the quality remain once the chosen sensors are installed?

### 9.2 The variance criterion

Suppose the candidate measurements 𝐳 and the target t vary jointly around their means with covariance Σ, and every sensor adds independent noise of variance rs. If the sensors in a set S are installed, the best linear estimate of the target from their readings has the error variance

| σt∣S2=σt2−ΣtS(ΣSS+𝐑S)−1ΣSt, | (9.1) |
|---|---|

where σt2 is the variance of the target, ΣSS the covariance of the chosen measurements, ΣtS their covariance with the target, and 𝐑S the diagonal matrix of their noise variances. The formula is the conditional variance of a Gaussian vector; for non-Gaussian variables it is still the error variance of the best linear estimate, which is what a PLS soft sensor provides. The share 1−σt∣S2∕σt2 is the fraction of the target’s variance that the sensors explain. Reading eq. ([9.1]) term by term shows what makes a good set: large covariance with the target (the numerator), small covariance among the chosen sensors (redundant sensors make ΣSS nearly singular and add little), and small noise. select.conditional_variance evaluates the formula for any set.

Minimising eq. ([9.1]) over all sets of k sensors is a combinatorial problem: with 50 candidates and 5 sensors there are more than two million sets. The greedy algorithm adds, at each step, the candidate that lowers the variance most (fig. [9.1]). It is not guaranteed to find the best set, but it comes close: for objectives with diminishing returns – submodular set functions, where a sensor adds less the more sensors are already present – greedy selection achieves at least 63 % (1−1∕e) of the optimal improvement [[87]]. Variance reduction is not exactly submodular, but it is close enough for similar guarantees to hold approximately [[88]], and [[89]] showed that greedy placement works well for Gaussian-process models of spatial fields.

![Figure 9.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/09-greedy.png)

Figure 9.1. Greedy sensor placement. Starting from an empty set, the candidate that lowers the (worst-case) variance of the target most is added, until the budget is spent or the required accuracy is reached. Scenarios – operating regimes, the loss of a sensor – enter through the variance that is minimised.



Example 9.1 Thermometers in a corridor

Task. The temperature along a 10 m corridor varies around 20 ∘C: neighbouring points are similar, points more than a few metres apart nearly independent. Where should one to five thermometers hang to estimate the average temperature of the corridor?

What we compute. The temperature is modelled as a random field with a standard deviation of 1 K and an exponential correlation with a length of 2 m; the average over the corridor is a linear function of the field, so its covariances with the candidate points follow directly. Candidates are every 0.5 m; each thermometer has 0.1 K noise. The greedy design is compared with evenly spaced thermometers (simulated data).

```
x = np.linspace(0, 10, 101)  # fine grid [m]
K = np.exp(-np.abs(x[:, None] - x[None, :]) / 2.0)  # covariance, 1 K standard deviation
avg = np.full(len(x), 1 / len(x))  # the average is a linear functional
cand = [f"x={v:.1f}" for v in x[::5]]  # candidate positions every 0.5 m
idx = {f"x={v:.1f}": i for i, v in enumerate(x) if i % 5 == 0}
C = pd.DataFrame(0.0, index=cand + ["mean"], columns=cand + ["mean"])
for a in cand:
    for b in cand:
        C.loc[a, b] = K[idx[a], idx[b]]
    C.loc[a, "mean"] = C.loc["mean", a] = K[idx[a]] @ avg
C.loc["mean", "mean"] = avg @ K @ avg
corridor = pss.select.greedy_sensor_placement(C, "mean", 5, noise=0.1**2)
print(corridor.round(3))
even = {
    n: [
        f"x={round(v * 2) / 2:.1f}"
        for v in np.linspace(10 / (2 * n), 10 - 10 / (2 * n), n)
    ]
    for n in [1, 2, 3, 4, 5]
}  # evenly spaced, for comparison

```

Example 09_placement/plot_09_placement:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/09_placement/plot_09_placement.ipynb)

![Figure 9.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/09_placement/plot_09_placement_1.png)

Figure 9.2. Placing thermometers to estimate the average temperature of a 10 m corridor (simulated temperature field, correlation length 2 m). Left: five realisations of the field and the first four greedy positions, numbered in the order chosen. Right: share of the variance of the average explained by greedy and by evenly spaced thermometers.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/09_placement/plot_09_placement.ipynb)[Example `plot_09_placement.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)

What we see. The first thermometer goes to the middle (5.0 m) and explains 41 % of the variance of the average. The second and third go to 2.0 and 8.0 m, raising the share to 60 and 79 %; the fourth and fifth fill the gaps at 3.5 and 6.5 m (83 and 88 %). Evenly spaced thermometers do slightly better for two, four and five sensors (65, 85 and 90 %) (fig. [9.2]).

Lesson. Each new thermometer goes where the existing ones know least, which is why the design spreads out. Because the greedy algorithm never moves a sensor it has placed, its first choice (the middle) constrains the later ones; a design that is optimal for two sensors need not contain the design optimal for one. The loss is small, and for real plants, where candidate locations are irregular and sensors are added over the years, the greedy order – what to install first, what next – is itself valuable.

### 9.3 Placing sensors on the column

On a process unit the candidates are not points of a field but measurements of different kinds, and the covariance must be estimated. For existing measurements it can be computed from historian data; for new locations it must come from a process model, run under representative disturbances (section [9.7]). 

Example 9.2 Which measurements does the column need?

Task. Suppose the eleven measurements of the column were candidates for a new installation. In which order should they be installed to estimate ln C4, and how does the greedy design compare with simply taking the individually best sensors?

What we compute. The covariance of the hourly means of the eleven tags and of ln C4 is estimated from the running periods of the development data; noise standard deviations are 0.1 K for temperatures, 0.02 bar for the pressure and 0.3 units for the other tags. select.greedy_sensor_placement chooses five sensors; for comparison, the sensors are ranked by the variance each explains alone.

```
column = pss.datasets.make_column()
dev, ops = column.split("2026-05-01")
TAGS = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump"
]
run = dev.truth.running
H = dev.process.loc[run, TAGS].resample("1h").mean()
H["lnC4"] = np.log(dev.truth.C4_bottom[run].resample("1h").mean())
H["mode"] = dev.truth["mode"][run].resample("1h").first()
H = H.dropna()
NOISE = {
    c: 0.1**2 if c.startswith("T") else (0.02**2 if c == "P_top" else 0.3**2)
    for c in TAGS
}
cov = H[TAGS + ["lnC4"]].cov()
greedy = pss.select.greedy_sensor_placement(cov, "lnC4", 5, noise=NOISE)
single = pd.Series(
    {
        c: 1
        - pss.select.conditional_variance(cov, "lnC4", [c], NOISE)
        / cov.loc["lnC4", "lnC4"]
        for c in TAGS
    }
).sort_values(ascending=False)
best_single = [
    1
    - pss.select.conditional_variance(cov, "lnC4", single.index[:k].tolist(), NOISE)
    / cov.loc["lnC4", "lnC4"]
    for k in range(1, 6)
]

```

Example 09_placement/plot_09_placement:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/09_placement/plot_09_placement.ipynb)

Table 9.1. Sensor placement for ln C4 on the simulated column (covariance of hourly means, development period). Greedy placement compared with the individually best sensors: share of the variance of ln C4 explained by the first one to five sensors of each design.

| sensors | greedy sensor | explained (greedy) | best individual sensors | explained (individual) |
|---|---|---|---|---|
| 1 | T_bottom | 0.927 | T_bottom | 0.927 |
| 2 | P_top | 0.997 | T_tray12 | 0.94 |
| 3 | T_tray12 | 0.997 | T_tray6 | 0.953 |
| 4 | Q_reb | 0.997 | Q_reb | 0.959 |
| 5 | T_tray6 | 0.997 | T_feed | 0.962 |

What we see. Both designs start with the bottom temperature, which alone explains 92.7 % of the variance. The greedy design adds the top pressure second and reaches 99.7 %; the individually best second sensor is the tray-12 temperature, which reaches only 94.0 %, and even five individually best sensors (96.2 %) do not reach two greedy ones (table [9.1]).

Lesson. The pressure explains almost nothing on its own, but it explains why the bottom temperature moves without a change of composition – the same physics as the pressure compensation of ?? 3.11. Ranking sensors one by one picks redundant temperatures; the conditional criterion picks complementary measurements. This is the placement counterpart of the redundancy trap of filter methods (?? 7.2).

### 9.4 One design for several operating regimes

The covariance of a process is not one matrix: it changes with the operating regime. A sensor that is informative in one product grade may be useless in another, and a design optimised on the dominant regime may leave the others poorly covered. The remedy is to optimise over the regimes jointly, for example by minimising the worst relative variance over all regimes or a weighted average of them. [[83]] formulated regime-dependent placement for data reconciliation as a multi-objective problem whose Pareto front shows the trade-off between regimes. greedy_sensor_placement accepts a dictionary of covariance matrices, one per regime, and minimises their mean or their maximum. 

Example 9.3 Winter and summer

Task. Does the column need a different design for its winter and summer specifications?

What we compute. Separate covariances are estimated for the two specifications; for one to three sensors, the worst-case design (criterion="max") is computed and compared with the designs that are optimal for each regime alone.

```
covs = {m: H.loc[H["mode"] == m, TAGS + ["lnC4"]].cov() for m in ["winter", "summer"]}
rows = 
for k in [1, 2, 3]:
    own = {
        m: pss.select.greedy_sensor_placement(covs[m], "lnC4", k, NOISE).sensor.tolist()
        for m in covs
    }
    joint = pss.select.greedy_sensor_placement(
        covs, "lnC4", k, NOISE, criterion="max"
    ).sensor.tolist()
    expl = [
        1
        - pss.select.conditional_variance(covs[m], "lnC4", joint, NOISE)
        / covs[m].loc["lnC4", "lnC4"]
        for m in covs
    ]
    differ = [
        f"{m}: {’, ’.join(sorted(set(own[m]) - set(joint)))}"
        for m in covs
        if set(own[m]) != set(joint)
    ]
    rows.append([k, ", ".join(joint)] + expl + ["; ".join(differ) or "same"])
regimes = pd.DataFrame(
    rows,
    columns=[
        "sensors", "worst-case design", "explained in winter",
        "explained in summer", "regime optimum differs"
    ],
).set_index("sensors")

```

Example 09_placement/plot_09_placement:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/09_placement/plot_09_placement.ipynb)

Table 9.2. Placement over two operating regimes of the simulated column: the worst-case design for one to three sensors, the share of the variance of ln C4 it explains in each regime, and where the optimum of a single regime differs from it.

| sensors | worst-case design | explained in winter | explained in summer | regime optimum differs |
|---|---|---|---|---|
| 1 | T_bottom | 0.687 | 0.559 | same |
| 2 | T_bottom, P_top | 0.972 | 0.984 | same |
| 3 | T_bottom, P_top, Q_reb | 0.974 | 0.984 | summer: T_tray12 |

What we see. For one and two sensors the regimes agree: the bottom temperature, then the top pressure. But one sensor explains 69 % of the variance in winter and only 56 % in summer, while two explain 97 and 98 %. Only the third sensor differs: the summer optimum would take the tray-12 temperature instead of the reboiler duty, and the difference is below 0.1 % (table [9.2]).

Lesson. In this column the same physics holds in both regimes, so one design serves both – but a single sensor would have been markedly worse in summer, which a winter-only study would not have revealed. Where regimes differ physically – different catalysts, feeds or products – the designs diverge, and the joint criterion makes the compromise explicit.

### 9.5 When a sensor fails

Sensors fail, drift and are taken out for maintenance. A design that relies on one dominant sensor estimates nothing while that sensor is out. A fault-tolerant design scores every candidate set by its worst case after the loss of any one sensor (tolerate_failures=1). It deliberately buys redundancy: a second sensor that can take over the role of the most important one. 

Example 9.4 A design that survives the loss of a sensor

Task. Choose three sensors for the column (winter covariance) so that the estimate stays usable if any one of them fails.

What we compute. Greedy placement with and without tolerate_failures=1; for each design, the share of the variance explained with all sensors working and after the worst single loss.

```
covw = covs["winter"]
v0w = covw.loc["lnC4", "lnC4"]
plain = pss.select.greedy_sensor_placement(covw, "lnC4", 3, NOISE).sensor.tolist()
robust = pss.select.greedy_sensor_placement(
    covw, "lnC4", 3, NOISE, tolerate_failures=1
).sensor.tolist()
rows = 
for name, S in [("greedy", plain), ("fault-tolerant greedy", robust)]:
    intact = 1 - pss.select.conditional_variance(covw, "lnC4", S, NOISE) / v0w
    losses = {
        s: 1
        - pss.select.conditional_variance(covw, "lnC4", [t for t in S if t != s], NOISE)
        / v0w
        for s in S
    }
    worst = min(losses, key=losses.get)
    rows.append((name, ", ".join(S), intact, losses[worst], worst))
failures = pd.DataFrame(
    rows,
    columns=[
        "design", "sensors", "explained, all working",
        "explained, worst single loss", "sensor lost"
    ],
).set_index("design")

```

Example 09_placement/plot_09_placement:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/09_placement/plot_09_placement.ipynb)

Table 9.3. Fault-tolerant sensor placement on the simulated column (winter covariance, three sensors): share of the variance of ln C4 explained with all sensors working and after the loss of the most critical sensor.

| design | sensors | explained, all working | explained, worst single loss | sensor lost |
|---|---|---|---|---|
| greedy | T_bottom, P_top, Q_reb | 0.974 | 0.0568 | T_bottom |
| fault-tolerant greedy | T_bottom, T_tray12, P_top | 0.974 | 0.782 | P_top |

What we see. Both designs explain 97.4 % with all sensors working. If the bottom temperature fails, the plain greedy design (bottom temperature, pressure, reboiler duty) explains only 5.7 %; the fault-tolerant design (bottom temperature, tray-12 temperature, pressure) still explains 78 % after its worst loss, that of the pressure (table [9.3]).

Lesson. Fault tolerance costs nothing here when all sensors work and saves the estimate when one fails. The fault-tolerant design contains two temperatures that can stand in for each other – the redundancy that section [7.8](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#do-the-selected-inputs-survive-later-operation) recommended for the choice of inputs, now derived from the design criterion.

### 9.6 Several objectives at once: the Pareto front

The greedy designs of the previous sections optimise one criterion at a time: the variance, then the variance over regimes, then the variance after a failure. In a real project these goals compete with each other and with the budget. A cheap design may be accurate but fragile; a fault-tolerant one may cost more or be slightly less accurate. Instead of fixing weights in advance, the designs can be compared on all objectives together and the Pareto front extracted: the sets that no other set beats in every objective at once. The engineer then chooses on the front, seeing what each improvement costs. Dörgő and Abonyi formulated sensor placement for data reconciliation in exactly this way, with costs, the precision of the reconciled estimates and the ability to detect gross errors as objectives [[83]]; the data reconciliation book develops this multi-objective view in its chapter [Designing measurement networks](https://complexsystemsintelligence.github.io/datareconciliation/book/09-designing-measurement-networks.html) [[13]]. For a soft sensor the natural objectives are the cost of the sensors, the share of the variance of the target left unexplained in the worst regime, and the same share after the worst loss of a sensor. With a dozen candidates, every set can be evaluated; select.pareto_sensor_placement does this and marks the front. 

Example 9.5 Cost, accuracy and fault tolerance on the column

Task. Choose sensors for the column when cost, accuracy and fault tolerance all matter. Which designs are on the Pareto front, what is the cheapest design that explains at least 95 % of the variance of ln C4 in both regimes, and what is the cheapest design that still explains 80 % after the loss of any one sensor?

What we compute. All sets of up to six of the eleven candidates are scored with the winter and summer covariances of ?? 9.3; the unexplained shares are those of the worse regime. The costs are assumptions of the example: 1 for a thermocouple, 2 for a pressure or level transmitter, 3 for a flow meter or a duty calculation.

```
COST = {c: 1.0 if c.startswith("T") else (2.0 if c.startswith(("P", "L")) else 3.0)
        for c in TAGS}  # thermocouple 1, pressure and level 2, flow and duty 3
sets = pss.select.pareto_sensor_placement(covs, "lnC4", NOISE, COST, max_sensors=6)
front = sets[sets.pareto]
print(f"sets evaluated: {len(sets)}, on the Pareto front: {len(front)}")
cheap95 = front[front.unexplained <= 0.05].sort_values("cost").iloc[0]
robust80 = front[front.unexplained_after_failure <= 0.20].sort_values("cost").iloc[0]
for name, r in [("cheapest with >= 95 % explained", cheap95),
                ("cheapest with >= 80 % after any single loss", robust80)]:
    print(f"{name}: {r.sensors} (cost {r.cost:.0f}); explained "
          f"{1 - r.unexplained:.3f}, after worst loss {1 - r.unexplained_after_failure:.3f}")

```

Example 09_placement/plot_09_placement:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/09_placement/plot_09_placement.ipynb)

![Figure 9.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/09_placement/plot_09_placement_2.png)

Figure 9.3. All 1485 sensor sets of up to six of the column’s eleven candidates (simulated column, both regimes): cost against the share of the variance of ln C4 explained in the worse regime, coloured by the share explained after the worst loss of one sensor. Circled: the 22 designs of the three-objective Pareto front. A is the cheapest design explaining at least 95 %, B the cheapest that keeps 80 % after any single loss.

What we see. Of the 1485 sets, 22 are on the front (fig. [9.3]). The cheapest accurate design A is the bottom temperature with the top pressure, at a cost of 3: it explains 97.2 % of the variance in the worse regime, but only 2.2 % after its worst loss, because nothing replaces the bottom temperature. The cheapest robust design B uses four thermocouples (top, tray 6, tray 12 and bottom) at a cost of 4: it explains 88.7 % with all sensors working and still 83.9 % after its worst loss. The worst-case greedy design of ?? 9.3 with three sensors (bottom temperature, pressure, reboiler duty) costs 6 and is not on the front: a design that is good in one objective is dominated once cost and fault tolerance are counted.

Lesson. The front replaces a debate about weights with a visible trade-off: one unit of cost buys the step from a fragile 97 % to a robust 89 %. Exhaustive evaluation is possible here because the candidates are few; with hundreds of candidates the same front is searched by multi-objective metaheuristics such as NSGA-II, as the data reconciliation book shows on a steam network of sixteen streams, where NSGA-II finds the exact front after evaluating less than 2 % of the sets.

### 9.7 Redundancy, observability and the source of the covariance

Fault tolerance is one reason for redundancy; gross error detection is another. When measurements are reconciled with balance equations (chapter [8](https://complexsystemsintelligence.github.io/pysoftsensor/book/08-data-reconciliation-and-data-fusion.html#data-reconciliation-and-data-fusion)), a measurement that adds little to the estimate may be what makes an error in another measurement detectable and locatable: a flow that is measured and can also be computed from a balance is redundant, and only redundant measurements can be checked. Placement for reconciliation therefore considers observability (can each variable of interest be determined?), redundancy (can each be checked?) and the precision of the reconciled estimates together [[13], [83], [86]]. The variance criterion of this chapter covers precision; the other two are structural properties of the balance equations. The data reconciliation book turns all three into numbers that can be optimised together ([chapter 9](https://complexsystemsintelligence.github.io/datareconciliation/book/09-designing-measurement-networks.html)): a QR decomposition of the balances gives observability, the degree of redundancy and the degree of estimability – how many sensors must fail before a variable can no longer be computed; the eigenvalues of the information matrix give A-, D- and E-optimal precision; the power of the measurement test gives the ability to catch a faulty sensor; and the balances of several operating regimes enter as local linear models. Its placement module provides these criteria and the NSGA-II, MOGA and simulated-annealing searches, with two applications that connect directly to this book: a heat exchanger network in two regimes, and the time balances of an assembly line, whose activity-time software sensor is the subject of section [6.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#activity-times-on-an-assembly-line).

Every placement study rests on the covariance in eq. ([9.1]), and its source decides how far the result can be trusted. For existing measurements, historian data give it directly, as in ?? 9.2, but only for the conditions the plant has visited and under its current control strategy: closed-loop data reflect the controllers (?? 3.2), and a new controller changes the covariance. For new locations – a tray that has no thermocouple, an analyser that does not exist yet – the covariance must come from a process model: a dynamic simulator, or a steady-state model run over the expected disturbances and set-point changes, with the control system included. The simulator of the debutanizer used in this book is exactly such a tool. Linearised models give the covariance analytically from the gains of the process; the classic choice of the temperature-control tray of a distillation column by the sensitivity of tray temperatures to the manipulated variables is an instance of this reasoning [[44]].

Finally, the laboratory is itself a sensor whose placement in time can be designed: how often samples are taken, and when. A soft sensor that is adapted with laboratory results (chapter [14](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#adaptation-and-maintenance)) needs them often enough to track drifts; sampling more often around grade changes, when the soft sensor is least reliable, is often more valuable than sampling more often everywhere.

The method in brief

Placing sensors for a soft sensor.

1.
Define the target and list candidate locations with their noise and cost.

2.
Obtain the covariance of candidates and target: from the historian for existing measurements, from a process model with its control system for new ones; one matrix per operating regime.

3.
Run greedy placement on the conditional variance eq. ([9.1]); record the variance after each step.

4.
Repeat with the regimes combined (mean or worst case) and with tolerance to the loss of a sensor; compare the designs.

5.
Where cost, accuracy and fault tolerance compete, compute the Pareto front and choose on it.

6.
Add redundancy where gross errors must be detectable or a sensor’s failure would leave the target unestimated.

7.
Stop when the remaining variance meets the requirement, or when the next sensor’s gain no longer justifies its cost.

Sample prompts for an AI assistant

- “We want to add up to three temperature measurements to a [unit] to estimate [quality]. Which locations would you consider from process knowledge, and how could we obtain the covariance needed for a variance-based placement study before installing anything?”
- “Write Python code that performs greedy sensor placement minimising the worst-case conditional variance of a target over several covariance matrices.”

### 9.8 Summary

- Measurements for estimation should carry information about the target together; the criterion is the variance of the best estimate given the chosen sensors.
- The conditional variance rewards covariance with the target and penalises redundancy among the chosen sensors and noise.
- Greedy placement is simple, gives a useful installation order and comes close to the optimum for objectives with diminishing returns.
- Individually best sensors are rarely the best set: on the column, a pressure that explains nothing alone completes the bottom temperature.
- Designs should be checked over operating regimes and against the loss of a sensor; fault tolerance often costs little.
- When cost, accuracy and fault tolerance compete, the Pareto front shows the trade-off; small problems are enumerated, large ones searched by multi-objective metaheuristics.
- Redundancy also makes gross errors detectable; the covariance must come from the historian for existing and from a process model for new measurements.

Next. With models, inputs, reconciled data and the right measurements in place, Part III turns to the question of trust. Chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) shows how to test a soft sensor honestly and how to quantify the uncertainty of its estimates.

### Review questions



1.
Interpret each term of eq. ([9.1]). Why does a second sensor that is highly correlated with the first add little?

2.
Why does the greedy algorithm usually perform well, and when can it be beaten?

3.
Why did the top pressure enter the column design second although it explains almost nothing alone?

4.
How can a placement design account for several operating regimes?

5.
What does a fault-tolerant design buy, and what does it cost?

6.
Why must the covariance for new sensor locations come from a process model, and why must that model include the control system?

### Exercises



1.
Exhaustive search. For the corridor of ?? 9.1, find the best two and three positions by exhaustive search and compare with the greedy and evenly spaced designs.

2.
Correlation length. Repeat ?? 9.1 with correlation lengths of 0.5 and 8 m. How do the positions and the explained shares change, and why?

3.
Noisy sensors. Increase the noise of the pressure transmitter in ?? 9.2 until the greedy design no longer chooses it second.

4.
Cost. Give each sensor type a cost (temperature 1, pressure 2, flow 3, analyser 20) and modify the greedy step to maximise variance reduction per unit cost. How does the design change?

5.
Two failures. Design four sensors for the column that tolerate the loss of any two. What is the price?
