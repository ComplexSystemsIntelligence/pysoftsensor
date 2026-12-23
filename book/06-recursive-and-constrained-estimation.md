# 6 Recursive and Constrained Estimation

> Many soft sensors do not predict a quality variable from a regression model fitted once; they estimate unmeasured quantities of a process model continuously, as the data arrive.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html

## Chapter 6
Recursive and Constrained Estimation

Many soft sensors do not predict a quality variable from a regression model fitted once; they estimate unmeasured quantities of a process model continuously, as the data arrive. The property of an unmeasured feed stream, the activity of a catalyst, the time an operator needs for an assembly step and the intercept of a melt index correlation are parameters or states that change slowly, and the measurements that reveal them are noisy and only weakly informative. This chapter treats such soft sensors as recursive estimators. It derives recursive least squares with forgetting, shows how prior knowledge enters as equality and inequality constraints through a projection step, compares the result with moving-window least squares and the Kalman filter on a blending benchmark, and applies the same tools to an assembly line and to a semi-mechanistic polymer model with an extended Kalman filter.

By the end of the chapter, the reader will be able to write a soft sensor problem in regression or state-space form; implement recursive least squares with forgetting and explain wind-up; impose bounds and balance equations on recursive estimates by projection; choose between moving-window least squares, recursive least squares and a Kalman filter; and combine a first-principles model with an extended Kalman filter to estimate a drifting model parameter.

| Lifecycle stage | Development and operation: the model is updated at every sample |
|---|---|
| Good practice asks | Estimates that respect physical limits and balances; tracking of slow changes without amplifying noise. |
| Question | Which unmeasured inputs, parameters or states can be estimated from the routine measurements, and how fast may they change? |
| Input | Measured outputs, measured inputs, a balance or process model, nominal values and physical limits. |
| Result | Recursive estimates with their uncertainty, a tuned forgetting or process noise, a check of identifiability. |

### 6.1 Soft sensors as estimators

A soft sensor answers a question about a quantity that is not measured. When the answer comes from a model fitted to historical data, the question is a regression problem (chapter [4](https://complexsystemsintelligence.github.io/pysoftsensor/book/04-data-driven-models-from-linear.html#datadriven-models-from-linear-regression-to-local-learning)). When the quantity is a parameter or a state of a process model, the question is an estimation problem: the model links the unknown quantity to the measurements, and the soft sensor inverts this link as the data arrive. Three examples from our own projects frame the chapter.

- In a blending or mixing system, the flows of the inlet streams and a property of the outlet are measured, but the properties of the inlet streams are not. A balance of the tank turns the outlet measurements into equations in the unknown inlet properties [[61]].
- On a paced assembly line, fixture sensors record how long each product spends at each workstation, and the bill of activities says which assembly activities were done there. The activity times – the basis of line balancing and of the wages of the operators – follow from the same kind of linear equations [[23]].
- In a polymerisation reactor, a semi-mechanistic model predicts the melt index from the gas composition and the residence time; one parameter of the model drifts with the activity of the catalyst and is corrected with every laboratory result [[31], [60]].

The first two are linear in the unknowns, and the unknowns change slowly or stepwise. Writing the measurement at sample k as

| yk=𝛗k𝖳𝜃k+ek, | (6.1) |
|---|---|

with the regressor vector 𝛗k built from measured quantities, the soft sensor must estimate the slowly varying parameter vector 𝜃k. Three properties make this harder than ordinary regression. The parameters change, so old data must be forgotten. The excitation of the regressors varies – the flows of the blending tank move only a little around their nominal values – so the data may carry too little information for a unique estimate. And there is prior knowledge: an inlet property cannot leave its physical range, the efficiencies of operators average to one, a mass fraction lies between zero and one. Using this knowledge is the subject of this chapter.

### 6.2 Recursive least squares with forgetting

Weighted least squares with exponential forgetting minimises ∑j≤kλk−j(yj−𝛗j𝖳𝜃)2, with the forgetting factor 0<λ≤1. Its solution can be updated sample by sample [[64]]:

| 𝐤k=𝐏k−1𝛗kλ+𝛗k𝖳𝐏k−1𝛗k,𝜃^k=𝜃^k−1+𝐤k(yk−𝛗k𝖳𝜃^k−1),𝐏k=1λ(𝐏k−1−𝐤k𝛗k𝖳𝐏k−1). | (6.2) |
|---|---|

The matrix 𝐏k is proportional to the covariance of the estimate. The forgetting factor sets the memory: the effective number of samples is about 1∕(1−λ), so λ=0.95 remembers twenty samples and λ=0.995 two hundred. A short memory tracks changes quickly and passes more noise to the estimate; a long memory smooths the estimate and lags behind steps.

Forgetting has a well-known failure mode. When the regressors carry no new information – the flows are constant, the line produces the same product type for a shift – the update ([6.2]) still divides 𝐏 by λ at every sample. The covariance grows exponentially in the unexcited directions (estimator wind-up), and the first informative sample after the quiet period moves the estimate violently. Practical implementations therefore limit the trace of 𝐏 or switch the forgetting off when it exceeds a bound; ConstrainedRLS does the latter with its max_trace argument.

### 6.3 Prior knowledge as constraints

Recursive least squares knows nothing about the physics behind the parameters. Its estimates can leave the physically possible range whenever the data are poorly informative, exactly when good estimates are most needed. Prior knowledge usually comes in three forms: bounds on individual parameters (𝜃min≤𝜃i≤𝜃max), equality constraints from balances or normalisations (𝐀𝜃=𝐛), and inequality constraints between parameters (𝐂𝜃≤𝐝).

The simplest way to respect them is to keep the recursive update ([6.2]) and project its result onto the feasible set. The projection that changes the estimate least in the metric of its own uncertainty solves the quadratic programme

| 𝜃^kc=arg⁡min𝜃(𝜃−𝜃^k)𝖳𝐏k−1(𝜃−𝜃^k)s.t.𝐀𝜃=𝐛,𝐂𝜃≤𝐝,𝜃min≤𝜃≤𝜃max. | (6.3) |
|---|---|

The weighting by 𝐏k−1 matters (fig. [6.1]). Parameters that are well determined by the data are moved little; poorly determined ones absorb the correction. The projected estimate replaces 𝜃^k in the next update, so the recursion itself stays within the feasible set. The same projection turns a Kalman filter into a constrained Kalman filter [[65]], and it is the method of our blending study [[61]].

![Figure 6.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/07-projection.png)

Figure 6.1. Projection of a recursive estimate onto its physical limits. The nearest point in the Euclidean sense ignores how well the data determine each direction; the projection in the metric of the inverse covariance is the first point of the feasible set reached by the growing uncertainty ellipse of the estimate.

The method in brief

Constrained recursive estimation. (1) Write the measurement equation in the regression form ([6.1]) from a balance or process model. (2) Collect the prior knowledge: nominal values, physical ranges, balances. (3) Choose the memory – a forgetting factor, a window length or the process noise of a Kalman filter – from the expected speed of change. (4) At each sample, update the estimate and its covariance, then project the estimate onto the feasible set with ([6.3]). (5) Guard against wind-up with a bound on the trace of the covariance. (6) Judge the estimator on simulated data with known truth before trusting it on the plant.

### 6.4 Estimating unmeasured inlet properties of a blending tank

A well-mixed tank of constant volume V receives five streams with measured flows qi and unknown properties ui; the property x of the outlet is measured. The component balance Vdx∕dt=∑iqi(ui−x) is exact in discrete time when the flows and inlet properties are constant over a sampling interval Δt:

![Figure 6.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/06-blending.png)

Figure 6.2. The simulated blending tank. Five streams with measured flows and unmeasured properties enter a well-mixed tank; only the property of the outlet is measured. The soft sensor estimates the five inlet properties.

| xk=akxk−1+(1−ak)∑iqi,k−1uiqk−1,ak=e−qk−1Δt∕V,q=∑iqi. | (6.4) |
|---|---|

Rearranged, yk=qk−1(xk−akxk−1)∕(1−ak)=∑iqi,k−1ui: the inlet flows are the regressors and the inlet properties the parameters of ([6.1]). The simulated data set make_blending reproduces the benchmark of [[61]] (fig. [6.2]): five streams with flows of about 0.06 and V=1, inlet properties that change stepwise, drift and oscillate, and the prior knowledge that every property stays within ±20% of its nominal value. 

Example 6.1 Unmeasured inlet properties of a blending tank

Task. Estimate the five inlet properties of the simulated blending tank (fig. [6.2]) from the measured flows and outlet property, and measure what the physical bounds contribute.

What we compute. The balance is written in regression form; moving-window least squares (window of 40 samples), recursive least squares with λ=0.95 and a random-walk Kalman filter are run, each with and without the bounds of ±20% around the nominal properties.

```
data = pss.datasets.make_blending()
flows = data[[f"q{i}" for i in range(1, 6)]]
Phi, y = es.blending_regression(data["x"], flows, volume=1.0, dt=1.0)
nominal = pss.datasets.BLENDING_NOMINAL
lb, ub = 0.8 * nominal, 1.2 * nominal  # prior knowledge: ±20 % around nominal

```

Example 06_recursive/plot_06_recursive:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/06_recursive/plot_06_recursive.ipynb)

```
estimators = {
    "moving-window LS": es.MovingWindowLS(nominal, window=40),
    "moving-window LS, bounds": es.MovingWindowLS(nominal, window=40, lb=lb, ub=ub),
    "RLS": es.ConstrainedRLS(nominal, forgetting=0.95, P0=10.0),
    "RLS-QP": es.ConstrainedRLS(nominal, forgetting=0.95, P0=10.0, lb=lb, ub=ub),
    "Kalman filter": es.RandomWalkKalman(nominal, Q=1e-4, R=1e-4, P0=0.1),
    "Kalman filter, bounds": es.RandomWalkKalman(
        nominal, Q=1e-4, R=1e-4, P0=0.1, lb=lb, ub=ub
    ),
}
estimates = {name: est.run(Phi, y) for name, est in estimators.items()}

```

Example 06_recursive/plot_06_recursive:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/06_recursive/plot_06_recursive.ipynb)

Table 6.1. Estimation of the five inlet properties of the simulated blending tank: sum over the streams of the RMS relative errors after the first 30 samples (performance index), and the largest relative error of any stream.

|  | performance index | largest relative error |
|---|---|---|
| moving-window LS | 0.576 | 0.864 |
| moving-window LS, bounds | 0.448 | 0.272 |
| RLS | 0.439 | 0.426 |
| RLS-QP | 0.369 | 0.265 |
| Kalman filter | 0.285 | 0.179 |
| Kalman filter, bounds | 0.285 | 0.179 |

![Figure 6.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/06_recursive/plot_06_recursive_1.png)

Figure 6.3. Inlet properties of two streams of the simulated blending tank and their recursive estimates. Unconstrained RLS (grey) leaves the physical range (dashed) when the flows carry little information; the projection keeps RLS-QP (vermilion) inside it.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/06_recursive/plot_06_recursive.ipynb)[Example `plot_06_recursive.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

What we see. The flows of the five streams fluctuate only a little and together, so the data determine the total contribution of the streams well and the split between them poorly. Moving-window least squares swings to an 86 % error in some stream when the window holds little excitation; with the bounds its largest error falls to 27 % and its index from 0.58 to 0.45. Recursive least squares improves from 0.44 to 0.37 (table [6.1], fig. [6.3]). The well-tuned Kalman filter, whose random-walk model limits the speed of change, is the best of all, and the bounds are never active for it.

Lesson. Constraints are a cheap and robust remedy where the estimator is poorly determined, and they never hurt; but they do not replace a good model of how fast the unknowns can change – the conclusion of the original study [[61]].

Figure [6.4] shows the wind-up of the covariance in the same problem. With λ=0.95 and five weakly excited directions, the trace of 𝐏 grows by three orders of magnitude within 200 samples. Here the excitation never disappears entirely and the large covariance merely makes the estimator nervous; limiting the trace makes it calmer but slower, and its index rises from 0.33 to 0.41. Wind-up protection is insurance against a quiet period, and its price is paid in tracking.

![Figure 6.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/06_recursive/plot_06_recursive_2.png)

Figure 6.4. Trace of the covariance matrix of the constrained RLS estimator with forgetting factor 0.95 on the simulated blending tank, without and with an upper bound on the trace. The legend gives the performance index of each estimator.

### 6.5 Activity times on an assembly line

The second application moves from a process plant to a production line. On the wire-harness assembly line studied in [[23]], products of many variants move on a paced conveyor through a series of workstations. Sensors in the fixtures and an indoor positioning system record when a product enters and leaves each station; the bill of activities of the variant says which activities – inserting a wire, taping, mounting a clip – were done there. The time spent at station s is therefore

| tp,s=ηs∑jnp,s,j𝜃j+ep,s, | (6.5) |
|---|---|

where np,s,j counts the activities of type j on product p at the station, 𝜃j is the standard time of the activity and ηs the relative speed of the operator at the station. The standard times are the basis of line balancing, and their estimate is a soft sensor of the line: it measures what no sensor measures, continuously and for every variant. Its estimates feed the design of experiments that chooses informative product sequences and the fault detection that flags unusual stations [[23]].

Equation ([6.5]) is bilinear: neither the activity times nor the efficiencies can be found without the other, and the product ηs𝜃j is unchanged if all efficiencies are doubled and all times halved. The ambiguity disappears with one piece of prior knowledge, an equality constraint: the efficiencies average to one. The data set make_assembly_line simulates 1000 products of 24 variants on six stations, with planted changes – activity a2 becomes 15 % slower from the 200th product, a5 20 % slower from the 300th, and the operator of station 2 slows down by 10 % from the 250th. Two constrained estimators run in alternation: the activity times with bounds of half and twice their nominal values, the efficiencies with bounds and the equality constraint. 

Example 6.2 Activity times and operator speeds

Task. Estimate the eight activity times and the six operator speeds of the simulated line from station times and bills of activities, and check whether the planted changes are found and kept apart.

What we compute. Two constrained recursive estimators run in alternation for every product: the activity times with bounds of half and twice their nominal values, the efficiencies with bounds and the equality constraint that they average to one.

```
theta = es.ConstrainedRLS(
    nom, forgetting=0.995, P0=1.0, lb=0.5 * nom, ub=2.0 * nom, names=acts
)
n_st = len(stations)
eff = es.ConstrainedRLS(
    np.ones(n_st),
    forgetting=0.99,
    P0=0.01,
    lb=0.7,
    ub=1.4,
    A_eq=np.ones((1, n_st)) / n_st,
    b_eq=[1.0],  # mean efficiency = 1
    names=[f"station {s}" for s in stations],
)
history_theta, history_eff = , 
for product, rows in R.groupby("product"):
    for counts, t, s in zip(rows[acts].to_numpy(float), rows["time"], rows["station"]):
        i = stations.index(s)
        theta.update(counts * eff.theta_[i], t)  # station time = eff ⋅ counts𝖳 𝜃
        phi = np.zeros(n_st)
        phi[i] = counts @ theta.theta_
        eff.update(phi, t)
    history_theta.append(theta.theta_.copy())
    history_eff.append(eff.theta_.copy())

```

Example 06_recursive/plot_06_recursive:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/06_recursive/plot_06_recursive.ipynb)

![Figure 6.5](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/06_recursive/plot_06_recursive_3.png)

Figure 6.5. Activity times on the simulated assembly line relative to their nominal values (left; dashed lines: truth) and relative operator times of three stations (right). The estimator follows the slower activities and separates the slower operator at station 2 from the activity times.

Table 6.2. Estimated and true times of the two activities that slow down, and the relative operator time at station 2, after 151 and 1000 products. The true efficiency is normalised to a mean of one over the stations.

|  | a2 [s] | a5 [s] | station 2 efficiency |
|---|---|---|---|
| estimate, product 151 | 19.9 | 14.9 | 1.01 |
| true, product 151 | 20 | 15 | 1 |
| estimate, product 1000 | 24.2 | 18.1 | 1.1 |
| true, product 1000 | 23 | 18 | 1.08 |

What we see. After 150 products all estimates are within 1 % of the truth; after 1000 the slower activities are found within about 5 % and the slower operator within 2 % (fig. [6.5], table [6.2]). When the operator of station 2 slows down, the estimator first attributes part of the change to the activities done there, and the equality constraint pushes the other efficiencies slightly below one to compensate.

Lesson. The bilinear structure has a price: a slower operator and a harder activity can be told apart only when the same activity is done at several stations or by several operators – an identifiability condition that the design of the product sequence can secure. Section [19.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/19-manufacturing-and-beyond.html#activity-times-in-wireharness-assembly) shows the industrial setting and the use of the same data for fault detection.

### 6.6 A semi-mechanistic soft sensor with an extended Kalman filter

When the unknown is a state of a nonlinear dynamic model, the natural estimator is the extended Kalman filter. The melt index soft sensor of the simulated polyethylene reactor (section [5.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#the-melt-index-of-a-polyethylene-reactor)) follows the approach of [[31]]: the bed of the gas-phase reactor is treated as a well-mixed vessel whose melt index relaxes towards the instantaneous melt index of the polymer currently produced, with the residence time τ of the bed as time constant,

| dln⁡MIdt=1τ(ln⁡MIi−ln⁡MI),ln⁡MIi=a0+a1ln⁡[H2][C2]+a2[C4][C2]+a3(T−T0). | (6.6) |
|---|---|

The coefficients a1–a3 come from the steady-state correlation; the intercept a0 reflects the catalyst, whose activity profile changes with the batch and with time and influences the operating conditions of the reactor [[60]]. Augmenting the state with a0, modelled as a random walk, lets the filter correct the model with every laboratory result. Between the results the filter only predicts; ExtendedKalmanFilter accepts missing measurements as NaN. 

Example 6.3 The melt index with an extended Kalman filter

Task. Estimate the melt index of the simulated reactor and the drifting intercept a0 through five months and ten grade transitions.

What we compute. An extended Kalman filter on the mixing model, with the state augmented by a0 as a random walk, corrected with every laboratory result.

```
def f(x, u):  # x = [ln MI of the bed, intercept a0]
    ln_mi_inst = x[1] + 1.05 * u[0] + 3.5 * u[1] + 0.045 * (u[2] - 88)
    return np.array([x[0] + dt / u[3] * (ln_mi_inst - x[0]), x[1]])


def h(x, u):
    return np.array([x[0]])


ekf = es.ExtendedKalmanFilter(
    f,
    h,
    x0=[np.log(pol.lab.value.iloc[0]), 2.0],
    P0=[0.1, 0.1],
    Q=[1e-5, 1e-5],
    R=0.04**2,
    names=["lnMI", "a0"],
)
state = ekf.run(inputs, z, index=P.index)  # NaN in z: prediction only

```

Example 06_recursive/plot_06_recursive:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/06_recursive/plot_06_recursive.ipynb)

![Figure 6.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/06_recursive/plot_06_recursive_4.png)

Figure 6.6. Extended Kalman filter for the melt index of the simulated polyethylene reactor. Top: true melt index, its estimate and the laboratory results through five grade cycles. Bottom: the drifting intercept of the melt index correlation and its estimate with±2standard deviations.

What we see. The relative error of the melt index estimate is 2 %, and the intercept is followed with an RMS error of 0.024 (fig. [6.6]).

Lesson. The model carries the dynamics of the transitions; the filter only has to remove a slowly varying bias. Two simplifications should be named. The laboratory result is used at the time of sampling, as if it arrived immediately; a real implementation processes delayed results by re-running the filter from the sampling time (chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration)). And the process noise of a0 is the tuning knob that decides how much of each laboratory surprise is attributed to the catalyst – too much makes the estimate follow laboratory errors, too little makes it miss a new catalyst batch.

### 6.7 Choosing the estimator

- Moving-window least squares is transparent and needs no tuning beyond the window, but its estimate jumps when informative samples leave the window. It profits most from bounds.
- Recursive least squares with forgetting is cheap and smooth; it needs protection against wind-up and gains from projection whenever the regressors are correlated.
- A random-walk Kalman filter states the expected speed of change of each parameter explicitly (𝐐) and the measurement noise separately (R). When these are known, it is the best of the three, and the constraints act as a safety net.
- An extended Kalman filter on a semi-mechanistic model estimates states and drifting parameters together; it is the method of choice when the process dynamics matter, as in grade transitions.

In every case, test the estimator on simulated data with known truth first. The estimation problems of this chapter all have directions that the data determine poorly, and only a simulation reveals whether the estimates in those directions are information or noise.

Recursive estimation is treated in depth by [[64]], and constrained Kalman filtering by [[65]]. The chapters [Dynamic reconciliation](https://complexsystemsintelligence.github.io/datareconciliation/book/07-dynamic-reconciliation.html), [Reconciliation and parameter estimation](https://complexsystemsintelligence.github.io/datareconciliation/book/10-reconciliation-and-parameter-estimation.html) and [Bayesian and learning-based reconciliation](https://complexsystemsintelligence.github.io/datareconciliation/book/12-bayesian-and-learning-based-reconciliation.html) of the data reconciliation book [[13]] treat Kalman filtering, moving-horizon estimation and constrained parameter estimation from the reconciliation side.

### 6.8 Summary

- Many soft sensors estimate unmeasured inputs, parameters or states of a process model recursively; a balance often gives a linear regression form.
- Recursive least squares with forgetting tracks slow changes; forgetting without excitation winds up the covariance.
- Bounds, balances and normalisations enter through a projection of the estimate in the metric of its covariance; they help most where the data are least informative.
- A Kalman filter with a well-chosen random-walk model is the strongest of the linear estimators; constraints are its safety net.
- An extended Kalman filter on a semi-mechanistic model corrects a drifting parameter with each laboratory result.

Next. The estimators of this chapter assumed that the inputs of the model were known. Chapter [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs) asks which measurements a soft sensor should use in the first place.

### Review questions



1.
How can a balance equation turn the estimation of unmeasured inlet properties into a linear regression?

2.
What is estimator wind-up, and how can it be prevented?

3.
Why is the projection of a constrained estimate done in the metric of its covariance rather than in the Euclidean metric?

4.
When is a random-walk Kalman filter preferable to recursive least squares with forgetting?

5.
Why can a slower operator and a harder activity be told apart only under certain conditions?

6.
What does the process noise of the intercept decide in the extended Kalman filter of the melt index?

### Exercises



1.
Run the blending example with forgetting factors 0.9, 0.97 and 0.99. How does the benefit of the bounds change with the memory of the estimator?

2.
Narrow the bounds of the blending problem to ±10% around nominal. When do tighter bounds start to hurt?

3.
In the assembly-line example, remove the equality constraint on the efficiencies. What happens to the estimates, and why?

4.
Change the process noise of a0 in the extended Kalman filter by a factor of ten in both directions and plot the estimate of the intercept. Which setting would you choose for a plant with a laboratory error of 4 %?
