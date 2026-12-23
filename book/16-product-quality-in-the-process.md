# 16 Product Quality in the Process Industries

> Estimating product quality is the oldest and still the most common use of soft sensors.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html

## Chapter 16
Product Quality in the Process Industries

Estimating product quality is the oldest and still the most common use of soft sensors. Compositions of distillation products, melt indices of polymers, octane numbers, viscosities and densities are measured by laboratories a few times a day or by analysers that are expensive and fail, while the control of the plant needs them continuously. This chapter shows how the methodology of the book works end to end on two typical quality problems. The first, a debutanizer column, runs through the whole lifecycle of chapter [15](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#mlops-and-industrial-practice) in one pass: charter and acceptance criteria, data, choice of sensor, release, and four months of operation in which the sensor is judged against its criteria and its monitoring against the events of the plant. The second, the melt index of a polyethylene reactor, turns accuracy into a decision: when does the product of a grade transition reach its new specification, and how much sooner does a soft sensor say so than the laboratory? Both plants are simulated (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)); they were built to reproduce the physics, the measurement situation and the typical events of real units, and their truth is known, which lets every claim be checked. They are meant as templates: the same sequence, with real data, is the skeleton of an industrial soft sensor project.

By the end of the chapter, the reader will be able to carry a soft sensor project through all lifecycle phases; select a sensor from candidates against acceptance criteria; evaluate a monitoring scheme by the events it detects; use a soft sensor, an analyser and the laboratory to check one another; validate a sensor across product grades; and evaluate a soft sensor by the decisions it supports rather than by its error alone.

| Lifecycle stage | The whole lifecycle on quality sensors |
|---|---|
| Good practice asks | All stages applied consistently and documented; decisions evaluated, not only errors. |
| Question | How does the methodology work end to end on a column and a polymer reactor, and what is a quality sensor worth? |
| Input | Eight months of simulated column data; five months of simulated reactor data with grade transitions. |
| Result | Released, monitored and maintained sensors with their records, and a switching rule for grade transitions. |

### 16.1 Quality soft sensors in industry

Product quality was the first target of inferential control. Distillation compositions estimated from tray temperatures were used for control already in the 1970s, and the estimation of compositions from several temperatures was analysed systematically by [[15]]. [[59]] developed an on-line inference of the melt index and density of polyethylene from reactor conditions, combining a mixing model with laboratory updates – the structure that chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) builds on – and semi-mechanistic melt index sensors were later developed for industrial reactors [[31]]. [[14]] describe soft sensors for refinery units, including the debutanizer that inspired our simulated column. Surveys of industrial practice show that quality estimation dominates the applications, and that model maintenance, not model building, is the main difficulty [[3], [6], [128]]; [[21]] report the long-term use of just-in-time quality sensors in the inferential control of a chemical plant and their economic impact.

Two features distinguish quality sensors from the other applications of Part V. Their reference is a laboratory, with its delays, errors and sparse sampling (chapter [3](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#data-for-soft-sensors-from-the-historian-and-the-laboratory-to-a-training-table)); and they usually feed decisions with direct economic consequences – how close to the specification a column is run, when a product is switched to the prime silo. Both features shape the projects that follow.

### 16.2 A debutanizer from charter to operation

The debutanizer separates butanes from the gasoline fraction (fig. [1.7](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#the-pannon-column-debutanizer-simulated-with-its-measured-tags-the-tray-temperature-controller-manipulates-the-reboiler-duty-the-butane-content-of-the-bottom-product-is-measured-three-times-a-day-in-the-laboratory-and-four-times-an-hour-by-a-gas-chromatograph)); the whole project is run on the simulated column used throughout the book.

Charter. The debutaniser separates butanes from the gasoline fraction; the butane content of the bottom product (C4, mol %) must stay below the specification of the gasoline pool, while every unnecessary tenth of a percent below it costs reboiler steam and gasoline volume. A gas chromatograph analyses the bottom product four times an hour; the laboratory measures it three times a day (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)). The soft sensor’s role is threefold:

- to give a continuous estimate while the chromatograph is out of service – several days a year;
- to check the chromatograph’s plausibility, because a drifting analyser misleads the controller and the operators without anyone noticing;
- to give operators a trend between analyser cycles that reacts to the temperatures immediately.

The acceptance criteria, fixed before modelling, follow from these roles: over each month of operation, RMSE against the reference below 0.10 mol % and absolute bias below 0.05 mol %; at least 85 % of the laboratory results inside the nominal 90 % interval (a wider interval is acceptable for a back-up, a narrower one is not); and every estimate outside the validated input region flagged.

Data and preparation. Four months of historian data (5-minute averages of twelve tags), 332 laboratory results and the chromatograph readings form the development period, January to April. The preparation follows section [3.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#a-preparation-pipeline): quality report and cleaning, the logarithm of the target, alignment of each laboratory result with the 30-minute process average before its sampling time, and removal of laboratory gross errors.

Table 16.1. Data quality of the development period: share of missing, spike and frozen values for the tags considered as inputs.

|  | missing % | spikes % | frozen % |
|---|---|---|---|
| T_tray6 | 0 | 0.95 | 0 |
| T_tray12 | 0 | 0.94 | 0 |
| T_bottom | 0 | 0.9 | 0 |
| P_top | 0 | 0.86 | 0.61 |
| T_top | 0 | 0.95 | 0 |
| Q_reb | 0 | 0.97 | 0 |
| F_feed | 0 | 1.15 | 0 |

```
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
print(f"{len(dev.lab) - len(lab)} laboratory gross errors removed; {len(lab)} results used")

```

Example 16_quality/plot_16_quality:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)

Choosing the sensor.

Example 16.1 Three candidates for the column

Task. Choose the sensor to release among three candidates: PLS on the four inputs (three temperatures and the top pressure), the same with a logarithmic target, and the logarithmic model with two additional inputs – the top temperature and the reboiler duty – that a plant engineer might argue for.

What we compute. Pooled forward-chaining predictions of the development period (5 folds, gap of 6 samples), against the laboratory.

```
INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
cands = {
    "PLS, 4 inputs": (pss.models.PLSRegressor(), INPUTS),
    "log-PLS, 4 inputs": (logged(pss.models.PLSRegressor()), INPUTS),
    "log-PLS, 6 inputs": (
        logged(pss.models.PLSRegressor()),
        INPUTS + ["T_top", "Q_reb"],
    ),
}
rows = {}
for k, (m, inp) in cands.items():
    s = pss.SoftSensor(m, inp, window="30min").fit(dev.process, lab)
    p = pss.validate.cross_val_predictions(
        s.model, s.table_[inp], s.table_.y, cv=pss.validate.BlockedTimeSplit(5, gap=6)
    )
    ok = ~np.isnan(p)
    rows[k] = pss.validate.metrics(s.table_.y[ok], p[ok])

```

Example 16_quality/plot_16_quality:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)

Table 16.2. Candidate soft sensors for the simulated column: pooled forward-chaining predictions of the development period (5 folds, 6-sample gap), against the laboratory.

|  | n | RMSE | bias | R2 | max_abs |
|---|---|---|---|---|---|
| PLS, 4 inputs | 277 | 0.176 | -0.001 | 0.84 | 0.498 |
| log-PLS, 4 inputs | 277 | 0.076 | 0.007 | 0.97 | 0.215 |
| log-PLS, 6 inputs | 277 | 0.074 | 0.015 | 0.972 | 0.264 |

What we see. The logarithmic target more than halves the error (0.176 to 0.076 mol %); the two extra inputs change it only within noise (0.074) while increasing the bias and the largest error (table [16.2]).

Lesson. The simplest adequate candidate – log-PLS on three temperatures and the top pressure – is chosen, and its card is completed for release:

```
sensor = pss.SoftSensor(
    logged(pss.models.PLSRegressor()),
    INPUTS,
    window="30min",
    name="DC-C4",
    target="C4_bottom",
    unit="mol %",
    output_limits=(0.01, 10),
).fit(dev.process, lab)
card = sensor.card(
    purpose="C4 in the debutaniser bottoms: analyser back-up and plausibility check",
    owner="process control engineer, area 2",
    approved_by="unit owner",
    monitoring={
        "domain": "T2, SPE 99 %",
        "residuals": "EWMA λ 0.2",
        "adaptation": "bias update, gain 0.3",
    },
)
print("release check – missing fields:", card.check() or "none")

```

Example 16_quality/plot_16_quality:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)

### 16.3 The debutanizer in operation

Operation against the acceptance criteria. The sensor goes into operation on 1 May with the bias update. table [16.3] judges each month against the acceptance criteria, using the true composition that only a simulator knows; in a plant the laboratory would stand in for it, with its own error added. 

Example 16.2 A monthly acceptance review

Task. Judge each month of operation of the released column sensor against the acceptance criteria of the charter.

What we compute. Monthly RMSE and bias against the true composition, coverage of the 90 % interval by the laboratory results, and the share of estimates outside the applicability domain.

Table 16.3. Monthly performance of the released column soft sensor (bias update) against the acceptance criteria: RMSE < 0.10 mol % and |bias| < 0.05 mol % against the true composition, at least 85 % of the laboratory results inside the 90 % interval; and the share of estimates outside the applicability domain.

|  | RMSE | bias | laboratory coverage | outside domain | meets criteria |
|---|---|---|---|---|---|
| 2026-05 | 0.021 | -0.008 | 0.897 | 0.192 | yes |
| 2026-06 | 0.021 | 0.002 | 0.951 | 0.309 | yes |
| 2026-07 | 0.043 | -0.017 | 0.826 | 0.206 | no |
| 2026-08 | 0.116 | -0.009 | 0.827 | 0.305 | no |

What we see. The sensor meets its RMSE and bias criteria until August, when the drifting bottom thermocouple – an input fault, not a model fault – breaks it (section [14.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/14-adaptation-and-maintenance.html#when-adaptation-hides-a-fault)). The coverage criterion is the harder one: in July, after the end of the summer specification moved the column to a new operating point, the errors grew faster than the rolling conformal interval adapted, and too many laboratory results fell outside it.

Lesson. Coverage is a property of the interval method and of the residuals it learns from, and it needs its own review; a month that fails on coverage alone calls for a wider interval, not a new model.

Did the monitoring see the events? The simulator planted seven events in the operation period. table [16.4] lists, for each, how the two monitoring signals of the soft sensor reacted: the share of estimates outside the applicability domain during the event – to be compared with the quarter of all estimates that are outside anyway, because the column moves to operating points not seen in development – and the first alarm of the EWMA chart of the laboratory residuals. 

Example 16.3 Did the monitoring see the events?

Task. For each of the seven planted events of the operation period, how did the monitoring of the soft sensor react?

What we compute. The share of estimates outside the applicability domain during the event, and the hours until the first EWMA alarm on the laboratory residuals.

Table 16.4. Planted events of the operation period and the reaction of the soft sensor’s monitoring: share of the estimates outside the applicability domain during the event (all running time: about 25 %), and hours from the start of the event until the first EWMA alarm on the laboratory residuals (within the event or the week after; a dash: no alarm).

| event | start | days | outside domain | EWMA alarm [h] |
|---|---|---|---|---|
| data gap | 08 May | 0.2 | 0.92 | – |
| feed change | 14 May | 12 | 0.41 | – |
| frozen value | 01 Jun | 0.2 | 0.65 | – |
| shutdown | 06 Jun | 1.5 | 1 | – |
| analyser drift | 18 Jun | 25 | 0.26 | 688 |
| sensor fault | 31 Jul | 12 | 0.58 | 28.7 |
| analyser outage | 12 Aug | 2 | 0.01 | 10.8 |

What we see. The data gap, the shutdown and the frozen pressure put most estimates outside the domain, and the new crude and the thermocouple drift clearly more than usual – the domain sees what happens to the inputs. The residual chart responds to the thermocouple drift within about a day, because the bias update cannot quite keep up with it; most slower changes are absorbed by the bias update before they become alarms. Events that do not touch the soft sensor’s inputs or its reference – the analyser’s calibration drift and outage – are invisible to its monitoring, as they should be. The alarms listed against them belong to other causes: the one a month after the start of the analyser drift to the change of operating point at the end of the summer specification in mid-July, the one shortly after the analyser outage to the end of the thermocouple fault.

Lesson. Monitoring should be judged by the events it detects; the analyser’s problems are visible from another angle.

Soft sensor, analyser and laboratory. The chromatograph, the soft sensor and the laboratory measure the same quantity in three independent ways. Comparing them pairwise is a powerful diagnostic: when two agree and the third does not, the third is the suspect. fig. [16.1] shows the daily difference between the chromatograph and the soft sensor, and between the laboratory and the soft sensor.

![Figure 16.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/16_quality/plot_16_quality_1.png)

Figure 16.1. Daily mean differences between the gas chromatograph and the soft sensor (blue) and between the laboratory and the soft sensor (orange), with the planted analyser calibration drift and the thermocouple fault shaded. During the analyser drift only the chromatograph disagrees; during the thermocouple fault both disagree with the soft sensor.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)[Example `plot_16_quality.py` in the gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)

During the analyser’s calibration drift the chromatograph disagrees with the soft sensor while the laboratory agrees with it: the analyser is wrong. During the thermocouple fault, both the chromatograph and the laboratory disagree with the soft sensor (until its bias update catches up): the soft sensor is wrong. This triangle is one of the most valuable uses of a soft sensor in a plant with online analysers – it turns three imperfect measurements into a self-checking system – and it is the reason why the charter listed the plausibility check among the roles.

Lessons.

- Fix the criteria first. The monthly acceptance table is a test only because the criteria were written before the model.
- Choose the simplest adequate candidate. The logarithm mattered, extra inputs did not.
- Judge monitoring by events. A list of what happened in the plant, compared with what the monitoring flagged, shows which signals are worth their alarms.
- Use redundancy. Analyser, soft sensor and laboratory check one another; none of them is the truth.

### 16.4 Melt index in grade transitions

The second project runs on the simulated polyethylene reactor (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)). It reuses the semi-mechanistic sensor of chapter [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) and adds what a production sensor needs: validation across grades, a new catalyst batch in operation, intervals in the logarithmic scale and a decision rule for switching the product to the prime silo.

The business case. The simulated polyethylene reactor produces four grades, A to D, whose melt indices span almost a decade, in a campaign that cycles A–B–C–D–C–B. The melt index is measured in the laboratory about every four hours, with a result one to one and a half hours later; its repeatability is about 4 %. During a grade transition the recipe – hydrogen and comonomer ratios, temperature – changes within an hour, but the product in the fluidised bed follows with the residence time of several hours (section [5.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#the-melt-index-of-a-polyethylene-reactor)). Product made between the end of the old grade’s and the start of the new grade’s specification is off-grade and is sold at a discount.

The conventional practice is to wait for laboratory confirmation – often two consecutive results within specification – before switching the product to the prime silo. Every hour of waiting after the product has actually reached specification is prime material sold as off-grade. The soft sensor’s role is therefore to support the switching decision during transitions, and to give operators a continuous melt index between laboratory results. Acceptance criteria follow from this role: the sensor must track the transition dynamics (the timing matters more than the level, which the bias update corrects), it must not declare a product on specification much earlier than it is, and it must stay valid across grades and catalyst batches.

Data and model. The sensor is the semi-mechanistic model of section [5.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#a-semimechanistic-soft-sensor): the logarithm of the melt index is a linear function of the recipe variables passed through the residence-time mixing filter of the reactor. Wrapped in a SoftSensor with the mixing as its feature function, the same computation runs in training and in operation.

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
sensor = pss.SoftSensor(
    logged(LinearRegression()),
    MIXED,
    window="10min",
    features=mixed_inputs,
    name="PE-MI",
    target="MI",
    unit="g/10 min",
).fit(pdev.process, pdev.lab)
print(sensor)

```

Example 16_quality/plot_16_quality:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)

Validation across grades. A melt index sensor that is accurate on average but biased for one grade is useless for that grade. Two tests matter beyond forward chaining: the error by grade, and leave-one-grade-out validation, which trains without a grade and tests on it – the situation of a new grade introduced after the sensor was built. 

Example 16.4 Validation by grade

Task. Is the melt index sensor equally good for every grade, and for a grade it has never seen?

What we compute. Relative errors of the forward-chaining predictions by grade, and of leave-one-grade-out predictions.

Table 16.5.Validation of the melt index soft sensor by grade: relative RMSE (in the log scale,≈relative error) of the forward-chaining predictions of the development period, and of leave-one-grade-out predictions (trained on the other three grades).

|  | samples | forward chaining | grade left out |
|---|---|---|---|
| A | 120 | 0.054 | 0.051 |
| B | 188 | 0.054 | 0.053 |
| C | 168 | 0.094 | 0.075 |
| D | 68 | 0.11 | 0.085 |

What we see. The relative error is between about 5 and 11 % – the laboratory’s repeatability of 4 % plus the errors of the transitions, which are larger for the grades reached by long transitions. Leaving a grade out does not increase it; for grades C and D it is even smaller, because the leave-out models are trained on more data than the early folds of forward chaining.

Lesson. The hydrogen exponent and the temperature coefficient learnt on the other grades carry over, because they are properties of the catalyst, not of the grade (table [5.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#coefficients-of-the-semimechanistic-soft-sensor-least-squares-on-the-mixed-inputs-development-period-and-the-kinetic-constants-of-the-simulator-the-hydrogen-exponent-and-the-temperature-coefficient-are-recovered-closely-the-comonomer-coefficient-is-less-certain-because-the-comonomer-ratio-varies-little)). For the extreme grades A and D, leaving them out means extrapolating, and a data-driven model without the logarithmic structure would do much worse (section [5.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#comparison-with-datadriven-soft-sensors)).

### 16.5 The melt index sensor in operation

Operation: a new catalyst batch. Shortly after the development period a new catalyst batch is loaded, with a higher activity and a higher kinetic constant – a step in the level of the melt index at the same recipe. With the bias update the sensor follows within a few laboratory results (table [16.6]). 

Example 16.5 A new catalyst batch

Task. How does the melt index sensor cope with a new catalyst batch that shifts the level of the melt index?

What we compute. Ten weeks of operation without and with the bias update; error against the true melt index and coverage of the 90 % interval.

Table 16.6. Ten weeks of operation of the melt index soft sensor after the development period, including a new catalyst batch, without and with the bias update; error against the true MI and empirical coverage of the 90 % interval.

|  | RMSE | bias | R2 | alarms | interval coverage |
|---|---|---|---|---|---|
| none | 0.292 | -0.152 | 0.979 | 313 | 0.912 |
| bias | 0.102 | 0.007 | 0.997 | 76 | 0.993 |

What we see. The interval covers the true melt index more often than its nominal 90 %. It is calibrated on residuals against the laboratory, which contain the laboratory’s error; against the true value – which the laboratory itself estimates – it is conservative.

Lesson. For a decision about the product this is the right side to err on.

When is the product on specification?

Example 16.6 Switching to the prime silo

Task. How much sooner than the laboratory rule can the soft sensor declare the product of a grade transition on specification, and how often is it too early?

What we compute. For each transition of the operation period we compare three times at which the product would be declared on specification – within ±8% of the new grade’s target melt index:

- the true time, when the true melt index enters the band and stays in it for an hour;
- the soft sensor time, when the estimate does the same;
- the laboratory time, when the second consecutive laboratory result within the band is reported.

```
grade = pops.process.grade
target = truth.groupby(grade).apply(lambda x: x.iloc[len(x) // 2 :].median())
TOL = 0.08


def entry(series, t0, tgt, hold="1h"):
    x = series.loc[t0 : t0 + pd.Timedelta("3D")]
    ok = ((x / tgt - 1).abs() <= TOL).astype(float).rolling(hold).min() == 1
    return ok.idxmax() - pd.Timedelta(hold) if ok.any() else pd.NaT


def lab_entry(t0, tgt):
    L = pops.lab[
        (pops.lab.sample_time >= t0) & (pops.lab.sample_time < t0 + pd.Timedelta("3D"))
    ]
    inb = (L.value / tgt - 1).abs() <= TOL
    two = inb & inb.shift(1, fill_value=False)
    return L.result_time[two].iloc[0] if two.any() else pd.NaT


starts = grade.index[grade.ne(grade.shift())][1:]
hours = lambda t, t0: (t - t0) / pd.Timedelta("1h")
rows = 
for t0 in starts:
    g, tgt = grade.loc[t0], target[grade.loc[t0]]
    rows.append(
        {
            "start": t0.strftime("%d %b %H:%M"),
            "to grade": g,
            "true": hours(entry(truth, t0, tgt), t0),
            "soft sensor": hours(entry(runs["bias"].timeline.yhat, t0, tgt), t0),
            "laboratory": hours(lab_entry(t0, tgt), t0),
        }
    )
sw = pd.DataFrame(rows).set_index("start")
sw["lead over laboratory"] = sw["laboratory"] - sw["soft sensor"]

```

Example 16_quality/plot_16_quality:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)

Table 16.7. Grade transitions of the operation period of the simulated reactor: hours from the start of the transition until the product is declared on specification (±8 % of the target MI, held for one hour), by the true MI, by the soft sensor and by two consecutive laboratory results, and the lead of the soft sensor over the laboratory.

| start | to grade | true | soft sensor | laboratory | lead over laboratory |
|---|---|---|---|---|---|
| 24 Mar 12:00 | C | 5.2 | 6.3 | 8.2 | 1.9 |
| 30 Mar 01:40 | D | 7.2 | 8.2 | 12.5 | 4.4 |
| 06 Apr 04:40 | C | 9.5 | 10.2 | 33.4 | 23.2 |
| 11 Apr 10:20 | B | 15.3 | 18.2 | 18.2 | 0.1 |
| 16 Apr 02:50 | A | 12.2 | 32.7 | 17.4 | -15.3 |
| 20 Apr 12:10 | B | 7.8 | 8 | 10.4 | 2.4 |
| 24 Apr 15:10 | C | 5.8 | 6.7 | 9.4 | 2.7 |
| 30 Apr 06:10 | D | 9.2 | 11.3 | 13.8 | 2.5 |
| 05 May 09:50 | C | 11.8 | 13.2 | 18.5 | 5.3 |
| 11 May 17:20 | B | 9.3 | 10.5 | 13 | 2.5 |
| 14 May 18:50 | A | 12 | 11.3 | 25.8 | 14.5 |
| 20 May 00:30 | B | 16.8 | 16.8 | 25.6 | 8.7 |
| 24 May 20:10 | C | 11.2 | 10.5 | 38.2 | 27.7 |
| 28 May 19:30 | D | 12 | 9 | 30.7 | 21.7 |

What we see. The soft sensor declares the product on specification a median of 0.9 hours after it actually is, the laboratory rule 5.3 hours after; over the 14 transitions of ten weeks, the soft sensor is ahead of the laboratory by 102 hours in total – hours of prime product that the conventional rule sends to the off-grade silo. The lead is not uniform: in the transition to grade A in mid-April the estimate stays just outside the narrow band of the low-melt-index grade for almost a day after the true value has entered it, and the laboratory is faster. A small bias in a tight band is enough to delay the decision. In 3 of the transitions, moreover, the soft sensor declares the product on specification before the true melt index has arrived (table [16.7], fig. [16.2]).

Lesson. An early declaration is the error that matters most, because it sends off-grade product to the prime silo. A responsible switching rule therefore does not replace the laboratory but combines the two: the soft sensor triggers an extra laboratory sample when it predicts that the product has reached specification, and the switch is confirmed by that one result instead of waiting for two routine samples. The hold time and the band can be tightened for the soft sensor (for example ±6 % for two hours) to trade a little of the lead for safety (Exercise 2).

![Figure 16.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/16_quality/plot_16_quality_2.png)

Figure 16.2. One grade transition of the operation period: true melt index, soft sensor estimate with its 90 % interval, laboratory results at their sampling times, and the±8 % band of the new grade. The vertical lines mark the on-specification times of the true MI, the soft sensor and the laboratory rule.

The card and the lessons.

```
card = sensor.card(
    purpose="melt index between laboratory results; "
    "switching support in grade transitions",
    owner="production engineer, PE line",
)
card.limitations = [
    "validated for grades A–D; a new grade outside MI 0.8–7 g/10 min "
    "needs revalidation",
    "a new catalyst batch shifts the level: bias update required, "
    "review after each batch",
    "on-specification decisions are confirmed by a laboratory result",
]
print(print(card.to_markdown().split("## Valid")[0]))

```

Example 16_quality/plot_16_quality:[gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/16_quality/plot_16_quality.html)⋅[Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/pysoftsensor/blob/gh-pages/notebooks/auto_examples/16_quality/plot_16_quality.ipynb)

Three lessons carry over to other product-quality sensors:

- Evaluate the decision, not only the error. The RMSE of the sensor says little about the hours gained in transitions or the risk of an early switch; both follow from the decision rule built on it.
- Validate by product. Errors by grade and leave-one-grade-out tests reveal whether the sensor will survive the next new grade.
- Physics carries the transitions. The mixing structure gives the sensor the right dynamics, the logarithm the right scaling across grades; the bias update handles the catalyst.

The method in brief

A product-quality soft sensor project in brief.

1.
Charter: define the role through the decision the sensor supports and the cost of errors in both directions; fix the acceptance criteria and the data inventory before modelling.

2.
Data: quality report, cleaning, target transformation, alignment, gross errors.

3.
Candidates: a few sensors of increasing complexity, with the process dynamics in their structure, compared by forward chaining and by product (leave-one-grade-out); choose the simplest adequate one.

4.
Release: card, check, registry, shadow mode.

5.
Operation: monthly acceptance review; event review of the monitoring; pairwise comparison with analysers and the laboratory; bias update for catalyst and feed changes; interval coverage check.

6.
Decisions: evaluate decision rules built on the sensor on replayed periods – time gained and premature decisions – and combine the estimate with targeted laboratory confirmation.

Sample prompts for an AI assistant

- “Here is a one-page description of our [unit] and the role of a planned soft sensor. Draft acceptance criteria and explain how each follows from the role.”
- “Our plant has a soft sensor, an online analyser and laboratory results for the same quantity. Write Python code that computes the three pairwise differences daily and flags which of the three is the likely outlier.”
- “For our polymer plant, estimate the value of declaring the product on specification N hours earlier per transition, given a production rate of P t/h, T transitions a year and a price difference D between prime and off-grade. Make the assumptions explicit.”

### 16.6 Summary

- Quality estimation is the oldest and most common use of soft sensors; maintenance, not model building, is its main difficulty.
- The column project runs through charter, data, candidates, release and operation in the order of CRISP-ML(Q); the released log-PLS sensor meets its accuracy criteria until an input fault, while interval coverage needs its own review.
- The applicability domain reacts within hours to input-side events; residual charts confirm errors; events outside the sensor’s inputs are invisible to its monitoring. Comparing the soft sensor with the analyser and the laboratory identifies which of the three is wrong.
- The melt index sensor’s value lies in grade transitions; it is validated by grade and with grades left out, handles a new catalyst batch with the bias update, and is hours ahead of the laboratory rule per transition – occasionally too early, which a targeted laboratory confirmation prevents.

Next. Both sensors of this chapter infer quality from ordinary process measurements. Chapter [17](https://complexsystemsintelligence.github.io/pysoftsensor/book/17-spectroscopic-soft-sensors.html#spectroscopic-soft-sensors) turns to a richer input: spectra, which carry chemical information directly and bring their own modelling and validation problems.

### Review questions



1.
Why are acceptance criteria stated per month rather than for the whole operation period?

2.
Why did the analyser’s calibration drift not trigger the soft sensor’s monitoring?

3.
How can a soft sensor, an analyser and the laboratory be used to decide which one is wrong?

4.
Why is interval coverage harder to guarantee than RMSE?

5.
Why is the timing of a melt index estimate during a transition more important than its level?

6.
What does leave-one-grade-out validation test that forward chaining does not?

7.
Why is the prediction interval conservative against the true melt index?

8.
What are the costs of declaring a product on specification too late, and too early?

### Exercises



1.
Without adaptation. Repeat the acceptance table without the bias update. Which months fail, and why?

2.
Analyser plausibility alarm. Design a chart on the daily chromatograph − soft sensor difference and tune it so that it alarms during the analyser drift but not otherwise.

3.
Back-up mode. During the analyser outages, how accurate is the soft sensor? Compare with the alternative of holding the last analyser value.

4.
Your own unit. Write a one-page charter for a soft sensor in a process you know, with roles, acceptance criteria and a data inventory.

5.
Static model. Repeat the switching analysis with the static PLS sensor of section [5.4](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#comparison-with-datadriven-soft-sensors). How do the time gained and the premature decisions change?

6.
Safer rule. Require the estimate to be within ±6 % for two hours. Compare the total lead over the laboratory and the number of premature declarations with the ±8 %, one-hour rule.

7.
Targeted sampling. Simulate the combined rule: an extra laboratory sample when the soft sensor enters the band, and the switch on its result. Use the simulator’s laboratory delay and noise.

8.
Economics. Assume 20 t/h and €150/t between prime and off-grade prices. What is the annual value of the lead over the laboratory, with 60 transitions a year?
