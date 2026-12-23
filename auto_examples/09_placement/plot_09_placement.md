> Choosing measurement locations that make an unmeasured quantity estimable: the conditional variance criterion and greedy placement, first for the average temperature of a corridor, then for the bottom composition of the simulated…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/09_placement/plot_09_placement.html

# Where to Measure: Sensor Placement

Choosing measurement locations that make an unmeasured quantity estimable: the conditional variance criterion and greedy placement, first for the average temperature of a corridor, then for the bottom composition of the simulated debutanizer column, over operating regimes and with tolerance to sensor failures.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)

```

Example 9.1 – thermometers in a corridor The temperature along a 10 m corridor is a random field: neighbouring points are similar, distant points nearly independent (correlation length 2 m). Target: the average temperature.

```Python
x = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0, 10, 101)  # fine grid [m]
K = [np.exp](https://numpy.org/doc/stable/reference/generated/numpy.exp.html#numpy.exp)(-np.abs(x[:, None] - x[None, :]) / 2.0)  # covariance, 1 K standard deviation
avg = [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(len(x), 1 / len(x))  # the average is a linear functional
cand = [f"x={v:.1f}" for v in x[::5]]  # candidate positions every 0.5 m
idx = {f"x={v:.1f}": i for i, v in enumerate(x) if i % 5 == 0}
C = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(0.0, index=cand + ["mean"], columns=cand + ["mean"])
for a in cand:
    for b in cand:
        C.loc[a, b] = K[idx[a], idx[b]]
    C.loc[a, "mean"] = C.loc["mean", a] = K[idx[a]] @ avg
C.loc["mean", "mean"] = avg @ K @ avg
corridor = [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(C, "mean", 5, noise=0.1**2)
print(corridor.round(3))
even = {
    n: [
        f"x={round(v * 2) / 2:.1f}"
        for v in [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(10 / (2 * n), 10 - 10 / (2 * n), n)
    ]
    for n in [1, 2, 3, 4, 5]
}  # evenly spaced, for comparison
v0 = C.loc["mean", "mean"]
even_expl = [
    1 - [pss.select.conditional_variance](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(C, "mean", even[n], 0.1**2) / v0 for n in even
]
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(4)
L = [np.linalg.cholesky](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html#numpy.linalg.cholesky)(K + 1e-9 * [np.eye](https://numpy.org/doc/stable/reference/generated/numpy.eye.html#numpy.eye)(len(x)))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
for i in range(5):
    ax[0].plot(x, 20 + L @ rng.normal(size=len(x)), lw=0.9, alpha=0.8)
for k, s in enumerate(corridor.sensor[:4]):
    pos = float(s.split("=")[1])
    ax[0].axvline(pos, color="#14304A", lw=1, ls="--")
    ax[0].text(pos, 23.6, str(k + 1), ha="center", fontsize=8, color="#14304A")
ax[0].set_xlabel("position along the corridor [m]")
ax[0].set_ylabel("temperature [°C]")
ax[0].set_ylim(16.5, 24)
n = [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(1, 6)
ax[1].plot(n, corridor.explained, "o-", color="#0072B2", label="greedy")
ax[1].plot(n, even_expl, "s--", color="#E69F00", label="evenly spaced", ms=4)
ax[1].set_xlabel("number of thermometers")
ax[1].set_ylabel("share of variance explained")
ax[1].set_xticks(n)
ax[1].legend(fontsize=8)
plt.tight_layout()

```

![plot 09 placement](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_09_placement_001.png)

```
     sensor  target_variance  explained
step
0     x=5.0            0.187      0.413
1     x=2.0            0.126      0.603
2     x=8.0            0.066      0.793
3     x=3.5            0.053      0.834
4     x=6.5            0.040      0.875

```

Example 9.2 – which measurements for the column?

```Python
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
TAGS = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump"
]
run = dev.truth.running
H = dev.process.loc[run, TAGS].resample("1h").mean()
H["lnC4"] = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(dev.truth.C4_bottom[run].resample("1h").mean())
H["mode"] = dev.truth["mode"][run].resample("1h").first()
H = H.dropna()
NOISE = {
    c: 0.1**2 if c.startswith("T") else (0.02**2 if c == "P_top" else 0.3**2)
    for c in TAGS
}
cov = H[TAGS + ["lnC4"]].cov()
greedy = [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(cov, "lnC4", 5, noise=NOISE)
single = [pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(
    {
        c: 1
        - [pss.select.conditional_variance](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(cov, "lnC4", [c], NOISE)
        / cov.loc["lnC4", "lnC4"]
        for c in TAGS
    }
).sort_values(ascending=False)
best_single = [
    1
    - [pss.select.conditional_variance](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(cov, "lnC4", single.index[:k].tolist(), NOISE)
    / cov.loc["lnC4", "lnC4"]
    for k in range(1, 6)
]
place = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        "greedy sensor": greedy.sensor.to_numpy(),
        "explained (greedy)": greedy.explained.to_numpy(),
        "best individual sensors": single.index[:5].to_numpy(),
        "explained (individual)": best_single,
    },
    index=[pd.Index](https://pandas.pydata.org/docs/reference/api/pandas.Index.html#pandas.Index)(range(1, 6), name="sensors"),
)
print(place.round(4))
pss.plotting.show_table(place.round(4), "09_placement/tbl-placement")

```

```
        greedy sensor  explained (greedy) best individual sensors  explained (individual)
sensors
1            T_bottom              0.9266                T_bottom                  0.9266
2               P_top              0.9965                T_tray12                  0.9395
3            T_tray12              0.9969                 T_tray6                  0.9527
4               Q_reb              0.9970                   Q_reb                  0.9594
5             T_tray6              0.9972                  T_feed                  0.9615
        greedy sensor  explained (greedy) best individual sensors  explained (individual)
sensors
1            T_bottom               0.927                T_bottom                   0.927
2               P_top               0.997                T_tray12                    0.94
3            T_tray12               0.997                 T_tray6                   0.953
4               Q_reb               0.997                   Q_reb                   0.959
5             T_tray6               0.997                  T_feed                   0.962

```

|  | greedy sensor | explained (greedy) | best individual sensors | explained (individual) |
|---|---|---|---|---|
| sensors |  |  |  |  |
| 1 | T_bottom | 0.9266 | T_bottom | 0.9266 |
| 2 | P_top | 0.9965 | T_tray12 | 0.9395 |
| 3 | T_tray12 | 0.9969 | T_tray6 | 0.9527 |
| 4 | Q_reb | 0.9970 | Q_reb | 0.9594 |
| 5 | T_tray6 | 0.9972 | T_feed | 0.9615 |

Example 9.3 – one design for two operating regimes

```Python
covs = {m: H.loc[H["mode"] == m, TAGS + ["lnC4"]].cov() for m in ["winter", "summer"]}
rows = 
for k in [1, 2, 3]:
    own = {
        m: [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(covs[m], "lnC4", k, NOISE).sensor.tolist()
        for m in covs
    }
    joint = [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(
        covs, "lnC4", k, NOISE, criterion="max"
    ).sensor.tolist()
    expl = [
        1
        - [pss.select.conditional_variance](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(covs[m], "lnC4", joint, NOISE)
        / covs[m].loc["lnC4", "lnC4"]
        for m in covs
    ]
    differ = [
        f"{m}: {', '.join(sorted(set(own[m]) - set(joint)))}"
        for m in covs
        if set(own[m]) != set(joint)
    ]
    rows.append([k, ", ".join(joint)] + expl + ["; ".join(differ) or "same"])
regimes = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    rows,
    columns=[
        "sensors", "worst-case design", "explained in winter",
        "explained in summer", "regime optimum differs"
    ],
).set_index("sensors")
print(regimes.round(3))
pss.plotting.show_table(regimes.round(3), "09_placement/tbl-placement-regimes")

```

```
              worst-case design  explained in winter  explained in summer regime optimum differs
sensors
1                      T_bottom                0.687                0.559                   same
2               T_bottom, P_top                0.972                0.984                   same
3        T_bottom, P_top, Q_reb                0.974                0.984       summer: T_tray12
              worst-case design  explained in winter  explained in summer regime optimum differs
sensors
1                      T_bottom                0.687                0.559                   same
2               T_bottom, P_top                0.972                0.984                   same
3        T_bottom, P_top, Q_reb                0.974                0.984       summer: T_tray12

```

|  | worst-case design | explained in winter | explained in summer | regime optimum differs |
|---|---|---|---|---|
| sensors |  |  |  |  |
| 1 | T_bottom | 0.687 | 0.559 | same |
| 2 | T_bottom, P_top | 0.972 | 0.984 | same |
| 3 | T_bottom, P_top, Q_reb | 0.974 | 0.984 | summer: T_tray12 |

Example 9.4 – a design that tolerates the loss of a sensor

```Python
covw = covs["winter"]
v0w = covw.loc["lnC4", "lnC4"]
plain = [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(covw, "lnC4", 3, NOISE).sensor.tolist()
robust = [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(
    covw, "lnC4", 3, NOISE, tolerate_failures=1
).sensor.tolist()
rows = 
for name, S in [("greedy", plain), ("fault-tolerant greedy", robust)]:
    intact = 1 - [pss.select.conditional_variance](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(covw, "lnC4", S, NOISE) / v0w
    losses = {
        s: 1
        - [pss.select.conditional_variance](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.conditional_variance.html#pysoftsensor.select.conditional_variance)(covw, "lnC4", [t for t in S if t != s], NOISE)
        / v0w
        for s in S
    }
    worst = min(losses, key=losses.get)
    rows.append((name, ", ".join(S), intact, losses[worst], worst))
failures = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    rows,
    columns=[
        "design", "sensors", "explained, all working",
        "explained, worst single loss", "sensor lost"
    ],
).set_index("design")
print(failures.round(4))
pss.plotting.show_table(failures.round(4), "09_placement/tbl-placement-failures")

```

```
                                         sensors  explained, all working  explained, worst single loss  \
design
greedy                    T_bottom, P_top, Q_reb                  0.9744                        0.0568
fault-tolerant greedy  T_bottom, T_tray12, P_top                  0.9744                        0.7824

                      sensor lost
design
greedy                   T_bottom
fault-tolerant greedy       P_top
                                         sensors  explained, all working  explained, worst single loss sensor lost
design
greedy                    T_bottom, P_top, Q_reb                   0.974                        0.0568    T_bottom
fault-tolerant greedy  T_bottom, T_tray12, P_top                   0.974                         0.782       P_top

```

|  | sensors | explained, all working | explained, worst single loss | sensor lost |
|---|---|---|---|---|
| design |  |  |  |  |
| greedy | T_bottom, P_top, Q_reb | 0.9744 | 0.0568 | T_bottom |
| fault-tolerant greedy | T_bottom, T_tray12, P_top | 0.9744 | 0.7824 | P_top |

Example 9.5 – cost, accuracy and fault tolerance together Every set of the eleven candidates (2047 sets) is scored by three objectives over both regimes: its cost, the share of the variance of ln C4 it leaves unexplained, and the share left after the worst loss of one sensor. The costs are assumptions of the example.

```Python
COST = {c: 1.0 if c.startswith("T") else (2.0 if c.startswith(("P", "L")) else 3.0)
        for c in TAGS}  # thermocouple 1, pressure and level 2, flow and duty 3
sets = [pss.select.pareto_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.pareto_sensor_placement.html#pysoftsensor.select.pareto_sensor_placement)(covs, "lnC4", NOISE, COST, max_sensors=6)
front = sets[sets.pareto]
print(f"sets evaluated: {len(sets)}, on the Pareto front: {len(front)}")
cheap95 = front[front.unexplained <= 0.05].sort_values("cost").iloc[0]
robust80 = front[front.unexplained_after_failure <= 0.20].sort_values("cost").iloc[0]
for name, r in [("cheapest with >= 95 % explained", cheap95),
                ("cheapest with >= 80 % after any single loss", robust80)]:
    print(f"{name}: {r.sensors} (cost {r.cost:.0f}); explained "
          f"{1 - r.unexplained:.3f}, after worst loss {1 - r.unexplained_after_failure:.3f}")
greedy3 = [pss.select.greedy_sensor_placement](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.greedy_sensor_placement.html#pysoftsensor.select.greedy_sensor_placement)(covs, "lnC4", 3, NOISE, criterion="max").sensor
g = sets[[set(x.split(", ")) == set(greedy3) for x in sets.sensors]].iloc[0]
print(f"worst-case greedy design {', '.join(greedy3)}: cost {g.cost:.0f}, "
      f"after worst loss {1 - g.unexplained_after_failure:.3f}, on front: {bool(g.pareto)}")
fig, ax = plt.subplots(figsize=(6.4, 3.0))
sc = ax.scatter(sets.cost, 1 - sets.unexplained, c=1 - sets.unexplained_after_failure,
                cmap="viridis", vmin=0, vmax=1, s=8, alpha=0.5)
ax.scatter(front.cost, 1 - front.unexplained, facecolor="none", edgecolor="#D55E00",
           s=34, lw=1.0, label="Pareto front (three objectives)")
for r, lab in [(cheap95, "A"), (robust80, "B")]:
    ax.annotate(lab, (r.cost, 1 - r.unexplained), xytext=(4, -10),
                textcoords="offset points", fontsize=9, fontweight="bold")
ax.set_xlabel("cost of the sensors")
ax.set_ylabel("share of variance explained\n(worse regime)")
ax.set_ylim(0, 1.02)
fig.colorbar(sc, ax=ax, label="explained after worst loss")
ax.legend(fontsize=7, loc="lower right")
plt.tight_layout()

```

![plot 09 placement](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_09_placement_002.png)

```
sets evaluated: 1485, on the Pareto front: 22
cheapest with >= 95 % explained: P_top, T_bottom (cost 3); explained 0.972, after worst loss 0.022
cheapest with >= 80 % after any single loss: T_top, T_tray6, T_tray12, T_bottom (cost 4); explained 0.887, after worst loss 0.839
worst-case greedy design T_bottom, P_top, Q_reb: cost 6, after worst loss 0.027, on front: False

```

**Total running time of the script:** (0 minutes 16.543 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
