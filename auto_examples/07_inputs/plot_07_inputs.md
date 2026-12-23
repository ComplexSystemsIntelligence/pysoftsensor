> Why a soft sensor should have few inputs, and how to choose them: candidates from process knowledge, filter rankings, wrapper and embedded selection, the stability of the selection, and a test of the selected sets on later…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/07_inputs/plot_07_inputs.html

# Selecting Inputs

Why a soft sensor should have few inputs, and how to choose them: candidates from process knowledge, filter rankings, wrapper and embedded selection, the stability of the selection, and a test of the selected sets on later operation of the simulated debutanizer column.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression), [lasso_path](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.lasso_path.html#sklearn.linear_model.lasso_path)
from sklearn.preprocessing import [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)

import pysoftsensor as pss

pss.set_style()
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_columns", 12)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 110)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
dev, ops = column.split("2026-05-01")
lab = dev.lab[~[pss.prep.lab_outliers](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.lab_outliers.html#pysoftsensor.prep.lab_outliers)(dev.lab, n_sigmas=5)]

def compensate(df):
    df = df.copy()
    for tag, slope in [("T_tray6", 3.1), ("T_tray12", 3.3), ("T_bottom", 3.4)]:
        df[tag + "_pc"] = [pss.prep.pressure_compensate](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.pressure_compensate.html#pysoftsensor.prep.pressure_compensate)(df[tag], df.P_top, slope, 10.5)
    return df

P = compensate(dev.process)
CAND = [
    "F_feed", "T_feed", "P_top", "T_top", "F_reflux", "T_tray6", "T_tray12",
    "T_bottom", "Q_reb", "F_bottom", "L_sump", "T_tray6_pc", "T_tray12_pc",
    "T_bottom_pc"
]
table = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(P, lab, inputs=CAND)
truth = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(P, lab, inputs=CAND, value_col="true").y
y_log = [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(table.y)
PLS3 = [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)(n_components=3)

```

Example 7.1 – irrelevant inputs cost accuracy Four informative inputs plus an increasing number of pure-noise inputs.

```Python
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(1)
GOOD = ["T_tray6", "T_tray12", "T_bottom", "P_top"]
rows = 
for k in [0, 5, 10, 20, 40, 80]:
    Xk = table[GOOD].copy()
    for i in range(k):
        Xk[f"noise_{i}"] = rng.normal(size=len(Xk))  # tags unrelated to the target
    for name, model in [
        ("least squares", [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression)()),
        ("PLS", [pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()),
    ]:
        pred = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)([pss.models.logged](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html#pysoftsensor.models.logged)(model), Xk, table.y)
        rows.append((k, name, [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth, pred)["RMSE"]))
noise = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, columns=["noise inputs", "model", "RMSE"]).pivot(
    index="noise inputs", columns="model", values="RMSE"
)
print(noise.round(4))
fig, ax = plt.subplots(figsize=(5.6, 2.8))
for col, c in zip(noise.columns, ["#D55E00", "#0072B2"]):
    ax.plot(noise.index, noise[col], "o-", color=c, label=col)
ax.set_xlabel("number of irrelevant inputs added to the four informative ones")
ax.set_ylabel("RMSE [mol %]")
ax.legend()
plt.tight_layout()

```

![plot 07 inputs](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_07_inputs_001.png)

```
model            PLS  least squares
noise inputs
0             0.0273         0.0270
5             0.0285         0.0286
10            0.0292         0.0301
20            0.0383         0.0388
40            0.0791         0.1202
80            0.1262         0.1172

```

Example 7.2 – filter rankings

```Python
rank = [pd.concat](https://pandas.pydata.org/docs/reference/api/pandas.concat.html#pandas.concat)(
    [
        [pss.select.rank_inputs](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.rank_inputs.html#pysoftsensor.select.rank_inputs)(table[CAND], y_log, m)
        for m in ["corr", "mi", "vip", "lasso"]
    ],
    axis=1,
).round(3)
pss.plotting.show_table(rank, "07_inputs/tbl-ranking")

```

```
             corr    mi   vip  lasso
T_bottom_pc 0.993  1.83   1.4   0.38
T_tray12_pc 0.991  1.84   1.4   0.07
T_tray6_pc  0.961 0.912  1.34      0
T_bottom    0.955  1.23  1.33      0
T_tray12    0.941  1.14  1.31      0
T_tray6     0.881 0.801  1.23      0
Q_reb       0.798 0.689  1.11  0.015
T_feed      0.629 0.307 0.906  0.006
P_top       0.436 0.256  0.81      0
T_top        0.22 0.135 0.593      0
F_bottom    0.164 0.299 0.289  0.003
F_reflux    0.072 0.161  0.34      0
F_feed      0.033 0.231 0.186      0
L_sump      0.023     0 0.041  0.002

```

|  | corr | mi | vip | lasso |
|---|---|---|---|---|
| T_bottom_pc | 0.993 | 1.835 | 1.402 | 0.380 |
| T_tray12_pc | 0.991 | 1.845 | 1.395 | 0.070 |
| T_tray6_pc | 0.961 | 0.912 | 1.342 | 0.000 |
| T_bottom | 0.955 | 1.229 | 1.327 | 0.000 |
| T_tray12 | 0.941 | 1.138 | 1.306 | 0.000 |
| T_tray6 | 0.881 | 0.801 | 1.232 | 0.000 |
| Q_reb | 0.798 | 0.689 | 1.113 | 0.015 |
| T_feed | 0.629 | 0.307 | 0.906 | 0.006 |
| P_top | 0.436 | 0.256 | 0.810 | 0.000 |
| T_top | 0.220 | 0.135 | 0.593 | 0.000 |
| F_bottom | 0.164 | 0.299 | 0.289 | 0.003 |
| F_reflux | 0.072 | 0.161 | 0.340 | 0.000 |
| F_feed | 0.033 | 0.231 | 0.186 | 0.000 |
| L_sump | 0.023 | 0.000 | 0.041 | 0.002 |

Example 7.3 – wrapper selection: forward selection and orthogonal least squares

```Python
sel, path = [pss.select.forward_selection](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.forward_selection.html#pysoftsensor.select.forward_selection)(
    table[CAND], y_log, estimator=PLS3, max_features=8, tol=-1.0
)
chosen, _ = [pss.select.forward_selection](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.forward_selection.html#pysoftsensor.select.forward_selection)(
    table[CAND], y_log, estimator=PLS3
)  # stops itself
ols = [pss.select.ols_ranking](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.ols_ranking.html#pysoftsensor.select.ols_ranking)(table[CAND], y_log, max_terms=6)
print(path.round(4), "\nchosen with the stopping rule:", chosen)
print(ols.round(4))
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(range(1, len(path) + 1), path.cv_error, "o-")
ax.set_xticks(range(1, len(path) + 1), path.added, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("CV RMSE [ln mol %]")
plt.tight_layout()
pss.plotting.show_table(ols.round(4), "07_inputs/tbl-ols")

```

![plot 07 inputs](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_07_inputs_002.png)

```
         added  cv_error
0  T_bottom_pc    0.0570
1        Q_reb    0.0559
2       T_feed    0.0554
3       L_sump    0.0555
4        P_top    0.0565
5     T_bottom    0.0561
6     T_tray12    0.0561
7      T_tray6    0.0561
chosen with the stopping rule: ['T_bottom_pc', 'Q_reb', 'T_feed']
                ERR  cumulative
variable
T_bottom_pc  0.9861      0.9861
Q_reb        0.0005      0.9866
F_bottom     0.0003      0.9869
T_feed       0.0002      0.9871
T_tray6_pc   0.0001      0.9872
T_tray12_pc  0.0001      0.9873
               ERR  cumulative
variable
T_bottom_pc  0.986       0.986
Q_reb       0.0005       0.987
F_bottom    0.0003       0.987
T_feed      0.0002       0.987
T_tray6_pc  0.0001       0.987
T_tray12_pc 0.0001       0.987

```

|  | ERR | cumulative |
|---|---|---|
| variable |  |  |
| T_bottom_pc | 0.9861 | 0.9861 |
| Q_reb | 0.0005 | 0.9866 |
| F_bottom | 0.0003 | 0.9869 |
| T_feed | 0.0002 | 0.9871 |
| T_tray6_pc | 0.0001 | 0.9872 |
| T_tray12_pc | 0.0001 | 0.9873 |

Example 7.4 – an embedded method: the Lasso path

```Python
Z = [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)().fit_transform(table[CAND])
alphas, coefs, _ = [lasso_path](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.lasso_path.html#sklearn.linear_model.lasso_path)(Z, y_log - y_log.mean(), n_alphas=80, eps=1e-4)
entry = {
    c: alphas[[np.argmax](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html#numpy.argmax)(np.abs(coefs[j]) > 1e-8)]
    if [np.any](https://numpy.org/doc/stable/reference/generated/numpy.any.html#numpy.any)(np.abs(coefs[j]) > 1e-8)
    else 0
    for j, c in enumerate(CAND)
}
print("order of entry:", sorted(entry, key=entry.get, reverse=True)[:6])
fig, ax = plt.subplots(figsize=(6.4, 3.0))
show = sorted(entry, key=entry.get, reverse=True)[:6]
palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#1F2933"]
for j, c in enumerate(CAND):
    if c in show:
        ax.plot(alphas, coefs[j], lw=1.6, color=palette[show.index(c)], label=c)
    else:
        ax.plot(alphas, coefs[j], lw=0.7, color="#C9D1D9")
ax.set_xscale("log")
ax.invert_xaxis()
ax.axhline(0, color="#6B7785", lw=0.6)
ax.set_xlabel("penalty λ (decreasing →)")
ax.set_ylabel("standardised coefficient")
ax.legend(fontsize=7.5, ncol=2)
plt.tight_layout()

```

![plot 07 inputs](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_07_inputs_003.png)

```
order of entry: ['T_bottom_pc', 'T_tray12_pc', 'Q_reb', 'F_bottom', 'T_feed', 'L_sump']

```

Example 7.5 – how stable is the selection?

```Python
rows = 
n = len(table)
for name, (a, b) in {
    "first half": (0, 0.5),
    "middle half": (0.25, 0.75),
    "second half": (0.5, 1.0),
}.items():
    t = table.iloc[int(a * n) : int(b * n)]
    s, _ = [pss.select.forward_selection](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.forward_selection.html#pysoftsensor.select.forward_selection)(
        t[CAND], [np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(t.y), estimator=PLS3, max_features=4
    )
    rows.append((name, ", ".join(s)))
freq = [pss.select.stability_selection](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.stability_selection.html#pysoftsensor.select.stability_selection)(table[CAND], y_log, n_resamples=200)
print(freq.round(2))
pss.plotting.show_table(
    [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows, columns=["period", "selected inputs (in order)"]).set_index(
        "period"
    ),
    "07_inputs/tbl-stability",
)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
f = freq[::-1]
ax.barh(
    f.index, f.values, color=["#0072B2" if v >= 0.6 else "#C9D1D9" for v in f.values]
)
ax.axvline(0.6, color="#D55E00", ls="--", lw=1)
ax.set_xlabel("selection frequency in 200 Lasso fits on half-samples")
ax.tick_params(axis="y", labelsize=7.5)
plt.tight_layout()

```

![plot 07 inputs](https://complexsystemsintelligence.github.io/pysoftsensor/_images/sphx_glr_plot_07_inputs_004.png)

```
T_bottom_pc    1.00
Q_reb          0.92
T_feed         0.91
L_sump         0.82
F_bottom       0.60
T_tray12_pc    0.59
T_top          0.40
T_bottom       0.40
F_feed         0.40
F_reflux       0.37
P_top          0.27
T_tray6_pc     0.02
T_tray6        0.00
T_tray12       0.00
Name: frequency, dtype: float64
                          selected inputs (in order)
period
first half      T_bottom_pc, Q_reb, F_reflux, T_feed
middle half                              T_bottom_pc
second half  T_bottom_pc, F_bottom, F_reflux, F_feed

```

Example 7.6 – do the selected sets survive later operation?

```Python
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
    cv = [pss.validate.cross_val_predictions](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.cross_val_predictions.html#pysoftsensor.validate.cross_val_predictions)(
        [pss.models.logged](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html#pysoftsensor.models.logged)([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()), table[inp], table.y
    )
    model = [pss.models.logged](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.logged.html#pysoftsensor.models.logged)([pss.models.PLSRegressor](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.models.PLSRegressor.html#pysoftsensor.models.PLSRegressor)()).fit(table[inp], table.y)
    to = [pss.prep.align_lab](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.align_lab.html#pysoftsensor.prep.align_lab)(Pops, ops.lab, inputs=inp, value_col="true")
    rows.append(
        (
            name,
            len(inp),
            [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(truth, cv)["RMSE"],
            [pss.validate.metrics](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.metrics.html#pysoftsensor.validate.metrics)(to.y, model.predict(to[inp]))["RMSE"],
        )
    )
sets_tab = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    rows, columns=["input set", "inputs", "RMSE development (CV)", "RMSE operation"]
).set_index("input set")
pss.plotting.show_table(sets_tab.round(3), "07_inputs/tbl-sets")

```

```
                                       inputs  RMSE development (CV)  RMSE operation
input set
all 14 candidates                          14                  0.037           0.165
top 4 by correlation                        4                  0.032           0.153
forward selection (stopping rule)           3                  0.024           0.203
Lasso (non-zero)                            6                  0.028           0.158
stability selection (freq. >= 0.6)          5                  0.022             0.2
knowledge: 3 compensated temperatures       3                  0.024           0.154

```

|  | inputs | RMSE development (CV) | RMSE operation |
|---|---|---|---|
| input set |  |  |  |
| all 14 candidates | 14 | 0.037 | 0.165 |
| top 4 by correlation | 4 | 0.032 | 0.153 |
| forward selection (stopping rule) | 3 | 0.024 | 0.203 |
| Lasso (non-zero) | 6 | 0.028 | 0.158 |
| stability selection (freq. >= 0.6) | 5 | 0.022 | 0.200 |
| knowledge: 3 compensated temperatures | 3 | 0.024 | 0.154 |

**Total running time of the script:** (0 minutes 12.883 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
