<a href="https://uni-pannon.hu/en/"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/pysoftsensor/main/docs/_static/pe-logo.svg" alt="University of Pannonia" height="56"></a>

# pysoftsensor

**Soft sensor development and operation in Python** – from the historian export and the
laboratory table to a monitored, self-maintaining estimator running next to the process.

How does pysoftsensor compare with other packages for soft sensors? See [choosing a package](https://complexsystemsintelligence.github.io/pysoftsensor/choosing.html).

[![tests](https://github.com/ComplexSystemsIntelligence/pysoftsensor/actions/workflows/ci.yml/badge.svg)](https://github.com/ComplexSystemsIntelligence/pysoftsensor/actions/workflows/ci.yml)
[![docs](https://img.shields.io/badge/docs-online-285780)](https://complexsystemsintelligence.github.io/pysoftsensor/)
[![book](https://img.shields.io/badge/book-Soft%20Sensors%20in%20Python-D55E00)](https://complexsystemsintelligence.github.io/pysoftsensor/book/)
[![PyPI](https://img.shields.io/pypi/v/pysoftsensor)](https://pypi.org/project/pysoftsensor/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25444307.svg)](https://doi.org/10.5281/zenodo.25444307)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A *soft sensor* (inferential sensor, virtual analyser) estimates a quality variable that is
measured rarely, late or expensively – a product composition, a melt index, a concentration –
from routine process measurements.  Building one is easy; keeping it right for years is not.
`pysoftsensor` covers the whole lifecycle:

| Stage | Module | What it does |
|---|---|---|
| Data | `prep` | laboratory alignment with sampling and transport delays, delay estimation, spikes, frozen values, steady states, operating regimes, spectral pre-processing, residence-time mixing |
| Inputs | `select` | correlation, mutual information, VIP and Lasso ranking; forward selection; greedy sensor placement |
| Models | `models` | PLS with cross-validated size, locally weighted PLS, just-in-time learning, hybrid (first-principles + data) and spline additive models |
| Balances | `reconcile` | data reconciliation, global and measurement tests, serial elimination of gross errors |
| Validation | `validate` | time-ordered splits with gaps, industrial metrics, split and rolling conformal intervals, SPC evaluation of online analysers |
| Explanation | `explain` | linear contributions, permutation importance, partial dependence |
| Operation | `SoftSensor`, `simulate_operation`, `deploy` | one object for development, replay, edge device and REST service |
| Monitoring | `monitor` | applicability domain (T², SPE), Shewhart, EWMA and CUSUM charts, PSI and KS drift tests |
| Maintenance | `adapt` | bias update, recursive least squares, moving windows, retraining rules |
| Records | `lifecycle` | soft sensor card and a file-based model registry |
| Data | `datasets` | three simulated plants with known truth and planted faults; debutanizer and SRU benchmark loaders |

Every model is a scikit-learn estimator; the core depends only on NumPy, pandas, SciPy,
scikit-learn, matplotlib and joblib.

## Installation

```bash
pip install pysoftsensor
```

## Quick start

```python
import numpy as np
from sklearn.compose import TransformedTargetRegressor
import pysoftsensor as pss

data = pss.datasets.make_column()                       # simulated debutanizer, known truth
dev, ops = data.split("2026-05-01")
lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]

model = TransformedTargetRegressor(pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp)
sensor = pss.SoftSensor(model, inputs=["T_tray6", "T_tray12", "T_bottom", "P_top"],
                        window="30min", name="DC-C4", target="C4_bottom", unit="mol %")
sensor.fit(dev.process, lab)

run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
print(run.summary(ops.truth["C4_bottom"], ops.truth["running"]))
print(sensor.card(owner="APC team").to_markdown())
```

```text
none   RMSE=0.156  bias=-0.080  R2=0.923  EWMA alarms=160  outside domain=26 %
bias   RMSE=0.062  bias=-0.008  R2=0.988  EWMA alarms=47  outside domain=26 %
```

## The book

The methodology behind the package is explained in the companion open book
**Soft Sensors in Python: A lifecycle methodology with pysoftsensor**
(János Abonyi, Tibor Kulcsár, Pál Péter Hanzelik, Alex Kummer; University of Pannonia, 2026; CC BY 4.0):
[web edition](https://complexsystemsintelligence.github.io/pysoftsensor/book/), [PDF](https://complexsystemsintelligence.github.io/pysoftsensor/pysoftsensor-book.pdf),
[EPUB](https://complexsystemsintelligence.github.io/pysoftsensor/pysoftsensor-book.epub).
Every computed figure, table and code listing of the book comes from a script of the
[example gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/index.html),
each of which also runs as a notebook in Google Colab; nine browser apps accompany the chapters.

The book sources are in [`book/`](book/): LaTeX chapters, the figure and table builder that runs the
examples, the cover, and the EPUB and web editions (`book/build.sh`).  The book text is licensed
under CC BY 4.0, the code under MIT.

## Citing

See [CITATION.cff](CITATION.cff).  The development was supported by the National Research,
Development and Innovation Office of Hungary (NKFIH) under grant ADVANCED_26-157695.

## License

MIT – see [LICENSE](LICENSE).
