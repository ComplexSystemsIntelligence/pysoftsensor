> Soft sensor (inferential sensor, virtual analyser) development and operation in Python: data preparation and laboratory alignment, input selection, PLS, locally weighted, just-in-time, hybrid and additive models, data reconciliation, time-aware validation with conformal intervals, monitoring, adaptation, lifecycle records and deployment.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/

# pysoftsensor: soft sensor development and operation in Python

![pysoftsensor](https://complexsystemsintelligence.github.io/pysoftsensor/_images/banner.png)

**pysoftsensor** covers the lifecycle of a soft sensor – an estimator of a quality that is measured rarely, late or not at all, from routine process measurements. It aligns laboratory results with the historian, selects inputs and places sensors, builds data-driven, hybrid and recursive models, reconciles and fuses measurements, validates with honest, time-ordered tests and conformal intervals, explains the estimates, and brings the sensor into operation with one object for development and the plant, monitoring of the applicability domain and the residuals, continuous validation against the laboratory and analysers, adaptation, soft sensor cards and a model registry. Every model is a scikit-learn estimator, and seven simulated plants return the truth, so every method can be judged against it.

```python
import pysoftsensor as pss

data = pss.datasets.make_column()                  # simulated debutanizer, known truth
dev, ops = data.split("2026-05-01")
sensor = pss.SoftSensor(pss.models.logged(pss.models.PLSRegressor()),
                        ["T_tray6", "T_tray12", "T_bottom", "P_top"]).fit(dev.process, dev.lab)
run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
print(run.summary(ops.truth.C4_bottom, ops.truth.running))

```

Install it from PyPI with `pipinstallpysoftsensor`; cite it with the DOI [10.5281/zenodo.25444307](https://doi.org/10.5281/zenodo.25444307) (see [Citing](https://complexsystemsintelligence.github.io/pysoftsensor/citing.html)).

The package collects two decades of soft sensor research at the University of Pannonia – semi-mechanistic melt index estimation, constrained input estimation, the continuous validation of analysers and soft sensors, energy targeting, the edge–cloud framework of Pál Péter Hanzelik, activity-time and machine-state sensors – and places it among the methods of the wider literature. The [example gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/index.html) reproduces every figure and number of the [companion book](https://complexsystemsintelligence.github.io/pysoftsensor/book.html).

Installation

`pipinstallpysoftsensor`

[Installation](https://complexsystemsintelligence.github.io/pysoftsensor/installation.html)

Quick start

A first soft sensor for the simulated column, replayed through four months of operation.

[Quick start](https://complexsystemsintelligence.github.io/pysoftsensor/quickstart.html)

Example gallery

21 runnable examples, one per chapter of the book, each with a Colab notebook.

[Example gallery](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/index.html)

API reference

Fourteen modules, from data preparation to lifecycle records.

[API reference](https://complexsystemsintelligence.github.io/pysoftsensor/api/index.html)

The book

*Soft Sensors in Python* (CC BY 4.0): web, PDF and EPUB.

[The book](https://complexsystemsintelligence.github.io/pysoftsensor/book.html)

Citing

The toolbox, the book and the original publications.

[Citing](https://complexsystemsintelligence.github.io/pysoftsensor/citing.html)
