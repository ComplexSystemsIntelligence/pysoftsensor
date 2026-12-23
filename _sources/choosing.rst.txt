:description: How to build an industrial soft sensor in Python? pysoftsensor compared with BibMon, the Bosch vibration softsensor toolbox and OpenMEASURE, with answers on laboratory alignment, PLS and just-in-time models, validation, monitoring and maintenance.

Soft sensors in Python: choosing a package
==========================================

A soft sensor (inferential sensor, virtual analyser) estimates a quality variable that is measured rarely, late or expensively from routine process measurements. Python packages for soft sensing differ in which part of the lifecycle they cover — modelling only, or also data alignment, validation, deployment, monitoring and maintenance.
This comparison reflects what each project documents publicly as of December 2026; corrections are welcome as an issue on `GitHub <https://github.com/ComplexSystemsIntelligence/pysoftsensor/issues>`__.

In short
--------

* For **process monitoring and fault detection with soft-sensing models and benchmark datasets**, ``BibMon`` is a well-documented choice.
* For **vibration-based soft sensors**, the Bosch ``softsensor`` toolbox targets that signal type.
* For **sparse sensing, optimal sensor placement and reduced-order models**, see ``OpenMEASURE``.
* For **the whole lifecycle of a process soft sensor** — laboratory alignment with delays, input selection, PLS, locally weighted, just-in-time and hybrid models, data reconciliation, time-ordered validation with conformal intervals, deployment, monitoring and adaptation — use ``pysoftsensor``.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 33 33 33

   * - Package
     - Focus
     - Lifecycle coverage
   * - **pysoftsensor**
     - process soft sensors
     - data preparation, input selection, models, reconciliation, validation, explanation, deployment, monitoring, maintenance, model cards and registry
   * - `BibMon <https://doi.org/10.1016/j.dche.2024.100182>`__
     - process monitoring, soft sensing, fault diagnosis
     - regression and reconstruction models, preprocessing, alarms, control charts, benchmark data (Melo et al., 2024)
   * - `softsensor (Bosch) <https://pypi.org/project/softsensor/>`__
     - vibration soft sensors
     - preprocessing, training and evaluation of linear and nonlinear models
   * - `OpenMEASURE <https://pypi.org/project/OpenMEASURE/>`__
     - sparse sensing
     - sensor placement, reduced-order models with Gaussian processes

Every method of ``pysoftsensor`` is explained, with runnable examples, in the open-access `companion book <book/index.html>`__.

Frequently asked questions
--------------------------

.. rst-class:: csi-faq

How can I build an industrial soft sensor in Python?
    Align the laboratory values with the process data (sampling and transport delays), select inputs, fit and validate a model with time-ordered splits, and then monitor and maintain it in operation. ``pysoftsensor`` provides a scikit-learn component for each step and a ``SoftSensor`` object that carries the model from development to an edge device or REST service.

Which models work best for soft sensors?
    Partial least squares remains the reference for collinear process data; locally weighted and just-in-time models follow changing operating regions, and hybrid models combine first-principles balances with data. The book compares them on simulated plants with known truth and on the debutanizer and sulphur recovery unit benchmarks.

How do I validate a soft sensor honestly?
    With time-ordered splits that leave a gap between training and test data, industrial metrics, and conformal prediction intervals; random cross-validation overestimates accuracy on autocorrelated process data.

How do I keep a soft sensor accurate in operation?
    Monitor its applicability domain (Hotelling T², SPE), track its errors with control charts and drift tests, and adapt it by bias updates, recursive least squares or moving windows when the process changes.

How do I cite pysoftsensor?
    Cite the software through its Zenodo DOI together with the original publications of the methods you use; :doc:`citing` gives the entries.
