pysoftsensor
============

**Soft sensor development and operation in Python** – from the historian export and the
laboratory table to a monitored, self-maintaining estimator running next to the process.

A *soft sensor* (inferential sensor, virtual analyser) estimates a quality variable that is
measured rarely, late or expensively – a product composition, a melt index, a concentration –
from routine process measurements.  Building one is easy; keeping it right for years is not.
``pysoftsensor`` therefore covers the whole lifecycle:

.. list-table::
   :widths: 22 78
   :header-rows: 1

   * - Stage
     - Module
   * - Data preparation
     - :mod:`pysoftsensor.prep` – laboratory alignment with sampling and transport delays,
       delay estimation, spikes, frozen values, steady states, operating regimes, spectral
       pre-processing, residence-time mixing
   * - Inputs
     - :mod:`pysoftsensor.select` – filter ranking (correlation, mutual information, VIP, Lasso),
       wrapper selection, greedy sensor placement
   * - Models
     - :mod:`pysoftsensor.models` – PLS with cross-validated size, locally weighted PLS,
       just-in-time learning, hybrid (first-principles + data) models, spline additive models
   * - Estimation
     - :mod:`pysoftsensor.estimation` – recursive least squares with forgetting, projection
       onto bounds and balances, random-walk and extended Kalman filters
   * - Balances
     - :mod:`pysoftsensor.reconcile` – data reconciliation, global and measurement tests,
       serial elimination of gross errors, data fusion
   * - Validation
     - :mod:`pysoftsensor.validate` – time-ordered splits with gaps, industrial metrics, split
       and rolling conformal intervals, SPC-based evaluation of online analysers, I/MR charts
       of QC samples, the validation triangle, the modified Harris index
   * - Explanation
     - :mod:`pysoftsensor.explain` – linear contributions, permutation importance,
       partial dependence
   * - Operation
     - :class:`~pysoftsensor.SoftSensor`, :func:`~pysoftsensor.simulate_operation`,
       :mod:`pysoftsensor.deploy` – one object for development, replay, edge and REST
   * - Monitoring
     - :mod:`pysoftsensor.monitor` – applicability domain (T², SPE), Shewhart, EWMA and
       CUSUM charts, PSI and KS drift tests
   * - Maintenance
     - :mod:`pysoftsensor.adapt` – bias update, recursive least squares, moving windows,
       retraining rules
   * - Records
     - :mod:`pysoftsensor.lifecycle` – the soft sensor card and a file-based model registry
   * - Data
     - :mod:`pysoftsensor.datasets` – simulated plants with known truth and planted faults
       (column, polymer reactor, spectra, furnace, blending tank, assembly line); loaders of the
       classic debutanizer and SRU benchmarks

Every model is a scikit-learn estimator; the package depends only on NumPy, pandas, SciPy,
scikit-learn, matplotlib and joblib.

The methodology behind the package is explained in the companion open book
:doc:`Soft Sensors in Python: A lifecycle methodology with pysoftsensor <book>`
(Abonyi, Kummer, Hanzelik; University of Pannonia, 2026), whose every figure and number is
computed by the scripts of the :doc:`example gallery <auto_examples/index>`.

.. toctree::
   :maxdepth: 2

   installation
   quickstart
   guide
   auto_examples/index
   api
   book
   citing
   changelog
