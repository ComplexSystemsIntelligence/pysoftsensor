pysoftsensor: soft sensor development and operation in Python
=============================================================

.. image:: _static/banner.png
   :alt: pysoftsensor
   :class: fc-banner

**pysoftsensor** covers the lifecycle of a soft sensor -- an estimator of a quality that is
measured rarely, late or not at all, from routine process measurements. It aligns laboratory
results with the historian, selects inputs and places sensors, builds data-driven, hybrid
and recursive models, reconciles and fuses measurements, validates with honest,
time-ordered tests and conformal intervals, explains the estimates, and brings the sensor
into operation with one object for development and the plant, monitoring of the
applicability domain and the residuals, continuous validation against the laboratory and
analysers, adaptation, soft sensor cards and a model registry. Every model is a
scikit-learn estimator, and seven simulated plants return the truth, so every method can be
judged against it.

.. code-block:: python

   import pysoftsensor as pss

   data = pss.datasets.make_column()                  # simulated debutanizer, known truth
   dev, ops = data.split("2026-05-01")
   sensor = pss.SoftSensor(pss.models.logged(pss.models.PLSRegressor()),
                           ["T_tray6", "T_tray12", "T_bottom", "P_top"]).fit(dev.process, dev.lab)
   run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt="bias")
   print(run.summary(ops.truth.C4_bottom, ops.truth.running))

Install it from PyPI with ``pip install pysoftsensor``; cite it with the DOI
`10.5281/zenodo.25444307 <https://doi.org/10.5281/zenodo.25444307>`_ (see :doc:`citing`).

The package collects two decades of soft sensor research at the University of Pannonia --
semi-mechanistic melt index estimation, constrained input estimation, the continuous
validation of analysers and soft sensors, energy targeting, the edge--cloud framework of
Pál Péter Hanzelik, activity-time and machine-state sensors -- and places it among the
methods of the wider literature. The :doc:`example gallery <auto_examples/index>`
reproduces every figure and number of the :doc:`companion book <book>`.

.. toctree::
   :maxdepth: 1
   :hidden:

   installation
   quickstart
   guide
   auto_examples/index
   api/index
   book
   choosing
   citing
   changelog

.. grid:: 1 2 2 3
   :gutter: 2

   .. grid-item-card:: Installation
      :link: installation
      :link-type: doc

      ``pip install pysoftsensor``

   .. grid-item-card:: Quick start
      :link: quickstart
      :link-type: doc

      A first soft sensor for the simulated column, replayed through four months of operation.

   .. grid-item-card:: Example gallery
      :link: auto_examples/index
      :link-type: doc

      21 runnable examples, one per chapter of the book, each with a Colab notebook.

   .. grid-item-card:: API reference
      :link: api/index
      :link-type: doc

      Fourteen modules, from data preparation to lifecycle records.

   .. grid-item-card:: The book
      :link: book
      :link-type: doc

      *Soft Sensors in Python* (CC BY 4.0): web, PDF and EPUB.

   .. grid-item-card:: Citing
      :link: citing
      :link-type: doc

      The toolbox, the book and the original publications.
