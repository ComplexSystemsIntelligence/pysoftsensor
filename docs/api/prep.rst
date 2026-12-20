Data preparation
================

.. currentmodule:: pysoftsensor.prep

.. automodule:: pysoftsensor.prep
   :no-members:

Laboratory alignment, delays, spikes, frozen values, steady states, regimes, spectral pre-processing, residence-time mixing, oversampling.

Classes
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

   LagFeatures
   OperatingRegimes
   SNV
   MSC
   SavGol

Functions
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst

   smote
   borderline_smote
   band_powers
   segment_timeseries
   hampel
   clean_spikes
   flatline
   range_check
   quality_report
   steady_state
   estimate_delay
   align_lab
   lab_outliers
   pressure_compensate
   mixing_filter
