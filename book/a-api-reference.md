# A API Reference

> The public objects of the package, module by module, with their call signatures and the first sentence of their documentation.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/a-api-reference.html

## Appendix A
API Reference

The public objects of the package, module by module, with their call signatures and the first sentence of their documentation. The complete reference with all parameters, attributes and examples is part of the online documentation.

### A.1 Soft sensor object and simulated operation: pysoftsensor.core



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| SoftSensor class | A soft sensor: input definition + model + uncertainty + applicability domain. |
|  |  |
| simulate_operation function | Replay a period of operation through a fitted soft sensor. |
|  |  |
| OperationResult class | Outcome of simulate_operation. |
|  |  |
|  |

### A.2 Running cases: pysoftsensor.datasets



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| ProcessData class | Container of a simulated (or real) soft sensor case. |
|  |  |
| make_column function | Pannon Column: a debutanizer with a butane soft sensor. |
|  |  |
| make_polymer function | Pannon Polymer: melt index (MI) of a gas-phase polyethylene reactor. |
|  |  |
| make_spectra function | Pannon Spectra: near-infrared-like absorbance spectra of a three-component blend. |
|  |  |
| make_blending function | Well-mixed blending tank with five inlet streams of unmeasured property. |
|  |  |
| make_assembly_line function | Paced assembly line with fixture sensors: activity times of a wire-harness-type product. |
|  |  |
| make_furnace function | Pannon Furnace: fired duty of a crude/vacuum furnace for energy monitoring. |
|  |  |
| make_machine_states function | Vibration windows of a CNC machine with logged operating states. |
|  |  |
| MACHINE_STATES constant |  |
|  |  |
| BLENDING_NOMINAL constant |  |
|  |  |
| ACTIVITY_NOMINAL constant |  |
|  |  |
| STATION_ACTIVITIES constant |  |
|  |  |
| load_debutanizer function | Debutanizer benchmark of Fortuna et al. |
|  |  |
| load_sru function | Sulphur recovery unit benchmark of Fortuna et al. |
|  |  |
|  |

### A.3 Data preparation: pysoftsensor.prep



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| smote function | Synthetic Minority Oversampling Technique (Chawla et al., 2002). |
|  |  |
| borderline_smote function | Borderline-SMOTE (Han, Wang and Mao, 2005; variant 1). |
|  |  |
| band_powers function | Average power spectral density of a signal in frequency bands (Welch’s method). |
|  |  |
| segment_timeseries function | Bottom-up segmentation of a multivariate time series into homogeneous periods. |
|  |  |
| hampel function | Hampel identifier: flag points far from the rolling median. |
|  |  |
| clean_spikes function | Apply hampel column by column; returns the cleaned frame and the outlier mask. |
|  |  |
| flatline function | Flag frozen (flat-lined) values: runs where the signal changes by at most tol. |
|  |  |
| range_check function | Flag values outside physically plausible limits, {tag: (low, high)}. |
|  |  |
| quality_report function | Share of missing, spiky and frozen samples per tag – a first look at a historian export. |
|  |  |
| steady_state function | Steady-state indicator from a rolling linear slope and rolling standard deviation. |
|  |  |
| estimate_delay function | Estimate the dead time from x to y by cross-correlation of the differenced signals. |
|  |  |
| align_lab function | Build the soft sensor training table: one row per laboratory sample. |
|  |  |
| lab_outliers function | Flag suspicious laboratory results with a Hampel identifier on the lab sequence. |
|  |  |
| pressure_compensate function | Pressure-compensated temperature T−slope⋅(P−P0). |
|  |  |
| mixing_filter function | First-order (perfectly mixed tank) filter with a possibly time-varying time constant. |
|  |  |
| LagFeatures class | Add lagged copies of the inputs (rows must be equidistant and in time order). |
|  |  |
| OperatingRegimes class | Identify operating regimes with a Gaussian mixture model on scaled inputs. |
|  |  |
| SNV class | Standard normal variate: centre and scale every spectrum by its own mean and std. |
|  |  |
| MSC class | Multiplicative scatter correction against the mean spectrum of the training set. |
|  |  |
| SavGol class | Savitzky–Golay smoothing or derivative along the wavelength axis (Savitzky & Golay, 1964). |
|  |  |
|  |

### A.4 Input selection: pysoftsensor.select



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| vip function | Variable importance in projection (VIP) of a fitted PLS model. |
|  |  |
| rank_inputs function | Rank candidate inputs by a filter criterion. |
|  |  |
| ols_ranking function | Orthogonal least squares (OLS) ranking of candidate explanatory variables. |
|  |  |
| forward_selection function | Greedy forward (wrapper) selection with time-ordered cross-validation. |
|  |  |
| stability_selection function | Selection frequency of each input in Lasso fits on random subsamples (stability selection). |
|  |  |
| conditional_variance function | Variance of the best linear estimate error of target from the measured sensors. |
|  |  |
| greedy_sensor_placement function | Choose k sensors that most reduce the conditional variance of target. |
|  |  |
| pareto_sensor_placement function | All sensor sets of a small candidate list with three objectives, and their Pareto front. |
|  |  |
|  |

### A.5 Models: pysoftsensor.models



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| PLSRegressor class | PLS regression with autoscaling and an optional cross-validated number of components. |
|  |  |
| LWPLS class | Locally weighted PLS (LW-PLS). |
|  |  |
| JITRegressor class | Just-in-time learning: fit a local model on the k nearest training samples. |
|  |  |
| HybridRegressor class | First-principles model + data-driven correction. |
|  |  |
| SplineGAM class | Generalised additive model: y = b +Σ_j s_j(x_j) with cubic B-spline shape functions. |
|  |  |
| logged function | Wrap a regressor so that it is fitted on ln(y) and predicts in the original units. |
|  |  |
|  |

### A.6 Recursive and constrained estimation: pysoftsensor.estimation



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| ConstrainedRLS class | Recursive least squares with forgetting and constraint projection (RLS-QP). |
|  |  |
| RandomWalkKalman class | Kalman filter for parameters that follow a random walk:𝜃_k =𝜃_{k−1} + w, y =φ𝖳𝜃+ v. |
|  |  |
| MovingWindowLS class | Least squares on the most recent window samples, optionally within bounds. |
|  |  |
| ExtendedKalmanFilter class | Extended Kalman filter with numerical Jacobians. |
|  |  |
| blending_regression function | Regression form of a well-mixed tank for inlet-property estimation. |
|  |  |
| project function | Project an estimate onto linear constraints in the metric of P−1. |
|  |  |
|  |

### A.7 Reconciliation and data fusion: pysoftsensor.reconcile



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| ReconciliationResult class | Result of one reconciliation. |
|  |  |
| reconcile function | Linear data reconciliation with the global and measurement tests. |
|  |  |
| DataReconciler class | Reconcile a time series of measurements row by row and run gross error detection. |
|  |  |
| unit_balance_matrix function | Incidence matrix from {unit: (inlet streams, outlet streams)}: +1 in,−1 out. |
|  |  |
|  |

### A.8 Validation and continuous validation: pysoftsensor.validate



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| oversampled_cv function | Stratified cross-validation of a classifier trained on oversampled data. |
|  |  |
| reproducibility_limit function | Reproducibility limit R = 2.8⋅s_R (ISO 5725-6): two results obtained in different laboratories differ by more than R with a probability of about 5 %. |
|  |  |
| ModelBoard class | Ranking of deployed soft sensor models by their agreement with the reference method. |
|  |  |
| BlockedTimeSplit class | Time-ordered splitter with a gap. |
|  |  |
| metrics function | Industrial accuracy indicators of a soft sensor. |
|  |  |
| cross_validate function | Fit and score estimator on every split; returns one row of metrics per fold. |
|  |  |
| cross_val_predictions function | Out-of-sample predictions of every split pooled into one vector (NaN where a sample was never in a test set, e.g. |
|  |  |
| SplitConformal class | Split conformal prediction intervals for any regressor. |
|  |  |
| RollingConformal class | Prediction intervals from the most recent window laboratory residuals. |
|  |  |
| AnalyserReport class | Comparison of an online analyser with laboratory results. |
|  |  |
| analyser_check function | Statistical process control of an online analyser against laboratory results. |
|  |  |
| harris_index function | Modified Harris index of a residual sequence (Abonyi, Farsang, Kulcsár 2014). |
|  |  |
| rolling_harris_index function | Modified Harris index on a moving window of the residual sequence. |
|  |  |
| imr_chart function | Individuals and moving-range chart as in ASTM D6299 (quality-control samples). |
|  |  |
| validation_triangle function | Pairwise comparison of an online analyser, a soft sensor and the laboratory. |
|  |  |
|  |

### A.9 Interpretability: pysoftsensor.explain



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| linear_contributions function | Contribution of each input to each estimate of a linear model. |
|  |  |
| importance function | Permutation importance: increase of the error when an input is shuffled. |
|  |  |
| dependence function | Partial dependence of the estimate on one input (averaged over the other inputs). |
|  |  |
| shapley_values function | Shapley values of the inputs for each estimate (interventional, model-agnostic). |
|  |  |
|  |

### A.10 Deployment: pysoftsensor.deploy



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| save function | Pickle a fitted sensor with joblib (and write its card next to it as JSON). |
|  |  |
| load function | Load a sensor saved with save. |
|  |  |
| OnlineRunner class | Run a fitted sensor sample by sample, as on an edge device. |
|  |  |
| make_api function | A FastAPI application serving the sensor (pip install pysoftsensor[deploy]). |
|  |  |
| to_onnx function | Export the model part of the sensor to ONNX (needs skl2onnx; scikit-learn models only). |
|  |  |
|  |

### A.11 Monitoring: pysoftsensor.monitor



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| ApplicabilityDomain class | PCA-based applicability domain: Hotelling T2and squared prediction error (SPE). |
|  |  |
| Shewhart class | Individuals (Shewhart) chart with±L⋅σlimits;σfrom the average moving range. |
|  |  |
| EWMA class | Exponentially weighted moving average chart (Roberts, 1959). |
|  |  |
| CUSUM class | Tabular CUSUM (Page, 1954) with reference value k⋅σand decision interval h⋅σ. |
|  |  |
| psi function | Population stability index between a reference and a current sample. |
|  |  |
| drift_table function | PSI and Kolmogorov–Smirnov p-value for every common column. |
|  |  |
|  |

### A.12 Adaptation: pysoftsensor.adapt



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| BiasCorrector class | Exponentially filtered bias update. |
|  |  |
| RLSRegressor class | Recursive least squares with exponential forgetting. |
|  |  |
| MovingWindowRegressor class | Refit estimator on the newest window samples whenever partial_fit is called. |
|  |  |
| RetrainPolicy class | Decide when to retrain from a stream of alarms. |
|  |  |
|  |

### A.13 Lifecycle records: pysoftsensor.lifecycle



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| SoftSensorCard class | Data sheet of a soft sensor version. |
|  |  |
| ModelRegistry class | Versioned storage of soft sensors with stages (staging, production, archived). |
|  |  |
|  |

### A.14 Figures: pysoftsensor.plotting



|  |
|---|
| Object | Purpose |
|  |
|  |  |
| set_style function | Apply the matplotlib style of the book. |
|  |  |
| PALETTE constant |  |
|  |  |
| PE_BLUE constant |  |
|  |  |
| plot_estimate function | Soft sensor estimate with interval, laboratory results and (optionally) the true signal. |
|  |  |
| plot_parity function | Estimated against measured values with the identity line. |
|  |  |
| plot_chart function | Control chart from the output of EWMA.run or Shewhart.run. |
|  |  |
| shade_events function | Shade planted events (start–end) on a time axis. |
|  |  |
|  |
