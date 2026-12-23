> PCA-based applicability domain: Hotelling T² and squared prediction error (SPE). Number of principal components, or the share of variance to keep (0–1).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.ApplicabilityDomain.html

# pysoftsensor.monitor.ApplicabilityDomain

classpysoftsensor.monitor.ApplicabilityDomain(*n_components=0.95*, *alpha=0.99*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/monitor.html#ApplicabilityDomain)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

PCA-based applicability domain: Hotelling T² and squared prediction error (SPE).

Parameters:

**n_components**int or float

Number of principal components, or the share of variance to keep (0–1).

**alpha**float

Confidence level of the control limits.

**The T² limit uses the F distribution, the SPE limit the Jackson–Mudholkar approximation**

**(Jackson & Mudholkar, 1979), or Box’s g·χ² approximation when the residual eigenvalues are very**

**uneven, as in classical multivariate statistical process control.**

contributions(*X*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/monitor.html#ApplicabilityDomain.contributions)

SPE contribution of every input (squared residual of its scaled value).

score(*X*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/monitor.html#ApplicabilityDomain.score)

T², SPE, their ratios to the limits and the `inside` flag for every row.
