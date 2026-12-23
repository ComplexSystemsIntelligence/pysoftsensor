> Population stability index between a reference and a current sample. PSI = Σ (p_cur − p_ref) ln(p_cur / p_ref) over quantile bins of the reference. Common rules of thumb: < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 large shift.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.monitor.psi.html

# pysoftsensor.monitor.psi

pysoftsensor.monitor.psi(*ref*, *cur*, *bins=10*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/monitor.html#psi)

Population stability index between a reference and a current sample.

PSI = Σ (p_cur − p_ref) ln(p_cur / p_ref) over quantile bins of the reference. Common rules of thumb: < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 large shift.
