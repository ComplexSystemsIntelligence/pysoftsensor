> Project an estimate onto linear constraints in the metric of P⁻¹. Solves min (θc − θ)ᵀ P⁻¹ (θc − θ) subject to A_eq θc = b_eq, A_ub θc ≤ b_ub and lb ≤ θc ≤ ub.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.project.html

# pysoftsensor.estimation.project

pysoftsensor.estimation.project(*theta*, *P*, *A_eq=None*, *b_eq=None*, *A_ub=None*, *b_ub=None*, *lb=None*, *ub=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/estimation.html#project)

Project an estimate onto linear constraints in the metric of `P⁻¹`.

Solves `min(θc−θ)ᵀP⁻¹(θc−θ)` subject to `A_eqθc=b_eq`, `A_ubθc≤b_ub` and `lb≤θc≤ub`. Directions in which the estimate is uncertain (large `P`) absorb most of the correction – the projection of the constrained Kalman filter and of constrained RLS.
