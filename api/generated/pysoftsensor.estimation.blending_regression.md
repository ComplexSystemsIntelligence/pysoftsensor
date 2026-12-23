> Regression form of a well-mixed tank for inlet-property estimation. With constant volume V and inlet flows q_i (columns of flows) the outlet property obeys V dx/dt = Σ q_i (u_i − x).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.estimation.blending_regression.html

# pysoftsensor.estimation.blending_regression

pysoftsensor.estimation.blending_regression(*outlet*, *flows*, *volume=1.0*, *dt=1.0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/estimation.html#blending_regression)

Regression form of a well-mixed tank for inlet-property estimation.

With constant volume `V` and inlet flows `q_i` (columns of `flows`) the outlet property obeys `Vdx/dt=Σq_i(u_i−x)`. For inputs constant over a sampling interval the discrete model is exact: `x(k)=ax(k−1)+(1−a)Σq_iu_i/q` with `a=exp(−qΔt/V)`, `q=Σq_i`. Rearranged, `y(k)=φ(k−1)ᵀu` with `y(k)=q(x(k)−ax(k−1))/(1−a)` and `φ=q_i`.

Returns `(Phi,y)` aligned so that row `k` relates the flows of interval `k−1` to the outlet measured at `k`; the first row is `NaN`.

## Examples using `pysoftsensor.estimation.blending_regression`

!

[Recursive and Constrained Estimation](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/06_recursive/plot_06_recursive.html)

Recursive and Constrained Estimation
