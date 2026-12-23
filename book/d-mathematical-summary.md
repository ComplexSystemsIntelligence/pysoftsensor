# D Mathematical Summary

> This appendix collects the formulas behind the methods of the book in the form in which pysoftsensor implements them.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/d-mathematical-summary.html

## Appendix D
Mathematical Summary

This appendix collects the formulas behind the methods of the book in the form in which pysoftsensor implements them. Notation: 𝐗 (n×p) is the matrix of autoscaled inputs, 𝐲 the centred target, ŷ an estimate, r=y−ŷ a residual, α a significance level.

### D.1 Partial least squares

PLS extracts latent components 𝐭a=𝐗a−1𝐰a with weights 𝐰a∝𝐗a−1⊤𝐲a−1, i.e. the directions of maximal covariance with the target, deflating 𝐗 and 𝐲 after each component [[26], [47]]. With 𝐖, 𝐏 (loadings 𝐩a=𝐗a−1⊤𝐭a∕𝐭a⊤𝐭a) and 𝐪 (target loadings), the regression vector is

| 𝐛=𝐖(𝐏⊤𝐖)−1𝐪. |
|---|

Number of components. For A=1,…,Amax the cross-validated RMSE and its standard error over folds are computed; the one-standard-error rule chooses the smallest A whose RMSE is within one standard error of the minimum.

VIP scores measure the importance of input j: VIPj=p∑aSSa(wja∕∥𝐰a∥)2∕∑aSSa, with SSa the target variance explained by component a.

Locally weighted PLS. For a query 𝐱q, sample weights ωi=exp⁡(−di∕(φσd)) with di the Euclidean distance between 𝐱i and 𝐱q (autoscaled), σd the standard deviation of the distances and φ a locality parameter; a weighted PLS model is fitted and evaluated at 𝐱q.

### D.2 Residence-time mixing

A perfectly mixed vessel with residence time τ(t) (bed mass over production rate) filters a property u as τdy∕dt=u−y. Discretised with step Δt:

| yk=yk−1+min(Δtτk,1)(uk−yk−1). |
|---|

Applied to ln⁡MI and its recipe inputs, the filter turns the dynamic melt index problem into a static regression on mixed inputs (section [5.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#a-semimechanistic-soft-sensor)).

### D.3 Data reconciliation

Measurements 𝐱 with covariance 𝐕 must satisfy linear balances 𝐀𝐱=0. The weighted least-squares adjustment and the reconciled values are

| 𝐱^=𝐱−𝐕𝐀⊤(𝐀𝐕𝐀⊤)−1𝐀𝐱. |
|---|

The global test compares χ2=𝐫⊤(𝐀𝐕𝐀⊤)−1𝐫, with balance residuals 𝐫=𝐀𝐱, against the χ2 distribution with rank𝐀 degrees of freedom. The measurement test standardises each adjustment ai by its standard deviation (𝐕 𝐀⊤(𝐀 𝐕 𝐀⊤)−1 𝐀 𝐕)ii and compares it with the normal distribution; serial elimination removes the most suspect measurement and repeats the test [[80]].

### D.4 Validation metrics

| RMSE=1n∑ri2,bias=1n∑(ŷi−yi),R2=1−∑ri2∑(yi−ȳ)2. |
|---|

If the laboratory error is independent with variance σℓ2, the RMSE against the laboratory satisfies RMSElab2≈RMSEtrue2+σℓ2 (section [10.3](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#the-laboratory-is-not-the-truth)).

### D.5 Conformal intervals

Split conformal. With nc calibration residuals, the interval is ŷ±q, where q is the ⌈(nc+1)(1−α)⌉-th smallest absolute calibration residual; under exchangeability the coverage is at least 1−α [[93], [95]]. Rolling conformal recomputes q from the most recent residuals in operation, trading the exchangeability guarantee for adaptation to drift.

### D.6 Applicability domain

With a PCA model of k components of the autoscaled training inputs (scores ta, variances λa):

| T2=∑a=1kta2λa,Tlim2=k(n−1)(n+1)n(n−k)F1−α(k,n−k). |
|---|

SPE=∥𝐱−𝐏𝐏⊤𝐱∥2. With 𝜃i=∑a>kλai and h0=1−2𝜃1𝜃3∕(3𝜃22), the Jackson–Mudholkar limit [[109]] is

| SPElim=𝜃1[cα2𝜃2h02𝜃1+1+𝜃2h0(h0−1)𝜃12]1∕h0; |
|---|

when the residual eigenvalues are very uneven (h0≤0.05) Box’s approximation SPElim=gχ1−α2(h) with g=𝜃2∕𝜃1, h=𝜃12∕𝜃2 is used.

### D.7 Control charts

With target μ and σ estimated from the average moving range (MR¯∕1.128) of reference residuals:

- Shewhart: alarm if |rk−μ|>Lσ.
- EWMA [[111]]: zk=λrk+(1−λ)zk−1, alarm if |zk−μ|>Lσλ2−λ[1−(1−λ)2k].
- CUSUM [[112]]: Ck+=max(0,Ck−1++rk−μ−K), Ck−=max(0,Ck−1−−rk+μ−K) with K=kσ; alarm if either exceeds H=hσ.

### D.8 Drift statistics

The population stability index over bins b defined by quantiles of the reference sample: PSI=∑b(pbcur−pbref)ln⁡(pbcur∕pbref), with a small constant added to empty bins. The two-sample Kolmogorov–Smirnov statistic is the maximal distance between the empirical distribution functions.

### D.9 Adaptation

Bias update: bk=bk−1+γ(ylab,k−ŷraw(ts,k)−bk−1), optionally with the step limited to ±Δmax.

Recursive least squares with forgetting factor λ:

| 𝐊k=𝐏k−1𝛗kλ+𝛗k⊤𝐏k−1𝛗k,𝜃k=𝜃k−1+𝐊k(yk−𝛗k⊤𝜃k−1),𝐏k=𝐏k−1−𝐊k𝛗k⊤𝐏k−1λ, |
|---|

with an effective memory of about 1∕(1−λ) samples.

### D.10 The same-limit rule

To keep the probability of violating an upper specification limit ymax at α, the mean must stay at ymax−z1−ασ. Reducing the standard deviation from σ0 to σ1 allows the mean to move by z1−α(σ0−σ1) at the same violation probability (section [15.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/15-mlops-and-industrial-practice.html#where-the-value-comes-from)).
