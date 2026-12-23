> Variable importance in projection (VIP) of a fitted PLS model. VIP_j = sqrt(p · Σ_a SSY_a · w_ja² / Σ_a SSY_a), where SSY_a is the output variance explained by component a and w the normalised weights.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.select.vip.html

# pysoftsensor.select.vip

pysoftsensor.select.vip(*pls*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/select.html#vip)

Variable importance in projection (VIP) of a fitted PLS model.

VIP_j = sqrt( p · Σ_a SSY_a · w_ja² / Σ_a SSY_a ), where SSY_a is the output variance explained by component *a* and w the normalised weights. Inputs with VIP > 1 are usually considered important (Wold et al., 2001).
