> Borderline-SMOTE (Han, Wang and Mao, 2005; variant 1). For each minority sample, its m nearest neighbours in the whole data set decide its group: NOISE if all of them belong to other classes, DANGER (borderline) if at least half…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.borderline_smote.html

# pysoftsensor.prep.borderline_smote

pysoftsensor.prep.borderline_smote(*X*, *y*, *k=5*, *m=10*, *target=None*, *random_state=0*, *return_groups=False*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#borderline_smote)

Borderline-SMOTE (Han, Wang and Mao, 2005; variant 1).

For each minority sample, its `m` nearest neighbours in the *whole* data set decide its group: NOISE if all of them belong to other classes, DANGER (borderline) if at least half do, SAFE otherwise. Synthetic samples are generated only from DANGER samples, towards their `k` nearest neighbours of the same class – where the class boundary is and where a classifier needs more examples – and never from samples that look like mislabelled noise. Classes without DANGER samples fall back to ordinary SMOTE.

Returns `X_res,y_res,synthetic` and, with `return_groups`, a Series of the group of every original sample (`"safe"`, `"danger"`, `"noise"`, or `"majority"`).

## Examples using `pysoftsensor.prep.borderline_smote`

!

[Manufacturing and Beyond](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)

Manufacturing and Beyond
