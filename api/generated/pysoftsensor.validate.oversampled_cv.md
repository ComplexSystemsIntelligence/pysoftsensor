> Stratified cross-validation of a classifier trained on oversampled data. scheme="inside" (correct): the minority classes are oversampled within each training fold and the model is scored on the untouched real samples of the test…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.validate.oversampled_cv.html

# pysoftsensor.validate.oversampled_cv

pysoftsensor.validate.oversampled_cv(*estimator*, *X*, *y*, *sampler=None*, *n_splits=10*, *scheme='inside'*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/validate.html#oversampled_cv)

Stratified cross-validation of a classifier trained on oversampled data.

`scheme="inside"` (correct): the minority classes are oversampled *within each training fold* and the model is scored on the untouched real samples of the test fold. `scheme="before"` (a common pitfall, shown for comparison): the whole data set is oversampled first and then split, so synthetic samples – interpolated between real samples that may sit in the test fold – appear in both training and test folds; scores are reported on all test samples and on the real ones only. `scheme="none"`: no oversampling.

`sampler(X,y)` must return `X_res,y_res,synthetic` (e.g. [`pysoftsensor.prep.borderline_smote()`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.borderline_smote.html#pysoftsensor.prep.borderline_smote)). Returns a dict with the macro average precision and recall, the confusion matrix (real test samples) and the class labels.

## Examples using `pysoftsensor.validate.oversampled_cv`

!

[Manufacturing and Beyond](https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/19_manufacturing/plot_19_manufacturing.html)

Manufacturing and Beyond
