> Synthetic Minority Oversampling Technique (Chawla et al., 2002). Every minority class is filled up to target samples (default: the size of the largest class).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.prep.smote.html

# pysoftsensor.prep.smote

pysoftsensor.prep.smote(*X*, *y*, *k=5*, *target=None*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/prep.html#smote)

Synthetic Minority Oversampling Technique (Chawla et al., 2002).

Every minority class is filled up to `target` samples (default: the size of the largest class). A synthetic sample lies on the segment between a randomly chosen sample of the class and one of its `k` nearest neighbours *within the class*: x_new = x_i + gap · (x_nn − x_i), gap ~ U(0, 1).

Returns `X_res,y_res,synthetic` (a boolean array marking the new samples). Features should be on comparable scales, since neighbours are found by Euclidean distance.
