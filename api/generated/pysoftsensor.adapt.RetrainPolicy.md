> Decide when to retrain from a stream of alarms. Retrain when at least min_alarms of the last window laboratory comparisons raised an alarm, provided that cooldown comparisons have passed since the last retraining and at least…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.RetrainPolicy.html

# pysoftsensor.adapt.RetrainPolicy

classpysoftsensor.adapt.RetrainPolicy(*min_alarms=3*, *window=6*, *cooldown=15*, *min_new=20*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/adapt.html#RetrainPolicy)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Decide when to retrain from a stream of alarms.

Retrain when at least `min_alarms` of the last `window` laboratory comparisons raised an alarm, provided that `cooldown` comparisons have passed since the last retraining and at least `min_new` new laboratory results are available. The rule avoids retraining on a single gross error and gives each new model time to prove itself.
