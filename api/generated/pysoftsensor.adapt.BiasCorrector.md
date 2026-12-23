> Exponentially filtered bias update. After every laboratory result: b ← b + gain · (y_lab − (ŷ + b)), clipped to ±max_step per update to protect against laboratory gross errors. The corrected estimate is ŷ + b.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.adapt.BiasCorrector.html

# pysoftsensor.adapt.BiasCorrector

classpysoftsensor.adapt.BiasCorrector(*gain=0.3*, *max_step=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/adapt.html#BiasCorrector)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Exponentially filtered bias update.

After every laboratory result: `b←b+gain·(y_lab−(ŷ+b))`, clipped to `±max_step` per update to protect against laboratory gross errors. The corrected estimate is ŷ + b.
