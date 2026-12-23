> Replay a period of operation through a fitted soft sensor. A fitted sensor (it is copied, the original is not modified). Historian and laboratory data of the operation period.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.core.simulate_operation.html

# pysoftsensor.core.simulate_operation

pysoftsensor.core.simulate_operation(*sensor*, *process*, *lab*, *adapt='bias'*, *gain=0.3*, *chart=None*, *policy=None*, *window_labs=120*, *reject_sigmas=5.0*, *interval_window=30*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/core.html#simulate_operation)

Replay a period of operation through a fitted soft sensor.

Parameters:

**sensor**SoftSensor

A fitted sensor (it is copied, the original is not modified).

**process, lab**DataFrame

Historian and laboratory data of the operation period.

**adapt**{‘none’, ‘bias’, ‘window’, ‘retrain’}

Adaptation strategy: no adaptation; filtered bias update; moving-window refit after every laboratory result; bias update plus rule-based retraining (`policy`).

**gain**float

Gain of the bias update.

**chart**control chart, optional

Chart run on the residuals (default: EWMA, λ = 0.2, σ from the calibration residuals).

**policy**RetrainPolicy, optional

Retraining rule for `adapt='retrain'`.

**window_labs**int

Number of newest laboratory samples used for moving-window and retraining fits.

**reject_sigmas**float

An isolated laboratory result whose residual exceeds this many σ is treated as a gross error: recorded, but not used for adaptation. Two consecutive large residuals of the same sign are accepted as a real shift.

**interval_window**int

Number of recent residuals behind the rolling conformal interval.
