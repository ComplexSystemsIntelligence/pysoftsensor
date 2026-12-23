> Data sheet of a soft sensor version. Release check: the fields that must be filled before deployment. YAML text (needs PyYAML; falls back to JSON, which is valid YAML).

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.SoftSensorCard.html

# pysoftsensor.lifecycle.SoftSensorCard

classpysoftsensor.lifecycle.SoftSensorCard(*name*, *target*, *unit=''*, *version='0.1.0'*, *purpose=''*, *owner=''*, *inputs=<factory>*, *window=''*, *delays=<factory>*, *model=''*, *training_period=(''*, *'')*, *n_train=0*, *validation=<factory>*, *interval=<factory>*, *valid_ranges=<factory>*, *applicability_domain=<factory>*, *monitoring=<factory>*, *limitations=<factory>*, *approved_by=''*, *created=<factory>*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/lifecycle.html#SoftSensorCard)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Data sheet of a soft sensor version.

check()[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/lifecycle.html#SoftSensorCard.check)

Release check: the fields that must be filled before deployment.

to_yaml(*path=None*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/lifecycle.html#SoftSensorCard.to_yaml)

YAML text (needs PyYAML; falls back to JSON, which is valid YAML).
