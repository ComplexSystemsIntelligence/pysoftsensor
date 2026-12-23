> Container of a simulated (or real) soft sensor case. Online process measurements indexed by time stamp (the historian). Laboratory results: sample_time, result_time and value columns.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.ProcessData.html

# pysoftsensor.datasets.ProcessData

classpysoftsensor.datasets.ProcessData(*process*, *lab*, *analyser=None*, *truth=None*, *events=<factory>*, *meta=<factory>*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#ProcessData)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Container of a simulated (or real) soft sensor case.

Attributes:

**process**DataFrame

Online process measurements indexed by time stamp (the historian).

**lab**DataFrame

Laboratory results: `sample_time`, `result_time` and `value` columns.

**analyser**DataFrame or None

Online analyser readings indexed by the time the reading became available.

**truth**DataFrame or None

The true quality variable (and hidden states) at every process time stamp.

**events**DataFrame

Planted events (`start`, `end`, `kind`, `description`).

**meta**dict

Units, tag descriptions and generator settings.

split(*at*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#ProcessData.split)

Split into a development and an operation period at time `at`.

tags()[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/datasets.html#ProcessData.tags)

Tag list of the process measurements (name, unit, description).

propertytarget

Name of the quality variable.
