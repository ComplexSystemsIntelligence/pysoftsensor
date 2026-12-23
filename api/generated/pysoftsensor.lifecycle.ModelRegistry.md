> Versioned storage of soft sensors with stages (staging, production, archived). Each version is a folder <root>/<name>/vN holding the pickled sensor (joblib) and its card (JSON); registry.json records the stage history.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.ModelRegistry.html

# pysoftsensor.lifecycle.ModelRegistry

classpysoftsensor.lifecycle.ModelRegistry(*root='registry'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/lifecycle.html#ModelRegistry)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Versioned storage of soft sensors with stages (`staging`, `production`, `archived`).

Each version is a folder `<root>/<name>/vN` holding the pickled sensor (joblib) and its card (JSON); `registry.json` records the stage history. The registry is deliberately simple – the same concepts map one-to-one to MLflow’s model registry when a server is available.

promote(*name*, *version*, *stage='production'*)[[source]](https://complexsystemsintelligence.github.io/pysoftsensor/_modules/pysoftsensor/lifecycle.html#ModelRegistry.promote)

Move a version to `stage`; the previous production version is archived.
