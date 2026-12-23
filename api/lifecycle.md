> Lifecycle records: the soft sensor card and a file-based model registry. A soft sensor that runs in a plant is a piece of measurement equipment.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/api/lifecycle.html

# Lifecycle records

Lifecycle records: the soft sensor card and a file-based model registry.

A soft sensor that runs in a plant is a piece of measurement equipment. Like any instrument it needs a data sheet – what it measures, from which inputs, in which range it is valid, how accurate it was when it was released and who is responsible for it. The [`SoftSensorCard`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.SoftSensorCard.html#pysoftsensor.lifecycle.SoftSensorCard) is that data sheet (in the spirit of the *model cards* of Mitchell et al., 2019); the [`ModelRegistry`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.ModelRegistry.html#pysoftsensor.lifecycle.ModelRegistry) keeps the versions, their cards and their release stage.

The soft sensor card and a file-based model registry.

## Classes

| [`SoftSensorCard`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.SoftSensorCard.html#pysoftsensor.lifecycle.SoftSensorCard)(name, target[, unit, ...]) | Data sheet of a soft sensor version. |
|---|---|
| [`ModelRegistry`](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.lifecycle.ModelRegistry.html#pysoftsensor.lifecycle.ModelRegistry)([root]) | Versioned storage of soft sensors with stages (`staging`, `production`, `archived`). |
