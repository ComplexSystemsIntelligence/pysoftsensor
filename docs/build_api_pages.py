"""Generate docs/api/*.rst (autosummary stubs) from the public API of every module."""

from __future__ import annotations

import importlib
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent / "api"
ROOT.mkdir(exist_ok=True)

SECTIONS = [
    ("pysoftsensor.core", "The soft sensor object",
     "SoftSensor, simulated operation and its result: one object for development, replay and operation."),
    ("pysoftsensor.datasets", "Simulated plants and benchmarks",
     "Simulators with known truth and planted faults: column, polymer reactor, spectra, furnace, "
     "blending tank, assembly line, machine tool; loaders of public benchmarks."),
    ("pysoftsensor.prep", "Data preparation",
     "Laboratory alignment, delays, spikes, frozen values, steady states, regimes, spectral "
     "pre-processing, residence-time mixing, oversampling."),
    ("pysoftsensor.select", "Inputs and sensors",
     "Filter ranking, forward selection, orthogonal least squares, stability selection and greedy "
     "sensor placement over regimes and failures."),
    ("pysoftsensor.models", "Models",
     "PLS with cross-validated size, locally weighted PLS, just-in-time learning, hybrid and additive models."),
    ("pysoftsensor.estimation", "Recursive and constrained estimation",
     "Recursive least squares with forgetting and projection onto bounds and balances, Kalman filters."),
    ("pysoftsensor.reconcile", "Reconciliation and fusion",
     "Data reconciliation, gross-error tests, serial elimination and inverse-variance fusion."),
    ("pysoftsensor.validate", "Validation",
     "Time-ordered splits, industrial metrics, conformal intervals, analyser checks, the validation "
     "triangle, the modified Harris index and the model board."),
    ("pysoftsensor.explain", "Interpretation",
     "Linear contributions, permutation importance, partial dependence and Shapley values."),
    ("pysoftsensor.deploy", "Deployment", "Saving and loading, the online runner, a REST service and ONNX export."),
    ("pysoftsensor.monitor", "Monitoring",
     "Applicability domain (T², SPE), Shewhart, EWMA and CUSUM charts, drift statistics."),
    ("pysoftsensor.adapt", "Adaptation", "Bias update, recursive and moving-window adaptation, retraining rules."),
    ("pysoftsensor.lifecycle", "Lifecycle records", "The soft sensor card and a file-based model registry."),
    ("pysoftsensor.plotting", "Figures", "House style and helpers of the figures of the book."),
]


def kind(obj):
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "data"


def main():
    index = ["API reference", "=" * 13, "",
             "The public API of ``pysoftsensor`` by module. Every model follows the scikit-learn "
             "conventions; the notation is the one of the :doc:`book <../book>`.", "",
             ".. toctree::", "   :maxdepth: 1", ""]
    for modname, title, blurb in SECTIONS:
        mod = importlib.import_module(modname)
        names = list(getattr(mod, "__all__", []))
        classes = [n for n in names if kind(getattr(mod, n)) == "class"]
        funcs = [n for n in names if kind(getattr(mod, n)) == "function"]
        slug = modname.split(".")[-1]
        lines = [f"{title}", "=" * len(title), "", f".. currentmodule:: {modname}", "",
                 f".. automodule:: {modname}", "   :no-members:", "", blurb, ""]
        for heading, items, tmpl in [("Classes", classes, "autosummary/class.rst"),
                                     ("Functions", funcs, "autosummary/function.rst")]:
            if not items:
                continue
            lines += [heading, "-" * len(heading), "", ".. autosummary::", "   :toctree: generated/"]
            if tmpl:
                lines.append(f"   :template: {tmpl}")
            lines.append("")
            lines += [f"   {n}" for n in items]
            lines.append("")
        (ROOT / f"{slug}.rst").write_text("\n".join(lines))
        index.append(f"   {slug}")
    (ROOT / "index.rst").write_text("\n".join(index) + "\n")
    print("api pages written")


if __name__ == "__main__":
    main()
