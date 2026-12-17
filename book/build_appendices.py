"""Generate the appendices of the book: the API reference and the example index.

``chapters/A_api.tex``: every public object of every module, with its call
signature and the first sentence of its docstring. ``chapters/B_examples.tex``:
every gallery script with its title and the first book figure it produced.
Run after changing the API or the examples:  ``python book/build_appendices.py``.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CHAPTERS = ROOT / "book" / "chapters"

MODULES = [
    ("pysoftsensor.core", "Soft sensor object and simulated operation"),
    ("pysoftsensor.datasets", "Running cases"),
    ("pysoftsensor.prep", "Data preparation"),
    ("pysoftsensor.select", "Input selection"),
    ("pysoftsensor.models", "Models"),
    ("pysoftsensor.estimation", "Recursive and constrained estimation"),
    ("pysoftsensor.reconcile", "Reconciliation and data fusion"),
    ("pysoftsensor.validate", "Validation and continuous validation"),
    ("pysoftsensor.explain", "Interpretability"),
    ("pysoftsensor.deploy", "Deployment"),
    ("pysoftsensor.monitor", "Monitoring"),
    ("pysoftsensor.adapt", "Adaptation"),
    ("pysoftsensor.lifecycle", "Lifecycle records"),
    ("pysoftsensor.plotting", "Figures"),
]

SECTIONS = {
    "01_introduction": ("Soft sensors", "sec-soft-sensors"),
    "02_data": ("Process data", "sec-process-data"),
    "03_preparation": ("Data preparation", "sec-data-preparation"),
    "04_inputs": ("Input selection", "sec-input-selection"),
    "05_models": ("Data-driven models", "sec-models"),
    "06_hybrid": ("Hybrid models", "sec-hybrid"),
    "07_recursive": ("Recursive and constrained estimation", "sec-recursive"),
    "08_reconciliation": ("Reconciliation and data fusion", "sec-reconciliation"),
    "09_validation": ("Validation", "sec-validation"),
    "10_continuous": ("Continuous validation", "sec-continuous"),
    "11_interpretability": ("Interpretability", "sec-interpretability"),
    "12_deployment": ("Deployment", "sec-deployment"),
    "13_monitoring": ("Monitoring", "sec-monitoring"),
    "14_adaptation": ("Adaptation", "sec-adaptation"),
    "15_mlops": ("MLOps", "sec-mlops"),
    "16_column": ("Case study: distillation column", "sec-case-column"),
    "17_polymer": ("Case study: polymer reactor", "sec-case-polymer"),
    "18_spectra": ("Case study: spectroscopy", "sec-case-spectroscopy"),
    "19_energy": ("Energy monitoring", "sec-energy"),
    "20_beyond": ("Beyond process plants", "sec-beyond"),
    "21_practice": ("Industrial practice", "sec-practice"),
    "22_outlook": ("Outlook", "sec-outlook"),
    "C_cases": ("The running cases", "sec-running-cases-appendix"),
}

UNI = {"–": "--", "—": "---", "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$", "²": r"$^2$", "−": "$-$",
       "→": r"$\rightarrow$", "…": r"\ldots{}", "ψ": r"$\psi$", "τ": r"$\tau$", "ρ": r"$\rho$", "δ": r"$\delta$"}


def tex(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    s = s.replace(r"\textbackslash\{\}", r"\textbackslash{}")
    for a, b in UNI.items():
        s = s.replace(a, b)
    return s


def first_sentence(doc: str | None) -> str:
    if not doc:
        return ""
    para = doc.strip().split("\n\n")[0].replace("\n", " ")
    para = re.sub(r":math:`([^`]*)`", r"\1", para)
    para = re.sub(r":(class|func|meth|data|attr):`~?([^`]*)`", r"\2", para)
    para = para.replace("``", "")
    m = re.match(r"(.+?\.)(\s|$)", para)
    return (m.group(1) if m else para)[:220]


def api() -> str:
    out = [r"\chapter{API Reference}\label{sec-api}", r"\begin{roadmap}",
           "The public objects of the package, module by module, with their call signatures and the first "
           "sentence of their documentation. The complete reference with all parameters, attributes and examples "
           "is part of the online documentation.", r"\end{roadmap}", ""]
    for mod, title in MODULES:
        m = importlib.import_module(mod)
        names = getattr(m, "__all__", [])
        out.append(rf"\section{{{tex(title)}: \code{{{tex(mod)}}}}}")
        out.append(r"{\small\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.38\textwidth}"
                   r">{\raggedright\arraybackslash}p{0.58\textwidth}@{}}")
        out.append(r"\toprule Object & Purpose \\\midrule\endfirsthead\toprule Object & Purpose \\\midrule\endhead"
                   r"\bottomrule\endfoot")
        for n in names:
            obj = getattr(m, n, None)
            if obj is None or inspect.ismodule(obj):
                continue
            kind = "class" if inspect.isclass(obj) else ("function" if callable(obj) else "constant")
            doc = first_sentence(inspect.getdoc(obj)) if kind != "constant" else ""
            out.append(rf"\code{{{tex(n)}}} {{\footnotesize\color{{fcgray}}{kind}}} & {tex(doc)} \\[2pt]")
        out.append(r"\end{longtable}}")
        out.append("")
    return "\n".join(out)


def examples() -> str:
    used = set()
    for f in CHAPTERS.glob("*.tex"):
        used |= set(re.findall(r"\\exf(?:ig)?(?:\[[^\]]*\])?\{([^}]*)\}", f.read_text(encoding="utf-8")))
    out = [r"\chapter{The Example Gallery}\label{sec-examples-appendix}", r"\begin{roadmap}",
           "Every method of the toolbox has at least one runnable example script. The scripts load or simulate "
           "their own data and produce the gallery of the online documentation, the Jupyter notebooks and every "
           "computed figure and code listing of this book. The tables list them by folder of \\code{examples/}, "
           "with the first figure of the book that each script produced.", r"\end{roadmap}", ""]
    for sec, (title, ch) in SECTIONS.items():
        folder = EXAMPLES / sec
        if not folder.exists():
            continue
        out.append(rf"\section{{{tex(title)}}}")
        out.append(rf"Folder \code{{examples/{tex(sec)}/}}. The methods are described in \cref{{{ch}}}.")
        out.append("")
        out.append(r"{\small\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.40\textwidth}"
                   r">{\raggedright\arraybackslash}p{0.44\textwidth}>{\raggedleft\arraybackslash}p{0.09\textwidth}@{}}")
        out.append(r"\toprule Script & Topic & Figure \\\midrule\endfirsthead\toprule Script & Topic & Figure \\"
                   r"\midrule\endhead\bottomrule\endfoot")
        for script in sorted(folder.glob("plot_*.py")):
            doc = ast.get_docstring(ast.parse(script.read_text(encoding="utf-8"))) or ""
            title_ = doc.strip().splitlines()[0] if doc else script.stem
            figs = sorted(f for f in used if f.startswith(f"{sec}/{script.stem}_"))
            ref = rf"\ref{{fig:{figs[0]}}}" if figs else "---"
            out.append(rf"\code{{{tex(script.name)}}} & {tex(title_)} & {ref} \\[2pt]")
        out.append(r"\end{longtable}}")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    (CHAPTERS / "A_api.tex").write_text(api(), encoding="utf-8")
    (CHAPTERS / "B_examples.tex").write_text(examples(), encoding="utf-8")
    print("wrote A_api.tex and B_examples.tex")
