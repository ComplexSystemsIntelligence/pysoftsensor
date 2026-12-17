"""One-off conversion of the Quarto chapters of *Soft Sensors in Practice* into the LaTeX
chapters and gallery example scripts of the pysoftsensor book (toolbox house style).

For every chapter:
* the prose is converted by pandoc (markdown -> LaTeX) after the Quarto-specific
  constructs (code cells, callout divs, shortcodes, equation labels) are replaced by
  placeholders or raw LaTeX;
* the Python cells become one gallery script ``examples/NN_slug/plot_NN_slug.py``; computation
  cells become code snippets of the book, figure cells figures (``\\exfig``) and table cells
  tables written by ``pss.plotting.show_table`` (``\\extab``).

Usage: python tools/convert_qmd.py /path/to/soft-sensors
"""
from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "soft-sensors"

CHAPTERS = {  # qmd stem -> (new number, slug)
    "01-soft-sensors": ("01", "introduction"),
    "02-process-data": ("02", "data"),
    "03-data-preparation": ("03", "preparation"),
    "04-input-selection": ("04", "inputs"),
    "05-data-driven-models": ("05", "models"),
    "06-hybrid-models": ("06", "hybrid"),
    "07-reconciliation-fusion": ("08", "reconciliation"),
    "08-validation": ("09", "validation"),
    "09-interpretability": ("11", "interpretability"),
    "10-deployment": ("12", "deployment"),
    "11-monitoring": ("13", "monitoring"),
    "12-adaptation": ("14", "adaptation"),
    "13-mlops": ("15", "mlops"),
    "14-case-column": ("16", "column"),
    "15-case-polymer": ("17", "polymer"),
    "16-case-spectroscopy": ("18", "spectra"),
    "17-beyond-process-plants": ("20", "beyond"),
    "18-industrial-practice": ("21", "practice"),
    "19-outlook": ("22", "outlook"),
}
COLORS = {"#E07B39": "#D55E00", "#B23A48": "#D55E00", "#1B3A57": "#14304A", "#285780": "#0072B2",
          "#8A9BAD": "#6B7785", "#E6EAEE": "#E8ECF0"}
CELL = re.compile(r"```\{python\}\n(.*?)```", re.S)
OPT = re.compile(r"^#\|\s*([\w-]+):\s*(.*)$")


def parse_cell(body):
    opts, code = {}, []
    for line in body.splitlines():
        m = OPT.match(line)
        if m and not code:
            v = m.group(2).strip()
            opts[m.group(1)] = v[1:-1] if len(v) > 1 and v[0] == v[-1] == '"' else v
        else:
            code.append(line)
    return opts, "\n".join(code).strip("\n")


def rescale_figsize(code):
    def f(m):
        w, h = float(m.group(1)), float(m.group(2))
        s = 6.4 / w if w > 6.4 else 1.0
        return f"figsize=({w * s:.2g}, {h * s:.2g})"
    return re.sub(r"figsize=\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", f, code)


def recolor(code):
    for a, b in COLORS.items():
        code = code.replace(a, b)
    return code


def wrap_last_expr(code, fn):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1]
    lines = code.splitlines()
    start, end = last.lineno - 1, last.end_lineno
    expr = "\n".join(lines[start:end])
    return "\n".join(lines[:start] + [fn(expr)] + lines[end:])


def tex_escape_caption(s):
    s = re.sub(r"@(fig|tbl|sec|eq)-([\w-]+)", lambda m: "\\cref{" + {"fig": "fig:fig-", "tbl": "tab:tbl-",
               "sec": "sec-", "eq": "eq-"}[m.group(1)] + m.group(2) + "}", s)
    s = re.sub(r"\[@([\w:-]+)\]", r"\\cite{\1}", s)
    s = re.sub(r"(?<![\w{])@([a-z][\w]*\d{4}\w*)", r"\\cite{\1}", s)
    out = []
    for part in re.split(r"(\$[^$]*\$|\\cref\{[^}]*\}|\\cite\{[^}]*\})", s):
        if part.startswith("$") or part.startswith("\\cref") or part.startswith("\\cite"):
            out.append(part)
        else:
            part = part.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("#", "\\#")
            part = part.replace("²", "$^2$").replace("σ", "$\\sigma$").replace("λ", "$\\lambda$") \
                .replace("γ", "$\\gamma$").replace("≈", "$\\approx$").replace("±", "$\\pm$").replace("×", "$\\times$") \
                .replace("−", "$-$").replace("→", "$\\to$").replace("°", "$^\\circ$").replace("≥", "$\\ge$") \
                .replace("≤", "$\\le$").replace("μ", "$\\mu$").replace("Δ", "$\\Delta$").replace("T²", "T$^2$")
            out.append(part)
    return "".join(out)


def convert(stem, num, slug):
    text = (SRC / "chapters" / f"{stem}.qmd").read_text()
    sec = f"{num}_{slug}"
    script_name = f"plot_{num}_{slug}"
    cells, placeholders = [], []
    nfig = 0

    def cell_repl(m):
        nonlocal nfig
        opts, code = parse_cell(m.group(1))
        code = recolor(rescale_figsize(code))
        label = opts.get("label", "")
        k = len(cells)
        kind = "setup" if opts.get("include") == "false" else (
            "fig" if label.startswith("fig-") else "tbl" if label.startswith("tbl-") else "code")
        if kind == "tbl":
            name = f"{sec}/{label}"
            code = code.replace("display(", f"pss.plotting.show_table(name='{name}', df=")
            code = wrap_last_expr(code, lambda e: f"pss.plotting.show_table({e}, '{name}')")
        elif kind in ("code", "setup"):
            code = wrap_last_expr(code, lambda e: f"print({e})")
        if kind == "fig":
            nfig += 1
            ph = f"\\exfig{{{sec}/{script_name}_{nfig}}}{{{tex_escape_caption(opts.get('fig-cap', ''))}}}{{{label}}}"
        elif kind == "tbl":
            ph = f"\\extab{{{sec}/{label}}}{{{tex_escape_caption(opts.get('tbl-cap', ''))}}}{{{label}}}"
        elif kind == "code" and len(code.splitlines()) <= 18:
            ph = f"\\pysnippet{{examples/{sec}/{script_name}.py}}{{s{k}}}"
        else:
            ph = ""
        cells.append((kind, code, f"s{k}", label))
        placeholders.append(ph)
        return f"\n```{{=latex}}\n%%CELL{k}%%\n```\n"

    text = CELL.sub(cell_repl, text)
    # divs
    text = re.sub(r"^::: \{\.roadmap\}\s*$", "```{=latex}\n\\\\begin{roadmap}\n```", text, flags=re.M)
    text = re.sub(r"^::: \{\.method\}\s*$", "```{=latex}\n\\\\begin{methodbox}\n```", text, flags=re.M)
    text = re.sub(r"^::: \{\.prompts\}\s*$", "```{=latex}\n\\\\begin{promptbox}\n```", text, flags=re.M)
    text = re.sub(r"^::: \{\.case-(\w+)\}\s*$", lambda m: "```{=latex}\n\\begin{hintbox}{Running case: Pannon "
                  + {"column": "Column", "polymer": "Polymer", "spectra": "Spectra"}[m.group(1)] + "}\n```", text, flags=re.M)
    # closing fences: track a stack
    out, stack = [], []
    for line in text.splitlines():
        if line.startswith("```{=latex}"):
            out.append(line)
            continue
        out.append(line)
    text = "\n".join(out)
    lines = text.splitlines()
    res, stack, i = [], [], 0
    while i < len(lines):
        line = lines[i]
        if line == "```{=latex}" and i + 1 < len(lines) and lines[i + 1].startswith("\\begin{"):
            env = re.match(r"\\begin\{(\w+)\}", lines[i + 1]).group(1)
            stack.append(env)
        if line.strip() == ":::" and stack:
            env = stack.pop()
            res += ["```{=latex}", f"\\end{{{env}}}", "```"]
            i += 1
            continue
        res.append(line)
        i += 1
    text = "\n".join(res)
    # shortcodes
    text = re.sub(r"\{\{< app ([\w-]+) title=\"([^\"]+)\"[^>]*>\}\}",
                  lambda m: f"```{{=latex}}\n\\applink{{{m.group(1)}}}{{{m.group(2)}}}\n```", text)
    text = re.sub(r"\{\{< notebook [^>]*>\}\}", "", text)
    # labelled display equations
    text = re.sub(r"\$\$\s*\n(.*?)\n\$\$\s*\{#(eq-[\w-]+)\}",
                  lambda m: "```{=latex}\n\\begin{equation}\n" + m.group(1).strip() + "\n\\label{" + m.group(2) + "}\n\\end{equation}\n```",
                  text, flags=re.S)
    # images (TikZ concept figures)
    text = re.sub(r"!\[(.*?)\]\(\.\./figures/build/([\w-]+)\.svg\)\{#(fig-[\w-]+)[^}]*\}",
                  lambda m: "```{=latex}\n\\exfig{concepts/" + m.group(2) + "}{" + tex_escape_caption(m.group(1)) + "}{" + m.group(3) + "}\n```",
                  text, flags=re.S)
    # cross references -> placeholders that pandoc will not touch
    text = re.sub(r"\[-?@((?:fig|tbl|sec|eq)-[\w-]+)\]", r"@\1", text)
    text = re.sub(r"@(fig|tbl|sec|eq)-([\w-]+[\w])", lambda m: "XREF" + m.group(1) + "XX" + m.group(2).replace("-", "MINUS") + "XEND", text)
    md = SRC / f"_tmp_{stem}.md"
    md.write_text(text)
    tex = subprocess.run(["quarto", "pandoc", str(md), "-f", "markdown+tex_math_dollars+raw_tex", "-t", "latex",
                          "--top-level-division=chapter", "--biblatex", "--wrap=none"],
                         capture_output=True, text=True, check=True).stdout
    md.unlink()

    def xref(m):
        kind, name = m.group(1), m.group(2).replace("MINUS", "-")
        return "\\cref{" + {"fig": "fig:fig-", "tbl": "tab:tbl-", "sec": "sec-", "eq": "eq-"}[kind] + name + "}"

    tex = re.sub(r"XREF(fig|tbl|sec|eq)XX([\w]+?)XEND", xref, tex)
    tex = re.sub(r"\\(?:auto|text|paren)cite\{", r"\\cite{", tex)
    tex = re.sub(r"\\hypertarget\{[^}]*\}\{%\n", "", tex)
    tex = re.sub(r"(\\label\{sec-[\w-]+\})\}", r"\1", tex)
    tex = tex.replace("\\label{tbl-", "\\label{tab:tbl-")
    tex = tex.replace("\\tightlist\n", "")
    for k, ph in enumerate(placeholders):
        tex = tex.replace(f"%%CELL{k}%%", ph)
    # section structure: "Review questions" etc. are unnumbered
    tex = re.sub(r"\\section\*?\{(Review questions|Exercises|Further reading)\}(\\label\{[^}]*\})?",
                 r"\\section*{\1}", tex)
    (ROOT / "book" / "chapters").mkdir(parents=True, exist_ok=True)
    (ROOT / "book" / "chapters" / f"{sec}.tex").write_text(tex)
    # gallery script
    title = re.search(r"^# (.+?)( \{#.*\})?$", (SRC / "chapters" / f"{stem}.qmd").read_text(), re.M).group(1)
    ex = ROOT / "examples" / sec
    ex.mkdir(parents=True, exist_ok=True)
    (ex / "README.rst").write_text(f"{title}\n{'-' * len(title)}\n\nExamples of the chapter *{title}*.\n")
    parts = [f'"""\n{title}\n{"=" * len(title)}\n\nThe computations and figures of the chapter *{title}* of the book, in the order\nin which they appear there.\n"""\n']
    for kind, code, tag, label in cells:
        hdr = {"setup": "# %%\n# Setup", "fig": f"# %%\n# Figure ``{label}``", "tbl": f"# %%\n# Table ``{label}``",
               "code": "# %%"}[kind]
        if kind == "code":
            parts.append(f"{hdr}\n# [snippet:{tag}]\n{code}\n# [/snippet:{tag}]\n")
        else:
            parts.append(f"{hdr}\n{code}\n")
    (ex / f"{script_name}.py").write_text("\n".join(parts))
    print(f"{stem} -> {sec}: {len(cells)} cells, {nfig} figures")


if __name__ == "__main__":
    for stem, (num, slug) in CHAPTERS.items():
        convert(stem, num, slug)
