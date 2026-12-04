"""CSV and LaTeX ``tabular`` output; every value comes from a logged run."""

from __future__ import annotations

import csv
import math
from pathlib import Path

__all__ = ["write_table"]


def _fmt(v, spec):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    if isinstance(v, str):
        return v
    return format(v, spec)


def write_table(rows: list[dict], columns: list[tuple[str, str, str]], path, *, label: str,
                caption: str, bold_first: str | None = None):
    """``columns = [(key, header, format_spec), ...]``; writes ``path.csv`` and ``path.tex``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c[1] for c in columns])
        for r in rows:
            w.writerow([r.get(c[0], "") for c in columns])
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular}{l" + "c" * (len(columns) - 1) + "}", r"\hline",
             " & ".join(rf"\textbf{{{c[1]}}}" for c in columns) + r" \\", r"\hline"]
    for r in rows:
        cells = [_fmt(r.get(c[0]), c[2]) for c in columns]
        if bold_first and r.get(columns[0][0]) == bold_first:
            cells = [rf"\textbf{{{x}}}" for x in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    path.with_suffix(".tex").write_text("\n".join(lines) + "\n")
