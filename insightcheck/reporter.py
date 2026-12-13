"""Report generation: JSON and a self-contained, responsive HTML page."""

from __future__ import annotations

import base64
import html
import io
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

GRADE_COLORS = {
    "Excellent": "#16a34a",
    "Good": "#2563eb",
    "Fair": "#d97706",
    "Poor": "#dc2626",
}

CSS = """
:root{--bg:#f3f5f9;--card:#fff;--text:#1f2937;--muted:#6b7280;--border:#e5e7eb;--accent:#2563eb}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}
header{background:linear-gradient(135deg,#1e3a8a,#2563eb);color:#fff;padding:32px 0}
.container{max-width:1100px;margin:0 auto;padding:0 20px}
header h1{margin:0 0 4px;font-size:1.8rem}
header p{margin:0;opacity:.85;word-break:break-word}
main{padding:24px 0 40px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:22px;margin-bottom:20px;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.card h2{margin:0 0 14px;font-size:1.2rem}
.hero{display:grid;grid-template-columns:200px 1fr;gap:28px;align-items:center}
.score-ring{width:180px;height:180px;border-radius:50%;background:conic-gradient(var(--score-color) var(--score-deg),#e5e7eb 0);display:flex;align-items:center;justify-content:center;margin:0 auto}
.score-inner{width:132px;height:132px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center}
.score-value{font-size:2.4rem;font-weight:700;color:var(--score-color);line-height:1}
.score-grade{color:var(--muted);font-size:.9rem;margin-top:4px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin-bottom:20px}
.stat{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px}
.stat .label{color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}
.stat .value{font-size:1.6rem;font-weight:700}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.9rem}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--border);white-space:nowrap}
td.wrap{white-space:normal}
th{background:#f9fafb;color:var(--muted);font-weight:600;font-size:.76rem;text-transform:uppercase;letter-spacing:.04em}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{background:#e5e7eb;border-radius:999px;height:8px;min-width:90px;overflow:hidden}
.bar span{display:block;height:100%;background:var(--accent);border-radius:999px}
.bar.warn span{background:#d97706}
.bar.bad span{background:#dc2626}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.75rem;background:#eff6ff;color:#1d4ed8;font-weight:600}
.chip{display:inline-block;background:#f3f4f6;border-radius:6px;padding:2px 8px;margin:2px 4px 2px 0;font-size:.82rem}
.ok{color:#16a34a;font-weight:600}
.muted{color:var(--muted)}
.note{font-size:.85rem;color:var(--muted);margin:12px 0 0}
img.chart{max-width:100%;height:auto;margin-top:16px;border-radius:8px}
footer{text-align:center;color:var(--muted);font-size:.8rem;padding:0 20px 32px}
@media (max-width:680px){.hero{grid-template-columns:1fr}header h1{font-size:1.4rem}.card{padding:16px}}
"""


# --- JSON -------------------------------------------------------------------------
def sanitize(obj: Any) -> Any:
    """Recursively convert numpy/pandas values to JSON-safe types (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        number = float(obj)
        return number if math.isfinite(number) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def write_json_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write the report as pretty-printed JSON and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(sanitize(report), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return target


# --- HTML helpers -----------------------------------------------------------------
def _fmt(value: Any) -> str:
    """Format a number for display."""
    if value is None:
        return "&mdash;"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{int(value):,}" if value.is_integer() else f"{value:,.2f}"
    return html.escape(str(value))


def _bar(percent: float, warn_at: float = 33.0, bad_at: float = 66.0) -> str:
    width = max(0.0, min(100.0, float(percent)))
    css = "bad" if width >= bad_at else "warn" if width >= warn_at else ""
    return f'<div class="bar {css}"><span style="width:{width:.1f}%"></span></div>'


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]], numeric: Iterable[int] = ()) -> str:
    """Render a table. Headers and cells must already be HTML-safe."""
    numeric = set(numeric)
    head = "".join(
        f'<th class="{"num" if i in numeric else ""}">{h}</th>' for i, h in enumerate(headers)
    )
    body = "".join(
        "<tr>"
        + "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(row))
        + "</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _missing_chart(report: dict[str, Any]) -> str | None:
    """Return a base64 PNG bar chart of missing values per column, or None."""
    columns = [
        (name, info["percent"])
        for name, info in report["missing"]["columns"].items()
        if info["count"] > 0
    ]
    if not columns:
        return None
    columns = sorted(columns, key=lambda item: -item[1])[:15]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [c[0] for c in columns][::-1]
        values = [c[1] for c in columns][::-1]
        fig, ax = plt.subplots(figsize=(7, max(2.0, 0.42 * len(columns) + 1.0)))
        ax.barh(names, values, color="#2563eb")
        ax.set_xlabel("Missing values (%)")
        ax.set_xlim(0, max(values) * 1.15)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for y, value in enumerate(values):
            ax.text(value, y, f" {value:.1f}%", va="center", fontsize=8)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:  # charts are a nicety; never fail the report because of them
        return None


# --- HTML sections ----------------------------------------------------------------
def _section_quality(report: dict[str, Any]) -> str:
    quality = report["quality"]
    labels = {"missing": "Missing values", "duplicates": "Duplicate rows", "invalid": "Invalid values"}
    rows = []
    for key, label in labels.items():
        comp = quality["components"][key]
        share = 100 * comp["penalty"] / comp["weight"] if comp["weight"] else 0
        rows.append(
            [label, f"{comp['ratio'] * 100:.2f}%", f"{comp['weight']:g}", f"-{comp['penalty']:g}", _bar(share)]
        )
    table = _table(["Component", "Problem rate", "Max penalty", "Penalty", "Share of max"], rows, numeric={1, 2, 3})
    note = (
        f"Each problem rate reaches its maximum penalty at {quality['saturation_ratio'] * 100:.0f}%. "
        "Score = 100 &minus; total penalty."
    )
    return f'<h2>Score breakdown</h2>{table}<p class="note">{note}</p>'


def _section_missing(report: dict[str, Any], chart: str | None) -> str:
    missing = report["missing"]
    rows = [
        [html.escape(name), _fmt(info["count"]), f"{info['percent']:.2f}%", _bar(info["percent"], 10, 30)]
        for name, info in sorted(missing["columns"].items(), key=lambda kv: -kv[1]["count"])
        if info["count"] > 0
    ]
    body = (
        _table(["Column", "Missing", "Percent", ""], rows, numeric={1, 2})
        if rows
        else '<p class="ok">No missing values found.</p>'
    )
    summary = (
        f'<p class="muted">{_fmt(missing["total_missing_cells"])} of {_fmt(missing["total_cells"])} cells '
        f'are missing ({missing["percent"]:.2f}%).</p>'
    )
    image = f'<img class="chart" alt="Missing values per column" src="data:image/png;base64,{chart}">' if chart else ""
    return f"<h2>Missing values</h2>{summary}{body}{image}"


def _section_duplicates(report: dict[str, Any]) -> str:
    dup = report["duplicates"]
    if dup["duplicate_rows"] == 0:
        return '<h2>Duplicate rows</h2><p class="ok">No duplicate rows found.</p>'
    listed = ", ".join(str(n) for n in dup["row_numbers"])
    more = " &hellip;" if dup["row_numbers_truncated"] else ""
    return (
        "<h2>Duplicate rows</h2>"
        f'<p><strong>{_fmt(dup["duplicate_rows"])}</strong> of {_fmt(dup["total_rows"])} rows '
        f'({dup["percent"]:.2f}%) repeat an earlier row.</p>'
        f'<p class="muted">Data row numbers: {html.escape(listed)}{more}</p>'
    )


def _section_invalid(report: dict[str, Any]) -> str:
    invalid = report["invalid"]
    if not invalid["issues"]:
        return '<h2>Invalid values</h2><p class="ok">No invalid values detected.</p>'
    rows = []
    for issue in invalid["issues"]:
        examples = "".join(f'<span class="chip">{html.escape(ex)}</span>' for ex in issue["examples"])
        rows_text = ", ".join(str(r) for r in issue["example_rows"])
        rows.append(
            [
                html.escape(issue["column"]),
                html.escape(issue["description"]),
                _fmt(issue["count"]),
                examples,
                html.escape(rows_text),
            ]
        )
    table = _table(["Column", "Problem", "Cells", "Examples", "Rows (first)"], rows, numeric={2})
    table = table.replace("<td class=\"\"><span class=\"chip\">", "<td class=\"wrap\"><span class=\"chip\">")
    summary = (
        f'<p class="muted">{_fmt(invalid["total_invalid_cells"])} invalid cells '
        f'({invalid["percent"]:.2f}% of non-missing cells).</p>'
    )
    return f"<h2>Invalid values</h2>{summary}{table}"


def _section_types(report: dict[str, Any]) -> str:
    rows = [
        [
            html.escape(col["name"]),
            f'<span class="badge">{html.escape(col["kind"])}</span>'
            + (' <span class="muted">(stored as text)</span>' if col["stored_as_text"] else ""),
            html.escape(col["dtype"]),
            _fmt(col["non_null"]),
            _fmt(col["unique"]),
        ]
        for col in report["columns"]
    ]
    return "<h2>Column types</h2>" + _table(
        ["Column", "Detected type", "Stored dtype", "Non-null", "Unique"], rows, numeric={3, 4}
    )


def _section_numeric(report: dict[str, Any]) -> str:
    summary = report["numeric_summary"]
    if not summary:
        return '<h2>Numeric summary</h2><p class="muted">No numeric columns found.</p>'
    rows = [
        [html.escape(name)]
        + [_fmt(s[k]) for k in ("count", "mean", "std", "min", "q1", "median", "q3", "max", "outliers_iqr")]
        for name, s in summary.items()
    ]
    headers = ["Column", "Count", "Mean", "Std", "Min", "25%", "Median", "75%", "Max", "Outliers"]
    note = '<p class="note">Outliers are values beyond 1.5 &times; IQR from the quartiles.</p>'
    return "<h2>Numeric summary</h2>" + _table(headers, rows, numeric=range(1, 10)) + note


def _section_categorical(report: dict[str, Any]) -> str:
    summary = report["categorical_summary"]
    if not summary:
        return '<h2>Categorical summary</h2><p class="muted">No categorical or text columns found.</p>'
    rows = []
    for name, info in summary.items():
        chips = "".join(
            f'<span class="chip">{html.escape(t["value"])} &middot; {t["count"]} ({t["percent"]:.0f}%)</span>'
            for t in info["top_values"]
        )
        rows.append([html.escape(name), _fmt(info["unique"]), chips])
    table = _table(["Column", "Unique", "Most frequent values"], rows, numeric={1})
    table = table.replace('<td class=""><span class="chip">', '<td class="wrap"><span class="chip">')
    return "<h2>Categorical summary</h2>" + table


def build_html(report: dict[str, Any], chart_base64: str | None = None) -> str:
    """Render the full report as one self-contained HTML document."""
    meta, dataset, quality = report["meta"], report["dataset"], report["quality"]
    color = GRADE_COLORS.get(quality["grade"], "#2563eb")
    degrees = max(0.0, min(100.0, quality["score"])) * 3.6
    title = f'InsightCheck Report &ndash; {html.escape(dataset["file"])}'

    stats = [
        ("Rows", _fmt(dataset["rows"])),
        ("Columns", _fmt(dataset["columns"])),
        ("Missing cells", _fmt(report["missing"]["total_missing_cells"])),
        ("Duplicate rows", _fmt(report["duplicates"]["duplicate_rows"])),
        ("Invalid cells", _fmt(report["invalid"]["total_invalid_cells"])),
    ]
    stats_html = "".join(
        f'<div class="stat"><div class="label">{label}</div><div class="value">{value}</div></div>'
        for label, value in stats
    )

    hero = (
        '<section class="card hero">'
        f'<div class="score-ring" style="--score-color:{color};--score-deg:{degrees:.1f}deg">'
        f'<div class="score-inner"><div class="score-value">{quality["score"]:g}</div>'
        f'<div class="score-grade">{html.escape(quality["grade"])}</div></div></div>'
        f'<div>{_section_quality(report)}</div></section>'
    )
    sections = [
        _section_missing(report, chart_base64),
        _section_duplicates(report),
        _section_invalid(report),
        _section_types(report),
        _section_numeric(report),
        _section_categorical(report),
    ]
    cards = "".join(f'<section class="card">{s}</section>' for s in sections)

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{CSS}</style></head><body>"
        f'<header><div class="container"><h1>InsightCheck Report</h1>'
        f'<p>{html.escape(dataset["file"])} &middot; {_fmt(dataset["rows"])} rows &middot; '
        f'{_fmt(dataset["columns"])} columns</p></div></header>'
        f'<main class="container">{hero}<div class="stats">{stats_html}</div>{cards}</main>'
        f'<footer>Generated by InsightCheck {html.escape(meta["version"])} '
        f'on {html.escape(meta["generated_at"])}</footer></body></html>\n'
    )


def write_html_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write the HTML report and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_html(report, _missing_chart(report)), encoding="utf-8")
    return target


def generate_reports(
    report: dict[str, Any],
    output_dir: str | Path,
    formats: Sequence[str] = ("json", "html"),
    basename: str | None = None,
) -> dict[str, Path]:
    """Write the requested report formats into ``output_dir``.

    Returns a mapping of format name to the written file path.
    """
    stem = basename or re.sub(r"[^A-Za-z0-9._-]+", "_", Path(report["dataset"]["file"]).stem) or "dataset"
    folder = Path(output_dir)
    written: dict[str, Path] = {}
    if "json" in formats:
        written["json"] = write_json_report(report, folder / f"{stem}_report.json")
    if "html" in formats:
        written["html"] = write_html_report(report, folder / f"{stem}_report.html")
    return written
