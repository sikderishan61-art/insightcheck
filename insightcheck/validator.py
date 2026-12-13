"""Invalid-value detection.

Each rule inspects a single column and reports the cells that look wrong.
Rows are reported as 1-based *data row numbers* (the header is not counted).
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Mapping

import numpy as np
import pandas as pd

MAX_EXAMPLES = 5
MAX_ROWS_LISTED = 10
MAX_PLAUSIBLE_AGE = 120

#: Text values that stand in for "no real value" but are not read as NaN by pandas.
PLACEHOLDERS = frozenset(
    {"?", "-", "--", "---", "unknown", "undefined", "tbd", "missing",
     "not available", "unspecified", "n.a.", "xxx"}
)

#: Column-name words that imply the values should never be negative.
NON_NEGATIVE_KEYWORDS = frozenset(
    {"age", "price", "cost", "salary", "income", "amount", "quantity", "qty",
     "count", "height", "weight", "distance", "revenue", "population", "stock"}
)

EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$"
)

RULE_DESCRIPTIONS = {
    "blank_text": "Blank or whitespace-only text",
    "non_numeric_value": "Non-numeric value in a numeric column",
    "placeholder_value": "Placeholder used instead of a real value",
    "invalid_date": "Value cannot be parsed as a date",
    "invalid_email": "Malformed email address",
    "infinite_value": "Infinite numeric value",
    "negative_value": "Negative value in a column that should not be negative",
    "implausible_age": f"Age above {MAX_PLAUSIBLE_AGE}",
}


def _tokens(name: str) -> set[str]:
    """Split a column name into lowercase words (handles snake_case and camelCase)."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return {t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t}


def _is_text(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _parse_dates(values: pd.Series) -> pd.Series:
    """Parse strings to datetimes, returning NaT for anything unparseable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(values, errors="coerce", format="mixed")
        except (TypeError, ValueError):  # older pandas without format="mixed"
            return pd.to_datetime(values, errors="coerce")


def _example(value: Any) -> str:
    """Format an example value (250.0 -> "250") for display."""
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _build_issue(
    column: str, rule: str, mask: np.ndarray, values: pd.Series
) -> tuple[dict[str, Any], np.ndarray] | None:
    """Create an issue record for a boolean mask, or None when nothing matched."""
    mask = np.asarray(mask, dtype=bool)
    count = int(mask.sum())
    if count == 0:
        return None
    positions = np.flatnonzero(mask)
    sample = values[mask].head(200)
    examples = list(dict.fromkeys(_example(v) for v in sample))[:MAX_EXAMPLES]
    issue = {
        "column": column,
        "rule": rule,
        "description": RULE_DESCRIPTIONS[rule],
        "count": count,
        "examples": examples,
        "example_rows": (positions[:MAX_ROWS_LISTED] + 1).tolist(),
    }
    return issue, positions


def _check_column(
    name: str, series: pd.Series, kind: str
) -> list[tuple[dict[str, Any], np.ndarray]]:
    found: list[tuple[dict[str, Any], np.ndarray]] = []

    def add(rule: str, mask: np.ndarray) -> None:
        result = _build_issue(name, rule, mask, series)
        if result is not None:
            found.append(result)

    tokens = _tokens(name)
    present = series.notna().to_numpy()
    numbers: np.ndarray | None = None

    if _is_text(series):
        stripped = series.astype(str).str.strip()
        nonblank = present & (stripped != "").to_numpy()
        add("blank_text", present & (stripped == "").to_numpy())

        if kind == "numeric":
            coerced = pd.to_numeric(stripped.where(nonblank), errors="coerce")
            add("non_numeric_value", nonblank & coerced.isna().to_numpy())
            numbers = coerced.to_numpy(dtype=float, na_value=np.nan)
        else:
            is_placeholder = stripped.str.lower().isin(PLACEHOLDERS).to_numpy()
            add("placeholder_value", nonblank & is_placeholder)
            if kind == "datetime":
                parsed = _parse_dates(stripped.where(nonblank))
                add("invalid_date", nonblank & parsed.isna().to_numpy())
            if tokens & {"email", "mail"}:
                bad = ~stripped.str.match(EMAIL_PATTERN).to_numpy(dtype=bool)
                add("invalid_email", nonblank & ~is_placeholder & bad)
    elif kind == "numeric":
        numbers = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )

    if numbers is not None:
        with np.errstate(invalid="ignore"):
            add("infinite_value", np.isinf(numbers))
            if tokens & NON_NEGATIVE_KEYWORDS:
                add("negative_value", numbers < 0)
            if "age" in tokens:
                add("implausible_age", numbers > MAX_PLAUSIBLE_AGE)
    return found


def find_invalid_values(df: pd.DataFrame, kinds: Mapping[str, str]) -> dict[str, Any]:
    """Run all validation rules over a DataFrame.

    Args:
        df: The dataset to validate.
        kinds: Mapping of column name to detected kind (``numeric``,
            ``datetime``, ``categorical``, ...), as produced by
            :func:`insightcheck.analyzer.column_kinds`.

    Returns:
        A dict with ``total_invalid_cells`` (unique cells, so a cell that breaks
        two rules is counted once), ``issue_count`` and the list of ``issues``.
    """
    issues: list[dict[str, Any]] = []
    invalid_cells: set[tuple[str, int]] = set()

    for column in df.columns:
        name = str(column)
        for issue, positions in _check_column(name, df[column], kinds.get(name, "text")):
            issues.append(issue)
            invalid_cells.update((name, int(p)) for p in positions)

    issues.sort(key=lambda i: (-i["count"], i["column"], i["rule"]))
    return {
        "total_invalid_cells": len(invalid_cells),
        "issue_count": len(issues),
        "issues": issues,
    }
