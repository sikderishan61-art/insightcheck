"""Core analysis: CSV loading, missing values, duplicates, types, statistics, scoring."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Union

import numpy as np
import pandas as pd

from . import __version__
from .validator import find_invalid_values

PathLike = Union[str, Path]

# --- Quality score configuration (documented in the README) -----------------
SCORE_WEIGHTS: dict[str, float] = {"missing": 40.0, "duplicates": 20.0, "invalid": 40.0}
#: A problem rate at or above this fraction costs the component's full weight.
SATURATION_RATIO = 0.25

# --- Type inference configuration -------------------------------------------
NUMERIC_TEXT_THRESHOLD = 0.9
DATE_TEXT_THRESHOLD = 0.8
CATEGORICAL_MAX_UNIQUE = 20
CATEGORICAL_MAX_RATIO = 0.8
CATEGORICAL_LOW_RATIO = 0.5
BOOLEAN_WORDS = frozenset({"true", "false", "yes", "no"})
MAX_LISTED_DUPLICATES = 20
TOP_VALUES = 5

_DATE_PATTERN = re.compile(
    r"^(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
    r"([ T]\d{1,2}:\d{2}(:\d{2})?)?$"
)


class InsightCheckError(Exception):
    """Raised for problems the user can fix (bad path, empty or invalid CSV)."""


def _num(value: Any) -> float | None:
    """Convert to a plain float, mapping NaN/inf to None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


# --- Loading ------------------------------------------------------------------
def load_csv(path: PathLike) -> pd.DataFrame:
    """Load a CSV file into a DataFrame with clear errors for common problems.

    Raises:
        InsightCheckError: if the file is missing, empty, unreadable, malformed
            or contains no data rows.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise InsightCheckError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise InsightCheckError(f"Not a file: {file_path}")

    try:
        if file_path.stat().st_size == 0:
            raise InsightCheckError(f"The file is empty: {file_path}")
        try:
            df = pd.read_csv(file_path)
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding="latin-1")
    except InsightCheckError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise InsightCheckError(f"The file contains no CSV data: {file_path}") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise InsightCheckError(f"Invalid CSV file ({file_path.name}): {exc}") from exc
    except OSError as exc:
        raise InsightCheckError(f"Could not read {file_path}: {exc}") from exc

    if df.shape[1] == 0:
        raise InsightCheckError(f"The file has no columns: {file_path}")
    if df.shape[0] == 0:
        raise InsightCheckError(f"The file has a header but no data rows: {file_path}")

    df.columns = [str(c) for c in df.columns]
    return df


# --- Type analysis --------------------------------------------------------------
def _classify(series: pd.Series) -> tuple[str, bool]:
    """Return (kind, stored_as_text) for a column."""
    if series.notna().sum() == 0:
        return "empty", False
    if pd.api.types.is_bool_dtype(series):
        return "boolean", False
    if pd.api.types.is_numeric_dtype(series):
        return "numeric", False
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime", False

    values = series.dropna().astype(str).str.strip()
    values = values[values != ""]
    if values.empty:
        return "empty", False

    if pd.to_numeric(values, errors="coerce").notna().mean() >= NUMERIC_TEXT_THRESHOLD:
        return "numeric", True
    if values.str.lower().isin(BOOLEAN_WORDS).all():
        return "boolean", True
    if values.str.match(_DATE_PATTERN).mean() >= DATE_TEXT_THRESHOLD:
        return "datetime", True

    unique = values.nunique()
    ratio = unique / len(values)
    if ratio <= CATEGORICAL_LOW_RATIO or (
        unique <= CATEGORICAL_MAX_UNIQUE and ratio <= CATEGORICAL_MAX_RATIO
    ):
        return "categorical", True
    return "text", True


def infer_column_types(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Describe each column: stored dtype, detected kind, non-null and unique counts.

    Detected kinds: ``numeric``, ``boolean``, ``datetime``, ``categorical``,
    ``text`` and ``empty``. ``stored_as_text`` is True when the values are
    strings in the file even though they look numeric/boolean/date.
    """
    result = []
    for column in df.columns:
        series = df[column]
        kind, as_text = _classify(series)
        result.append(
            {
                "name": str(column),
                "dtype": str(series.dtype),
                "kind": kind,
                "stored_as_text": bool(as_text and kind in {"numeric", "boolean", "datetime"}),
                "non_null": int(series.notna().sum()),
                "unique": int(series.nunique(dropna=True)),
            }
        )
    return result


def column_kinds(df: pd.DataFrame) -> dict[str, str]:
    """Return a ``{column: kind}`` mapping."""
    return {t["name"]: t["kind"] for t in infer_column_types(df)}


# --- Missing values and duplicates ----------------------------------------------
def missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Count missing (NaN/empty) cells overall and per column."""
    rows = len(df)
    counts = df.isna().sum()
    total = int(counts.sum())
    cells = int(df.size)
    ratio = total / cells if cells else 0.0
    return {
        "total_missing_cells": total,
        "total_cells": cells,
        "missing_ratio": round(ratio, 6),
        "percent": round(100 * ratio, 2),
        "columns_with_missing": int((counts > 0).sum()),
        "columns": {
            str(col): {
                "count": int(n),
                "percent": round(100 * int(n) / rows, 2) if rows else 0.0,
            }
            for col, n in counts.items()
        },
    }


def duplicate_rows(df: pd.DataFrame) -> dict[str, Any]:
    """Find rows that exactly repeat an earlier row (the first copy is kept)."""
    rows = len(df)
    mask = df.duplicated(keep="first").to_numpy()
    numbers = (np.flatnonzero(mask) + 1).tolist()
    ratio = len(numbers) / rows if rows else 0.0
    return {
        "duplicate_rows": len(numbers),
        "total_rows": rows,
        "duplicate_ratio": round(ratio, 6),
        "percent": round(100 * ratio, 2),
        "row_numbers": numbers[:MAX_LISTED_DUPLICATES],
        "row_numbers_truncated": len(numbers) > MAX_LISTED_DUPLICATES,
    }


# --- Statistics -----------------------------------------------------------------
def _numeric_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def numeric_summary(df: pd.DataFrame, kinds: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Descriptive statistics for numeric columns (including numbers stored as text)."""
    summary: dict[str, dict[str, Any]] = {}
    for column in df.columns:
        if kinds.get(str(column)) != "numeric":
            continue
        values = _numeric_values(df[column])
        if values.empty:
            continue
        q1, median, q3 = (float(v) for v in values.quantile([0.25, 0.5, 0.75]))
        iqr = q3 - q1
        outliers = 0
        if iqr > 0:
            outliers = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        summary[str(column)] = {
            "count": int(values.count()),
            "mean": _num(values.mean()),
            "std": _num(values.std()),
            "min": _num(values.min()),
            "q1": q1,
            "median": median,
            "q3": q3,
            "max": _num(values.max()),
            "outliers_iqr": outliers,
        }
    return summary


def categorical_summary(df: pd.DataFrame, kinds: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Unique counts and most frequent values for categorical, boolean and text columns."""
    summary: dict[str, dict[str, Any]] = {}
    for column in df.columns:
        if kinds.get(str(column)) not in {"categorical", "boolean", "text"}:
            continue
        values = df[column].dropna().astype(str)
        if values.empty:
            continue
        counts = values.value_counts()
        summary[str(column)] = {
            "count": int(len(values)),
            "unique": int(counts.size),
            "mode": str(counts.index[0]),
            "top_values": [
                {
                    "value": str(value),
                    "count": int(n),
                    "percent": round(100 * int(n) / len(values), 2),
                }
                for value, n in counts.head(TOP_VALUES).items()
            ],
        }
    return summary


# --- Scoring --------------------------------------------------------------------
def _grade(score: float) -> str:
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 50:
        return "Fair"
    return "Poor"


def compute_quality_score(
    missing_ratio: float, duplicate_ratio: float, invalid_ratio: float
) -> dict[str, Any]:
    """Compute the 0-100 quality score.

    Each problem rate (0-1) is scaled so that ``SATURATION_RATIO`` (25%) costs
    the component's whole weight, then subtracted from 100::

        penalty = weight * min(1, ratio / 0.25)
        score   = 100 - (missing_penalty + duplicate_penalty + invalid_penalty)
    """
    ratios = {
        "missing": missing_ratio,
        "duplicates": duplicate_ratio,
        "invalid": invalid_ratio,
    }
    components: dict[str, dict[str, float]] = {}
    for name, raw in ratios.items():
        ratio = min(max(float(raw), 0.0), 1.0)
        weight = SCORE_WEIGHTS[name]
        penalty = weight * min(1.0, ratio / SATURATION_RATIO)
        components[name] = {
            "ratio": round(ratio, 4),
            "weight": weight,
            "penalty": round(penalty, 2),
        }
    score = round(max(0.0, 100.0 - sum(c["penalty"] for c in components.values())), 1)
    return {
        "score": score,
        "grade": _grade(score),
        "components": components,
        "saturation_ratio": SATURATION_RATIO,
    }


# --- Orchestration ----------------------------------------------------------------
def analyze_dataframe(df: pd.DataFrame, source: str = "dataset.csv") -> dict[str, Any]:
    """Run every analysis on a DataFrame and return one report dictionary."""
    if df is None or df.shape[0] == 0 or df.shape[1] == 0:
        raise InsightCheckError("The dataset has no rows or no columns to analyze.")

    types = infer_column_types(df)
    kinds = {t["name"]: t["kind"] for t in types}
    missing = missing_values(df)
    duplicates = duplicate_rows(df)
    invalid = find_invalid_values(df, kinds)

    non_missing = missing["total_cells"] - missing["total_missing_cells"]
    invalid_ratio = invalid["total_invalid_cells"] / non_missing if non_missing else 0.0
    invalid["invalid_ratio"] = round(invalid_ratio, 6)
    invalid["percent"] = round(100 * invalid_ratio, 2)

    return {
        "meta": {
            "tool": "InsightCheck",
            "version": __version__,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "dataset": {
            "file": str(source),
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024, 1),
        },
        "quality": compute_quality_score(
            missing["missing_ratio"], duplicates["duplicate_ratio"], invalid_ratio
        ),
        "missing": missing,
        "duplicates": duplicates,
        "columns": types,
        "invalid": invalid,
        "numeric_summary": numeric_summary(df, kinds),
        "categorical_summary": categorical_summary(df, kinds),
    }


def analyze_file(path: PathLike) -> dict[str, Any]:
    """Load a CSV file and analyze it."""
    return analyze_dataframe(load_csv(path), source=Path(path).name)
