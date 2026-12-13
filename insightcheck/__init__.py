"""InsightCheck: a lightweight data quality analyzer for CSV files."""

__version__ = "1.0.0"

from .analyzer import (  # noqa: E402
    InsightCheckError,
    analyze_dataframe,
    analyze_file,
    load_csv,
)

__all__ = [
    "InsightCheckError",
    "__version__",
    "analyze_dataframe",
    "analyze_file",
    "load_csv",
]
