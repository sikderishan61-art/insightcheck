from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from insightcheck.analyzer import (
    InsightCheckError,
    analyze_dataframe,
    analyze_file,
    categorical_summary,
    column_kinds,
    compute_quality_score,
    duplicate_rows,
    infer_column_types,
    load_csv,
    missing_values,
    numeric_summary,
)

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_data.csv"


# --- loading ---------------------------------------------------------------------
def test_load_csv_reads_valid_file(tmp_path):
    path = tmp_path / "ok.csv"
    path.write_text("a,b\n1,x\n2,y\n", encoding="utf-8")
    df = load_csv(path)
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_load_csv_missing_file(tmp_path):
    with pytest.raises(InsightCheckError, match="not found"):
        load_csv(tmp_path / "nope.csv")


def test_load_csv_directory(tmp_path):
    with pytest.raises(InsightCheckError, match="Not a file"):
        load_csv(tmp_path)


def test_load_csv_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(InsightCheckError, match="empty"):
        load_csv(path)


def test_load_csv_header_only(tmp_path):
    path = tmp_path / "header.csv"
    path.write_text("a,b,c\n", encoding="utf-8")
    with pytest.raises(InsightCheckError, match="no data rows"):
        load_csv(path)


def test_load_csv_malformed(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n3,4,5,6,7\n", encoding="utf-8")
    with pytest.raises(InsightCheckError, match="Invalid CSV"):
        load_csv(path)


def test_load_csv_falls_back_to_latin1(tmp_path):
    path = tmp_path / "latin.csv"
    path.write_bytes("name\nJos\xe9\n".encode("latin-1"))
    assert load_csv(path).iloc[0, 0] == "Jos\xe9"


# --- missing values and duplicates --------------------------------------------------
def test_missing_values_counts_and_percentages():
    df = pd.DataFrame({"a": [1, None, 3, None], "b": ["x", "y", None, "z"]})
    result = missing_values(df)
    assert result["total_missing_cells"] == 3
    assert result["total_cells"] == 8
    assert result["columns"]["a"] == {"count": 2, "percent": 50.0}
    assert result["columns"]["b"]["count"] == 1
    assert result["columns_with_missing"] == 2
    assert result["missing_ratio"] == pytest.approx(0.375)


def test_duplicate_rows_keeps_first_occurrence():
    df = pd.DataFrame({"a": [1, 2, 1, 1], "b": ["x", "y", "x", "x"]})
    result = duplicate_rows(df)
    assert result["duplicate_rows"] == 2
    assert result["row_numbers"] == [3, 4]
    assert result["duplicate_ratio"] == pytest.approx(0.5)


def test_duplicate_rows_none():
    assert duplicate_rows(pd.DataFrame({"a": [1, 2, 3]}))["duplicate_rows"] == 0


# --- types ----------------------------------------------------------------------------
def test_infer_column_types():
    df = pd.DataFrame(
        {
            "num": [1, 2, 3, 4],
            "num_text": ["1", "2", "3", "x4"] * 1,
            "flag": ["yes", "no", "yes", "no"],
            "when": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
            "cat": ["a", "b", "a", "b"],
            "free": ["alpha one", "beta two", "gamma three", "delta four"],
            "none": [None, None, None, None],
        }
    )
    kinds = column_kinds(df)
    assert kinds["num"] == "numeric"
    assert kinds["flag"] == "boolean"
    assert kinds["when"] == "datetime"
    assert kinds["cat"] == "categorical"
    assert kinds["free"] == "text"
    assert kinds["none"] == "empty"
    # 3 of 4 values parse as numbers (75%) -> below the 90% threshold
    assert kinds["num_text"] != "numeric"


def test_numbers_stored_as_text_are_detected():
    df = pd.DataFrame({"salary": ["100", "200", "300", "400", "500", "600", "700", "800", "900", "abc"]})
    info = infer_column_types(df)[0]
    assert info["kind"] == "numeric"
    assert info["stored_as_text"] is True
    assert info["non_null"] == 10


# --- statistics -------------------------------------------------------------------------
def test_numeric_summary_values():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 100]})
    stats = numeric_summary(df, {"x": "numeric"})["x"]
    assert stats["count"] == 6
    assert stats["min"] == 1.0
    assert stats["max"] == 100.0
    assert stats["median"] == pytest.approx(3.5)
    assert stats["mean"] == pytest.approx(115 / 6)
    assert stats["outliers_iqr"] == 1


def test_numeric_summary_single_value_has_no_std():
    stats = numeric_summary(pd.DataFrame({"x": [5]}), {"x": "numeric"})["x"]
    assert stats["std"] is None
    assert stats["outliers_iqr"] == 0


def test_numeric_summary_ignores_non_numeric_text_and_inf():
    df = pd.DataFrame({"x": ["1", "2", "3", "oops", "inf"]})
    stats = numeric_summary(df, {"x": "numeric"})["x"]
    assert stats["count"] == 3
    assert stats["max"] == 3.0


def test_categorical_summary_top_values():
    df = pd.DataFrame({"c": ["a", "a", "a", "b", "b", "c", None]})
    info = categorical_summary(df, {"c": "categorical"})["c"]
    assert info["unique"] == 3
    assert info["mode"] == "a"
    assert info["top_values"][0] == {"value": "a", "count": 3, "percent": 50.0}
    assert len(info["top_values"]) == 3


# --- scoring -------------------------------------------------------------------------------
def test_quality_score_perfect_data():
    result = compute_quality_score(0, 0, 0)
    assert result["score"] == 100.0
    assert result["grade"] == "Excellent"


def test_quality_score_worst_case_is_zero():
    assert compute_quality_score(1, 1, 1)["score"] == 0.0
    assert compute_quality_score(0.5, 0.5, 0.5)["score"] == 0.0


def test_quality_score_known_value():
    # 5% missing -> 40 * (0.05/0.25) = 8 ; 10% duplicates -> 20 * 0.4 = 8 ; 0% invalid
    result = compute_quality_score(0.05, 0.10, 0.0)
    assert result["components"]["missing"]["penalty"] == 8.0
    assert result["components"]["duplicates"]["penalty"] == 8.0
    assert result["score"] == 84.0
    assert result["grade"] == "Good"


def test_quality_score_is_monotonic_and_bounded():
    scores = [compute_quality_score(r, 0, 0)["score"] for r in (0, 0.02, 0.1, 0.3, 2.0, -1.0)]
    assert scores[:5] == sorted(scores[:5], reverse=True)
    assert all(0.0 <= s <= 100.0 for s in scores)


# --- full analysis -----------------------------------------------------------------------------
def test_analyze_dataframe_report_structure():
    df = pd.DataFrame({"age": [20, 30, 40], "name": ["a", "b", "c"]})
    report = analyze_dataframe(df, source="demo.csv")
    for key in (
        "meta", "dataset", "quality", "missing", "duplicates",
        "columns", "invalid", "numeric_summary", "categorical_summary",
    ):
        assert key in report
    assert report["dataset"]["file"] == "demo.csv"
    assert report["dataset"]["rows"] == 3
    assert report["quality"]["score"] == 100.0


def test_analyze_dataframe_rejects_empty():
    with pytest.raises(InsightCheckError):
        analyze_dataframe(pd.DataFrame())


def test_analyze_file_on_sample_data_finds_problems():
    report = analyze_file(SAMPLE)
    assert report["dataset"]["rows"] == 29
    assert report["duplicates"]["duplicate_rows"] == 2
    assert report["missing"]["total_missing_cells"] > 0
    assert report["invalid"]["total_invalid_cells"] > 0
    assert 0 < report["quality"]["score"] < 100
