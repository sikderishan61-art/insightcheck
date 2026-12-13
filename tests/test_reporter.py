import json
from pathlib import Path

import numpy as np
import pandas as pd

from insightcheck.analyzer import analyze_dataframe, analyze_file
from insightcheck.cli import main
from insightcheck.reporter import build_html, generate_reports, sanitize

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_data.csv"


def test_sanitize_handles_numpy_and_nan():
    data = {"a": np.int64(3), "b": np.float64("nan"), "c": [np.float32(1.5)], "d": np.bool_(True)}
    clean = sanitize(data)
    assert clean == {"a": 3, "b": None, "c": [1.5], "d": True}
    json.dumps(clean)  # must not raise


def test_generate_reports_writes_valid_json_and_html(tmp_path):
    report = analyze_file(SAMPLE)
    paths = generate_reports(report, tmp_path / "out")
    assert paths["json"].name == "sample_data_report.json"
    assert paths["html"].name == "sample_data_report.html"

    loaded = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert loaded["quality"]["score"] == report["quality"]["score"]
    assert loaded["dataset"]["rows"] == 29

    page = paths["html"].read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "viewport" in page
    assert str(report["quality"]["score"]) in page
    assert "Invalid values" in page


def test_html_escapes_untrusted_text():
    df = pd.DataFrame({"<script>alert(1)</script>": ["<b>x</b>", "y", "z"]})
    page = build_html(analyze_dataframe(df, source="<evil>.csv"))
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert "<b>x</b>" not in page


def test_format_selection(tmp_path):
    report = analyze_file(SAMPLE)
    paths = generate_reports(report, tmp_path, formats=("json",))
    assert set(paths) == {"json"}
    assert not list(tmp_path.glob("*.html"))


# --- CLI ----------------------------------------------------------------------------
def test_cli_analyze_creates_both_reports(tmp_path, capsys):
    code = main(["analyze", str(SAMPLE), "--output-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Quality score" in out
    assert (tmp_path / "sample_data_report.json").exists()
    assert (tmp_path / "sample_data_report.html").exists()


def test_cli_json_only_and_quiet(tmp_path, capsys):
    code = main(["analyze", str(SAMPLE), "-o", str(tmp_path), "-f", "json", "-q"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Quality score" not in out
    assert "JSON report" in out
    assert not list(tmp_path.glob("*.html"))


def test_cli_missing_file_returns_error(tmp_path, capsys):
    code = main(["analyze", str(tmp_path / "missing.csv"), "-o", str(tmp_path)])
    assert code == 1
    assert "File not found" in capsys.readouterr().err


def test_cli_empty_file_returns_error(tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    assert main(["analyze", str(empty), "-o", str(tmp_path)]) == 1
    assert "empty" in capsys.readouterr().err


def test_cli_without_command_shows_help(capsys):
    assert main([]) == 2
    assert "analyze" in capsys.readouterr().out
