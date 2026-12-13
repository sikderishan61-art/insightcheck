import numpy as np
import pandas as pd

from insightcheck.analyzer import column_kinds
from insightcheck.validator import find_invalid_values


def run(df: pd.DataFrame) -> dict:
    return find_invalid_values(df, column_kinds(df))


def rules(result: dict) -> dict:
    return {(i["column"], i["rule"]): i for i in result["issues"]}


def test_clean_dataframe_has_no_issues():
    df = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "email": ["a@x.com", "b@y.org", "c@z.io"],
            "city": ["Rome", "Paris", "Oslo"],
        }
    )
    result = run(df)
    assert result["issues"] == []
    assert result["total_invalid_cells"] == 0


def test_negative_values_flagged_only_in_non_negative_columns():
    df = pd.DataFrame({"price": [10, -5, 20], "temperature": [-3, -1, 4]})
    found = rules(run(df))
    assert ("price", "negative_value") in found
    assert found[("price", "negative_value")]["count"] == 1
    assert found[("price", "negative_value")]["example_rows"] == [2]
    assert ("temperature", "negative_value") not in found


def test_implausible_age():
    df = pd.DataFrame({"age": [25, 130, 400, 60]})
    found = rules(run(df))
    assert found[("age", "implausible_age")]["count"] == 2


def test_invalid_emails_detected():
    df = pd.DataFrame({"email": ["ok@example.com", "bad@example", "no-at-sign.com", "fine@a.org"]})
    found = rules(run(df))
    assert found[("email", "invalid_email")]["count"] == 2


def test_placeholders_and_blank_text():
    df = pd.DataFrame({"status": ["active", "?", "unknown", "   ", "active", "active", "inactive"]})
    found = rules(run(df))
    assert found[("status", "placeholder_value")]["count"] == 2
    assert found[("status", "blank_text")]["count"] == 1


def test_non_numeric_in_numeric_column():
    df = pd.DataFrame({"salary": ["100", "200", "300", "400", "500", "600", "700", "800", "900", "n/a?"]})
    found = rules(run(df))
    assert found[("salary", "non_numeric_value")]["count"] == 1
    assert found[("salary", "non_numeric_value")]["examples"] == ["n/a?"]


def test_invalid_dates():
    df = pd.DataFrame({"signup_date": ["2024-01-05", "2024-02-30", "2024-13-01", "2024-03-10", "2024-04-01"]})
    found = rules(run(df))
    assert found[("signup_date", "invalid_date")]["count"] == 2


def test_infinite_values():
    df = pd.DataFrame({"ratio": [1.0, np.inf, 3.0, -np.inf]})
    found = rules(run(df))
    assert found[("ratio", "infinite_value")]["count"] == 2


def test_missing_values_are_not_reported_as_invalid():
    df = pd.DataFrame({"age": [25, None, 30], "email": ["a@b.com", None, "c@d.com"]})
    assert run(df)["issues"] == []


def test_cell_breaking_two_rules_is_counted_once():
    df = pd.DataFrame({"age": [-5, 200, 30]})  # -5 negative, 200 implausible
    result = run(df)
    assert result["issue_count"] == 2
    assert result["total_invalid_cells"] == 2

    df2 = pd.DataFrame({"age": [-np.inf, 30]})  # infinite AND negative
    result2 = run(df2)
    assert result2["issue_count"] == 2
    assert result2["total_invalid_cells"] == 1


def test_examples_are_limited():
    df = pd.DataFrame({"price": [-i for i in range(1, 30)]})
    issue = rules(run(df))[("price", "negative_value")]
    assert issue["count"] == 29
    assert len(issue["examples"]) == 5
    assert len(issue["example_rows"]) == 10
