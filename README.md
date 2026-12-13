# InsightCheck

**A lightweight data quality analyzer for CSV files.**

InsightCheck loads a CSV, looks for common data problems (missing values, duplicate rows, invalid entries), summarizes the data, and rolls everything into a transparent **0–100 quality score**. Results are written as a machine-readable JSON report and a clean, responsive HTML report.

No databases, no web services, no heavy frameworks: just Python, Pandas, NumPy and Matplotlib.

## Features

- **CSV loading** with clear errors for missing, empty, header-only and malformed files (falls back to Latin-1 for non-UTF-8 files)
- **Missing-value detection**: totals and per-column counts and percentages
- **Duplicate-row detection**: exact repeats of an earlier row, with row numbers
- **Column data-type analysis**: detects numeric, boolean, datetime, categorical, text and empty columns, including numbers/dates/booleans stored as text
- **Invalid-value detection**: eight rules (see [Invalid-value rules](#invalid-value-rules))
- **Numeric summaries**: count, mean, std, min, quartiles, max and IQR outliers
- **Categorical summaries**: unique counts and the most frequent values
- **Quality score (0–100)** with a per-component breakdown
- **JSON report** and a **self-contained HTML report** (inline CSS, embedded chart, no external assets)
- **Simple CLI** with output directory and format options

## Technology stack

| Purpose | Library |
|---|---|
| Language | Python 3.10+ |
| Data handling | Pandas, NumPy |
| Charts (HTML report) | Matplotlib |
| Tests | Pytest |
| Everything else | Python standard library (`argparse`, `json`, `re`, `html`, ...) |

## Installation

```bash
git clone https://github.com/<your-username>/insightcheck.git
cd insightcheck

# optional but recommended
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

Analyze a file and write both reports to `reports/`:

```bash
python main.py analyze examples/sample_data.csv
```

Choose an output directory and format:

```bash
python main.py analyze examples/sample_data.csv --output-dir my_reports
python main.py analyze examples/sample_data.csv -o my_reports -f json    # json | html | both
python main.py analyze examples/sample_data.csv -q                       # only print report paths
python main.py --version
```

| Option | Description | Default |
|---|---|---|
| `csv_path` | Path to the CSV file | required |
| `-o`, `--output-dir` | Directory for the reports (created if needed) | `reports` |
| `-f`, `--format` | `json`, `html` or `both` | `both` |
| `-q`, `--quiet` | Skip the console summary | off |

Reports are named after the input file, e.g. `sample_data_report.json` and `sample_data_report.html`.

**Exit codes:** `0` success, `1` error (file not found, empty or invalid CSV, unwritable output directory), `2` usage error.

### Use it from Python

```python
from insightcheck import analyze_file
from insightcheck.reporter import generate_reports

report = analyze_file("examples/sample_data.csv")
print(report["quality"]["score"], report["quality"]["grade"])

generate_reports(report, "reports", formats=("json", "html"))
```

## Project structure

```
insightcheck/
├── insightcheck/
│   ├── __init__.py       # package version and public API
│   ├── analyzer.py       # loading, missing values, duplicates, types, statistics, scoring
│   ├── validator.py      # invalid-value detection rules
│   ├── reporter.py       # JSON and HTML report generation
│   └── cli.py            # command-line interface
├── tests/
│   ├── conftest.py       # makes the package importable for a bare `pytest`
│   ├── test_analyzer.py
│   ├── test_validator.py
│   └── test_reporter.py  # reports and CLI
├── examples/
│   └── sample_data.csv   # small dataset with deliberate problems
├── reports/
│   └── .gitkeep          # generated reports are git-ignored
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── main.py               # entry point
```

## Sample output

Running `python main.py analyze examples/sample_data.csv` prints:

```
InsightCheck: sample_data.csv
  Rows x columns : 29 x 8
  Quality score  : 86.8 / 100 (Good)
  Missing cells  : 4 (1.72%)
  Duplicate rows : 2 (6.90%)
  Invalid cells  : 7 (3.07%)
    - age: Age above 120 (1)
    - age: Negative value in a column that should not be negative (1)
    - email: Malformed email address (1)
    - name: Blank or whitespace-only text (1)
    - salary: Non-numeric value in a numeric column (1)

JSON report: reports/sample_data_report.json
HTML report: reports/sample_data_report.html
```

The console lists the five largest issues; the reports contain all of them (here also an invalid date in `signup_date` and a `?` placeholder in `status`).

An excerpt of the JSON report:

```json
{
  "dataset": { "file": "sample_data.csv", "rows": 29, "columns": 8 },
  "quality": {
    "score": 86.8,
    "grade": "Good",
    "components": {
      "missing":    { "ratio": 0.0172, "weight": 40.0, "penalty": 2.76 },
      "duplicates": { "ratio": 0.069,  "weight": 20.0, "penalty": 5.52 },
      "invalid":    { "ratio": 0.0307, "weight": 40.0, "penalty": 4.91 }
    }
  },
  "duplicates": { "duplicate_rows": 2, "row_numbers": [27, 28] }
}
```

The JSON report also contains per-column missing counts, column types, every invalid-value issue (with examples and row numbers), numeric summaries and categorical summaries.

The HTML report shows the score ring and breakdown, summary cards, a missing-values chart and table, duplicates, invalid values, column types, and numeric and categorical summaries. It works on phones and desktops, and every value from your data is HTML-escaped.

## Scoring methodology

The score starts at **100** and subtracts a penalty for each of three problem types.

| Component | Problem rate | Maximum penalty |
|---|---|---|
| Missing values | missing cells ÷ all cells | **40** |
| Duplicate records | duplicate rows ÷ all rows | **20** |
| Invalid data | invalid cells ÷ non-missing cells | **40** |

Each problem rate reaches its maximum penalty at **25%**:

```
penalty = weight × min(1, problem_rate / 0.25)
score   = 100 − (missing_penalty + duplicate_penalty + invalid_penalty)
```

The score is rounded to one decimal place and cannot go below 0.

**Worked example (the sample file):**

| Component | Rate | Penalty |
|---|---|---|
| Missing | 4 / 232 = 1.72% | 40 × (0.0172 / 0.25) = 2.76 |
| Duplicates | 2 / 29 = 6.90% | 20 × (0.0690 / 0.25) = 5.52 |
| Invalid | 7 / 228 = 3.07% | 40 × (0.0307 / 0.25) = 4.91 |

Score = 100 − 13.19 = **86.8**.

**Grades:** 90–100 Excellent · 75–89.9 Good · 50–74.9 Fair · below 50 Poor.

Notes:
- Invalid cells are counted once even if they break several rules, and missing cells are never counted as invalid.
- The weights and the 25% saturation point are constants (`SCORE_WEIGHTS`, `SATURATION_RATIO`) at the top of `insightcheck/analyzer.py`.

### What counts as missing

Pandas' default markers are read as missing, including empty cells, `NA`, `N/A`, `NaN`, `null`, `None` and `#N/A`.

### Invalid-value rules

| Rule | Applies to | Flags |
|---|---|---|
| Blank text | text columns | whitespace-only values |
| Non-numeric value | columns that are mostly numbers | values that are not numbers (e.g. `abc` in `salary`) |
| Placeholder value | text columns | `?`, `-`, `--`, `unknown`, `undefined`, `tbd`, `missing`, ... |
| Invalid date | columns that are mostly dates | values that cannot be parsed (e.g. `2023-13-45`) |
| Invalid email | columns whose name contains `email` or `mail` | malformed addresses |
| Infinite value | numeric columns | `inf` / `-inf` |
| Negative value | numeric columns named like `age`, `price`, `salary`, `quantity`, `amount`, `count`, `cost`, `weight`, ... | values below 0 |
| Implausible age | numeric columns named like `age` | values above 120 |

A column counts as numeric (or a date column) when at least 90% (or 80%) of its non-empty values parse as such, so a few bad entries are reported as invalid rather than hiding the column's type.

## Testing

```bash
pip install -r requirements.txt
python -m pytest -v
```

The suite covers CSV loading and error handling, missing/duplicate detection, type inference, statistics, score calculation, every validation rule, JSON/HTML generation (including HTML escaping), and the CLI.

## Limitations

- The whole file is loaded into memory, so very large CSVs are not supported.
- Only CSV input with a header row and the default comma delimiter is supported.
- Duplicate detection is for exact full-row matches only (no fuzzy matching, no key-column checks).
- Validation rules are heuristics based on column names and content. Rules like "negative value" or "email" only run on columns whose names suggest them, and outlier detection uses a simple IQR rule.
- Placeholder detection uses a fixed list of words in English.
- Date handling is format-agnostic, so ambiguous dates such as `03/04/2024` are accepted as valid either way.
- The score weights are sensible defaults, not an industry standard.

## Future improvements

- Delimiter and encoding options (TSV, semicolon-separated files, explicit encodings)
- Chunked reading for large files
- Custom rules and thresholds through a small config file
- Correlation analysis and richer outlier detection
- Comparing two datasets or reports over time
- Optional Markdown report output

## License

This project is released under the **MIT License**. See the [LICENSE](LICENSE) file for details.
