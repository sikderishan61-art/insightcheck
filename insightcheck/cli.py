"""Command-line interface for InsightCheck."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__
from .analyzer import InsightCheckError, analyze_file
from .reporter import generate_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="insightcheck",
        description="Analyze the data quality of a CSV file.",
    )
    parser.add_argument("--version", action="version", version=f"InsightCheck {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    analyze = subparsers.add_parser("analyze", help="analyze a CSV file and write reports")
    analyze.add_argument("csv_path", help="path to the CSV file")
    analyze.add_argument("-o", "--output-dir", default="reports", help="directory for reports (default: reports)")
    analyze.add_argument(
        "-f", "--format", choices=("json", "html", "both"), default="both",
        help="report format to write (default: both)",
    )
    analyze.add_argument("-q", "--quiet", action="store_true", help="only print report paths")
    return parser


def _print_summary(report: dict) -> None:
    dataset, quality = report["dataset"], report["quality"]
    print(f"InsightCheck: {dataset['file']}")
    print(f"  Rows x columns : {dataset['rows']} x {dataset['columns']}")
    print(f"  Quality score  : {quality['score']:g} / 100 ({quality['grade']})")
    print(
        f"  Missing cells  : {report['missing']['total_missing_cells']} "
        f"({report['missing']['percent']:.2f}%)"
    )
    print(
        f"  Duplicate rows : {report['duplicates']['duplicate_rows']} "
        f"({report['duplicates']['percent']:.2f}%)"
    )
    print(
        f"  Invalid cells  : {report['invalid']['total_invalid_cells']} "
        f"({report['invalid']['percent']:.2f}%)"
    )
    for issue in report["invalid"]["issues"][:5]:
        print(f"    - {issue['column']}: {issue['description']} ({issue['count']})")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code (0 ok, 1 error, 2 usage)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "analyze":
        parser.print_help()
        return 2

    formats = ("json", "html") if args.format == "both" else (args.format,)
    try:
        report = analyze_file(args.csv_path)
        paths = generate_reports(report, args.output_dir, formats)
    except InsightCheckError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: could not write reports: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        _print_summary(report)
        print()
    for kind, path in paths.items():
        print(f"{kind.upper()} report: {path}")
    return 0
