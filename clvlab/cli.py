"""Command line for validation, text reports, and the HTML dashboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clvlab.analysis import analyze_files
from clvlab.dashboard import render_dashboard
from clvlab.schema import SchemaError
from clvlab.synthetic import write_synthetic
from clvlab.textreport import format_text_report


def main(argv: list[str] | None = None) -> int:
    """Run a clvlab command. Returns a process status code."""

    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "dashboard":
            return _dashboard(args)
        if args.command == "report":
            return _report(args)
        if args.command == "validate":
            return _validate(args)
        if args.command == "make-synthetic":
            bet_path, closing_path = write_synthetic(args.out_dir)
            print(f"wrote {bet_path}")
            print(f"wrote {closing_path}")
            return 0
        if args.command == "demo":
            return _demo(args)
    except SchemaError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command}")
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clvlab",
        description=(
            "Measure closing line value, apply multiple-testing guardrails, "
            "and report bankroll risk. This program does not place bets."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dashboard = sub.add_parser("dashboard", help="write a self-contained HTML report")
    _add_inputs(dashboard)
    dashboard.add_argument("--out", required=True, help="HTML file to write")
    dashboard.add_argument(
        "--synthetic",
        action="store_true",
        help="force the synthetic-data banner (also shown when every row is tagged synthetic)",
    )

    report = sub.add_parser("report", help="print a text summary")
    _add_inputs(report)

    validate = sub.add_parser("validate", help="check a bet log and a closing snapshot")
    validate.add_argument("--bets", required=True)
    validate.add_argument("--closings", required=True)

    synthetic = sub.add_parser("make-synthetic", help="write the synthetic example CSVs")
    synthetic.add_argument("--out-dir", default="examples")

    demo = sub.add_parser("demo", help="write the synthetic CSVs, dashboard, and text report")
    demo.add_argument("--out-dir", default="examples")
    demo.add_argument("--bankroll", type=float, default=1000.0)
    return parser


def _add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bets", required=True, help="bet log CSV")
    parser.add_argument("--closings", required=True, help="closing-line CSV")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="starting bankroll in stake units")


def _dashboard(args: argparse.Namespace) -> int:
    report = analyze_files(args.bets, args.closings, bankroll=args.bankroll)
    document = render_dashboard(
        report,
        bets_name=str(args.bets),
        closings_name=str(args.closings),
        force_synthetic=args.synthetic,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document, encoding="utf-8")
    print(f"wrote {out}")
    return 0


def _report(args: argparse.Namespace) -> int:
    report = analyze_files(args.bets, args.closings, bankroll=args.bankroll)
    sys.stdout.write(format_text_report(report))
    return 0


def _validate(args: argparse.Namespace) -> int:
    from clvlab.schema import load_bets, load_closings

    bets = load_bets(args.bets)
    closings = load_closings(args.closings)
    print(f"bet log: {len(bets)} rows ok")
    print(f"closing snapshot: {len(closings)} rows ok")
    return 0


def _demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    bet_path, closing_path = write_synthetic(out_dir)
    report = analyze_files(bet_path, closing_path, bankroll=args.bankroll)
    document = render_dashboard(
        report,
        bets_name=str(bet_path),
        closings_name=str(closing_path),
        force_synthetic=True,
    )
    dashboard_path = out_dir / "synthetic_dashboard.html"
    dashboard_path.write_text(document, encoding="utf-8")
    sys.stdout.write(format_text_report(report))
    print(f"wrote {bet_path}")
    print(f"wrote {closing_path}")
    print(f"wrote {dashboard_path}")
    return 0
