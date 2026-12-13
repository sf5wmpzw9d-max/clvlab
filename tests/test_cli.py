"""The module entry point writes a report and rejects a bad log."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from clvlab.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_dashboard_and_report(tmp_path) -> None:
    out_dir = tmp_path / "out"
    status = main(["demo", "--out-dir", str(out_dir), "--bankroll", "1000"])
    assert status == 0
    dashboard = out_dir / "synthetic_dashboard.html"
    assert dashboard.is_file()
    text = dashboard.read_text(encoding="utf-8")
    assert "square_longshot" in text
    assert "<svg" in text
    report = subprocess.run(
        [
            sys.executable,
            "-m",
            "clvlab",
            "report",
            "--bets",
            str(out_dir / "synthetic_bets.csv"),
            "--closings",
            str(out_dir / "synthetic_closings.csv"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "variance, not edge" in report.stdout
    assert "square_longshot" in report.stdout
    assert "PROVEN" in report.stdout
    validated = subprocess.run(
        [
            sys.executable,
            "-m",
            "clvlab",
            "validate",
            "--bets",
            str(out_dir / "synthetic_bets.csv"),
            "--closings",
            str(out_dir / "synthetic_closings.csv"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "rows ok" in validated.stdout


def test_cli_validate_reports_a_missing_field(tmp_path) -> None:
    bets = tmp_path / "bets.csv"
    closings = tmp_path / "closings.csv"
    bets.write_text(
        "bet_id,match_id,outcome,kickoff,placed_at,book_odds,stake,segment,status\n"
        "B1,M1,home,2024-08-01T15:00:00Z,2024-08-01T12:00:00Z,1.9,1,s,win\n",
        encoding="utf-8",
    )
    closings.write_text(
        "match_id,market,outcome,kickoff,closing_odds\n"
        "M1,ml,home,2024-08-01T15:00:00Z,1.91\n"
        "M1,ml,away,2024-08-01T15:00:00Z,1.91\n",
        encoding="utf-8",
    )
    status = main(["validate", "--bets", str(bets), "--closings", str(closings)])
    assert status == 2
