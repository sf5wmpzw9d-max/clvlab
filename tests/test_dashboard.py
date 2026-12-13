"""HTML report generation from a compliant log."""

from __future__ import annotations

from clvlab.analysis import analyze_rows
from clvlab.dashboard import render_dashboard
from clvlab.synthetic import build_synthetic_rows


def _page() -> str:
    bets, closings = build_synthetic_rows()
    report = analyze_rows(bets, closings, bankroll=1000)
    return render_dashboard(
        report,
        bets_name="examples/synthetic_bets.csv",
        closings_name="examples/synthetic_closings.csv",
    )


def test_dashboard_contains_the_measurement_sections() -> None:
    page = _page()
    assert page.startswith("<!DOCTYPE html>")
    assert "<svg" in page
    assert "square_longshot" in page
    assert "Variance, not edge" in page
    assert "Path to proven" in page
    assert "PROVEN" in page
    assert "CANDIDATE" in page
    assert "Power" in page and "Multiplicative" in page
    assert "10%" in page
    assert "25%" in page
    assert "Closing-line coverage" in page
    assert "quarter Kelly" in page
    assert "Synthetic example" in page
    assert "data-theme-set" in page
    assert "data-segment-filter" in page
    assert page.count("<script>") == 1


def test_dashboard_is_deterministic() -> None:
    assert _page() == _page()


def test_dashboard_escapes_segment_names() -> None:
    hostile = '<img src=x onerror=alert(1)>'
    bets = []
    closings = []
    for index, status in enumerate(("win", "loss"), start=1):
        kick = f"2024-09-0{index}T15:00:00Z"
        placed = f"2024-09-0{index}T12:00:00Z"
        match = f"M{index}"
        bets.append(
            {
                "bet_id": f"B{index}",
                "match_id": match,
                "market": "ml",
                "outcome": "home",
                "kickoff": kick,
                "placed_at": placed,
                "book_odds": "2.10",
                "stake": "5",
                "segment": hostile,
                "status": status,
                "data_note": "",
            }
        )
        closings.extend(
            [
                {
                    "match_id": match,
                    "market": "ml",
                    "outcome": "home",
                    "kickoff": kick,
                    "closing_odds": "1.91",
                },
                {
                    "match_id": match,
                    "market": "ml",
                    "outcome": "away",
                    "kickoff": kick,
                    "closing_odds": "1.91",
                },
            ]
        )
    report = analyze_rows(bets, closings, bankroll=500)
    page = render_dashboard(report, bets_name="bets.csv", closings_name="closings.csv")
    assert "<img" not in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page
    assert "Synthetic example" not in page
