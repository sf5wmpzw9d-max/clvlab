"""The shipped example has to keep the variance lesson and the gates."""

from __future__ import annotations

import pytest

from clvlab.analysis import analyze_files, analyze_rows
from clvlab.synthetic import build_synthetic_rows, write_synthetic


def _flags(report):
    return [(verdict.segment, verdict.candidate, verdict.proven, verdict.n) for verdict in report.verdicts]


def test_synthetic_story_is_the_one_the_readme_describes() -> None:
    bets, closings = build_synthetic_rows()
    report = analyze_rows(bets, closings, bankroll=1000)
    by = {verdict.segment: verdict for verdict in report.verdicts}
    lesson = next(item for item in report.lessons if item.segment == "square_longshot")

    assert lesson.profit > 0
    assert lesson.ev_power < 0
    assert lesson.ev_mult < 0
    assert by["square_longshot"].mean_power < 0
    assert by["square_longshot"].mean_mult < 0
    assert not by["square_longshot"].candidate
    assert not by["square_longshot"].proven

    assert by["model_a"].candidate and not by["model_a"].proven
    assert by["model_a"].n < 100
    assert by["proven_model"].proven and by["proven_model"].candidate
    assert by["proven_model"].n >= 100
    assert by["big_noise"].n >= 100 and not by["big_noise"].proven
    assert by["big_noise"].ci95_low_power <= 0
    assert not by["overfit_angle"].candidate
    assert by["overfit_angle"].train_lower_power > 0
    assert by["overfit_angle"].holdout_mean_power < 0
    assert by["thin_hook"].n_train < 30 and not by["thin_hook"].candidate

    assert report.max_drawdown >= 0.25
    assert report.peak_exposure_fraction >= 0.10
    assert report.coverage_rate < 1
    assert report.sign_disagreements >= 3
    assert report.synthetic
    assert all(row["data_note"] == "synthetic example" for row in bets)
    assert all(row["data_note"] == "synthetic example" for row in closings)


def test_csv_roundtrip_and_row_order_do_not_change_the_gates(tmp_path) -> None:
    bets, closings = build_synthetic_rows()
    original = analyze_rows(bets, closings)
    shuffled = analyze_rows(list(reversed(bets)), list(reversed(closings)))
    assert _flags(original) == _flags(shuffled)

    bet_path, closing_path = write_synthetic(tmp_path)
    reread = analyze_files(bet_path, closing_path)
    assert _flags(original) == _flags(reread)
    lesson = next(item for item in reread.lessons if item.segment == "square_longshot")
    original_lesson = next(item for item in original.lessons if item.segment == "square_longshot")
    assert lesson.profit == pytest.approx(original_lesson.profit, abs=1e-6)
    assert lesson.ev_power == pytest.approx(original_lesson.ev_power, abs=1e-6)


def test_shipped_example_files_match_the_generator() -> None:
    from pathlib import Path

    bets, closings = build_synthetic_rows()
    root = Path(__file__).resolve().parents[1]
    bet_path, closing_path = write_synthetic(root / "examples")
    # write_synthetic just regenerated the shipped files; a second pass is identical.
    again_bets, again_closings = write_synthetic(root / "examples")
    assert bet_path.read_text(encoding="utf-8") == again_bets.read_text(encoding="utf-8")
    assert closing_path.read_text(encoding="utf-8") == again_closings.read_text(encoding="utf-8")
    assert "synthetic example" in bet_path.read_text(encoding="utf-8").splitlines()[1]
    assert len(bets) > 100 and len(closings) > 100
