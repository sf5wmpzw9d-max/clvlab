"""CSV schema: required fields, odds, timestamps, and market shape."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from clvlab.schema import SchemaError, load_bets, validate_bet_rows, validate_closing_rows

KICK = "2024-08-01T15:00:00Z"
PLACE = "2024-08-01T12:00:00Z"


def _bet(**overrides: str) -> dict[str, str]:
    row = {
        "bet_id": "B1",
        "match_id": "M1",
        "market": "ml",
        "outcome": "home",
        "kickoff": KICK,
        "placed_at": PLACE,
        "book_odds": "1.95",
        "stake": "10",
        "segment": "model_a",
        "status": "win",
    }
    row.update(overrides)
    return row


def _close(**overrides: str) -> dict[str, str]:
    row = {
        "match_id": "M1",
        "market": "ml",
        "outcome": "home",
        "kickoff": KICK,
        "closing_odds": "1.91",
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize("field", ["match_id", "market", "outcome", "kickoff"])
def test_missing_required_bet_field_is_named(field: str) -> None:
    row = _bet()
    row[field] = ""
    with pytest.raises(SchemaError, match=field) as caught:
        validate_bet_rows([row], row_offset=2)
    assert any(field in error for error in caught.value.errors)


@pytest.mark.parametrize("field", ["match_id", "market", "outcome", "kickoff"])
def test_missing_required_closing_column_is_named(field: str) -> None:
    row = _close()
    del row[field]
    with pytest.raises(SchemaError, match=field):
        validate_closing_rows([row])


def test_blank_kickoff_names_the_row() -> None:
    with pytest.raises(SchemaError, match=r"row 4: missing required field 'kickoff'"):
        validate_bet_rows([_bet(), _bet(bet_id="B2", kickoff="")], row_offset=3)


def test_odds_at_or_below_one_are_rejected() -> None:
    with pytest.raises(SchemaError, match="greater than 1"):
        validate_bet_rows([_bet(book_odds="0.91")])
    with pytest.raises(SchemaError, match="decimal number"):
        validate_closing_rows([_close(closing_odds="2,10")])


def test_timestamps_must_be_timezone_aware_iso8601() -> None:
    with pytest.raises(SchemaError, match="ISO-8601"):
        validate_bet_rows([_bet(kickoff="tomorrow")])
    with pytest.raises(SchemaError, match="timezone"):
        validate_bet_rows([_bet(placed_at="2024-08-01T12:00:00")])


def test_unknown_market_and_bad_status_are_named() -> None:
    with pytest.raises(SchemaError, match="unknown market"):
        validate_bet_rows([_bet(market="corners")])
    with pytest.raises(SchemaError, match="status"):
        validate_bet_rows([_bet(status="won")])


def test_duplicate_bet_id_and_conflicting_kickoff() -> None:
    with pytest.raises(SchemaError, match="duplicate bet_id"):
        validate_bet_rows([_bet(), _bet()])
    later = "2024-08-02T15:00:00Z"
    with pytest.raises(SchemaError, match="disagrees"):
        validate_bet_rows([_bet(), _bet(bet_id="B2", kickoff=later)])


def test_one_x_two_aliases_canonicalize() -> None:
    home = validate_closing_rows([_close(market="1x2", outcome="1", closing_odds="2.40")])[0]
    assert home.family == "1x2"
    assert home.outcome == "home"
    draw = validate_bet_rows([_bet(market="1X2", outcome="X")])[0]
    assert draw.outcome == "draw"
    with pytest.raises(SchemaError, match="1x2 outcome"):
        validate_bet_rows([_bet(market="1x2", outcome="over")])


def test_valid_row_parses_and_keeps_the_synthetic_note(tmp_path) -> None:
    bets = tmp_path / "bets.csv"
    bets.write_text(
        "bet_id,match_id,market,outcome,kickoff,placed_at,book_odds,stake,segment,status,data_note\n"
        "B1,M1,ml,home,2024-08-01T15:00:00Z,2024-08-01T12:00:00Z,1.95,10,model_a,win,synthetic example\n",
        encoding="utf-8",
    )
    loaded = load_bets(bets)
    assert loaded[0].data_note == "synthetic example"
    assert loaded[0].kickoff == datetime(2024, 8, 1, 15, 0, tzinfo=timezone.utc)
    assert loaded[0].book_odds == pytest.approx(1.95)


def test_model_probability_must_lie_inside_the_unit_interval() -> None:
    with pytest.raises(SchemaError, match="model_prob"):
        validate_bet_rows([_bet(model_prob="1")])
    parsed = validate_bet_rows([_bet(model_prob="0.51")])[0]
    assert parsed.model_prob == pytest.approx(0.51)


def test_closing_duplicate_outcome_is_rejected() -> None:
    with pytest.raises(SchemaError, match="duplicate closing price"):
        validate_closing_rows(
            [
                _close(outcome="home"),
                _close(outcome="Home"),
            ]
        )
