"""Quarter Kelly, the fixed test stake, and the hard caps."""

from __future__ import annotations

import pytest

from clvlab.staking import (
    StakingError,
    kelly_fraction,
    recommend_stake,
    round_half_up,
    units_at_most,
)


def test_kelly_fraction_matches_edge_over_net_odds() -> None:
    # o = 2, p = 0.55 -> edge 0.10, full Kelly 0.10, quarter 0.025
    assert kelly_fraction(2.0, 0.55) == pytest.approx(0.10)
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=0.55,
        proven=True,
        open_exposure_units=0,
        peak_bankroll=1000,
    )
    assert decision.quarter_kelly_fraction == pytest.approx(0.025)
    assert decision.raw_units == pytest.approx(25)
    assert decision.stake_units == 20
    assert "quarter_kelly" in decision.reasons
    assert "bet_cap" in decision.reasons


def test_uncapped_quarter_kelly_rounds_half_up() -> None:
    # edge 0.046 at odds 2 -> full Kelly 0.046, quarter 0.0115, 11.5 units -> 12
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=0.523,
        proven=True,
        open_exposure_units=0,
        peak_bankroll=1000,
    )
    assert decision.raw_units == pytest.approx(11.5)
    assert decision.stake_units == 12
    assert "bet_cap" not in decision.reasons


def test_negative_edge_stakes_zero() -> None:
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.10,
        fair_prob=0.45,
        proven=True,
        open_exposure_units=0,
        peak_bankroll=1000,
    )
    assert kelly_fraction(2.10, 0.45) < 0
    assert decision.stake_units == 0
    assert "negative_edge" in decision.reasons


def test_unproven_segment_uses_the_test_stake_instead_of_kelly() -> None:
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=0.60,
        proven=False,
        open_exposure_units=0,
        peak_bankroll=1000,
        test_stake_units=1,
    )
    assert decision.stake_units == 1
    assert "unproven_test_stake" in decision.reasons
    assert "quarter_kelly" not in decision.reasons


def test_test_stake_is_cut_by_the_two_percent_cap() -> None:
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=0.5,
        proven=False,
        open_exposure_units=0,
        peak_bankroll=1000,
        test_stake_units=50,
    )
    assert decision.stake_units == 20
    assert "bet_cap" in decision.reasons


def test_open_exposure_cap_is_ten_percent() -> None:
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=0.55,
        proven=True,
        open_exposure_units=90,
        peak_bankroll=1000,
    )
    assert decision.exposure_room_units == pytest.approx(10)
    assert decision.stake_units == 10
    assert "exposure_cap" in decision.reasons

    blocked = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=0.55,
        proven=True,
        open_exposure_units=100,
        peak_bankroll=1000,
    )
    assert blocked.stake_units == 0
    assert "exposure_cap" in blocked.reasons


def test_rounding_cannot_cross_the_cap() -> None:
    assert units_at_most(11.5, 20) == 12
    assert units_at_most(12.6, 12.4) == 12
    assert units_at_most(0.6, 0.6) == 0
    assert units_at_most(20, 20) == 20
    assert round_half_up(2.5) == 3


def test_drawdown_warning_does_not_zero_the_stake() -> None:
    warned = recommend_stake(
        bankroll=750,
        decimal_odds=2.0,
        fair_prob=0.52,
        proven=False,
        open_exposure_units=0,
        peak_bankroll=1000,
        test_stake_units=1,
    )
    assert warned.drawdown == pytest.approx(0.25)
    assert warned.drawdown_warning
    assert warned.stake_units == 1
    assert "drawdown_warning" in warned.reasons

    quiet = recommend_stake(
        bankroll=751,
        decimal_odds=2.0,
        fair_prob=0.52,
        proven=False,
        open_exposure_units=0,
        peak_bankroll=1000,
    )
    assert quiet.drawdown == pytest.approx(0.249)
    assert not quiet.drawdown_warning


def test_missing_probability_does_not_invent_a_kelly_stake() -> None:
    decision = recommend_stake(
        bankroll=1000,
        decimal_odds=2.0,
        fair_prob=None,
        proven=True,
        open_exposure_units=0,
        peak_bankroll=1000,
        probability_source="unavailable",
    )
    assert decision.stake_units == 0
    assert "no_probability" in decision.reasons


def test_staking_rejects_a_non_positive_bankroll() -> None:
    with pytest.raises(StakingError, match="bankroll"):
        recommend_stake(
            bankroll=0,
            decimal_odds=2.0,
            fair_prob=0.5,
            proven=False,
            open_exposure_units=0,
            peak_bankroll=1000,
        )
