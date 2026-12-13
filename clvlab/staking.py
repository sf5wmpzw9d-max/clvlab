"""Stake size for unproven and proven segments, plus hard risk caps.

Unproven segments use a fixed test stake. Proven segments use one-quarter Kelly
rounded to whole units. Kelly here is

    f* = (o * p - 1) / (o - 1)

with ``p`` supplied by the caller. In a retrospective CLV report the only
``p`` on hand is often the de-vigged closing probability. That is hindsight:
the close is the benchmark, not a number available when the bet was placed.
The dashboard labels that case. Pass a model probability when you have one.

Hard caps, applied after the raw stake and again after rounding:

* at most 2% of current bankroll on one bet
* at most 10% of current bankroll in open stakes, including this bet

A drawdown of 25% from the peak sets a warning and does not by itself zero
the stake. The warning is there so a hot or cold stretch is visible while the
caps still bind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class StakingError(ValueError):
    """Stake inputs cannot be turned into a recommendation."""


MAX_BET_FRACTION = 0.02
MAX_EXPOSURE_FRACTION = 0.10
DRAWDOWN_WARNING_FRACTION = 0.25
DEFAULT_TEST_STAKE_UNITS = 1

REASON_LABELS = {
    "quarter_kelly": "quarter Kelly",
    "unproven_test_stake": "fixed test stake",
    "bet_cap": "capped at 2% of bankroll",
    "exposure_cap": "capped by the 10% open-exposure limit",
    "negative_edge": "no edge at this probability",
    "no_probability": "no probability, so Kelly is not applied",
    "drawdown_warning": "drawdown is at or past 25%",
}


@dataclass(frozen=True)
class StakeDecision:
    """Whole-unit stake after the policy and the caps."""

    stake_units: int
    raw_units: float
    fraction_of_bankroll: float
    kelly_fraction: float
    quarter_kelly_fraction: float
    bet_cap_units: float
    exposure_room_units: float
    drawdown: float
    drawdown_warning: bool
    proven: bool
    probability_source: str
    reasons: tuple[str, ...]


def kelly_fraction(decimal_odds: float, fair_prob: float) -> float:
    """Full Kelly fraction of bankroll. Negative when the price has no edge."""

    odds = float(decimal_odds)
    prob = float(fair_prob)
    if not math.isfinite(odds) or odds <= 1.0:
        raise StakingError(f"decimal odds must be finite and greater than 1, got {odds}")
    if not math.isfinite(prob) or prob <= 0.0 or prob >= 1.0:
        raise StakingError(f"fair probability must be strictly between 0 and 1, got {prob}")
    edge = odds * prob - 1.0
    return edge / (odds - 1.0)


def round_half_up(value: float) -> int:
    """Round a non-negative stake half away from zero to an integer."""

    if not math.isfinite(value) or value < 0.0:
        raise StakingError(f"stake to round must be finite and non-negative, got {value}")
    return int(math.floor(value + 0.5))


def units_at_most(desired: float, cap: float) -> int:
    """Largest whole-unit stake that does not exceed ``desired`` after rounding or ``cap``.

    Half-up rounding is applied to ``min(desired, cap)``. If that integer would
    sit above the cap, the stake steps down to the greatest integer the cap allows.
    """

    if not math.isfinite(desired) or not math.isfinite(cap):
        raise StakingError("desired stake and cap must be finite")
    if desired <= 0.0 or cap <= 0.0:
        return 0
    target = min(desired, cap)
    rounded = round_half_up(target)
    if rounded > cap + 1e-9:
        rounded = int(math.floor(cap + 1e-12))
    return max(0, rounded)


def recommend_stake(
    *,
    bankroll: float,
    decimal_odds: float,
    fair_prob: float | None,
    proven: bool,
    open_exposure_units: float,
    peak_bankroll: float,
    test_stake_units: int = DEFAULT_TEST_STAKE_UNITS,
    max_bet_fraction: float = MAX_BET_FRACTION,
    max_exposure_fraction: float = MAX_EXPOSURE_FRACTION,
    drawdown_warning_fraction: float = DRAWDOWN_WARNING_FRACTION,
    probability_source: str = "model",
) -> StakeDecision:
    """Recommend a whole-unit stake under the test-stake / quarter-Kelly policy."""

    if not math.isfinite(bankroll) or bankroll <= 0.0:
        raise StakingError(f"bankroll must be finite and positive, got {bankroll}")
    if not math.isfinite(peak_bankroll) or peak_bankroll <= 0.0:
        raise StakingError(f"peak bankroll must be finite and positive, got {peak_bankroll}")
    if peak_bankroll + 1e-9 < bankroll:
        raise StakingError("peak bankroll is below current bankroll")
    if not math.isfinite(open_exposure_units) or open_exposure_units < 0.0:
        raise StakingError(f"open exposure must be finite and non-negative, got {open_exposure_units}")
    if test_stake_units < 1:
        raise StakingError("test stake must be at least 1 unit")
    for name, fraction in (
        ("max bet fraction", max_bet_fraction),
        ("max exposure fraction", max_exposure_fraction),
        ("drawdown warning fraction", drawdown_warning_fraction),
    ):
        if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
            raise StakingError(f"{name} must be in (0, 1], got {fraction}")

    drawdown = (peak_bankroll - bankroll) / peak_bankroll
    warning = drawdown >= drawdown_warning_fraction - 1e-15
    reasons: list[str] = []

    full = 0.0
    quarter = 0.0
    if fair_prob is not None:
        full = kelly_fraction(decimal_odds, fair_prob)
        quarter = 0.25 * full

    if proven:
        if fair_prob is None:
            desired = 0.0
            reasons.append("no_probability")
        elif quarter <= 0.0:
            desired = 0.0
            reasons.append("negative_edge")
        else:
            desired = quarter * bankroll
            reasons.append("quarter_kelly")
    else:
        desired = float(test_stake_units)
        reasons.append("unproven_test_stake")

    bet_cap = max_bet_fraction * bankroll
    exposure_room = max_exposure_fraction * bankroll - open_exposure_units
    if exposure_room < 0.0:
        exposure_room = 0.0
    cap = min(bet_cap, exposure_room)
    if desired > bet_cap + 1e-9:
        reasons.append("bet_cap")
    if desired > exposure_room + 1e-9:
        reasons.append("exposure_cap")
    if warning:
        reasons.append("drawdown_warning")

    stake = units_at_most(desired, cap)
    return StakeDecision(
        stake_units=stake,
        raw_units=desired,
        fraction_of_bankroll=stake / bankroll,
        kelly_fraction=full,
        quarter_kelly_fraction=quarter,
        bet_cap_units=bet_cap,
        exposure_room_units=exposure_room,
        drawdown=drawdown,
        drawdown_warning=warning,
        proven=proven,
        probability_source=probability_source,
        reasons=tuple(reasons),
    )
