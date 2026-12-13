"""De-vig closing markets and turn the no-vig price into closing line value.

Two removals of the overround are reported side by side because the margin
does not identify a unique set of probabilities:

* multiplicative (proportional) de-vig divides raw implied probabilities by
  their sum;
* power de-vig solves ``sum_i (1/odds_i) ** (1/k) = 1`` and uses those terms
  as the fair probabilities. The exponent ``alpha = 1/k`` is the usual power
  parameter: overround markets have ``alpha > 1`` and ``k < 1``.

Closing line value on a bet taken at decimal odds ``o`` is

    CLV = o * p_fair_close - 1

which is the expected return per unit stake if ``p_fair_close`` is the true
win probability. It is not a profit claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


class DevigError(ValueError):
    """A market cannot be de-vigged with the inputs given."""


@dataclass(frozen=True)
class DevigResult:
    """Both de-vigs of one market.

    Mapping keys are outcome labels. ``k`` is defined by
    ``sum(implied ** (1/k)) == 1``. ``alpha`` is ``1/k``.
    """

    implied: dict[str, float]
    multiplicative: dict[str, float]
    power: dict[str, float]
    k: float
    alpha: float
    overround: float


def _as_odds(odds: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(odds, Mapping) or len(odds) < 2:
        raise DevigError(
            f"de-vig needs at least 2 outcomes, got {0 if not isinstance(odds, Mapping) else len(odds)}"
        )
    clean: dict[str, float] = {}
    for name, raw in odds.items():
        label = str(name).strip()
        if not label:
            raise DevigError("outcome label is empty")
        if label in clean:
            raise DevigError(f"duplicate outcome {label!r}")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise DevigError(f"decimal odds for {label!r} are not a number: {raw!r}") from exc
        if not math.isfinite(value) or value <= 1.0:
            raise DevigError(
                f"decimal odds must be finite and greater than 1, got {value} for outcome {label!r}"
            )
        clean[label] = value
    return clean


def _implied(odds: Mapping[str, float]) -> dict[str, float]:
    return {name: 1.0 / value for name, value in odds.items()}


def multiplicative_probabilities(odds: Mapping[str, float]) -> dict[str, float]:
    """Proportional de-vig: raw implied probabilities divided by their sum."""

    clean = _as_odds(odds)
    implied = _implied(clean)
    total = sum(implied.values())
    if total <= 0 or not math.isfinite(total):
        raise DevigError("implied probabilities do not have a positive finite sum")
    return {name: value / total for name, value in implied.items()}


def _power_alpha(implied: list[float]) -> float:
    """Return alpha > 0 such that sum(p ** alpha) == 1.

    The reported power parameter is k = 1/alpha, so this is the root of
    sum(p_i ** (1/k)) = 1. Bisection is used because the map is strictly
    monotone for probabilities in (0, 1): larger alpha shrinks the sum.
    """

    if any(p <= 0.0 or p >= 1.0 or not math.isfinite(p) for p in implied):
        raise DevigError("power de-vig needs each implied probability strictly between 0 and 1")

    def gap(alpha: float) -> float:
        total = 0.0
        for prob in implied:
            total += math.exp(alpha * math.log(prob))
        return total - 1.0

    total = sum(implied)
    if abs(total - 1.0) <= 1e-15:
        return 1.0

    if total > 1.0:
        lo, hi = 1.0, 2.0
        f_lo = gap(lo)
        if f_lo == 0.0:
            return lo
        while gap(hi) > 0.0:
            hi *= 2.0
            if hi > 1e6:
                raise DevigError(
                    f"power de-vig did not bracket a root (implied sum {total:.6f})"
                )
    else:
        hi = 1.0
        lo = 0.5
        while gap(lo) < 0.0:
            lo *= 0.5
            if lo < 1e-12:
                raise DevigError(
                    f"power de-vig did not bracket a root (implied sum {total:.6f})"
                )

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        value = gap(mid)
        if abs(value) < 1e-14 or (hi - lo) < 1e-14:
            return mid
        if value > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def power_probabilities(odds: Mapping[str, float]) -> tuple[dict[str, float], float]:
    """Power de-vig.

    Returns ``(fair_probabilities, k)`` where ``k`` solves
    ``sum_i implied_i ** (1/k) = 1`` and the fair probability is that term.
    """

    clean = _as_odds(odds)
    implied = _implied(clean)
    alpha = _power_alpha(list(implied.values()))
    if alpha == 0.0:
        raise DevigError("power de-vig produced a zero exponent")
    fair = {
        name: math.exp(alpha * math.log(prob))
        for name, prob in implied.items()
    }
    return fair, 1.0 / alpha


def devig_market(odds: Mapping[str, float]) -> DevigResult:
    """De-vig one market with both methods."""

    clean = _as_odds(odds)
    implied = _implied(clean)
    multiplicative = multiplicative_probabilities(clean)
    power, k = power_probabilities(clean)
    return DevigResult(
        implied=implied,
        multiplicative=multiplicative,
        power=power,
        k=k,
        alpha=1.0 / k,
        overround=sum(implied.values()) - 1.0,
    )


def closing_line_value(book_odds: float, fair_prob: float) -> float:
    """Expected return per unit stake if ``fair_prob`` is true: ``o * p - 1``."""

    try:
        odds = float(book_odds)
        prob = float(fair_prob)
    except (TypeError, ValueError) as exc:
        raise DevigError("CLV inputs must be numbers") from exc
    if not math.isfinite(odds) or odds <= 1.0:
        raise DevigError(f"book odds must be finite and greater than 1, got {odds}")
    if not math.isfinite(prob) or prob <= 0.0 or prob >= 1.0:
        raise DevigError(f"fair probability must be strictly between 0 and 1, got {prob}")
    return odds * prob - 1.0


def clv_both(
    book_odds: float,
    market_odds: Mapping[str, float],
    outcome: str,
) -> tuple[float, float]:
    """CLV under power de-vig and multiplicative de-vig, in that order."""

    label = str(outcome).strip()
    result = devig_market(market_odds)
    if label not in result.power or label not in result.multiplicative:
        known = ", ".join(sorted(result.power))
        raise DevigError(f"outcome {label!r} is not in the closing market (have {known})")
    return (
        closing_line_value(book_odds, result.power[label]),
        closing_line_value(book_odds, result.multiplicative[label]),
    )
