"""Power de-vig, multiplicative de-vig, and closing line value."""

from __future__ import annotations

import math

import pytest

from clvlab.devig import (
    DevigError,
    closing_line_value,
    clv_both,
    devig_market,
    multiplicative_probabilities,
    power_probabilities,
)


def test_symmetric_market_is_even_under_both_methods() -> None:
    result = devig_market({"home": 1.91, "away": 1.91})
    assert result.power["home"] == pytest.approx(0.5)
    assert result.power["away"] == pytest.approx(0.5)
    assert result.multiplicative["home"] == pytest.approx(0.5)
    assert result.overround > 0
    assert result.k < 1
    assert result.alpha > 1


def test_no_overround_uses_exponent_one() -> None:
    result = devig_market({"home": 2.0, "away": 2.0})
    assert result.k == pytest.approx(1.0)
    assert result.overround == pytest.approx(0.0)
    assert result.power["home"] == pytest.approx(0.5)


def test_underround_pushes_k_above_one() -> None:
    result = devig_market({"home": 2.2, "away": 2.2})
    assert result.overround < 0
    assert result.k > 1
    assert result.power["home"] == pytest.approx(0.5)
    assert sum(result.power.values()) == pytest.approx(1.0)


def test_power_probabilities_match_the_defining_exponent() -> None:
    odds = {"home": 2.0, "away": 1.8, "draw": 4.2}
    probs, k = power_probabilities(odds)
    alpha = 1.0 / k
    for name, price in odds.items():
        assert probs[name] == pytest.approx((1.0 / price) ** alpha)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-8)


def test_three_way_power_loads_more_on_the_favorite_than_multiplicative() -> None:
    result = devig_market({"home": 1.50, "draw": 4.50, "away": 6.00})
    assert result.power["home"] == pytest.approx(0.649581, abs=1e-4)
    assert result.power["draw"] == pytest.approx(0.201818, abs=1e-4)
    assert result.power["away"] == pytest.approx(0.148601, abs=1e-4)
    assert result.multiplicative["home"] == pytest.approx(0.631579, abs=1e-4)
    assert result.power["home"] > result.multiplicative["home"]
    assert result.power["away"] < result.multiplicative["away"]
    assert sum(result.multiplicative.values()) == pytest.approx(1.0)
    assert result.k == pytest.approx(0.939821, abs=1e-4)


def test_multiplicative_devig_is_the_normalized_implied_probability() -> None:
    odds = {"home": 1.90, "draw": 3.40, "away": 4.20}
    implied = {name: 1.0 / price for name, price in odds.items()}
    total = sum(implied.values())
    fair = multiplicative_probabilities(odds)
    for name in odds:
        assert fair[name] == pytest.approx(implied[name] / total)


def test_heavy_favorite_still_sums_to_one() -> None:
    result = devig_market({"fav": 1.02, "dog": 12.0})
    assert sum(result.power.values()) == pytest.approx(1.0, abs=1e-8)
    assert sum(result.multiplicative.values()) == pytest.approx(1.0)
    assert 0.0 < result.power["dog"] < result.power["fav"] < 1.0


def test_closing_line_value_is_odds_times_probability_minus_one() -> None:
    assert closing_line_value(2.10, 0.50) == pytest.approx(0.05)
    assert closing_line_value(1.80, 0.52) == pytest.approx(1.80 * 0.52 - 1.0)


def test_clv_both_can_disagree_on_sign() -> None:
    market = {"home": 1.50, "draw": 4.50, "away": 6.00}
    power, mult = clv_both(1.55, market, "home")
    assert power > 0
    assert mult < 0


def test_devig_rejects_bad_markets() -> None:
    with pytest.raises(DevigError, match="at least 2"):
        devig_market({"only": 1.8})
    with pytest.raises(DevigError, match="greater than 1"):
        devig_market({"home": 1.0, "away": 2.2})
    with pytest.raises(DevigError, match="greater than 1"):
        devig_market({"home": -2.0, "away": 1.8})
    with pytest.raises(DevigError, match="finite"):
        devig_market({"home": math.nan, "away": 1.8})
    with pytest.raises(DevigError, match="not in the closing market"):
        clv_both(1.9, {"home": 1.9, "away": 1.9}, "draw")


def test_clv_rejects_probabilities_outside_the_unit_interval() -> None:
    with pytest.raises(DevigError, match="between 0 and 1"):
        closing_line_value(2.0, 0.0)
    with pytest.raises(DevigError, match="between 0 and 1"):
        closing_line_value(2.0, 1.0)
