"""Cluster intervals, multiplicity control, and the promotion gates."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from clvlab.stats import (
    ScoredPoint,
    SegmentSample,
    benjamini_hochberg,
    bonferroni_alpha,
    chronological_split,
    confidence_interval,
    evaluate_segments,
    student_t_cdf,
    student_t_ppf,
    summarize_mean,
    two_sided_t_p,
)

_T95 = {
    1: 12.7062047364,
    2: 4.30265272975,
    5: 2.57058183661,
    10: 2.22813885199,
    30: 2.04227245630,
    60: 2.00029782196,
}


def _point(index: int, clv_power: float, clv_mult: float | None = None, match: str | None = None) -> ScoredPoint:
    return ScoredPoint(
        bet_id=f"B{index:04d}",
        placed_at=datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index),
        match_id=match or f"M{index:04d}",
        clv_power=clv_power,
        clv_mult=clv_power if clv_mult is None else clv_mult,
    )


def _sample(name: str, points: list[ScoredPoint]) -> SegmentSample:
    return SegmentSample(segment=name, points=tuple(points))


def test_student_t_quantiles_match_published_values() -> None:
    for df, expected in _T95.items():
        assert student_t_ppf(0.975, df) == pytest.approx(expected, abs=1e-5)
        assert student_t_cdf(expected, df) == pytest.approx(0.975, abs=1e-5)
    assert student_t_cdf(0.0, 10) == pytest.approx(0.5)
    assert student_t_ppf(0.975, 1_000_000) == pytest.approx(1.959964, abs=1e-4)
    assert student_t_ppf(0.995, 10) == pytest.approx(3.169273, abs=1e-4)


def test_singleton_clusters_match_the_iid_standard_error() -> None:
    values = [0.02, -0.01, 0.04, 0.015, -0.005]
    estimate = summarize_mean(values, [str(i) for i in range(len(values))])
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    assert estimate.method == "cluster"
    assert estimate.mean == pytest.approx(mean)
    assert estimate.std_error == pytest.approx(math.sqrt(variance / len(values)))
    assert estimate.df == len(values) - 1


def test_two_cluster_standard_error_follows_the_score_formula() -> None:
    values = [0.10, 0.20, -0.05]
    clusters = ["A", "A", "B"]
    estimate = summarize_mean(values, clusters)
    mean = sum(values) / 3
    scores = [
        (0.10 - mean) + (0.20 - mean),
        (-0.05 - mean),
    ]
    variance = (2 / 1) * sum(score ** 2 for score in scores) / 9
    assert estimate.n_clusters == 2
    assert estimate.df == 1
    assert estimate.std_error == pytest.approx(math.sqrt(variance))
    interval = confidence_interval(estimate)
    assert interval is not None
    critical = student_t_ppf(0.975, 1)
    assert interval[0] == pytest.approx(estimate.mean - critical * estimate.std_error)


def test_one_cluster_falls_back_to_iid_and_says_so() -> None:
    estimate = summarize_mean([0.01, 0.03, -0.02], ["same", "same", "same"])
    assert estimate.method == "iid"
    assert estimate.df == 2


def test_single_observation_has_no_interval() -> None:
    estimate = summarize_mean([0.04], ["only"])
    assert estimate.method == "undefined"
    assert confidence_interval(estimate) is None


def test_constant_series_has_a_zero_width_interval() -> None:
    estimate = summarize_mean([0.02, 0.02, 0.02, 0.02], list("abcd"))
    interval = confidence_interval(estimate)
    assert estimate.std_error == pytest.approx(0.0)
    assert interval == pytest.approx((0.02, 0.02))


def test_bonferroni_divides_alpha_by_the_number_of_tests() -> None:
    assert bonferroni_alpha(0.05, 1) == pytest.approx(0.05)
    assert bonferroni_alpha(0.05, 6) == pytest.approx(0.05 / 6)
    with pytest.raises(ValueError, match="at least one"):
        bonferroni_alpha(0.05, 0)


def test_bonferroni_interval_can_cover_zero_when_the_ordinary_interval_does_not() -> None:
    values = [0.10] * 40 + [-0.06] * 40
    estimate = summarize_mean(values, [str(i) for i in range(len(values))])
    ordinary = confidence_interval(estimate, 0.05)
    adjusted = confidence_interval(estimate, bonferroni_alpha(0.05, 20))
    assert ordinary is not None and adjusted is not None
    assert ordinary[0] > 0
    assert adjusted[0] <= 0


def test_benjamini_hochberg_rejects_through_the_largest_passing_rank() -> None:
    result = benjamini_hochberg([0.01, 0.04, 0.20], alpha=0.05)
    assert result.rejected == (True, False, False)
    # The largest rank passes, so the middle p-value is rejected with it
    # even though it misses its own threshold: sorted 0.01, 0.04, 0.045.
    pulled = benjamini_hochberg([0.04, 0.045, 0.01], alpha=0.05)
    assert pulled.rejected == (True, True, True)
    assert all(q <= 0.05 for q in pulled.q_values)


def test_benjamini_hochberg_q_values_are_monotone_in_rank() -> None:
    p_values = [0.04, 0.01, 0.20]
    result = benjamini_hochberg(p_values, alpha=0.05)
    order = sorted(range(3), key=lambda i: p_values[i])
    ranked_q = [result.q_values[i] for i in order]
    assert ranked_q == sorted(ranked_q)


def test_two_sided_p_value_is_one_when_the_mean_is_zero_with_no_error() -> None:
    assert two_sided_t_p(0.0, 0.0, df=10) == 1.0
    assert two_sided_t_p(0.02, 0.0, df=10) == 0.0


def test_chronological_split_uses_time_not_input_order() -> None:
    points = [_point(i, 0.01) for i in range(10)]
    train, holdout = chronological_split(list(reversed(points)), 0.70)
    assert [point.bet_id for point in train] == [f"B{i:04d}" for i in range(7)]
    assert [point.bet_id for point in holdout] == [f"B{i:04d}" for i in range(7, 10)]
    assert len(chronological_split([_point(i, 0.01) for i in range(100)])[0]) == 70


def test_candidate_requires_training_size_both_methods_and_holdout() -> None:
    good = [_point(i, 0.04) for i in range(50)]
    verdict = evaluate_segments([_sample("edge", good)])[0]
    assert verdict.n_train == 35
    assert verdict.n_holdout == 15
    assert verdict.candidate
    assert not verdict.proven

    short = evaluate_segments([_sample("edge", [_point(i, 0.04) for i in range(40)])])[0]
    assert short.n_train == 28
    assert not short.candidate
    assert any("training sample is 28" in note for note in short.notes)

    faded = [_point(i, 0.05) for i in range(35)] + [_point(i, -0.04) for i in range(35, 50)]
    holdout_fail = evaluate_segments([_sample("edge", faded)])[0]
    assert holdout_fail.train_lower_power is not None and holdout_fail.train_lower_power > 0
    assert holdout_fail.holdout_mean_power is not None and holdout_fail.holdout_mean_power < 0
    assert not holdout_fail.candidate
    assert any("holdout mean" in note for note in holdout_fail.notes)

    one_method = [_point(i, 0.05, clv_mult=-0.02) for i in range(50)]
    method_fail = evaluate_segments([_sample("edge", one_method)])[0]
    assert method_fail.train_lower_power is not None and method_fail.train_lower_power > 0
    assert method_fail.train_lower_mult is not None and method_fail.train_lower_mult <= 0
    assert not method_fail.candidate

    split_holdout = [_point(i, 0.05) for i in range(35)] + [
        _point(i, 0.04, clv_mult=-0.03) for i in range(35, 50)
    ]
    holdout_method = evaluate_segments([_sample("edge", split_holdout)])[0]
    assert holdout_method.holdout_mean_power is not None and holdout_method.holdout_mean_power > 0
    assert holdout_method.holdout_mean_mult is not None and holdout_method.holdout_mean_mult < 0
    assert not holdout_method.candidate


def test_input_order_does_not_change_the_candidate_decision() -> None:
    points = [_point(i, 0.05) for i in range(35)] + [_point(i, -0.04) for i in range(35, 50)]
    forward = evaluate_segments([_sample("edge", points)])[0]
    backward = evaluate_segments([_sample("edge", list(reversed(points)))])[0]
    assert forward.candidate == backward.candidate
    assert forward.holdout_mean_power == pytest.approx(backward.holdout_mean_power)


def test_proven_gate_needs_one_hundred_bets_and_both_intervals() -> None:
    proven = evaluate_segments([_sample("edge", [_point(i, 0.03) for i in range(100)])])[0]
    assert proven.proven
    assert proven.candidate
    assert proven.ci95_low_power is not None and proven.ci95_low_power > 0
    assert proven.ci95_low_mult is not None and proven.ci95_low_mult > 0

    almost = evaluate_segments([_sample("edge", [_point(i, 0.03) for i in range(99)])])[0]
    assert almost.candidate
    assert not almost.proven
    assert any("needs 100" in note for note in almost.notes)

    one_sided = evaluate_segments(
        [_sample("edge", [_point(i, 0.03, clv_mult=-0.01) for i in range(120)])]
    )[0]
    assert not one_sided.proven
    assert any("multiplicative 95%" in note for note in one_sided.notes)


def test_empty_segments_count_toward_bonferroni_m() -> None:
    # Mean +2% with enough noise that the ordinary training interval clears zero
    # and the m=20 Bonferroni interval does not.
    noisy = [_point(i, 0.075 if i % 2 == 0 else -0.035) for i in range(80)]
    alone = evaluate_segments([_sample("edge", noisy)])[0]
    crowded = evaluate_segments([_sample("edge", noisy), *[_sample(f"empty-{i}", []) for i in range(19)]])
    edge = next(verdict for verdict in crowded if verdict.segment == "edge")
    assert alone.candidate
    assert alone.train_lower_power is not None and alone.train_lower_power > 0
    assert edge.train_lower_power is not None and edge.train_lower_power <= 0
    assert not edge.candidate
