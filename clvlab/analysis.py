"""Join a bet log to its closing lines and build one measurement report.

Inference uses settled bets that have a complete closing market. Open bets
stay in the exposure and staking sections. Void bets are ignored by both
profit and CLV. A bet can move the bankroll without moving expected value
when its closing line is missing; the coverage list names those bets.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from clvlab.devig import DevigError, closing_line_value, devig_market
from clvlab.schema import (
    Bet,
    ClosingPrice,
    index_closings,
    load_bets,
    load_closings,
    validate_bet_rows,
    validate_closing_rows,
)
from clvlab.staking import StakeDecision, recommend_stake
from clvlab.stats import (
    MeanEstimate,
    ScoredPoint,
    SegmentSample,
    SegmentVerdict,
    evaluate_segments,
    summarize_mean,
)

SETTLED = frozenset({"win", "loss", "push"})
_ONE_X_TWO = frozenset({"home", "draw", "away"})


@dataclass(frozen=True)
class BetView:
    """A bet plus the closing-line measurement, when the market is complete."""

    bet: Bet
    clv_power: float | None
    clv_mult: float | None
    fair_power: float | None
    fair_mult: float | None
    profit: float | None
    covered: bool
    coverage_note: str


@dataclass(frozen=True)
class SeriesPoint:
    """Bankroll, expected bankroll, and drawdown after one settlement."""

    t: datetime
    bet_id: str
    segment: str
    cum_profit: float
    cum_ev_power: float
    cum_ev_mult: float
    bankroll: float
    expected_power: float
    expected_mult: float
    drawdown: float
    clv_power: float | None
    clv_mult: float | None


@dataclass(frozen=True)
class ExposurePoint:
    """Open stake after a placement or a settlement."""

    t: datetime
    bet_id: str
    kind: str
    exposure_units: float
    exposure_fraction: float
    bankroll: float


@dataclass(frozen=True)
class VarianceLesson:
    """A segment whose realized profit and closing-line EV disagree in sign."""

    segment: str
    profit: float
    ev_power: float
    ev_mult: float
    n: int


@dataclass(frozen=True)
class CoverageGap:
    """Why a non-void bet has no closing-line value."""

    bet_id: str
    match_id: str
    market: str
    outcome: str
    reason: str


@dataclass(frozen=True)
class OpenStakeRow:
    """Logged stake beside the stake the policy would have written."""

    bet_id: str
    segment: str
    book_odds: float
    logged_stake: float
    decision: StakeDecision


@dataclass(frozen=True)
class Report:
    """Everything the text summary and the HTML dashboard render."""

    views: tuple[BetView, ...]
    verdicts: tuple[SegmentVerdict, ...]
    series: tuple[SeriesPoint, ...]
    segment_series: dict[str, tuple[SeriesPoint, ...]]
    exposure: tuple[ExposurePoint, ...]
    lessons: tuple[VarianceLesson, ...]
    gaps: tuple[CoverageGap, ...]
    open_stakes: tuple[OpenStakeRow, ...]
    bankroll_start: float
    ending_bankroll: float
    peak_bankroll: float
    max_drawdown: float
    current_drawdown: float
    ending_exposure_units: float
    ending_exposure_fraction: float
    peak_exposure_fraction: float
    coverage_rate: float | None
    n_bets: int
    n_void: int
    n_eligible: int
    n_covered: int
    n_settled_measured: int
    sign_disagreements: int
    synthetic: bool
    overall_power: MeanEstimate | None
    overall_mult: MeanEstimate | None
    m_tests: int
    alpha: float


def analyze_files(
    bets_path: Path | str,
    closings_path: Path | str,
    *,
    bankroll: float = 1000.0,
    alpha: float = 0.05,
) -> Report:
    """Validate two CSVs and build a report."""

    return analyze_bets(
        load_bets(bets_path),
        load_closings(closings_path),
        bankroll=bankroll,
        alpha=alpha,
    )


def analyze_rows(
    bet_rows: Sequence[Mapping[str, str]],
    closing_rows: Sequence[Mapping[str, str]],
    *,
    bankroll: float = 1000.0,
    alpha: float = 0.05,
    row_offset: int = 2,
) -> Report:
    """Validate in-memory rows (as a CSV would store them) and build a report."""

    return analyze_bets(
        validate_bet_rows(bet_rows, row_offset=row_offset),
        validate_closing_rows(closing_rows, row_offset=row_offset),
        bankroll=bankroll,
        alpha=alpha,
    )


def analyze_bets(
    bets: Sequence[Bet],
    closings: Sequence[ClosingPrice],
    *,
    bankroll: float = 1000.0,
    alpha: float = 0.05,
) -> Report:
    """Measure CLV, run the gates, and trace bankroll, EV, exposure, and drawdown."""

    if not math.isfinite(bankroll) or bankroll <= 0.0:
        raise ValueError(f"bankroll must be finite and positive, got {bankroll}")
    markets = index_closings(closings)
    views = tuple(_score_bet(bet, markets) for bet in bets)
    verdicts = tuple(_verdicts(views, alpha=alpha))
    series, segment_series, peak, max_dd, current_dd = _series(views, bankroll)
    exposure, peak_frac = _exposure(views, bankroll)
    ending_units = sum(view.bet.stake for view in views if view.bet.status == "open")
    ending_bankroll = series[-1].bankroll if series else bankroll
    ending_frac = ending_units / ending_bankroll if ending_bankroll > 0 else math.nan
    lessons = tuple(_lessons(views))
    gaps = tuple(
        CoverageGap(
            bet_id=view.bet.bet_id,
            match_id=view.bet.match_id,
            market=view.bet.market,
            outcome=view.bet.outcome_label,
            reason=view.coverage_note,
        )
        for view in views
        if view.bet.status != "void" and not view.covered
    )
    eligible = [view for view in views if view.bet.status != "void"]
    covered = [view for view in eligible if view.covered]
    measured = [view for view in views if _measured(view)]
    synthetic = bool(views) and all(
        "synthetic" in view.bet.data_note.casefold() and view.bet.data_note.strip()
        for view in views
    )
    overall_power = _overall(measured, power=True)
    overall_mult = _overall(measured, power=False)
    disagreements = sum(
        1
        for view in measured
        if view.clv_power is not None
        and view.clv_mult is not None
        and view.clv_power * view.clv_mult < 0.0
    )
    open_stakes = tuple(
        _open_stakes(
            views,
            verdicts,
            bankroll=ending_bankroll,
            peak_bankroll=peak,
        )
    )
    return Report(
        views=views,
        verdicts=verdicts,
        series=series,
        segment_series=segment_series,
        exposure=exposure,
        lessons=lessons,
        gaps=gaps,
        open_stakes=open_stakes,
        bankroll_start=bankroll,
        ending_bankroll=ending_bankroll,
        peak_bankroll=peak,
        max_drawdown=max_dd,
        current_drawdown=current_dd,
        ending_exposure_units=ending_units,
        ending_exposure_fraction=ending_frac,
        peak_exposure_fraction=peak_frac,
        coverage_rate=(len(covered) / len(eligible)) if eligible else None,
        n_bets=len(views),
        n_void=sum(1 for view in views if view.bet.status == "void"),
        n_eligible=len(eligible),
        n_covered=len(covered),
        n_settled_measured=len(measured),
        sign_disagreements=disagreements,
        synthetic=synthetic,
        overall_power=overall_power,
        overall_mult=overall_mult,
        m_tests=len(verdicts),
        alpha=alpha,
    )


def _score_bet(
    bet: Bet,
    markets: Mapping[tuple[str, str], Mapping[str, ClosingPrice]],
) -> BetView:
    profit = _profit(bet)
    prices = markets.get((bet.match_id, bet.market_key), {})
    ok, note, odds = _complete_market(bet, prices)
    if not ok or odds is None:
        return BetView(
            bet=bet,
            clv_power=None,
            clv_mult=None,
            fair_power=None,
            fair_mult=None,
            profit=profit,
            covered=False,
            coverage_note=note,
        )
    try:
        devigged = devig_market(odds)
        fair_power = devigged.power[bet.outcome]
        fair_mult = devigged.multiplicative[bet.outcome]
        clv_power = closing_line_value(bet.book_odds, fair_power)
        clv_mult = closing_line_value(bet.book_odds, fair_mult)
    except DevigError as exc:
        return BetView(
            bet=bet,
            clv_power=None,
            clv_mult=None,
            fair_power=None,
            fair_mult=None,
            profit=profit,
            covered=False,
            coverage_note=str(exc),
        )
    return BetView(
        bet=bet,
        clv_power=clv_power,
        clv_mult=clv_mult,
        fair_power=fair_power,
        fair_mult=fair_mult,
        profit=profit,
        covered=True,
        coverage_note="",
    )


def _complete_market(
    bet: Bet,
    prices: Mapping[str, ClosingPrice],
) -> tuple[bool, str, dict[str, float] | None]:
    if not prices:
        return False, "no closing snapshot for this match and market", None
    for price in prices.values():
        if price.kickoff != bet.kickoff:
            return False, "closing kickoff does not match the bet kickoff", None
        if price.family != bet.family:
            return False, "closing market family does not match the bet", None
    have = set(prices)
    if bet.family == "1x2":
        missing = sorted(_ONE_X_TWO - have)
        extra = sorted(have - _ONE_X_TWO)
        if missing:
            return False, f"1x2 closing market is missing {', '.join(missing)}", None
        if extra:
            return False, f"1x2 closing market has unexpected outcome {', '.join(extra)}", None
    elif len(prices) != 2:
        return False, f"two-way closing market has {len(prices)} outcomes, expected 2", None
    if bet.outcome not in prices:
        return False, "bet outcome is not in the closing market", None
    return True, "", {name: price.closing_odds for name, price in prices.items()}


def _profit(bet: Bet) -> float | None:
    if bet.status == "win":
        return bet.stake * (bet.book_odds - 1.0)
    if bet.status == "loss":
        return -bet.stake
    if bet.status == "push":
        return 0.0
    return None


def _measured(view: BetView) -> bool:
    return (
        view.bet.status in SETTLED
        and view.clv_power is not None
        and view.clv_mult is not None
    )


def _verdicts(views: Sequence[BetView], *, alpha: float) -> list[SegmentVerdict]:
    grouped: dict[str, list[BetView]] = defaultdict(list)
    first: dict[str, tuple[datetime, str]] = {}
    for view in views:
        grouped[view.bet.segment].append(view)
        key = (view.bet.placed_at, view.bet.bet_id)
        prior = first.get(view.bet.segment)
        if prior is None or key < prior:
            first[view.bet.segment] = key
    samples: list[SegmentSample] = []
    for segment in sorted(first, key=lambda name: (first[name], name)):
        points = []
        for view in grouped[segment]:
            if not _measured(view):
                continue
            assert view.clv_power is not None and view.clv_mult is not None
            points.append(
                ScoredPoint(
                    bet_id=view.bet.bet_id,
                    placed_at=view.bet.placed_at,
                    match_id=view.bet.match_id,
                    clv_power=view.clv_power,
                    clv_mult=view.clv_mult,
                )
            )
        samples.append(SegmentSample(segment=segment, points=tuple(points)))
    return evaluate_segments(samples, alpha=alpha)


def _series(
    views: Sequence[BetView],
    bankroll: float,
) -> tuple[tuple[SeriesPoint, ...], dict[str, tuple[SeriesPoint, ...]], float, float, float]:
    settled = [view for view in views if view.profit is not None]
    if not views:
        return (), {}, bankroll, 0.0, 0.0
    anchor_time = min(view.bet.placed_at for view in views)
    overall: list[SeriesPoint] = [
        SeriesPoint(
            t=anchor_time,
            bet_id="start",
            segment="",
            cum_profit=0.0,
            cum_ev_power=0.0,
            cum_ev_mult=0.0,
            bankroll=bankroll,
            expected_power=bankroll,
            expected_mult=bankroll,
            drawdown=0.0,
            clv_power=None,
            clv_mult=None,
        )
    ]
    cum_profit = 0.0
    cum_ev_power = 0.0
    cum_ev_mult = 0.0
    peak = bankroll
    max_dd = 0.0
    for view in sorted(settled, key=lambda item: (item.bet.kickoff, item.bet.bet_id)):
        assert view.profit is not None
        cum_profit += view.profit
        if view.clv_power is not None and view.clv_mult is not None:
            cum_ev_power += view.bet.stake * view.clv_power
            cum_ev_mult += view.bet.stake * view.clv_mult
        level = bankroll + cum_profit
        peak = max(peak, level)
        drawdown = (peak - level) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, drawdown)
        overall.append(
            SeriesPoint(
                t=view.bet.kickoff,
                bet_id=view.bet.bet_id,
                segment=view.bet.segment,
                cum_profit=cum_profit,
                cum_ev_power=cum_ev_power,
                cum_ev_mult=cum_ev_mult,
                bankroll=level,
                expected_power=bankroll + cum_ev_power,
                expected_mult=bankroll + cum_ev_mult,
                drawdown=drawdown,
                clv_power=view.clv_power,
                clv_mult=view.clv_mult,
            )
        )
    current = overall[-1].drawdown
    by_segment: dict[str, tuple[SeriesPoint, ...]] = {}
    segments = {view.bet.segment for view in views}
    for segment in segments:
        by_segment[segment] = _segment_series(
            [view for view in settled if view.bet.segment == segment],
            anchor=min(
                (view.bet.placed_at for view in views if view.bet.segment == segment),
                default=anchor_time,
            ),
        )
    return tuple(overall), by_segment, peak, max_dd, current


def _segment_series(settled: Sequence[BetView], *, anchor: datetime) -> tuple[SeriesPoint, ...]:
    """Segment profit and segment EV, both starting at zero."""

    points = [
        SeriesPoint(
            t=anchor,
            bet_id="start",
            segment=settled[0].bet.segment if settled else "",
            cum_profit=0.0,
            cum_ev_power=0.0,
            cum_ev_mult=0.0,
            bankroll=0.0,
            expected_power=0.0,
            expected_mult=0.0,
            drawdown=0.0,
            clv_power=None,
            clv_mult=None,
        )
    ]
    cum_profit = 0.0
    cum_ev_power = 0.0
    cum_ev_mult = 0.0
    peak = 0.0
    for view in sorted(settled, key=lambda item: (item.bet.kickoff, item.bet.bet_id)):
        assert view.profit is not None
        cum_profit += view.profit
        if view.clv_power is not None and view.clv_mult is not None:
            cum_ev_power += view.bet.stake * view.clv_power
            cum_ev_mult += view.bet.stake * view.clv_mult
        peak = max(peak, cum_profit)
        drawdown = (peak - cum_profit) / peak if peak > 0 else 0.0
        points.append(
            SeriesPoint(
                t=view.bet.kickoff,
                bet_id=view.bet.bet_id,
                segment=view.bet.segment,
                cum_profit=cum_profit,
                cum_ev_power=cum_ev_power,
                cum_ev_mult=cum_ev_mult,
                bankroll=cum_profit,
                expected_power=cum_ev_power,
                expected_mult=cum_ev_mult,
                drawdown=drawdown,
                clv_power=view.clv_power,
                clv_mult=view.clv_mult,
            )
        )
    return tuple(points)


def _exposure(
    views: Sequence[BetView],
    bankroll: float,
) -> tuple[tuple[ExposurePoint, ...], float]:
    events: list[tuple[datetime, int, str, str, BetView]] = []
    for view in views:
        if view.bet.status == "void":
            continue
        events.append((view.bet.placed_at, 0, view.bet.bet_id, "place", view))
        if view.bet.status != "open":
            events.append((view.bet.kickoff, 1, view.bet.bet_id, "settle", view))
    events.sort()
    level = bankroll
    exposure = 0.0
    points: list[ExposurePoint] = []
    peak_frac = 0.0
    for t, _order, bet_id, kind, view in events:
        if kind == "place":
            exposure += view.bet.stake
        else:
            exposure -= view.bet.stake
            if abs(exposure) < 1e-9:
                exposure = 0.0
            if view.profit is not None:
                level += view.profit
        fraction = exposure / level if level > 0 else math.nan
        if math.isfinite(fraction):
            peak_frac = max(peak_frac, fraction)
        points.append(
            ExposurePoint(
                t=t,
                bet_id=bet_id,
                kind=kind,
                exposure_units=exposure,
                exposure_fraction=fraction,
                bankroll=level,
            )
        )
    return tuple(points), peak_frac


def _lessons(views: Sequence[BetView]) -> list[VarianceLesson]:
    grouped: dict[str, list[BetView]] = defaultdict(list)
    for view in views:
        grouped[view.bet.segment].append(view)
    lessons: list[VarianceLesson] = []
    for segment, members in grouped.items():
        settled = [view for view in members if view.profit is not None]
        if not settled:
            continue
        if any(view.clv_power is None or view.clv_mult is None for view in settled):
            continue
        profit = sum(view.profit or 0.0 for view in settled)
        ev_power = sum((view.clv_power or 0.0) * view.bet.stake for view in settled)
        ev_mult = sum((view.clv_mult or 0.0) * view.bet.stake for view in settled)
        if profit > 0.0 and ev_power < 0.0 and ev_mult < 0.0:
            lessons.append(
                VarianceLesson(
                    segment=segment,
                    profit=profit,
                    ev_power=ev_power,
                    ev_mult=ev_mult,
                    n=len(settled),
                )
            )
    lessons.sort(key=lambda lesson: lesson.segment)
    return lessons


def _overall(measured: Sequence[BetView], *, power: bool) -> MeanEstimate | None:
    if len(measured) < 2:
        return None
    values = [view.clv_power if power else view.clv_mult for view in measured]
    assert all(value is not None for value in values)
    return summarize_mean(
        [float(value) for value in values if value is not None],
        [view.bet.match_id for view in measured],
    )


def _open_stakes(
    views: Sequence[BetView],
    verdicts: Sequence[SegmentVerdict],
    *,
    bankroll: float,
    peak_bankroll: float,
) -> list[OpenStakeRow]:
    if bankroll <= 0.0 or peak_bankroll <= 0.0:
        return []
    proven = {verdict.segment: verdict.proven for verdict in verdicts}
    pending = [view for view in views if view.bet.status == "open"]
    pending.sort(key=lambda view: (view.bet.placed_at, view.bet.bet_id))
    # Size the open bets as a fresh book: exposure starts at zero and accumulates
    # policy stakes, so a logged stake that already breached the cap is not
    # treated as room that has been used up.
    exposure = 0.0
    rows: list[OpenStakeRow] = []
    safe_peak = max(peak_bankroll, bankroll)
    for view in pending:
        if view.bet.model_prob is not None:
            fair: float | None = view.bet.model_prob
            source = "model"
        elif view.fair_power is not None and view.fair_mult is not None:
            fair = min(view.fair_power, view.fair_mult)
            source = "closing_hindsight"
        else:
            fair = None
            source = "unavailable"
        decision = recommend_stake(
            bankroll=bankroll,
            decimal_odds=view.bet.book_odds,
            fair_prob=fair,
            proven=proven.get(view.bet.segment, False),
            open_exposure_units=exposure,
            peak_bankroll=safe_peak,
            probability_source=source,
        )
        rows.append(
            OpenStakeRow(
                bet_id=view.bet.bet_id,
                segment=view.bet.segment,
                book_odds=view.bet.book_odds,
                logged_stake=view.bet.stake,
                decision=decision,
            )
        )
        exposure += decision.stake_units
    return rows
