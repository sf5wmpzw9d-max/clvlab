"""Deterministic synthetic bet log used by the README, the tests, and the demo.

Nothing in this module is a real price, a real match, or a real staking record.
Every row is tagged ``synthetic example``. The season is constructed so that
one segment finishes in profit while both de-vigged closing lines say the
prices were bad, and so that the candidate screen, the proven gate, the
drawdown alert, and the exposure cap each have something to say.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

from clvlab.analysis import analyze_rows
from clvlab.devig import devig_market

DATA_NOTE = "synthetic example"
BET_COLUMNS = (
    "bet_id",
    "segment",
    "match_id",
    "market",
    "outcome",
    "kickoff",
    "placed_at",
    "book_odds",
    "stake",
    "status",
    "data_note",
)
CLOSING_COLUMNS = (
    "match_id",
    "market",
    "outcome",
    "kickoff",
    "closing_odds",
    "data_note",
)


def build_synthetic_rows() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return bet rows and closing rows. Raises if the designed story fails."""

    book = _Book()
    _add_big_noise(book)
    _add_square(book)
    _add_overfit(book)
    _add_model(book)
    _add_proven(book)
    _add_thin(book)
    _add_devig_split(book)
    _add_open(book)
    bets, closings = book.rows()
    _assert_story(bets, closings)
    return bets, closings


def write_synthetic(out_dir: Path | str) -> tuple[Path, Path]:
    """Write ``synthetic_bets.csv`` and ``synthetic_closings.csv``."""

    bets, closings = build_synthetic_rows()
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    bet_path = directory / "synthetic_bets.csv"
    closing_path = directory / "synthetic_closings.csv"
    _write_csv(bet_path, bets, BET_COLUMNS)
    _write_csv(closing_path, closings, CLOSING_COLUMNS)
    return bet_path, closing_path


class _Book:
    def __init__(self) -> None:
        self.now = datetime(2024, 8, 1, 12, 0, tzinfo=timezone.utc)
        self.bets: list[dict[str, str]] = []
        self.closings: list[dict[str, str]] = []
        self._closing_keys: set[tuple[str, str, str]] = set()
        self._match_n = 0
        self._bet_n = 0

    def advance(self, hours: float) -> None:
        self.now += timedelta(hours=hours)

    def match_id(self) -> str:
        self._match_n += 1
        return f"M{self._match_n:04d}"

    def add_closings(
        self,
        match_id: str,
        market: str,
        kickoff: datetime,
        odds_by_outcome: Mapping[str, float],
    ) -> None:
        for outcome, odds in odds_by_outcome.items():
            key = (match_id, market, outcome)
            if key in self._closing_keys:
                continue
            self._closing_keys.add(key)
            self.closings.append(
                {
                    "match_id": match_id,
                    "market": market,
                    "outcome": outcome,
                    "kickoff": _iso(kickoff),
                    "closing_odds": _num(odds),
                    "data_note": DATA_NOTE,
                }
            )

    def add_bet(
        self,
        *,
        segment: str,
        match_id: str,
        market: str,
        outcome: str,
        kickoff: datetime,
        placed_at: datetime,
        book_odds: float,
        stake: float,
        status: str,
    ) -> None:
        self._bet_n += 1
        self.bets.append(
            {
                "bet_id": f"B{self._bet_n:04d}",
                "segment": segment,
                "match_id": match_id,
                "market": market,
                "outcome": outcome,
                "kickoff": _iso(kickoff),
                "placed_at": _iso(placed_at),
                "book_odds": _num(book_odds),
                "stake": _num(stake),
                "status": status,
                "data_note": DATA_NOTE,
            }
        )

    def rows(self) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        return list(self.bets), list(self.closings)


def _add_big_noise(book: _Book) -> None:
    """110 even-money bets with mean CLV at zero, opened by a losing streak.

    The first 30 lose one at a time and dig a drawdown through 25%. The next
    16 are placed together, which pushes open exposure through 10% of the
    bankroll that remains. Closing prices are symmetric, so both de-vigs agree.
    """

    for index in range(30):
        placed = book.now
        kickoff = placed + timedelta(hours=5)
        _symmetric_bet(
            book,
            segment="big_noise",
            placed=placed,
            kickoff=kickoff,
            stake=10,
            status="loss",
            target=0.03 if index % 2 == 0 else -0.03,
        )
        book.advance(8)

    placed = book.now
    kickoff = placed + timedelta(hours=40)
    for offset in range(16):
        index = 30 + offset
        _symmetric_bet(
            book,
            segment="big_noise",
            placed=placed,
            kickoff=kickoff,
            stake=10,
            status="push",
            target=0.03 if index % 2 == 0 else -0.03,
        )
    book.now = kickoff + timedelta(hours=6)

    for offset in range(64):
        index = 46 + offset
        placed = book.now
        kickoff = placed + timedelta(hours=18)
        _symmetric_bet(
            book,
            segment="big_noise",
            placed=placed,
            kickoff=kickoff,
            stake=10,
            status="win" if index % 2 == 0 else "loss",
            target=0.03 if index % 2 == 0 else -0.03,
        )
        book.advance(12)


def _add_square(book: _Book) -> None:
    """Underdogs priced worse than the close, with a lucky even win/loss split.

    Decimal odds stay above 2, so splitting wins and losses still books a
    profit. Every CLV in the segment is negative under both de-vigs, so the
    profit is variance.
    """

    for index in range(48):
        probability = 0.36 + (index % 5) * 0.008
        margin = 0.045
        closing = {
            "home": 1.0 / ((1.0 - probability) * (1.0 + margin)),
            "away": 1.0 / (probability * (1.0 + margin)),
        }
        book_odds = _price_ceiling(closing, "away", -0.03)
        if book_odds <= 2.0:
            raise RuntimeError(f"square odds {book_odds} are not above 2")
        placed = book.now
        kickoff = placed + timedelta(hours=20)
        match = book.match_id()
        book.add_closings(match, "ml", kickoff, closing)
        book.add_bet(
            segment="square_longshot",
            match_id=match,
            market="ml",
            outcome="away",
            kickoff=kickoff,
            placed_at=placed,
            book_odds=book_odds,
            stake=10,
            status="win" if index % 2 == 0 else "loss",
        )
        book.advance(10)


def _add_overfit(book: _Book) -> None:
    """Positive CLV in the training window, negative CLV in the holdout."""

    for index in range(50):
        probability = 0.47 + (index % 4) * 0.015
        _banded_bet(
            book,
            segment="overfit_angle",
            probability=probability,
            floor=0.03 if index < 35 else None,
            ceiling=None if index < 35 else -0.03,
            stake=5,
            status="win" if index % 2 == 0 else "loss",
        )


def _add_model(book: _Book) -> None:
    """Small positive CLV, enough training bets to be a candidate, not 100 yet."""

    for index in range(72):
        probability = 0.44 + (index % 6) * 0.02
        _banded_bet(
            book,
            segment="model_a",
            probability=probability,
            floor=0.025,
            stake=5,
            status="win" if index % 2 == 0 else "loss",
        )


def _add_proven(book: _Book) -> None:
    """120 settled bets with CLV bounded above zero under both de-vigs.

    Bets are paired on a match (moneyline and total) so the cluster-robust
    interval has something to cluster.
    """

    for index in range(60):
        placed = book.now
        kickoff = placed + timedelta(hours=22)
        match = book.match_id()
        home_p = 0.47 + (index % 5) * 0.012
        _paired_market(
            book,
            segment="proven_model",
            match_id=match,
            placed=placed,
            kickoff=kickoff,
            home_p=home_p,
            floor=0.015,
            stake=5,
            status="win" if index % 2 == 0 else "loss",
        )
        book.advance(9)


def _add_thin(book: _Book) -> None:
    """Too few training bets, plus one missing close and one void."""

    for index in range(24):
        probability = 0.48 + (index % 3) * 0.02
        _banded_bet(
            book,
            segment="thin_hook",
            probability=probability,
            floor=0.02,
            stake=5,
            status="win" if index % 2 == 0 else "loss",
        )
    placed = book.now
    kickoff = placed + timedelta(hours=20)
    book.add_bet(
        segment="thin_hook",
        match_id=book.match_id(),
        market="ml",
        outcome="home",
        kickoff=kickoff,
        placed_at=placed,
        book_odds=1.95,
        stake=5,
        status="win",
    )
    book.advance(8)
    placed = book.now
    kickoff = placed + timedelta(hours=20)
    match = book.match_id()
    closing = {"home": 1.91, "away": 1.91}
    book.add_closings(match, "ml", kickoff, closing)
    book.add_bet(
        segment="thin_hook",
        match_id=match,
        market="ml",
        outcome="home",
        kickoff=kickoff,
        placed_at=placed,
        book_odds=1.95,
        stake=5,
        status="void",
    )
    book.advance(8)


def _add_devig_split(book: _Book) -> None:
    """Three-way longshots where power and multiplicative CLV have opposite signs."""

    found = 0
    specs = (
        (0.72, 0.18, 0.10, 0.06),
        (0.75, 0.15, 0.10, 0.07),
        (0.78, 0.14, 0.08, 0.08),
        (0.80, 0.13, 0.07, 0.08),
        (0.83, 0.11, 0.06, 0.09),
        (0.86, 0.09, 0.05, 0.10),
    )
    for home, draw, away, margin in specs:
        closing = {
            "home": 1.0 / (home * (1.0 + margin)),
            "draw": 1.0 / (draw * (1.0 + margin)),
            "away": 1.0 / (away * (1.0 + margin)),
        }
        priced = _split_price(closing)
        if priced is None:
            continue
        outcome, book_odds = priced
        placed = book.now
        kickoff = placed + timedelta(hours=24)
        match = book.match_id()
        book.add_closings(match, "1x2", kickoff, closing)
        book.add_bet(
            segment="devig_split",
            match_id=match,
            market="1x2",
            outcome=outcome,
            kickoff=kickoff,
            placed_at=placed,
            book_odds=book_odds,
            stake=1,
            status="loss",
        )
        book.advance(12)
        found += 1
    if found < 3:
        raise RuntimeError(f"devig split produced only {found} bets")


def _add_open(book: _Book) -> None:
    """Open bets with logged stakes the policy should refuse to copy."""

    for segment, probability in (("model_a", 0.48), ("proven_model", 0.51)):
        for _copy in range(2):
            closing = _two_way(probability, 0.04)
            book_odds = _price_floor(closing, "home", 0.02)
            placed = book.now
            kickoff = placed + timedelta(days=3)
            match = book.match_id()
            book.add_closings(match, "ml", kickoff, closing)
            book.add_bet(
                segment=segment,
                match_id=match,
                market="ml",
                outcome="home",
                kickoff=kickoff,
                placed_at=placed,
                book_odds=book_odds,
                stake=40,
                status="open",
            )
            book.advance(1)


def _symmetric_bet(
    book: _Book,
    *,
    segment: str,
    placed: datetime,
    kickoff: datetime,
    stake: float,
    status: str,
    target: float,
) -> None:
    closing = {"home": 1.0 / 0.52, "away": 1.0 / 0.52}
    devigged = devig_market(closing)
    fair = devigged.multiplicative["home"]
    book_odds = (1.0 + target) / fair
    match = book.match_id()
    book.add_closings(match, "ml", kickoff, closing)
    book.add_bet(
        segment=segment,
        match_id=match,
        market="ml",
        outcome="home",
        kickoff=kickoff,
        placed_at=placed,
        book_odds=book_odds,
        stake=stake,
        status=status,
    )


def _banded_bet(
    book: _Book,
    *,
    segment: str,
    probability: float,
    stake: float,
    status: str,
    floor: float | None = None,
    ceiling: float | None = None,
) -> None:
    closing = _two_way(probability, 0.04)
    book_odds = _price_bound(closing, "home", floor=floor, ceiling=ceiling)
    placed = book.now
    kickoff = placed + timedelta(hours=20)
    match = book.match_id()
    book.add_closings(match, "ml", kickoff, closing)
    book.add_bet(
        segment=segment,
        match_id=match,
        market="ml",
        outcome="home",
        kickoff=kickoff,
        placed_at=placed,
        book_odds=book_odds,
        stake=stake,
        status=status,
    )
    book.advance(8)


def _paired_market(
    book: _Book,
    *,
    segment: str,
    match_id: str,
    placed: datetime,
    kickoff: datetime,
    home_p: float,
    floor: float,
    stake: float,
    status: str,
) -> None:
    moneyline = _two_way(home_p, 0.04)
    total = {"over": 1.0 / (0.5 * 1.045), "under": 1.0 / (0.5 * 1.045)}
    book.add_closings(match_id, "ml", kickoff, moneyline)
    book.add_closings(match_id, "totals", kickoff, total)
    book.add_bet(
        segment=segment,
        match_id=match_id,
        market="ml",
        outcome="home",
        kickoff=kickoff,
        placed_at=placed,
        book_odds=_price_floor(moneyline, "home", floor),
        stake=stake,
        status=status,
    )
    book.add_bet(
        segment=segment,
        match_id=match_id,
        market="totals",
        outcome="over",
        kickoff=kickoff,
        placed_at=placed + timedelta(minutes=5),
        book_odds=_price_floor(total, "over", floor),
        stake=stake,
        status=status,
    )


def _two_way(probability: float, margin: float) -> dict[str, float]:
    return {
        "home": 1.0 / (probability * (1.0 + margin)),
        "away": 1.0 / ((1.0 - probability) * (1.0 + margin)),
    }


def _price_bound(
    closing: Mapping[str, float],
    outcome: str,
    *,
    floor: float | None = None,
    ceiling: float | None = None,
) -> float:
    if floor is not None:
        return _price_floor(closing, outcome, floor)
    if ceiling is None:
        raise RuntimeError("price bound needs a floor or a ceiling")
    return _price_ceiling(closing, outcome, ceiling)


def _price_floor(closing: Mapping[str, float], outcome: str, floor: float) -> float:
    """Lowest odds at which both de-vig CLVs are at least ``floor``.

    The binding probability is the smaller of the two fair prices, so the
    other method lands slightly higher and neither can slip under the floor.
    """

    devigged = devig_market(closing)
    fair = min(devigged.power[outcome], devigged.multiplicative[outcome])
    book = (1.0 + floor) / fair
    if book <= 1.0:
        raise RuntimeError(f"floor {floor} produced book odds {book} for {outcome}")
    return book


def _price_ceiling(closing: Mapping[str, float], outcome: str, ceiling: float) -> float:
    """Highest odds at which both de-vig CLVs are at most ``ceiling``."""

    devigged = devig_market(closing)
    fair = max(devigged.power[outcome], devigged.multiplicative[outcome])
    book = (1.0 + ceiling) / fair
    if book <= 1.0:
        raise RuntimeError(f"ceiling {ceiling} produced book odds {book} for {outcome}")
    return book


def _split_price(closing: Mapping[str, float]) -> tuple[str, float] | None:
    """Odds between the two fair prices, so the CLV signs disagree."""

    devigged = devig_market(closing)
    best: tuple[str, float] | None = None
    best_gap = 0.0
    for outcome in closing:
        inverse = sorted((1.0 / devigged.power[outcome], 1.0 / devigged.multiplicative[outcome]))
        gap = inverse[1] - inverse[0]
        if gap <= best_gap or inverse[0] <= 1.0:
            continue
        book_odds = 0.5 * (inverse[0] + inverse[1])
        clv_power = book_odds * devigged.power[outcome] - 1.0
        clv_mult = book_odds * devigged.multiplicative[outcome] - 1.0
        if clv_power * clv_mult < 0.0:
            best = (outcome, book_odds)
            best_gap = gap
    return best


def _assert_story(bets: list[dict[str, str]], closings: list[dict[str, str]]) -> None:
    report = analyze_rows(bets, closings, bankroll=1000.0)
    by = {verdict.segment: verdict for verdict in report.verdicts}
    square = by["square_longshot"]
    if square.candidate or square.proven:
        raise RuntimeError(f"square_longshot should not be promoted: {square.notes}")
    if square.mean_power is None or square.mean_power >= 0 or square.mean_mult is None or square.mean_mult >= 0:
        raise RuntimeError("square_longshot mean CLV is not negative under both de-vigs")
    lessons = {lesson.segment: lesson for lesson in report.lessons}
    if "square_longshot" not in lessons:
        raise RuntimeError("square_longshot did not produce a variance lesson")
    lesson = lessons["square_longshot"]
    if lesson.profit <= 0 or lesson.ev_power >= 0 or lesson.ev_mult >= 0:
        raise RuntimeError(f"variance lesson has the wrong signs: {lesson}")

    model = by["model_a"]
    if not model.candidate or model.proven:
        raise RuntimeError(f"model_a gates: candidate={model.candidate} proven={model.proven} {model.notes}")

    overfit = by["overfit_angle"]
    if overfit.candidate or overfit.proven:
        raise RuntimeError(f"overfit_angle should fail the holdout: {overfit.notes}")
    if (
        overfit.train_lower_power is None
        or overfit.train_lower_power <= 0
        or overfit.train_lower_mult is None
        or overfit.train_lower_mult <= 0
    ):
        raise RuntimeError(f"overfit training bound did not clear: {overfit.notes}")
    if overfit.holdout_mean_power is None or overfit.holdout_mean_power >= 0:
        raise RuntimeError("overfit holdout is not negative")

    thin = by["thin_hook"]
    if thin.n_train >= 30 or thin.candidate or thin.proven:
        raise RuntimeError(f"thin_hook should fail on training size: {thin.notes}")

    proven = by["proven_model"]
    if not proven.proven or not proven.candidate:
        raise RuntimeError(f"proven_model gates failed: {proven.notes}")
    if proven.n < 100:
        raise RuntimeError(f"proven_model n={proven.n}")

    noise = by["big_noise"]
    if noise.n < 100 or noise.proven or noise.candidate:
        raise RuntimeError(f"big_noise should be large and unproven: {noise.notes}")
    if noise.ci95_low_power is None or noise.ci95_low_power > 0:
        raise RuntimeError("big_noise power interval should not sit above zero")

    if report.max_drawdown < 0.25:
        raise RuntimeError(f"max drawdown {report.max_drawdown:.3f} did not reach 25%")
    if report.peak_exposure_fraction < 0.10:
        raise RuntimeError(
            f"peak exposure {report.peak_exposure_fraction:.3f} did not reach 10%"
        )
    if report.coverage_rate is None or report.coverage_rate >= 1.0:
        raise RuntimeError("synthetic log should contain a closing-line gap")
    if report.sign_disagreements < 3:
        raise RuntimeError(f"expected de-vig sign disagreements, found {report.sign_disagreements}")
    if not report.synthetic:
        raise RuntimeError("synthetic rows were not labeled")


def _write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(value: float) -> str:
    text = f"{value:.8f}".rstrip("0").rstrip(".")
    return text if text else "0"
