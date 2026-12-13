"""Strict CSV schema for bet logs and closing-line snapshots.

Required bet fields are ``bet_id``, ``match_id``, ``market``, ``outcome``,
``kickoff``, ``placed_at``, ``book_odds``, ``stake``, ``segment``, and
``status``. Required closing fields are ``match_id``, ``market``, ``outcome``,
``kickoff``, and ``closing_odds``.

Markets are either three-way (``1x2``) or two-way (``ml``, ``totals``, ``ah``,
and the other codes in ``TWO_WAY_MARKETS``). Kickoff and placement timestamps
must carry a timezone offset. The validator collects errors instead of
stopping at the first bad cell.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

BET_COLUMNS = (
    "bet_id",
    "match_id",
    "market",
    "outcome",
    "kickoff",
    "placed_at",
    "book_odds",
    "stake",
    "segment",
    "status",
)
CLOSING_COLUMNS = (
    "match_id",
    "market",
    "outcome",
    "kickoff",
    "closing_odds",
)
STATUSES = ("win", "loss", "push", "void", "open")
THREE_WAY_MARKETS = {"1x2", "threeway", "fulltime"}
TWO_WAY_MARKETS = {"ml", "moneyline", "dnb", "ah", "spread", "ou", "totals", "total", "btts"}
_ONE_X_TWO = {
    "home": "home",
    "h": "home",
    "1": "home",
    "draw": "draw",
    "d": "draw",
    "x": "draw",
    "away": "away",
    "a": "away",
    "2": "away",
}
_MAX_ERRORS = 50


class SchemaError(ValueError):
    """One or more schema violations, with a message per problem."""

    def __init__(self, errors: list[str]):
        if not errors:
            raise ValueError("SchemaError requires at least one message")
        self.errors = list(errors)
        rendered = "\n".join(f"  - {error}" for error in self.errors)
        super().__init__(f"schema validation failed:\n{rendered}")


@dataclass(frozen=True)
class Bet:
    """One validated bet-log row."""

    bet_id: str
    match_id: str
    market: str
    market_key: str
    family: str
    outcome: str
    outcome_label: str
    kickoff: datetime
    placed_at: datetime
    book_odds: float
    stake: float
    segment: str
    status: str
    model_prob: float | None
    data_note: str
    source_row: int


@dataclass(frozen=True)
class ClosingPrice:
    """One validated closing-price row."""

    match_id: str
    market: str
    market_key: str
    family: str
    outcome: str
    outcome_label: str
    kickoff: datetime
    closing_odds: float
    data_note: str
    source_row: int


def market_key(raw: str) -> str:
    """Case-fold a market code and drop spaces, hyphens, and underscores."""

    return "".join(ch for ch in raw.strip().lower() if ch not in " _-")


def market_family(raw: str) -> str:
    """Return ``1x2`` or ``twoway`` for a known market code."""

    key = market_key(raw)
    if key in THREE_WAY_MARKETS:
        return "1x2"
    if key in TWO_WAY_MARKETS:
        return "twoway"
    known = ", ".join(sorted(THREE_WAY_MARKETS | TWO_WAY_MARKETS))
    raise SchemaError(
        [
            f"unknown market {raw!r}; expected a 1x2 code or a two-way code ({known})"
        ]
    )


def canonical_outcome(family: str, raw: str) -> str:
    """Normalize an outcome label. Three-way aliases collapse to home/draw/away."""

    label = raw.strip()
    if not label:
        raise SchemaError(["outcome is empty"])
    if family == "1x2":
        key = _ONE_X_TWO.get(label.casefold())
        if key is None:
            raise SchemaError(
                [
                    f"1x2 outcome {raw!r} is not home/draw/away (aliases: 1, X, 2)"
                ]
            )
        return key
    return label.casefold()


def read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    """Read a UTF-8 CSV into row dicts with stripped, lower-cased headers."""

    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise SchemaError([f"could not read {file_path}: {exc}"]) from exc
    if not text.strip():
        raise SchemaError([f"{file_path} is empty"])
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise SchemaError([f"{file_path} has no header row"])
    fieldnames = [name.strip().lower() if name is not None else "" for name in reader.fieldnames]
    if any(not name for name in fieldnames):
        raise SchemaError([f"{file_path} has a blank column name"])
    rows: list[dict[str, str]] = []
    for raw in reader:
        row: dict[str, str] = {}
        for key, value in raw.items():
            if key is None:
                continue
            row[key.strip().lower()] = "" if value is None else value.strip()
        rows.append(row)
    if not rows:
        raise SchemaError([f"{file_path} has a header but no data rows"])
    return rows


def validate_bet_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    row_offset: int = 2,
) -> list[Bet]:
    """Validate bet-log rows. ``row_offset`` is the file line of the first data row."""

    return _validate_bets(rows, row_offset=row_offset, source="bet log")


def validate_closing_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    row_offset: int = 2,
) -> list[ClosingPrice]:
    """Validate closing-snapshot rows."""

    return _validate_closings(rows, row_offset=row_offset, source="closing snapshot")


def load_bets(path: Path | str) -> list[Bet]:
    """Read and validate a bet-log CSV."""

    return validate_bet_rows(read_csv_rows(path))


def load_closings(path: Path | str) -> list[ClosingPrice]:
    """Read and validate a closing-snapshot CSV."""

    return validate_closing_rows(read_csv_rows(path))


def _validate_bets(
    rows: Sequence[Mapping[str, str]],
    *,
    row_offset: int,
    source: str,
) -> list[Bet]:
    errors: list[str] = []
    if not rows:
        raise SchemaError([f"{source} has no data rows"])
    headers = {key.strip().lower() for row in rows for key in row}
    missing = [name for name in BET_COLUMNS if name not in headers]
    if missing:
        errors.append(
            f"{source} is missing required column {', '.join(repr(name) for name in missing)}"
        )
        raise SchemaError(errors)

    bets: list[Bet] = []
    seen_ids: dict[str, int] = {}
    kickoffs: dict[str, tuple[datetime, int]] = {}
    for index, row in enumerate(rows):
        line = row_offset + index
        if len(errors) >= _MAX_ERRORS:
            errors.append(f"stopped after {_MAX_ERRORS} errors")
            break
        blank = _missing_fields(row, BET_COLUMNS, line)
        if blank:
            errors.extend(blank)
            continue
        try:
            family = market_family(row["market"])
            outcome = canonical_outcome(family, row["outcome"])
        except SchemaError as exc:
            errors.extend(f"row {line}: {msg}" for msg in exc.errors)
            continue
        try:
            kickoff = _parse_datetime(row["kickoff"], line, "kickoff")
            placed = _parse_datetime(row["placed_at"], line, "placed_at")
            odds = _parse_odds(row["book_odds"], line, "book_odds")
            stake = _parse_stake(row["stake"], line)
            status = row["status"].strip().lower()
            model_prob = _parse_optional_prob(row.get("model_prob", ""), line)
        except SchemaError as exc:
            errors.extend(exc.errors)
            continue
        if status not in STATUSES:
            errors.append(
                f"row {line}: status {row['status']!r} is not one of {', '.join(STATUSES)}"
            )
            continue
        bet_id = row["bet_id"].strip()
        match_id = row["match_id"].strip()
        segment = row["segment"].strip()
        if bet_id in seen_ids:
            errors.append(
                f"row {line}: duplicate bet_id {bet_id!r} (first seen on row {seen_ids[bet_id]})"
            )
            continue
        seen_ids[bet_id] = line
        prior = kickoffs.get(match_id)
        if prior is not None and prior[0] != kickoff:
            errors.append(
                f"row {line}: match_id {match_id!r} kickoff {row['kickoff']!r} "
                f"disagrees with row {prior[1]}"
            )
            continue
        kickoffs[match_id] = (kickoff, line)
        bets.append(
            Bet(
                bet_id=bet_id,
                match_id=match_id,
                market=row["market"].strip(),
                market_key=market_key(row["market"]),
                family=family,
                outcome=outcome,
                outcome_label=row["outcome"].strip(),
                kickoff=kickoff,
                placed_at=placed,
                book_odds=odds,
                stake=stake,
                segment=segment,
                status=status,
                model_prob=model_prob,
                data_note=row.get("data_note", "").strip(),
                source_row=line,
            )
        )
    if errors:
        raise SchemaError(errors)
    return bets


def _validate_closings(
    rows: Sequence[Mapping[str, str]],
    *,
    row_offset: int,
    source: str,
) -> list[ClosingPrice]:
    errors: list[str] = []
    if not rows:
        raise SchemaError([f"{source} has no data rows"])
    headers = {key.strip().lower() for row in rows for key in row}
    missing = [name for name in CLOSING_COLUMNS if name not in headers]
    if missing:
        errors.append(
            f"{source} is missing required column {', '.join(repr(name) for name in missing)}"
        )
        raise SchemaError(errors)

    prices: list[ClosingPrice] = []
    seen: dict[tuple[str, str, str], int] = {}
    kickoffs: dict[str, tuple[datetime, int]] = {}
    for index, row in enumerate(rows):
        line = row_offset + index
        if len(errors) >= _MAX_ERRORS:
            errors.append(f"stopped after {_MAX_ERRORS} errors")
            break
        blank = _missing_fields(row, CLOSING_COLUMNS, line)
        if blank:
            errors.extend(blank)
            continue
        try:
            family = market_family(row["market"])
            outcome = canonical_outcome(family, row["outcome"])
        except SchemaError as exc:
            errors.extend(f"row {line}: {msg}" for msg in exc.errors)
            continue
        try:
            kickoff = _parse_datetime(row["kickoff"], line, "kickoff")
            odds = _parse_odds(row["closing_odds"], line, "closing_odds")
        except SchemaError as exc:
            errors.extend(exc.errors)
            continue
        match_id = row["match_id"].strip()
        key = (match_id, market_key(row["market"]), outcome)
        if key in seen:
            errors.append(
                f"row {line}: duplicate closing price for match {match_id!r}, "
                f"market {row['market']!r}, outcome {row['outcome']!r} "
                f"(first seen on row {seen[key]})"
            )
            continue
        seen[key] = line
        prior = kickoffs.get(match_id)
        if prior is not None and prior[0] != kickoff:
            errors.append(
                f"row {line}: match_id {match_id!r} kickoff {row['kickoff']!r} "
                f"disagrees with row {prior[1]}"
            )
            continue
        kickoffs[match_id] = (kickoff, line)
        prices.append(
            ClosingPrice(
                match_id=match_id,
                market=row["market"].strip(),
                market_key=market_key(row["market"]),
                family=family,
                outcome=outcome,
                outcome_label=row["outcome"].strip(),
                kickoff=kickoff,
                closing_odds=odds,
                data_note=row.get("data_note", "").strip(),
                source_row=line,
            )
        )
    if errors:
        raise SchemaError(errors)
    return prices


def index_closings(
    prices: Sequence[ClosingPrice],
) -> dict[tuple[str, str], dict[str, ClosingPrice]]:
    """Group closing rows by ``(match_id, market_key)`` and canonical outcome."""

    grouped: dict[tuple[str, str], dict[str, ClosingPrice]] = defaultdict(dict)
    for price in prices:
        grouped[(price.match_id, price.market_key)][price.outcome] = price
    return dict(grouped)


def _missing_fields(row: Mapping[str, str], columns: tuple[str, ...], line: int) -> list[str]:
    missing = []
    for name in columns:
        if not str(row.get(name, "")).strip():
            missing.append(f"row {line}: missing required field {name!r}")
    return missing


def _parse_datetime(raw: str, line: int, field: str) -> datetime:
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SchemaError(
            [f"row {line}: {field} is not a valid ISO-8601 datetime: {raw!r}"]
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SchemaError(
            [
                f"row {line}: {field} must include a timezone offset "
                f"(for example 2024-08-01T15:00:00Z), got {raw!r}"
            ]
        )
    return parsed


def _parse_odds(raw: str, line: int, field: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise SchemaError(
            [f"row {line}: {field} must be a decimal number, got {raw!r}"]
        ) from exc
    if not math.isfinite(value) or value <= 1.0:
        raise SchemaError(
            [f"row {line}: {field} must be greater than 1, got {raw!r}"]
        )
    return value


def _parse_stake(raw: str, line: int) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise SchemaError(
            [f"row {line}: stake must be a decimal number, got {raw!r}"]
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise SchemaError([f"row {line}: stake must be greater than 0, got {raw!r}"])
    return value


def _parse_optional_prob(raw: str, line: int) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise SchemaError(
            [f"row {line}: model_prob must be a decimal number, got {raw!r}"]
        ) from exc
    if not math.isfinite(value) or value <= 0.0 or value >= 1.0:
        raise SchemaError(
            [f"row {line}: model_prob must be strictly between 0 and 1, got {raw!r}"]
        )
    return value
