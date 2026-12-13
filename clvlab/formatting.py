"""Shared numeric formatting for the text report and the HTML dashboard."""

from __future__ import annotations

import math


def format_signed_pct(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.{digits}f}%"


def format_signed_units(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:+,.2f}"


def format_units(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:,.2f}"


def format_frac_pct(value: float | None, digits: int = 1) -> str:
    """Format a fraction such as 0.10 as '10.0%' without a forced sign."""

    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"
