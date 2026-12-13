"""Closing line value lab: measurement, multiplicity control, and bankroll risk.

This package does not place bets, scrape prices, or claim that a strategy wins.
It measures closing line value and reports how much of a result is compatible
with variance.
"""

from clvlab.devig import (
    DevigError,
    DevigResult,
    closing_line_value,
    devig_market,
    multiplicative_probabilities,
    power_probabilities,
)
from clvlab.stats import (
    MeanEstimate,
    SegmentVerdict,
    benjamini_hochberg,
    bonferroni_alpha,
    evaluate_segments,
    summarize_mean,
)

__version__ = "0.1.0"

__all__ = [
    "DevigError",
    "DevigResult",
    "MeanEstimate",
    "SegmentVerdict",
    "benjamini_hochberg",
    "bonferroni_alpha",
    "closing_line_value",
    "devig_market",
    "evaluate_segments",
    "multiplicative_probabilities",
    "power_probabilities",
    "summarize_mean",
    "__version__",
]
