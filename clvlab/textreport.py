"""Plain-text summary of a CLV report."""

from __future__ import annotations

from clvlab.analysis import Report
from clvlab.formatting import format_frac_pct, format_signed_pct, format_signed_units, format_units
from clvlab.staking import REASON_LABELS


def format_text_report(report: Report) -> str:
    """Render the measurement, the gates, and the variance lesson as text."""

    lines: list[str] = []
    lines.append("clvlab report")
    lines.append(
        f"bets {report.n_bets}  settled CLV-measured {report.n_settled_measured}  "
        f"segments {report.m_tests}  Bonferroni alpha/{report.m_tests or 1} = "
        f"{(report.alpha / report.m_tests) if report.m_tests else report.alpha:.4f}"
    )
    lines.append(
        f"bankroll start {format_units(report.bankroll_start)}  "
        f"end {format_units(report.ending_bankroll)}  "
        f"peak {format_units(report.peak_bankroll)}"
    )
    if report.series:
        last = report.series[-1]
        lines.append(
            "expected bankroll  "
            f"power {format_units(last.expected_power)}  "
            f"multiplicative {format_units(last.expected_mult)}"
        )
    lines.append(
        f"max drawdown {format_frac_pct(report.max_drawdown)}  "
        f"current drawdown {format_frac_pct(report.current_drawdown)}  "
        f"alert at 25%"
    )
    lines.append(
        f"peak open exposure {format_frac_pct(report.peak_exposure_fraction)}  "
        f"current {format_frac_pct(report.ending_exposure_fraction)}  "
        f"cap 10%"
    )
    lines.append(
        "closing coverage "
        + (format_frac_pct(report.coverage_rate) if report.coverage_rate is not None else "n/a")
        + f"  gaps {len(report.gaps)}  de-vig sign disagreements {report.sign_disagreements}"
    )
    if report.synthetic:
        lines.append("data: synthetic example (not a real betting record)")
    lines.append("")
    if report.lessons:
        lines.append("variance, not edge")
        for lesson in report.lessons:
            lines.append(
                f"  {lesson.segment}: realized {format_signed_units(lesson.profit)}  "
                f"expected power {format_signed_units(lesson.ev_power)}  "
                f"expected multiplicative {format_signed_units(lesson.ev_mult)}  "
                f"n {lesson.n}"
            )
        lines.append(
            "  Positive profit with negative closing-line value is a property of the results, not of the prices."
        )
        lines.append("")
    header = (
        f"{'segment':<18} {'n':>5} {'train':>5} {'hold':>5} "
        f"{'mean P':>9} {'low P':>9} {'mean M':>9} {'low M':>9}  status"
    )
    lines.append(header)
    for verdict in report.verdicts:
        status = _status(verdict.candidate, verdict.proven)
        lines.append(
            f"{verdict.segment:<18} {verdict.n:5d} {verdict.n_train:5d} {verdict.n_holdout:5d} "
            f"{format_signed_pct(verdict.mean_power):>9} {format_signed_pct(verdict.ci95_low_power):>9} "
            f"{format_signed_pct(verdict.mean_mult):>9} {format_signed_pct(verdict.ci95_low_mult):>9}  {status}"
        )
    lines.append("")
    lines.append("P is power de-vig, M is multiplicative de-vig. low is the 95% lower bound.")
    lines.append("CANDIDATE also requires a Bonferroni training bound and a positive holdout under both.")
    if report.open_stakes:
        lines.append("")
        lines.append("open bets, logged stake vs policy stake")
        for row in report.open_stakes:
            reasons = ", ".join(REASON_LABELS.get(code, code) for code in row.decision.reasons)
            lines.append(
                f"  {row.bet_id} {row.segment}: logged {format_units(row.logged_stake)}  "
                f"policy {row.decision.stake_units}  ({reasons}; {row.decision.probability_source})"
            )
    lines.append("")
    return "\n".join(lines)


def _status(candidate: bool, proven: bool) -> str:
    if proven and candidate:
        return "PROVEN, CANDIDATE"
    if proven:
        return "PROVEN"
    if candidate:
        return "CANDIDATE"
    return "not promoted"
