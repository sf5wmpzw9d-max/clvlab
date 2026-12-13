"""Self-contained HTML report. No external images, fonts, or scripts.

Charts are inline SVG. A short script switches the theme and filters
segment blocks. The page still shows every chart if that script does not run.
"""

from __future__ import annotations

import html
import math
from datetime import datetime, timezone

from clvlab.analysis import Report, SeriesPoint
from clvlab.formatting import (
    format_frac_pct,
    format_signed_pct,
    format_signed_units,
    format_units,
)
from clvlab.staking import (
    DRAWDOWN_WARNING_FRACTION,
    MAX_BET_FRACTION,
    MAX_EXPOSURE_FRACTION,
    REASON_LABELS,
)
from clvlab.stats import confidence_interval

_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def render_dashboard(
    report: Report,
    *,
    bets_name: str,
    closings_name: str,
    force_synthetic: bool = False,
) -> str:
    """Return a complete HTML document for one report."""

    synthetic = force_synthetic or report.synthetic
    body = "\n".join(
        (
            _header(report, bets_name, closings_name, synthetic),
            _measure_strip(report),
            _variance_section(report),
            _clv_section(report),
            _proven_section(report),
            _risk_section(report),
            _staking_section(report),
            _table_section(report),
            _footer(),
        )
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>CLV Lab report</title>\n"
        f"<style>\n{_CSS}\n</style>\n"
        "</head>\n"
        "<body>\n"
        f"{body}\n"
        f"<script>\n{_SCRIPT}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _header(report: Report, bets_name: str, closings_name: str, synthetic: bool) -> str:
    banner = ""
    if synthetic:
        banner = (
            '<p class="banner">Synthetic example. These are not real bets, '
            "not a price feed, and not a track record.</p>"
        )
    return f"""
<header class="top">
  <div class="top-row">
    <p class="kicker">CLV Lab</p>
    <div class="theme" role="group" aria-label="Color theme">
      <button type="button" data-theme-set="system">System</button>
      <button type="button" data-theme-set="light">Light</button>
      <button type="button" data-theme-set="dark">Dark</button>
    </div>
  </div>
  <h1>Closing line value, not a profit claim</h1>
  <p class="lede">Profit is what happened. Closing line value is what the price was worth
  if the de-vigged close is the true probability. The two come apart whenever
  a short sequence of results runs hot or cold. This report keeps them apart,
  under both ways of removing the overround.</p>
  {banner}
  <p class="sources"><span>Bets</span> {_esc(bets_name)} <span>Closes</span> {_esc(closings_name)}</p>
</header>
"""


def _measure_strip(report: Report) -> str:
    last = report.series[-1] if report.series else None
    power_ci = confidence_interval(report.overall_power) if report.overall_power else None
    mult_ci = confidence_interval(report.overall_mult) if report.overall_mult else None
    cells = (
        ("Ending bankroll", format_units(report.ending_bankroll), f"started at {format_units(report.bankroll_start)}"),
        (
            "Expected, power",
            format_units(last.expected_power) if last else "n/a",
            "stake × power CLV, accumulated",
        ),
        (
            "Expected, multiplicative",
            format_units(last.expected_mult) if last else "n/a",
            "stake × multiplicative CLV",
        ),
        (
            "Mean CLV, power",
            format_signed_pct(report.overall_power.mean) if report.overall_power else "n/a",
            _ci_phrase(power_ci),
        ),
        (
            "Mean CLV, multiplicative",
            format_signed_pct(report.overall_mult.mean) if report.overall_mult else "n/a",
            _ci_phrase(mult_ci),
        ),
        (
            "Closing coverage",
            format_frac_pct(report.coverage_rate) if report.coverage_rate is not None else "n/a",
            f"{report.n_covered} of {report.n_eligible} non-void bets",
        ),
    )
    items = "\n".join(
        f"<div><p>{_esc(label)}</p><strong>{_esc(value)}</strong><em>{_esc(note)}</em></div>"
        for label, value, note in cells
    )
    return f'<section class="strip" aria-label="Summary measurements">\n{items}\n</section>'


def _variance_section(report: Report) -> str:
    lessons = "\n".join(_lesson_block(report, lesson.segment) for lesson in report.lessons)
    if not lessons:
        lessons = (
            '<p class="quiet">No segment finished in profit while both closing-line '
            "expected values were negative.</p>"
        )
    chart = _bankroll_chart(report)
    last = report.series[-1] if report.series else None
    if last is None:
        caption = "No settled bets."
    else:
        caption = (
            f"Both expected curves start at {format_units(report.bankroll_start)}, "
            f"the same place as the bankroll. They end at {format_units(last.expected_power)} "
            f"(power) and {format_units(last.expected_mult)} (multiplicative). "
            f"The realized bankroll ends at {format_units(last.bankroll)}. "
            "The gap is the part a closing-line model does not explain."
        )
    return f"""
<section id="variance">
  <h2><span>01</span> Bankroll is not the measurement</h2>
  <p>The realized curve spends the logged stakes and the logged results. Each expected
  curve spends the same stakes at the de-vigged closing probability. A rising bankroll
  with a falling expected curve is a lucky path. It is not evidence of an edge.</p>
  {chart}
  <p class="caption">{_esc(caption)}</p>
  {lessons}
</section>
"""


def _lesson_block(report: Report, segment: str) -> str:
    lesson = next(item for item in report.lessons if item.segment == segment)
    series = report.segment_series.get(segment, ())
    chart = _profit_chart(series, f"{segment} profit against closing-line expected value")
    return f"""
<aside class="lesson" data-segment="{_esc(segment)}">
  <p class="kicker">Variance, not edge</p>
  <h3>{_esc(segment)} made {format_signed_units(lesson.profit)} units</h3>
  <p>Over {lesson.n} settled bets the closing line expected
  {format_signed_units(lesson.ev_power)} under power de-vig and
  {format_signed_units(lesson.ev_mult)} under multiplicative de-vig.
  Both are losses. The profit is the win-loss sequence, not the prices.
  Short samples do this. It is the reason a bankroll chart is not a test.</p>
  {chart}
</aside>
"""


def _clv_section(report: Report) -> str:
    points = [point for point in report.series if point.clv_power is not None and point.clv_mult is not None]
    chart = _clv_chart(points)
    return f"""
<section id="clv">
  <h2><span>02</span> Raw closing line value, both de-vigs</h2>
  <p>Each dot is one settled bet. The lines are the cumulative mean. Power and
  multiplicative de-vig remove the overround differently, and on a skewed
  market they can disagree about the sign. {report.sign_disagreements} bets in
  this log disagree. A result that exists under only one of them is not a result.</p>
  {chart}
  <p class="caption">Horizontal line is 0% CLV. Rings mark bets whose two de-vigs have opposite signs.
  The axis follows the bulk of the sample; bets outside it are drawn on the frame and their
  true value is in the hover text.</p>
</section>
"""


def _proven_section(report: Report) -> str:
    domain = _forest_domain(report.verdicts)
    axis = _axis_row(domain)
    cards = "\n".join(_segment_card(verdict, domain) for verdict in report.verdicts)
    filters = _filters(report)
    return f"""
<section id="proven">
  <h2><span>03</span> Path to proven</h2>
  <p>The bar is settled CLV-measured bets against 100. The whiskers are two-sided
  95% match-clustered intervals for the mean. A segment is proven only when the
  count has reached 100 and both lower bounds sit above the zero line. The
  candidate screen is stricter about search: a Bonferroni lower bound on the
  training window, then a positive holdout mean, under both de-vigs. Intervals
  wider than the segments that already have 30 bets are drawn to the edge of
  the scale; the numbers beside them are the unclipped interval.</p>
  {filters}
  {axis}
  {cards}
</section>
"""


def _risk_section(report: Report) -> str:
    exposure_scale = max(
        MAX_EXPOSURE_FRACTION * 1.35,
        report.ending_exposure_fraction * 1.08 if math.isfinite(report.ending_exposure_fraction) else 0.0,
        report.peak_exposure_fraction * 1.08,
        0.01,
    )
    drawdown_scale = max(
        DRAWDOWN_WARNING_FRACTION * 1.35,
        report.max_drawdown * 1.08,
        report.current_drawdown * 1.08,
        0.01,
    )
    exposure_chart = _fraction_chart(
        [(point.t.timestamp(), point.exposure_fraction) for point in report.exposure],
        threshold=MAX_EXPOSURE_FRACTION,
        threshold_label="10% open-exposure cap",
        aria="Open exposure as a fraction of bankroll",
        step=True,
    )
    drawdown_chart = _fraction_chart(
        [(point.t.timestamp(), point.drawdown) for point in report.series],
        threshold=DRAWDOWN_WARNING_FRACTION,
        threshold_label="25% drawdown alert",
        aria="Drawdown from the peak bankroll",
        step=False,
    )
    gaps = _gap_list(report)
    return f"""
<section id="risk">
  <h2><span>04</span> Exposure, drawdown, coverage</h2>
  <p>Two limits bind the stake: {format_frac_pct(MAX_BET_FRACTION, digits=0)} of bankroll
  on one bet, and {format_frac_pct(MAX_EXPOSURE_FRACTION, digits=0)} of bankroll open at once.
  A drawdown of {format_frac_pct(DRAWDOWN_WARNING_FRACTION, digits=0)} raises a warning
  and does not by itself zero the stake. The charts use the logged stakes, which
  are free to breach a cap the policy would have refused.</p>
  <div class="risk-grid">
    <article>
      <h3>Open exposure</h3>
      {_meter(report.ending_exposure_fraction, MAX_EXPOSURE_FRACTION, exposure_scale, breached=report.ending_exposure_fraction > MAX_EXPOSURE_FRACTION)}
      <p class="caption">Current {format_frac_pct(report.ending_exposure_fraction)}
      ({format_units(report.ending_exposure_units)} units).
      Peak {format_frac_pct(report.peak_exposure_fraction)}. Cap 10%.</p>
      {exposure_chart}
    </article>
    <article>
      <h3>Drawdown</h3>
      {_meter(report.current_drawdown, DRAWDOWN_WARNING_FRACTION, drawdown_scale, breached=report.current_drawdown >= DRAWDOWN_WARNING_FRACTION)}
      <p class="caption">Reached {format_frac_pct(report.max_drawdown)}
      (alert 25%). Current {format_frac_pct(report.current_drawdown)}.</p>
      {drawdown_chart}
    </article>
  </div>
  <article class="coverage">
    <h3>Closing-line coverage</h3>
    {_meter(report.coverage_rate or 0.0, 1.0, 1.0, breached=report.coverage_rate is not None and report.coverage_rate < 0.99)}
    <p class="caption">{format_frac_pct(report.coverage_rate) if report.coverage_rate is not None else "n/a"}
    of non-void bets have a complete closing market. Void bets are left out of this rate
    and out of the CLV sample. {len(report.gaps)} gap{"s" if len(report.gaps) != 1 else ""}.</p>
    {gaps}
  </article>
</section>
"""


def _staking_section(report: Report) -> str:
    if not report.open_stakes:
        body = "<p class=\"quiet\">No open bets. Settled stakes stay as logged; this table sizes bets that are still open.</p>"
    else:
        rows = "\n".join(_stake_row(row) for row in report.open_stakes)
        body = f"""
<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Bet</th><th>Segment</th><th>Odds</th><th>Logged</th><th>Policy</th><th>Why</th><th>Probability</th>
    </tr>
  </thead>
  <tbody>
    {rows}
  </tbody>
</table>
</div>
"""
    return f"""
<section id="staking">
  <h2><span>05</span> Test stakes and quarter Kelly</h2>
  <p>An unproven segment gets a fixed 1-unit test stake. A proven segment gets
  one-quarter Kelly, rounded half-up to whole units, then cut by the 2% and 10% caps.
  Where the log has no model probability, Kelly uses the smaller of the two
  de-vigged closing probabilities. That is hindsight. The close is the benchmark,
  not a number that was available when the bet was placed. Read those rows as
  an illustration of the rule, not as a stake you could have taken.</p>
  {body}
</section>
"""


def _table_section(report: Report) -> str:
    rows = "\n".join(_verdict_row(verdict) for verdict in report.verdicts)
    return f"""
<section id="segments">
  <h2><span>06</span> Segment audit</h2>
  <p>Low is the ordinary 95% lower bound on the full measured sample.
  The candidate screen instead uses a Bonferroni bound on the training window
  and the sign of the holdout mean. BH q-values sit beside that screen.
  They do not promote a segment.</p>
  <div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th>Segment</th><th>n</th><th>Train</th><th>Hold</th>
        <th>Mean P</th><th>Low P</th><th>Mean M</th><th>Low M</th>
        <th>Train low P</th><th>Hold P</th><th>q P</th><th>Status</th>
      </tr>
    </thead>
    <tbody>
      {rows}
    </tbody>
  </table>
  </div>
  <p class="caption">P is power de-vig. M is multiplicative. q P is the Benjamini-Hochberg
  q-value for a two-sided test that the power-method mean is zero. A small q-value
  on a negative mean is evidence of a bad price, not of an edge.</p>
</section>
"""


def _footer() -> str:
    return """
<footer>
  <p>CLV = decimal odds taken × fair closing probability − 1.
  Power de-vig solves ∑ (1/odds)<sup>1/k</sup> = 1 and uses those terms as probabilities.
  Multiplicative de-vig divides the raw implied probabilities by their sum.
  Intervals cluster on match id. With one bet per match that matches the usual standard error.</p>
  <p>Candidate: at least 30 training bets, Bonferroni lower bound above zero on that
  window under both de-vigs, and a strictly positive holdout mean under both.
  The training window is the earliest floor(70%) of the settled CLV-measured bets.
  Proven: at least 100 settled CLV-measured bets and a 95% lower bound above zero
  under both de-vigs. The proven gate is not multiplicity-adjusted. Running it on
  every slice you can invent reopens the search.</p>
  <p>clvlab does not place bets, scrape bookmakers, or claim that a strategy wins.</p>
</footer>
"""


def _bankroll_chart(report: Report) -> str:
    if len(report.series) < 2:
        return '<p class="quiet">Not enough settled bets to draw a bankroll.</p>'
    return _line_chart(
        series=(
            _time_series(report.series, lambda point: point.bankroll, "s-real", "Realized bankroll"),
            _time_series(report.series, lambda point: point.expected_power, "s-evp", "Expected, power"),
            _time_series(
                report.series,
                lambda point: point.expected_mult,
                "s-evm",
                "Expected, multiplicative",
                dash="5 4",
            ),
        ),
        hlines=((report.bankroll_start, "s-zero", "Starting bankroll"),),
        y_mode="units",
        aria="Realized bankroll against closing-line expected bankroll",
        legend=True,
    )


def _profit_chart(points: tuple[SeriesPoint, ...], aria: str) -> str:
    if len(points) < 2:
        return '<p class="quiet">Not enough settled bets in this segment.</p>'
    return _line_chart(
        series=(
            _time_series(points, lambda point: point.cum_profit, "s-real", "Realized profit"),
            _time_series(points, lambda point: point.cum_ev_power, "s-evp", "Expected, power"),
            _time_series(
                points,
                lambda point: point.cum_ev_mult,
                "s-evm",
                "Expected, multiplicative",
                dash="5 4",
            ),
        ),
        hlines=((0.0, "s-zero", "Zero"),),
        y_mode="units",
        aria=aria,
        legend=True,
        height=240,
    )


def _clv_chart(points: list[SeriesPoint]) -> str:
    if not points:
        return '<p class="quiet">No settled bets have a closing line.</p>'
    xs = [point.t.timestamp() for point in points]
    power = [point.clv_power or 0.0 for point in points]
    mult = [point.clv_mult or 0.0 for point in points]
    power_mean = _cumulative_mean(power)
    mult_mean = _cumulative_mean(mult)
    split: list[tuple[float, float]] = []
    for point in points:
        if (
            point.clv_power is not None
            and point.clv_mult is not None
            and point.clv_power * point.clv_mult < 0.0
        ):
            split.append((point.t.timestamp(), point.clv_power))
            split.append((point.t.timestamp(), point.clv_mult))
    labels_p = [_clv_label(point, "power") for point in points]
    labels_m = [_clv_label(point, "multiplicative") for point in points]
    y_limits = _display_limits([*power, *mult, 0.0])
    return _line_chart(
        series=(
            _ChartSeries("Power CLV", tuple(zip(xs, power, strict=True)), "s-dot-evp", dots=True, labels=tuple(labels_p)),
            _ChartSeries(
                "Multiplicative CLV",
                tuple(zip(xs, mult, strict=True)),
                "s-dot-evm",
                dots=True,
                labels=tuple(labels_m),
                dot_radius=2.6,
            ),
            _ChartSeries("Cumulative mean, power", tuple(zip(xs, power_mean, strict=True)), "s-evp", width=1.8),
            _ChartSeries(
                "Cumulative mean, multiplicative",
                tuple(zip(xs, mult_mean, strict=True)),
                "s-evm",
                width=1.8,
                dash="5 4",
            ),
            _ChartSeries("Sign disagreement", tuple(split), "s-split", dots=True, dot_radius=6.0, rings=True),
        ),
        hlines=((0.0, "s-zero", "Zero CLV"),),
        y_mode="clv",
        aria="Closing line value over time under power and multiplicative de-vig",
        legend=True,
        height=320,
        y_limits=y_limits,
    )


def _fraction_chart(
    points: list[tuple[float, float]],
    *,
    threshold: float,
    threshold_label: str,
    aria: str,
    step: bool,
) -> str:
    finite = [(x, y) for x, y in points if math.isfinite(x) and math.isfinite(y)]
    if len(finite) < 2:
        return '<p class="quiet">Not enough of a path to draw.</p>'
    if step:
        finite = _as_step([(finite[0][0], 0.0), *finite])
    return _line_chart(
        series=(_ChartSeries(aria, tuple(finite), "s-real", width=1.6),),
        hlines=((threshold, "s-alert", threshold_label),),
        y_mode="frac",
        aria=aria,
        legend=False,
        height=200,
        include_zero=True,
    )


def _segment_card(verdict, domain: tuple[float, float]) -> str:
    proven = "good" if verdict.proven else ""
    candidate = "good" if verdict.candidate else ""
    n_width = min(100.0, 100.0 * verdict.n / 100.0)
    notes = "".join(f"<li>{_esc(note)}</li>" for note in verdict.notes)
    return f"""
<article class="seg" data-segment="{_esc(verdict.segment)}">
  <header>
    <div>
      <h3>{_esc(verdict.segment)}</h3>
      <p class="pills">
        <span class="pill {proven}">{"PROVEN" if verdict.proven else "NOT PROVEN"}</span>
        <span class="pill {candidate}">{"CANDIDATE" if verdict.candidate else "NOT A CANDIDATE"}</span>
      </p>
    </div>
    <div class="nstat">
      <div class="meter" title="{verdict.n} settled CLV-measured bets, gate at 100">
        <span style="width:{n_width:.2f}%"></span>
        <i class="tick" style="left:100%"></i>
      </div>
      <p>{verdict.n} / 100 settled CLV bets · train {verdict.n_train} · holdout {verdict.n_holdout}</p>
    </div>
  </header>
  {_whisker_row("Power", verdict.ci95_low_power, verdict.ci95_high_power, verdict.mean_power, domain)}
  {_whisker_row("Multiplicative", verdict.ci95_low_mult, verdict.ci95_high_mult, verdict.mean_mult, domain)}
  <ul class="notes">{notes}</ul>
</article>
"""


def _whisker_row(
    method: str,
    low: float | None,
    high: float | None,
    mean: float | None,
    domain: tuple[float, float],
) -> str:
    numbers = (
        f"{format_signed_pct(mean)}  [{format_signed_pct(low)}, {format_signed_pct(high)}]"
    )
    if low is None or high is None or mean is None:
        track = '<p class="quiet">Interval undefined.</p>'
    else:
        lo, hi = domain
        span = hi - lo if hi > lo else 1.0

        def pos(value: float) -> float:
            return (value - lo) / span * 100.0

        vis_low = min(max(low, lo), hi)
        vis_high = min(max(high, lo), hi)
        left = pos(vis_low)
        width = max(0.0, pos(vis_high) - left)
        dot = min(max(pos(mean), 0.0), 100.0)
        zero = min(max(pos(0.0), 0.0), 100.0)
        tone = "up" if low > 0.0 else "down"
        clip = ""
        if low < lo - 1e-12:
            clip += " clipped-left"
        if high > hi + 1e-12:
            clip += " clipped-right"
        title = html.escape(numbers, quote=True)
        track = (
            f'<div class="ci-track{clip}" title="{title}">'
            f'<i class="zero" style="left:{zero:.3f}%"></i>'
            f'<i class="bar {tone}" style="left:{left:.3f}%;width:{width:.3f}%"></i>'
            f'<i class="dot {tone}" style="left:{dot:.3f}%"></i>'
            "</div>"
        )
    return (
        '<div class="ci-row">'
        f"<span>{_esc(method)}</span>"
        f"{track}"
        f"<strong>{_esc(numbers)}</strong>"
        "</div>"
    )


def _axis_row(domain: tuple[float, float]) -> str:
    lo, hi = domain
    span = hi - lo if hi > lo else 1.0
    zero = min(max((0.0 - lo) / span * 100.0, 0.0), 100.0)
    return (
        '<div class="ci-axis" aria-hidden="true">'
        "<span></span>"
        "<span class=\"axis\">"
        f"<em style=\"left:0\">{format_signed_pct(lo, digits=1)}</em>"
        f"<em style=\"left:{zero:.3f}%\">0</em>"
        f"<em style=\"left:100%\">{format_signed_pct(hi, digits=1)}</em>"
        "</span><span></span></div>"
    )


def _filters(report: Report) -> str:
    boxes = "\n".join(
        "<label>"
        f'<input type="checkbox" data-segment-filter value="{_esc(verdict.segment)}" checked> '
        f"{_esc(verdict.segment)}</label>"
        for verdict in report.verdicts
    )
    return (
        '<fieldset class="filters"><legend>Show segments</legend>'
        f"{boxes}"
        '<button type="button" id="show-all">Show all</button>'
        "</fieldset>"
    )


def _stake_row(row) -> str:
    reasons = "; ".join(REASON_LABELS.get(code, code) for code in row.decision.reasons)
    source = {
        "model": "model probability",
        "closing_hindsight": "closing line, hindsight",
        "unavailable": "unavailable",
    }.get(row.decision.probability_source, row.decision.probability_source)
    return (
        f'<tr data-segment="{_esc(row.segment)}">'
        f"<td>{_esc(row.bet_id)}</td>"
        f"<td>{_esc(row.segment)}</td>"
        f"<td>{row.book_odds:.3f}</td>"
        f"<td>{format_units(row.logged_stake)}</td>"
        f"<td>{row.decision.stake_units}</td>"
        f"<td>{_esc(reasons)}</td>"
        f"<td>{_esc(source)}</td>"
        "</tr>"
    )


def _verdict_row(verdict) -> str:
    status = []
    if verdict.proven:
        status.append("PROVEN")
    if verdict.candidate:
        status.append("CANDIDATE")
    if not status:
        status.append("not promoted")
    q_value = f"{verdict.q_value_power:.3f}" if verdict.q_value_power is not None else "n/a"
    return (
        f'<tr data-segment="{_esc(verdict.segment)}">'
        f"<td>{_esc(verdict.segment)}</td>"
        f"<td>{verdict.n}</td><td>{verdict.n_train}</td><td>{verdict.n_holdout}</td>"
        f"<td>{format_signed_pct(verdict.mean_power)}</td>"
        f"<td>{format_signed_pct(verdict.ci95_low_power)}</td>"
        f"<td>{format_signed_pct(verdict.mean_mult)}</td>"
        f"<td>{format_signed_pct(verdict.ci95_low_mult)}</td>"
        f"<td>{format_signed_pct(verdict.train_lower_power)}</td>"
        f"<td>{format_signed_pct(verdict.holdout_mean_power)}</td>"
        f"<td>{q_value}</td>"
        f"<td>{_esc(', '.join(status))}</td>"
        "</tr>"
    )


def _gap_list(report: Report) -> str:
    if not report.gaps:
        return "<p class=\"quiet\">Every non-void bet has a complete closing market.</p>"
    items = []
    for gap in report.gaps[:8]:
        items.append(
            "<li><strong>"
            + _esc(gap.bet_id)
            + "</strong> "
            + _esc(gap.match_id)
            + " "
            + _esc(gap.market)
            + " "
            + _esc(gap.outcome)
            + " — "
            + _esc(gap.reason)
            + "</li>"
        )
    extra = ""
    if len(report.gaps) > 8:
        extra = f"<li>{len(report.gaps) - 8} more</li>"
    return "<ul class=\"gaps\">" + "".join(items) + extra + "</ul>"


def _meter(value: float, mark: float, scale: float, *, breached: bool) -> str:
    if not math.isfinite(value) or scale <= 0:
        return '<p class="quiet">n/a</p>'
    width = min(100.0, max(0.0, value / scale * 100.0))
    tick = min(100.0, max(0.0, mark / scale * 100.0))
    klass = "meter over" if breached else "meter"
    return (
        f'<div class="{klass}">'
        f'<span style="width:{width:.2f}%"></span>'
        f'<i class="tick" style="left:{tick:.2f}%"></i>'
        "</div>"
    )


def _forest_domain(verdicts) -> tuple[float, float]:
    values = [0.0]
    eligible = [verdict for verdict in verdicts if verdict.n >= 30]
    pool = eligible or list(verdicts)
    for verdict in pool:
        for value in (
            verdict.ci95_low_power,
            verdict.ci95_high_power,
            verdict.mean_power,
            verdict.ci95_low_mult,
            verdict.ci95_high_mult,
            verdict.mean_mult,
        ):
            if value is not None and math.isfinite(value):
                values.append(value)
    lo = min(values)
    hi = max(values)
    if hi - lo < 0.01:
        lo -= 0.01
        hi += 0.01
    pad = 0.12 * (hi - lo)
    return lo - pad, hi + pad


class _ChartSeries:
    def __init__(
        self,
        name: str,
        points: tuple[tuple[float, float], ...],
        css: str,
        *,
        width: float = 1.7,
        dash: str = "",
        dots: bool = False,
        labels: tuple[str, ...] | None = None,
        dot_radius: float = 2.2,
        rings: bool = False,
    ) -> None:
        self.name = name
        self.points = points
        self.css = css
        self.width = width
        self.dash = dash
        self.dots = dots
        self.labels = labels
        self.dot_radius = dot_radius
        self.rings = rings


def _time_series(points, getter, css: str, name: str, *, dash: str = "") -> _ChartSeries:
    data = tuple(
        (point.t.timestamp(), getter(point))
        for point in points
        if math.isfinite(getter(point))
    )
    return _ChartSeries(name, data, css, dash=dash)


def _line_chart(
    *,
    series: tuple[_ChartSeries, ...],
    hlines: tuple[tuple[float, str, str], ...],
    y_mode: str,
    aria: str,
    legend: bool,
    height: int = 300,
    include_zero: bool = False,
    y_limits: tuple[float, float] | None = None,
) -> str:
    width = 760
    left, right, top, bottom = 58, 14, 12, 32
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs: list[float] = []
    ys: list[float] = []
    for item in series:
        for x_value, y_value in item.points:
            if math.isfinite(x_value) and math.isfinite(y_value):
                xs.append(x_value)
                ys.append(y_value)
    for y_value, _css, _label in hlines:
        if math.isfinite(y_value):
            ys.append(y_value)
    if include_zero:
        ys.append(0.0)
    if len(xs) < 2 or not ys:
        return '<p class="quiet">Not enough points to draw this chart.</p>'
    x0, x1 = min(xs), max(xs)
    if x1 <= x0:
        x0 -= 1.0
        x1 += 1.0
    if y_limits is None:
        y0, y1 = min(ys), max(ys)
        if y1 <= y0:
            y0 -= 1.0
            y1 += 1.0
        pad = 0.08 * (y1 - y0)
        y0 -= pad
        y1 += pad
    else:
        y0, y1 = y_limits
        if y1 <= y0:
            y0 -= 1.0
            y1 += 1.0

    def px(x_value: float) -> float:
        return left + (x_value - x0) / (x1 - x0) * plot_w

    def py(y_value: float) -> float:
        y_draw = min(max(y_value, y0), y1)
        return top + (y1 - y_draw) / (y1 - y0) * plot_h

    parts: list[str] = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(aria)}">'
    ]
    for tick in _nice_ticks(y0, y1, 5):
        if tick < y0 - 1e-9 or tick > y1 + 1e-9:
            continue
        y_pos = py(tick)
        parts.append(
            f'<line class="s-grid" x1="{left}" y1="{y_pos:.2f}" x2="{left + plot_w}" y2="{y_pos:.2f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 8}" y="{y_pos + 3:.2f}" text-anchor="end">'
            f"{_esc(_format_tick(tick, y_mode))}</text>"
        )
    for y_value, css, label in hlines:
        if not y0 <= y_value <= y1:
            continue
        y_pos = py(y_value)
        parts.append(
            f'<line class="{css}" x1="{left}" y1="{y_pos:.2f}" x2="{left + plot_w}" y2="{y_pos:.2f}">'
            f"<title>{_esc(label)}</title></line>"
        )
    for item in series:
        coords = [
            (px(x_value), py(y_value))
            for x_value, y_value in item.points
            if math.isfinite(x_value) and math.isfinite(y_value)
        ]
        if len(coords) >= 2 and not item.dots and not item.rings:
            dash = f' stroke-dasharray="{item.dash}"' if item.dash else ""
            path = " ".join(
                f"{'M' if index == 0 else 'L'}{x_pos:.2f},{y_pos:.2f}"
                for index, (x_pos, y_pos) in enumerate(coords)
            )
            parts.append(
                f'<path class="{item.css}" d="{path}" stroke-width="{item.width}"{dash}>'
                f"<title>{_esc(item.name)}</title></path>"
            )
        if item.dots or item.rings:
            for index, (x_pos, y_pos) in enumerate(coords):
                label = item.labels[index] if item.labels and index < len(item.labels) else item.name
                fill = ' fill="none"' if item.rings else ""
                parts.append(
                    f'<circle class="{item.css}" cx="{x_pos:.2f}" cy="{y_pos:.2f}" '
                    f'r="{item.dot_radius}"{fill}><title>{_esc(label)}</title></circle>'
                )
    for tick in _time_ticks(x0, x1):
        parts.append(
            f'<text class="tick" x="{px(tick):.2f}" y="{height - 10}" text-anchor="middle">'
            f"{_esc(_format_time(tick))}</text>"
        )
    parts.append("</svg>")
    legend_html = ""
    if legend:
        items = "".join(
            f'<li><i class="{item.css}"></i>{_esc(item.name)}</li>'
            for item in series
            if item.points and not item.rings
        )
        legend_html = f'<ul class="legend">{items}</ul>'
    return legend_html + "".join(parts)


def _as_step(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    stepped: list[tuple[float, float]] = []
    for index, (x_value, y_value) in enumerate(points):
        if index:
            stepped.append((x_value, points[index - 1][1]))
        stepped.append((x_value, y_value))
    return stepped


def _nice_ticks(lo: float, hi: float, count: int) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    residual = raw / magnitude
    if residual <= 1:
        step = magnitude
    elif residual <= 2:
        step = 2 * magnitude
    elif residual <= 2.5:
        step = 2.5 * magnitude
    elif residual <= 5:
        step = 5 * magnitude
    else:
        step = 10 * magnitude
    start = math.ceil((lo - 1e-12) / step) * step
    ticks: list[float] = []
    value = start
    while value <= hi + step * 1e-6 and len(ticks) < 8:
        if value >= lo - step * 1e-6:
            ticks.append(value)
        value += step
    return ticks


def _time_ticks(lo: float, hi: float) -> list[float]:
    if hi <= lo:
        return [lo]
    return [lo + (hi - lo) * index / 3 for index in range(4)]


def _format_tick(value: float, mode: str) -> str:
    if mode == "clv":
        return f"{value * 100:.1f}%"
    if mode == "frac":
        return f"{value * 100:.0f}%"
    if abs(value) >= 100 or abs(value) < 1e-9:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _format_time(epoch: float) -> str:
    moment = datetime.fromtimestamp(epoch, timezone.utc)
    return f"{moment.day} {_MONTHS[moment.month - 1]}"


def _display_limits(values: list[float]) -> tuple[float, float]:
    """Axis limits from the central mass of a series, always covering zero.

    A few three-way longshots can be tens of percent away from the rest of a
    log. Letting them set the scale hides the series the chart exists to show.
    """

    ordered = sorted(value for value in values if math.isfinite(value))
    if not ordered:
        return -0.05, 0.05
    last = len(ordered) - 1
    lo = ordered[int(0.015 * last)]
    hi = ordered[int(0.985 * last)]
    lo = min(lo, 0.0)
    hi = max(hi, 0.0)
    if hi - lo < 0.02:
        lo -= 0.01
        hi += 0.01
    pad = 0.12 * (hi - lo)
    return lo - pad, hi + pad


def _cumulative_mean(values: list[float]) -> list[float]:
    total = 0.0
    means: list[float] = []
    for index, value in enumerate(values, start=1):
        total += value
        means.append(total / index)
    return means


def _clv_label(point: SeriesPoint, method: str) -> str:
    value = point.clv_power if method == "power" else point.clv_mult
    return (
        f"{_format_time(point.t.timestamp())} {point.segment} {point.bet_id} "
        f"{method} {format_signed_pct(value)}"
    )


def _ci_phrase(interval: tuple[float, float] | None) -> str:
    if interval is None:
        return "95% interval unavailable"
    return f"95% interval {format_signed_pct(interval[0])} to {format_signed_pct(interval[1])}"


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


_CSS = """
:root {
  color-scheme: light;
  --bg: #f3efe6;
  --paper: #fbf8f2;
  --ink: #1c1915;
  --muted: #5c564c;
  --rule: #ddd4c4;
  --brass: #8a5a28;
  --up: #1b6842;
  --down: #9a3a28;
  --warn: #8a5a12;
  --real: #1c1915;
  --evp: #1b6842;
  --evm: #8a5a28;
  --chip: #efe6d6;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
  --sans: "Avenir Next", "Segoe UI", sans-serif;
  --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme]) {
    color-scheme: dark;
    --bg: #121410;
    --paper: #1b1e19;
    --ink: #e8e3d7;
    --muted: #aaa494;
    --rule: #31362e;
    --brass: #e0c089;
    --up: #8fcead;
    --down: #f0a090;
    --warn: #e6c27a;
    --real: #e8e3d7;
    --evp: #8fcead;
    --evm: #e0c089;
    --chip: #262a23;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #121410;
  --paper: #1b1e19;
  --ink: #e8e3d7;
  --muted: #aaa494;
  --rule: #31362e;
  --brass: #e0c089;
  --up: #8fcead;
  --down: #f0a090;
  --warn: #e6c27a;
  --real: #e8e3d7;
  --evp: #8fcead;
  --evm: #e0c089;
  --chip: #262a23;
}
:root[data-theme="light"] { color-scheme: light; }
* { box-sizing: border-box; }
html { background: var(--bg); }
body {
  margin: 0 auto;
  max-width: 1080px;
  padding: 32px 24px 88px;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 16px;
  line-height: 1.5;
}
h1, h2, h3 { font-family: var(--serif); font-weight: 500; letter-spacing: -0.02em; }
h1 { font-size: 2.35rem; line-height: 1.12; margin: 0.2rem 0 0.8rem; max-width: 18ch; }
h2 { font-size: 1.55rem; margin: 0 0 0.4rem; }
h2 span {
  font-family: var(--mono);
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  color: var(--brass);
  margin-right: 0.4rem;
  position: relative;
  top: -0.35rem;
}
h3 { font-size: 1.15rem; margin: 0 0 0.35rem; }
p { margin: 0.4rem 0 0.8rem; }
.kicker {
  font-family: var(--mono);
  font-size: 0.72rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--brass);
  margin: 0;
}
.lede { max-width: 68ch; font-size: 1.05rem; }
.caption, .quiet { color: var(--muted); font-size: 0.92rem; }
.sources { font-family: var(--mono); font-size: 0.78rem; color: var(--muted); }
.sources span { color: var(--brass); margin-right: 0.35rem; margin-left: 0.8rem; }
.sources span:first-child { margin-left: 0; }
.banner {
  border-left: 3px solid var(--brass);
  padding: 0.2rem 0 0.2rem 0.8rem;
  color: var(--brass);
  font-family: var(--mono);
  font-size: 0.82rem;
  letter-spacing: 0.02em;
}
.top-row { display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
.theme { display: flex; gap: 0.35rem; }
.theme button, .filters button {
  background: transparent;
  color: var(--ink);
  border: 1px solid var(--rule);
  font-family: var(--mono);
  font-size: 0.72rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.35rem 0.55rem;
  cursor: pointer;
}
.theme button:hover, .filters button:hover { border-color: var(--brass); }
.strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
  margin: 1.5rem 0 2.2rem;
}
.strip div { padding: 0.85rem 1rem 0.9rem 0; border-bottom: 1px solid var(--rule); }
.strip p { margin: 0; color: var(--muted); font-size: 0.75rem; letter-spacing: 0.06em; text-transform: uppercase; }
.strip strong {
  display: block;
  margin: 0.2rem 0;
  font-family: var(--serif);
  font-size: 1.45rem;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
.strip em { font-style: normal; color: var(--muted); font-size: 0.82rem; }
section { margin: 2.4rem 0; }
.legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.1rem; list-style: none; padding: 0; margin: 0 0 0.4rem; }
.legend li { display: flex; align-items: center; gap: 0.4rem; font-size: 0.82rem; color: var(--muted); }
.legend i, .s-real, .s-evp, .s-evm { background: transparent; }
.legend i { width: 1.1rem; height: 0; border-top: 2px solid var(--ink); display: inline-block; }
.legend .s-evp { border-top-color: var(--evp); }
.legend .s-evm { border-top-color: var(--evm); border-top-style: dashed; }
.legend .s-dot-evp { border: none; height: 0.45rem; width: 0.45rem; border-radius: 50%; background: var(--evp); }
.legend .s-dot-evm { border: 1.5px solid var(--evm); height: 0.45rem; width: 0.45rem; border-radius: 50%; background: transparent; }
svg.chart { width: 100%; height: auto; display: block; }
svg.chart .s-real, svg.chart .s-evp, svg.chart .s-evm, svg.chart .s-zero, svg.chart .s-alert, svg.chart .s-grid, svg.chart .s-split {
  fill: none;
  vector-effect: non-scaling-stroke;
}
svg.chart .s-real { stroke: var(--real); }
svg.chart .s-evp { stroke: var(--evp); }
svg.chart .s-evm { stroke: var(--evm); }
svg.chart .s-zero { stroke: var(--muted); stroke-dasharray: 2 4; }
svg.chart .s-alert { stroke: var(--down); stroke-dasharray: 4 3; }
svg.chart .s-grid { stroke: var(--rule); }
svg.chart .s-dot-evp { fill: var(--evp); stroke: none; opacity: 0.72; }
svg.chart .s-dot-evm { fill: none; stroke: var(--evm); }
svg.chart .s-split { fill: none; stroke: var(--warn); }
svg.chart .tick { fill: var(--muted); font-size: 11px; font-family: var(--sans); }
.lesson {
  margin: 1.2rem 0 1.6rem;
  padding: 0.4rem 0 0.2rem 1rem;
  border-left: 3px solid var(--down);
  background: var(--paper);
}
.filters {
  border: 1px solid var(--rule);
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem 0.9rem;
  padding: 0.7rem 0.8rem 0.8rem;
  margin: 0.8rem 0 1rem;
}
.filters legend { padding: 0 0.3rem; color: var(--muted); font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; }
.filters label { font-family: var(--mono); font-size: 0.78rem; }
.seg {
  border-top: 1px solid var(--rule);
  padding: 1rem 0 0.4rem;
}
.seg header { display: grid; grid-template-columns: 1fr minmax(220px, 320px); gap: 1rem; align-items: end; }
.pills { display: flex; gap: 0.4rem; flex-wrap: wrap; }
.pill {
  font-family: var(--mono);
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  border: 1px solid var(--rule);
  color: var(--muted);
  padding: 0.12rem 0.4rem;
}
.pill.good { color: var(--up); border-color: var(--up); }
.nstat p { margin: 0.35rem 0 0; font-family: var(--mono); font-size: 0.75rem; color: var(--muted); }
.meter { position: relative; height: 8px; background: var(--chip); }
.meter > span { display: block; height: 100%; background: var(--brass); }
.meter.over > span { background: var(--down); }
.meter .tick { position: absolute; top: -3px; width: 1px; height: 14px; background: var(--ink); }
.ci-axis, .ci-row {
  display: grid;
  grid-template-columns: 8.5rem 1fr minmax(11rem, 16rem);
  gap: 0.6rem;
  align-items: center;
}
.ci-row { margin: 0.28rem 0; font-size: 0.86rem; }
.ci-row span { color: var(--muted); font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.04em; }
.ci-row strong { font-weight: 500; font-variant-numeric: tabular-nums; font-size: 0.82rem; }
.ci-track { position: relative; height: 16px; }
.ci-track .zero { position: absolute; top: 0; width: 1px; height: 16px; background: var(--ink); }
.ci-track .bar { position: absolute; top: 7px; height: 2px; background: var(--down); }
.ci-track .bar.up { background: var(--up); }
.ci-track .dot {
  position: absolute;
  top: 4px;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--down);
  transform: translateX(-50%);
}
.ci-track .dot.up { background: var(--up); }
.axis { position: relative; height: 1.2rem; }
.axis em {
  position: absolute;
  top: 0;
  transform: translateX(-50%);
  font-style: normal;
  font-family: var(--mono);
  font-size: 0.68rem;
  color: var(--muted);
}
.axis em:first-child { transform: none; }
.axis em:last-child { transform: translateX(-100%); }
.notes { margin: 0.4rem 0 0.8rem; padding-left: 1.1rem; color: var(--muted); font-size: 0.88rem; }
.risk-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.4rem; }
.coverage { margin-top: 1.2rem; }
.gaps { padding-left: 1.1rem; }
.gaps li { margin: 0.25rem 0; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 0.86rem; }
th { text-align: left; font-weight: 500; color: var(--muted); font-size: 0.72rem; letter-spacing: 0.04em; text-transform: uppercase; }
td, th { padding: 0.45rem 0.7rem 0.45rem 0; border-bottom: 1px solid var(--rule); vertical-align: top; white-space: nowrap; }
footer { border-top: 1px solid var(--rule); margin-top: 2rem; padding-top: 1rem; color: var(--muted); font-size: 0.88rem; }
footer p { max-width: 78ch; }
[hidden] { display: none !important; }
@media (max-width: 800px) {
  .strip, .risk-grid, .seg header { grid-template-columns: 1fr; }
  h1 { font-size: 1.9rem; }
  .ci-axis, .ci-row { grid-template-columns: 1fr; }
  .ci-row strong { margin-bottom: 0.4rem; }
}
"""

_SCRIPT = """
(function () {
  var root = document.documentElement;
  var key = "clvlab-theme";
  function apply(theme) {
    if (theme) root.setAttribute("data-theme", theme);
    else root.removeAttribute("data-theme");
  }
  try {
    var saved = localStorage.getItem(key);
    if (saved === "light" || saved === "dark") apply(saved);
  } catch (err) {}
  document.querySelectorAll("[data-theme-set]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var theme = btn.getAttribute("data-theme-set");
      if (theme === "system") {
        apply(null);
        try { localStorage.removeItem(key); } catch (err) {}
      } else {
        apply(theme);
        try { localStorage.setItem(key, theme); } catch (err) {}
      }
    });
  });
  var boxes = Array.prototype.slice.call(document.querySelectorAll("[data-segment-filter]"));
  function paint() {
    var active = boxes.filter(function (box) { return box.checked; }).map(function (box) { return box.value; });
    var all = boxes.length === 0 || active.length === boxes.length;
    document.querySelectorAll("[data-segment]").forEach(function (el) {
      var name = el.getAttribute("data-segment");
      el.hidden = !all && active.indexOf(name) === -1;
    });
  }
  boxes.forEach(function (box) { box.addEventListener("change", paint); });
  var showAll = document.getElementById("show-all");
  if (showAll) {
    showAll.addEventListener("click", function () {
      boxes.forEach(function (box) { box.checked = true; });
      paint();
    });
  }
})();
"""
