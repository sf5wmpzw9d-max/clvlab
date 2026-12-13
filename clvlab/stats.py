"""Sampling uncertainty for mean CLV, multiplicity control, and promotion gates.

Intervals are match-clustered. Bets on the same match share a game script and
often the same closing error, so the standard error treats the match as the
independent unit. With one bet per match the cluster formula matches the usual
iid standard error of the mean.

The candidate screen and the proven gate answer different questions:

* ``CANDIDATE`` — a segment survived a search. Training CLV must clear a
  Bonferroni lower bound under both de-vigs, and the chronological holdout
  mean must be positive under both de-vigs.
* ``PROVEN`` — a nominated segment has at least 100 settled CLV-measured bets
  and a two-sided 95% lower bound above zero under both de-vigs. This gate is
  not multiplicity-adjusted. Applying it to every slice you can invent reopens
  the search problem the candidate screen exists to constrain.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass


class StatsError(ValueError):
    """A statistical summary was asked for inputs that cannot support it."""


@dataclass(frozen=True)
class MeanEstimate:
    """Mean of one CLV series and the standard error of that mean."""

    n: int
    n_clusters: int
    mean: float
    std_error: float
    df: int
    method: str

    @property
    def defined(self) -> bool:
        return self.n >= 2 and math.isfinite(self.std_error)


@dataclass(frozen=True)
class ScoredPoint:
    """One settled, CLV-measured bet used by the promotion gates."""

    bet_id: str
    placed_at: object
    match_id: str
    clv_power: float
    clv_mult: float


@dataclass(frozen=True)
class SegmentSample:
    """Every segment in the search, including those with no measured bets."""

    segment: str
    points: tuple[ScoredPoint, ...]


@dataclass(frozen=True)
class BHResult:
    """Benjamini-Hochberg step-up result, aligned with the input p-values."""

    rejected: tuple[bool, ...]
    q_values: tuple[float, ...]


@dataclass(frozen=True)
class SegmentVerdict:
    """Candidate screen and proven gate for one segment."""

    segment: str
    n: int
    n_clusters_power: int
    n_train: int
    n_holdout: int
    mean_power: float | None
    mean_mult: float | None
    ci95_low_power: float | None
    ci95_high_power: float | None
    ci95_low_mult: float | None
    ci95_high_mult: float | None
    train_lower_power: float | None
    train_lower_mult: float | None
    holdout_mean_power: float | None
    holdout_mean_mult: float | None
    p_value_power: float | None
    p_value_mult: float | None
    q_value_power: float | None
    q_value_mult: float | None
    bh_positive_power: bool
    bh_positive_mult: bool
    candidate: bool
    proven: bool
    se_method_power: str
    se_method_mult: str
    notes: tuple[str, ...]


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for the incomplete beta function."""

    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""

    if a <= 0 or b <= 0:
        raise StatsError("incomplete beta parameters must be positive")
    if x < 0.0 or x > 1.0 or not math.isfinite(x):
        raise StatsError(f"incomplete beta x must be in [0, 1], got {x}")
    if x == 0.0 or x == 1.0:
        return x
    log_bt = (
        -_log_beta(a, b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t with ``df`` degrees of freedom."""

    if df <= 0 or not math.isfinite(df):
        raise StatsError(f"t degrees of freedom must be positive, got {df}")
    if not math.isfinite(t):
        return 1.0 if t > 0 else 0.0
    x = df / (df + t * t)
    a = df / 2.0
    b = 0.5
    if t >= 0.0:
        return 1.0 - 0.5 * regularized_incomplete_beta(a, b, x)
    return 0.5 * regularized_incomplete_beta(a, b, x)


def student_t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t. ``p`` is a probability in (0, 1)."""

    if not 0.0 < p < 1.0:
        raise StatsError(f"t quantile probability must be in (0, 1), got {p}")
    if df <= 0 or not math.isfinite(df):
        raise StatsError(f"t degrees of freedom must be positive, got {df}")
    if abs(p - 0.5) < 1e-15:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e8:
            raise StatsError("t quantile failed to bracket")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def two_sided_t_p(mean: float, std_error: float, df: int) -> float:
    """Two-sided p-value for H0: mean == 0."""

    if df <= 0:
        raise StatsError("p-value needs positive degrees of freedom")
    if not math.isfinite(mean) or not math.isfinite(std_error) or std_error < 0:
        raise StatsError("p-value needs a finite mean and a non-negative standard error")
    if std_error == 0.0:
        return 0.0 if mean != 0.0 else 1.0
    t_stat = abs(mean / std_error)
    p_value = 2.0 * (1.0 - student_t_cdf(t_stat, df))
    if p_value < 0.0:
        return 0.0
    if p_value > 1.0:
        return 1.0
    return p_value


def summarize_mean(values: Sequence[float], clusters: Sequence[str]) -> MeanEstimate:
    """Mean CLV with a match-clustered standard error.

    The cluster-robust variance of the sample mean (Liang-Zeger / Cameron-Miller
    form, with the ``G/(G-1)`` finite-sample factor) is

        Var(mean) = [G / (G - 1)] * (1 / n**2) * sum_g (sum_{i in g} (y_i - mean))**2

    When every cluster has one observation this equals ``s**2 / n``. A single
    cluster cannot support that formula, so the estimate falls back to the iid
    standard error and says so via ``method``.
    """

    if len(values) != len(clusters):
        raise StatsError(
            f"values and clusters differ in length ({len(values)} vs {len(clusters)})"
        )
    n = len(values)
    if n == 0:
        raise StatsError("cannot summarize an empty CLV series")
    ys = [float(v) for v in values]
    if any(not math.isfinite(v) for v in ys):
        raise StatsError("CLV values must be finite")
    labels = [str(c) for c in clusters]
    if any(not label for label in labels):
        raise StatsError("cluster id is empty")
    mean = sum(ys) / n
    if n == 1:
        return MeanEstimate(
            n=1,
            n_clusters=1,
            mean=mean,
            std_error=math.nan,
            df=0,
            method="undefined",
        )

    grouped: dict[str, list[float]] = defaultdict(list)
    for value, label in zip(ys, labels, strict=True):
        grouped[label].append(value)
    g_count = len(grouped)
    if g_count >= 2:
        score_sq = 0.0
        for members in grouped.values():
            score = sum(value - mean for value in members)
            score_sq += score * score
        variance = (g_count / (g_count - 1)) * score_sq / (n * n)
        if variance < 0.0 and variance > -1e-18:
            variance = 0.0
        return MeanEstimate(
            n=n,
            n_clusters=g_count,
            mean=mean,
            std_error=math.sqrt(variance),
            df=g_count - 1,
            method="cluster",
        )

    resid = sum((value - mean) ** 2 for value in ys)
    variance = resid / (n - 1) / n
    return MeanEstimate(
        n=n,
        n_clusters=1,
        mean=mean,
        std_error=math.sqrt(variance),
        df=n - 1,
        method="iid",
    )


def confidence_interval(
    estimate: MeanEstimate,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Two-sided mean interval at level ``1 - alpha``.

    The critical value is a Student-t quantile on the estimate's degrees of
    freedom (cluster count minus one, or ``n - 1`` for the iid fallback).
    Returns ``None`` when the standard error is undefined.
    """

    if not 0.0 < alpha < 1.0:
        raise StatsError(f"alpha must be in (0, 1), got {alpha}")
    if not estimate.defined:
        return None
    critical = student_t_ppf(1.0 - alpha / 2.0, estimate.df)
    half = critical * estimate.std_error
    return estimate.mean - half, estimate.mean + half


def bonferroni_alpha(alpha: float, m: int) -> float:
    """Family-wise Bonferroni level: ``alpha / m``."""

    if not 0.0 < alpha < 1.0:
        raise StatsError(f"alpha must be in (0, 1), got {alpha}")
    if m < 1:
        raise StatsError(f"Bonferroni needs at least one test, got m={m}")
    return alpha / m


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> BHResult:
    """Benjamini-Hochberg FDR step-up procedure.

    Rejects the ordered p-values through the largest rank ``k`` with
    ``p_(k) <= (k / m) * alpha``. Adjusted q-values use the same running
    minimum, so ``q <= alpha`` matches that rejection set.
    """

    if not 0.0 < alpha < 1.0:
        raise StatsError(f"alpha must be in (0, 1), got {alpha}")
    m = len(p_values)
    cleaned = [float(p) for p in p_values]
    for p_value in cleaned:
        if not math.isfinite(p_value) or p_value < 0.0 or p_value > 1.0:
            raise StatsError(f"p-values must lie in [0, 1], got {p_value}")
    if m == 0:
        return BHResult(rejected=(), q_values=())
    order = sorted(range(m), key=lambda i: (cleaned[i], i))
    q_values = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        candidate = cleaned[idx] * m / rank
        running = min(running, candidate)
        q_values[idx] = min(1.0, running)
    rejected = tuple(q <= alpha for q in q_values)
    return BHResult(rejected=rejected, q_values=tuple(q_values))


def chronological_split(
    points: Sequence[ScoredPoint],
    train_fraction: float = 0.70,
) -> tuple[list[ScoredPoint], list[ScoredPoint]]:
    """Earliest ``floor(train_fraction * n)`` bets, then the remainder.

    Sort key is ``(placed_at, bet_id)``, so file order does not matter and
    ties break on the bet id. The holdout is the chronological final portion
    and is at least ``1 - train_fraction`` of the measured sample.
    """

    if not 0.0 < train_fraction < 1.0:
        raise StatsError(f"train_fraction must be in (0, 1), got {train_fraction}")
    ordered = sorted(points, key=lambda point: (point.placed_at, point.bet_id))
    n_train = _train_size(len(ordered), train_fraction)
    return ordered[:n_train], ordered[n_train:]


def _train_size(n: int, train_fraction: float) -> int:
    """How many leading bets form the training window.

    A two-decimal fraction such as 0.70 uses integer arithmetic
    ``(n * 70) // 100`` so that ``floor(n * 0.70)`` cannot slip to ``n - 1``
    when ``n * 0.70`` is not exact in binary floating point.
    """

    percent = train_fraction * 100.0
    nearest = round(percent)
    if abs(percent - nearest) <= 1e-8:
        return (n * int(nearest)) // 100
    return int(math.floor(n * train_fraction + 1e-10))


def _pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.2f}%"


def _lower(estimate: MeanEstimate | None, alpha: float) -> tuple[float | None, tuple[float, float] | None]:
    if estimate is None:
        return None, None
    interval = confidence_interval(estimate, alpha)
    if interval is None:
        return None, None
    return interval[0], interval


def evaluate_segments(
    samples: Sequence[SegmentSample],
    *,
    alpha: float = 0.05,
    train_fraction: float = 0.70,
    min_train: int = 30,
    proven_min_n: int = 100,
) -> list[SegmentVerdict]:
    """Apply the candidate screen and the proven gate to every segment.

    ``m`` is the number of segments passed in, including empty ones. Bonferroni
    uses ``alpha / m`` on the training window only. The proven gate uses an
    ordinary 95% interval (``alpha``, default 0.05) on the full measured sample
    and does not divide by ``m``.

    A holdout mean counts as positive only when it is strictly greater than
    zero. Both de-vig methods must clear the training bound and the holdout,
    because a result that exists under only one removal of the overround is
    not a result.
    """

    if min_train < 1 or proven_min_n < 1:
        raise StatsError("sample-size gates must be positive")
    m = len(samples)
    if m == 0:
        return []
    family_alpha = bonferroni_alpha(alpha, m)
    p_power: list[float] = []
    p_mult: list[float] = []
    prepared: list[dict[str, object]] = []

    for sample in samples:
        train, holdout = chronological_split(sample.points, train_fraction)
        full_power = _estimate([point.clv_power for point in sample.points], sample.points)
        full_mult = _estimate([point.clv_mult for point in sample.points], sample.points)
        train_power = _estimate([point.clv_power for point in train], train)
        train_mult = _estimate([point.clv_mult for point in train], train)
        prepared.append(
            {
                "sample": sample,
                "train": train,
                "holdout": holdout,
                "full_power": full_power,
                "full_mult": full_mult,
                "train_power": train_power,
                "train_mult": train_mult,
            }
        )
        p_power.append(_p_or_one(full_power))
        p_mult.append(_p_or_one(full_mult))

    bh_power = benjamini_hochberg(p_power, alpha)
    bh_mult = benjamini_hochberg(p_mult, alpha)
    verdicts: list[SegmentVerdict] = []
    for idx, item in enumerate(prepared):
        sample = item["sample"]
        assert isinstance(sample, SegmentSample)
        train = item["train"]
        holdout = item["holdout"]
        assert isinstance(train, list) and isinstance(holdout, list)
        full_power = item["full_power"]
        full_mult = item["full_mult"]
        train_power = item["train_power"]
        train_mult = item["train_mult"]
        assert isinstance(full_power, MeanEstimate | None)
        assert isinstance(full_mult, MeanEstimate | None)
        assert isinstance(train_power, MeanEstimate | None)
        assert isinstance(train_mult, MeanEstimate | None)

        ci_power = confidence_interval(full_power, alpha) if full_power else None
        ci_mult = confidence_interval(full_mult, alpha) if full_mult else None
        train_low_power, _ = _lower(train_power, family_alpha)
        train_low_mult, _ = _lower(train_mult, family_alpha)
        hold_power = _mean_or_none([point.clv_power for point in holdout])
        hold_mult = _mean_or_none([point.clv_mult for point in holdout])
        mean_power = full_power.mean if full_power is not None else None
        mean_mult = full_mult.mean if full_mult is not None else None

        notes: list[str] = []
        candidate_ok = True
        if len(train) < min_train:
            candidate_ok = False
            notes.append(
                f"Not a candidate: training sample is {len(train)} settled CLV-measured bets (need {min_train})."
            )
        if train_low_power is None or train_low_power <= 0.0:
            candidate_ok = False
            notes.append(
                "Not a candidate: power-method Bonferroni lower bound on training "
                f"is {_pct(train_low_power)} (m={m}, alpha/{m}={family_alpha:.4f})."
            )
        if train_low_mult is None or train_low_mult <= 0.0:
            candidate_ok = False
            notes.append(
                "Not a candidate: multiplicative Bonferroni lower bound on training "
                f"is {_pct(train_low_mult)} (m={m}, alpha/{m}={family_alpha:.4f})."
            )
        if hold_power is None or hold_power <= 0.0:
            candidate_ok = False
            notes.append(
                f"Not a candidate: holdout mean CLV under power de-vig is {_pct(hold_power)}."
            )
        if hold_mult is None or hold_mult <= 0.0:
            candidate_ok = False
            notes.append(
                "Not a candidate: holdout mean CLV under multiplicative de-vig is "
                f"{_pct(hold_mult)}."
            )
        if candidate_ok:
            notes.append(
                "Candidate screen passed: training lower bounds clear the Bonferroni "
                f"line (m={m}) under both de-vigs, and both holdout means are positive."
            )

        n = len(sample.points)
        proven_ok = True
        low_power = ci_power[0] if ci_power else None
        low_mult = ci_mult[0] if ci_mult else None
        if n < proven_min_n:
            proven_ok = False
            notes.append(
                f"Not proven: {n} settled CLV-measured bets (the gate needs {proven_min_n})."
            )
        if low_power is None or low_power <= 0.0:
            proven_ok = False
            notes.append(
                f"Not proven: power-method 95% lower bound is {_pct(low_power)} (must be above 0)."
            )
        if low_mult is None or low_mult <= 0.0:
            proven_ok = False
            notes.append(
                "Not proven: multiplicative 95% lower bound is "
                f"{_pct(low_mult)} (must be above 0)."
            )
        if proven_ok:
            notes.append(
                "Proven gate passed: "
                f"{n} settled CLV-measured bets and both 95% lower bounds are above zero."
            )
        if proven_ok and not candidate_ok:
            notes.append(
                "Proven on the full sample while the candidate screen did not pass. "
                "Treat this as exploratory unless the segment was pre-registered."
            )

        q_power = bh_power.q_values[idx]
        q_mult = bh_mult.q_values[idx]
        verdicts.append(
            SegmentVerdict(
                segment=sample.segment,
                n=n,
                n_clusters_power=full_power.n_clusters if full_power is not None else 0,
                n_train=len(train),
                n_holdout=len(holdout),
                mean_power=mean_power,
                mean_mult=mean_mult,
                ci95_low_power=ci_power[0] if ci_power else None,
                ci95_high_power=ci_power[1] if ci_power else None,
                ci95_low_mult=ci_mult[0] if ci_mult else None,
                ci95_high_mult=ci_mult[1] if ci_mult else None,
                train_lower_power=train_low_power,
                train_lower_mult=train_low_mult,
                holdout_mean_power=hold_power,
                holdout_mean_mult=hold_mult,
                p_value_power=None if full_power is None or not full_power.defined else two_sided_t_p(
                    full_power.mean, full_power.std_error, full_power.df
                ),
                p_value_mult=None if full_mult is None or not full_mult.defined else two_sided_t_p(
                    full_mult.mean, full_mult.std_error, full_mult.df
                ),
                q_value_power=q_power,
                q_value_mult=q_mult,
                bh_positive_power=bool(
                    bh_power.rejected[idx] and mean_power is not None and mean_power > 0.0
                ),
                bh_positive_mult=bool(
                    bh_mult.rejected[idx] and mean_mult is not None and mean_mult > 0.0
                ),
                candidate=candidate_ok,
                proven=proven_ok,
                se_method_power=full_power.method if full_power is not None else "undefined",
                se_method_mult=full_mult.method if full_mult is not None else "undefined",
                notes=tuple(notes),
            )
        )
    return verdicts


def _estimate(values: Sequence[float], points: Sequence[ScoredPoint]) -> MeanEstimate | None:
    if len(values) == 0:
        return None
    return summarize_mean(values, [point.match_id for point in points])


def _p_or_one(estimate: MeanEstimate | None) -> float:
    if estimate is None or not estimate.defined:
        return 1.0
    return two_sided_t_p(estimate.mean, estimate.std_error, estimate.df)


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
