# clvlab

Measure closing line value. Apply multiple-testing guardrails. Report bankroll risk separately from the price.

clvlab does not place bets, scrape bookmakers, or claim that a strategy wins. A rising bankroll is not evidence of an edge. The number this toolkit is built around is

```text
CLV = decimal odds taken × fair closing probability − 1
```

That is the expected return per unit stake if the de-vigged closing probability is the true win probability. It is an estimate, and the de-vig method is part of the estimate.

## The variance lesson

The synthetic log shipped in `examples/` is labeled `synthetic example` on every row. It is not a track record.

`square_longshot` is 48 settled bets on underdogs. Both de-vigs say the prices were bad:

| | Power de-vig | Multiplicative de-vig |
| --- | ---: | ---: |
| Mean CLV | −5.20% | −3.00% |
| Closing-line expected profit | −24.97 units | −14.40 units |
| Realized profit | **+140.27 units** | **+140.27 units** |

Half the bets won and half lost. The odds were above 2, so an even split of results still books a profit. The closing line says that split was luck. The same log's bankroll tells a different aggregate story: it starts at 1,000, falls to about 700 during a cold streak (max drawdown 30%, past the 25% warning), and finishes at **914.07**. Closing-line expected bankroll at the end is about **998** (power) and **1,012** (multiplicative). The book is behind its prices, and the one segment that "made money" is the segment with negative CLV.

That is the chart the dashboard opens with.

## Quickstart

Python 3.11 or newer. The core uses only the standard library. `pytest` is the test dependency.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m clvlab demo --out-dir examples --bankroll 1000
```

Open `examples/synthetic_dashboard.html` in a browser. The page is one file: inline SVG, no external fonts, images, or scripts beyond a short theme and filter snippet. It still renders if that snippet does not run.

Without installing the package:

```bash
PYTHONPATH=. python -m pytest
PYTHONPATH=. python -m clvlab demo --out-dir examples
```

## Commands

```bash
python -m clvlab validate \
  --bets examples/synthetic_bets.csv \
  --closings examples/synthetic_closings.csv

python -m clvlab report \
  --bets examples/synthetic_bets.csv \
  --closings examples/synthetic_closings.csv \
  --bankroll 1000

python -m clvlab dashboard \
  --bets examples/synthetic_bets.csv \
  --closings examples/synthetic_closings.csv \
  --out report.html \
  --bankroll 1000

python -m clvlab make-synthetic --out-dir examples
```

`validate` exits 2 when the schema fails and names the row and the field. `--synthetic` forces the banner on a dashboard; the banner also appears on its own when every bet row is tagged synthetic.

## Architecture

```text
bets.csv + closings.csv
        │
        ▼
   schema.py          required fields, odds, timezone, market family
        │
        ▼
    devig.py          power and multiplicative fair probabilities
        │
        ▼
    stats.py          cluster intervals, Bonferroni, BH, holdout, proven
        │
        ▼
   staking.py         1-unit test stake, or ¼ Kelly, then the caps
        │
        ▼
  dashboard.py        one self-contained HTML file
```

`analysis.py` joins a bet to the closing market `(match_id, market)` and builds the series the report draws. `synthetic.py` builds the example and refuses to write it if the variance lesson or the gates stop holding.

## Methodology

### Two de-vigs, always

Raw implied probability is `1 / decimal_odds`. The book sum is above 1 when the market is overround. There is no unique way to remove that margin.

Multiplicative de-vig divides each implied probability by the sum.

Power de-vig finds `k > 0` such that

```text
sum_i (1 / odds_i) ^ (1 / k) = 1
```

and uses those terms as the fair probabilities. The usual power exponent is `alpha = 1 / k`. Overround markets have `alpha > 1` and `k < 1`. The root is found by bisection.

On a symmetric market both methods return 1/2. On a skewed market they do not. For the close 1.50 / 4.50 / 6.00:

| Outcome | Power | Multiplicative |
| --- | ---: | ---: |
| Home | 0.6496 | 0.6316 |
| Draw | 0.2018 | 0.2105 |
| Away | 0.1486 | 0.1579 |

A bet on home at 1.55 is about **+0.7%** CLV under power and about **−2.1%** under multiplicative. The sign flipped. The synthetic segment `devig_split` is six three-way bets built so this happens on purpose. A result that exists under only one removal of the overround is not treated as a result.

### Intervals

The mean is the arithmetic mean of per-bet CLV. The standard error is match-clustered. Bets on the same match share a game and often the same closing error, so the match is the independent unit:

```text
Var(mean) = [G / (G − 1)] × (1 / n²) × Σ_g (Σ_{i in g} (y_i − mean))²
```

With one bet per match this equals the usual `s² / n`. A single cluster cannot support the formula, and the report falls back to the iid standard error and says so. Critical values are Student-t quantiles on `G − 1` degrees of freedom (or `n − 1` in the fallback), from the regularized incomplete beta function. There is no SciPy dependency.

### Candidate and proven are different questions

`m` is the number of segments in the log, including thin ones. Searching more slices spends the error budget.

**Candidate.** A segment is flagged only when all of these hold:

- at least 30 settled, CLV-measured bets in the training window
- the Bonferroni lower bound on that window is above zero under **both** de-vigs (`alpha / m`, two-sided)
- the holdout mean is strictly positive under **both** de-vigs

The training window is the earliest `floor(70%)` of the settled CLV-measured bets, in placement order (`(n × 70) // 100`, so the split does not slip on binary floating point). The holdout is the chronological remainder, which is at least 30%. File order is irrelevant. Open bets and bets without a complete close are not in this sample.

**Proven.** At least 100 settled CLV-measured bets, and a two-sided 95% lower bound above zero under both de-vigs. This gate is not divided by `m`. It assumes the segment was nominated before the extra sample arrived. Running it on every slice you can invent reopens the search. If a segment passes proven and fails the candidate screen, the report says to treat that as exploratory unless the segment was pre-registered.

Benjamini-Hochberg q-values are reported next to the screen. They do not promote a segment. A small q-value on a negative mean is evidence of a bad price, not of an edge.

In the synthetic log, with `m = 7`:

| Segment | What it is for |
| --- | --- |
| `square_longshot` | Negative CLV, positive profit. Not promoted. |
| `model_a` | Positive CLV, 72 bets. **Candidate**, not proven. |
| `proven_model` | 120 bets, both 95% lower bounds near +1.5%. **Proven** and candidate. |
| `overfit_angle` | Training bound above zero, holdout mean negative. Not a candidate, even though the full-sample 95% interval is above zero. |
| `thin_hook` | 16 training bets. Below the 30-bet screen. |
| `big_noise` | 110 bets, mean near zero, 95% lower bound about −0.57%. Sample size without a positive interval is not proof. |
| `devig_split` | Power and multiplicative CLV have opposite signs. |

### Staking

Unproven segments get a fixed **1 unit** test stake. Proven segments get **quarter Kelly**

```text
f* = (odds × p − 1) / (odds − 1)
stake = round_half_up(0.25 × f* × bankroll)
```

rounded to whole units. `p` is a probability you supply (`model_prob` in the CSV). If the log has no model probability, the retrospective illustration uses the smaller of the two de-vigged closing probabilities and labels it hindsight. The close is the benchmark, not a number available when the bet was placed.

Hard caps, applied again after rounding so the integer cannot step through them:

- at most **2%** of current bankroll on one bet
- at most **10%** of current bankroll open, including this bet

A drawdown of **25%** from peak sets a warning and does not by itself zero the stake. The synthetic log breaches the exposure cap on purpose (peak open exposure about 22.9%, ending about 17.5% against a 10% cap). The staking table shows the logged stake next to the stake the policy would have written: 40 units logged, against a 1-unit test stake or about 5 units of quarter Kelly.

### What is in the sample

| Status | Profit | CLV inference | Exposure |
| --- | --- | --- | --- |
| win, loss, push | yes | yes, if the close is complete | until kickoff |
| open | no | no | from placement onward |
| void | no | no | no |

A complete close is both sides of a two-way market (`ml`, `totals`, `ah`, `spread`, `ou`, `dnb`, `btts`, …) or home/draw/away for `1x2` (aliases `1`, `X`, `2`). Coverage in the example is 99.8% because one settled bet has no closing row.

## Schema

Bet log columns: `bet_id`, `match_id`, `market`, `outcome`, `kickoff`, `placed_at`, `book_odds`, `stake`, `segment`, `status`. Optional: `model_prob`, `data_note`.

Closing columns: `match_id`, `market`, `outcome`, `kickoff`, `closing_odds`.

`status` is `win`, `loss`, `push`, `void`, or `open`. Decimal odds must be greater than 1. Timestamps must be ISO-8601 with a timezone offset (`2024-08-01T15:00:00Z`). The same `match_id` cannot carry two kickoffs. Extra columns are ignored.

```text
row 4: missing required field 'kickoff'
row 12: book_odds must be greater than 1, got '0.91'
row 2: kickoff is not a valid ISO-8601 datetime: 'tomorrow'
```

## Tests

```bash
pytest
```

The suite covers the power root (including the symmetric, heavy-favorite, and three-way cases), cluster standard errors against the score formula, Student-t quantiles, Bonferroni and Benjamini-Hochberg, the chronological holdout, each failed candidate condition, the proven gate, staking caps and half-up rounding, schema errors, HTML escaping, and the synthetic story above. Generating the example twice writes the same CSV.

## License

MIT. See [LICENSE](LICENSE).
