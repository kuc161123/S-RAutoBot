# Opportunity Scanner — walk-forward backtest (8 Dec 2026)

Question: should the Apex Desk trade the Opportunity Scanner (engine v1.1, the
dashboard's "trading partner") instead of the Shadow Book?

## Method

* Data: Hyperliquid public candles, fetched 8 Dec 2026 — daily (up to 1,600 bars)
  and 4H (4,990 bars, from 28 Aug 2024) for the 105 perps that pass the scanner's
  liquidity gate today (37 crypto, 49 stocks, 6 commodities, 6 index/ETF, 2 FX, 5 other).
* Rules replayed bar by bar with no look-ahead (`scanner_backtest_20261208/bt_worker.js`):
  daily setup from the 300 closed daily bars before each 4H candle; the 4H trigger from
  the 120 closed 4H bars; entry at the next 4H open + 0.03% slippage; fees 0.045% per
  fill; stop first when a candle touches both; half at T1 with the stop to entry, rest
  at T2; 60-day time stop; one trade per impulse leg; portfolio max 6 open at 1% risk.
* Live entry rule (what `apex_bot/scanner.py` emits): grade A/A+ (score >= 7), 4H entry
  signal, price in the zone or <= 2% through it, R:R >= 1.5 to T1 and >= 2.5 blended.
* Funding history was not available: the funding points are assumed +0.5 (neutral).
  Spread was not checked historically.

## Result — no edge

| Variant | Trades | Win % | Avg R | PF | Sum R | Book at 1% risk | Max DD |
|---|---|---|---|---|---|---|---|
| **Live rule (A/A+, 4H trigger)** | 96 | 37.5 | +0.02 | 1.03 | +1.8 | −3.1% | 12.8% |
| Same, B and better | 106 | 37.7 | −0.01 | 0.99 | −0.9 | −2.8% | 11.9% |
| Same, every grade | 110 | 36.4 | −0.05 | 0.92 | −5.7 | −4.3% | 11.9% |
| Same, funding points 0 | 75 | 38.7 | +0.10 | 1.15 | +7.1 | −1.3% | 10.1% |
| Same, 30-day time stop | 98 | 40.8 | −0.01 | 0.98 | −1.2 | −9.5% | 13.1% |
| A/A+ without the 4H trigger | 250 | 31.6 | −0.14 | 0.80 | −34.1 | −20.8% | 26.2% |
| Every grade, no trigger | 459 | 31.8 | −0.12 | 0.83 | −54.3 | −39.5% | 46.2% |

Live rule by half-year: 2024H2 −0.18R (5) · 2025H1 −0.41R (15) · 2025H2 +0.44R (29) ·
2026H1 +0.19R (16) · 2026H2 −0.23R (31). Only one half-year was clearly positive.
By class: crypto +0.00R (77), stocks −0.23R (13), commodities +1.66R (4 — too few).
A+ (8+) did worse than A (7–8): −0.05R vs +0.10R — the score does not rank outcomes.
Exits: 60 stops, 12 break-even, 6 target 2, 18 time stops: target 1 (the leg end) is
rarely reached.

Caveats: survivorship (only markets liquid today), 2.3 years, no funding cost, no
spread history. These flatter the result, so the true figure is likely worse.

## Decision

Not switched on. The 4H trigger is the only part that helps (without it the rule
loses 0.12–0.14R a trade). The integration (`apex_bot/scanner.py`, the "scanner" desk
source) is kept on the `scanner-signal-source` branch, off main, so nothing deploys.
