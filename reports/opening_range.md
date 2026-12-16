# Strategy D: opening range breakout on stocks in play

Zarattini, Barbon and Aziz (2024), SSRN 4729284. Paper settings throughout; nothing was tuned here.

**Result: the signal is real before costs, but it does not survive realistic fills.**

Return a year (simple average) and Sharpe ratio, without leverage:

| Ranges and ranking from | Period | No cost | Paper's commission | Measured cost, median | Measured cost, trimmed mean |
|---|---|---|---|---|---|
| Consolidated data | 2016-2023 | +17.7% (2.67) | +12.6% (1.89) | -19.2% (-2.89) | -35.4% (-5.32) |
| Consolidated data | 2024-2026 | +18.3% (2.36) | +13.2% (1.70) | -18.0% (-2.32) | -33.8% (-4.36) |
| IEX, as traded live | 2020-2023 | +18.7% (2.38) | +12.9% (1.64) | -18.3% (-2.33) | -43.1% (-5.48) |
| IEX, as traded live | 2024-2026 | +5.4% (0.77) | +0.3% (0.04) | -31.0% (-4.45) | -55.3% (-7.94) |

With the paper's leverage (4x) and commission, 2016-2023 gives +28.3% a year and a Sharpe ratio of 2.16. The paper
reports 41.6% and 2.81. It counts commission only, no spread or slippage.

## Why costs decide it

The stop loss sits 10% of the daily range from the entry, about 0.35% of the price. About 86% of trades lose, and
the rest have to pay for them. A sample of about 590 trades from 2024-2026 per data source was repriced with the
quotes in force 0.2 seconds after each trigger. A round trip cost a median of 17 to 18 bps and a trimmed mean of 26 to 28 bps.

## Method

- Every possible ticker of one to four letters was queried, so delisted companies are included. Tickers with five
  letters are not.
- The order of entry and stop inside one minute was settled with individual trades wherever it mattered. One-minute
  bars alone leave a range from very good to ruinous.
- Costs measured on 2024-2026 trades are applied to all years, at the same rate for every trade.
- Borrow limits on short sales are not modelled. Live, stocks that cannot be borrowed are skipped.
- IEX opening data start in August 2020.

Code: `qtp/strategies/opening_range/` (`data.py`, `backtest.py`, `ticks.py`, `report.py`).
