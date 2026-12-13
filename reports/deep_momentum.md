# Strategy A: deep momentum

Selected on the development period: **lstm_cost** (LSTM, paper features, net-of-cost Sharpe loss).

## Development period

2019-07-01 to 2023-12-31. These figures chose the variant, so they are biased upwards.

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long_only | +0.28 | +0.07 | -0.67 | +1.41 | +0.28 | +1.82% | +1.86% | 7.50% | -14.2% | 0.01 | 0.04% | +0.30 |
| lstm | +0.29 | +0.14 | -0.65 | +1.43 | +0.33 | +0.59% | +0.68% | 2.13% | -5.0% | 0.01 | 0.09% | +0.07 |
| lstm_cost | +0.35 | +0.18 | -0.56 | +1.46 | +0.37 | +0.56% | +0.60% | 1.64% | -3.8% | 0.01 | 0.04% | +0.06 |
| lstm_plus | +0.29 | +0.12 | -0.62 | +1.39 | +0.31 | +0.89% | +0.97% | 3.26% | -7.4% | 0.01 | 0.08% | +0.12 |
| macd | +0.12 | +0.05 | -0.71 | +0.91 | +0.19 | +0.44% | +0.78% | 4.74% | -12.3% | 0.03 | 0.34% | -0.04 |
| sign | +0.12 | +0.08 | -0.82 | +1.09 | +0.22 | +0.46% | +0.99% | 5.10% | -14.8% | 0.05 | 0.53% | -0.07 |

## Final test period

2024-01-01 to 2026-12-11. Settings were frozen before this was run.

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long_only | +1.27 | +0.59 | +0.31 | +2.34 | +1.27 | +8.09% | +8.14% | 6.30% | -6.4% | 0.01 | 0.05% | +0.32 |
| sign | +0.93 | +0.28 | -0.12 | +2.06 | +0.99 | +4.51% | +4.82% | 4.88% | -5.8% | 0.04 | 0.30% | +0.19 |
| macd | +0.61 | +0.05 | -0.37 | +1.57 | +0.68 | +2.76% | +3.06% | 4.61% | -6.3% | 0.03 | 0.29% | +0.13 |
| lstm | +0.06 | -0.31 | -0.90 | +0.95 | +0.73 | +0.04% | +0.54% | 0.75% | -1.1% | 0.07 | 0.50% | +0.02 |
| lstm_cost | +1.48 | +0.88 | +0.53 | +2.55 | +1.60 | +0.98% | +1.06% | 0.66% | -0.6% | 0.01 | 0.08% | +0.03 |
| lstm_plus | +0.54 | +0.11 | -0.49 | +1.64 | +0.65 | +1.14% | +1.37% | 2.14% | -2.6% | 0.03 | 0.23% | +0.08 |

Other statistics:

| Variant | Sortino | Calmar | Win rate | Profit factor | Expectancy bps | Holding days | Closing fills | Gross exposure | Days invested | P(Sharpe>0) | Deflated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long_only | +1.82 | +1.27 | 87.6% | 23.37 | +707.6 | 531.89 | 1,465 | 0.99 | 100% | 98.4% | 97.2% |
| sign | +1.27 | +0.78 | 71.3% | 1.61 | +60.1 | 200.65 | 1,704 | 0.98 | 100% | 94.0% | 91.0% |
| macd | +0.85 | +0.44 | 56.0% | 1.41 | +59.9 | 196.01 | 3,654 | 0.85 | 100% | 85.1% | 79.5% |
| lstm | +0.08 | +0.04 | 48.8% | 1.06 | +2.5 | 14.47 | 6,128 | 0.19 | 100% | 54.1% | 45.4% |
| lstm_cost | +2.15 | +1.56 | 60.7% | 2.69 | +76.5 | 93.52 | 1,275 | 0.12 | 100% | 99.3% | 98.7% |
| lstm_plus | +0.76 | +0.43 | 55.1% | 1.40 | +28.1 | 51.09 | 3,142 | 0.34 | 100% | 82.1% | 75.8% |

"Deflated" is the probability that the true Sharpe ratio exceeds what the best of the tried variants would show by luck.

## Cost and execution sensitivity

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm_cost@cost0x | +1.59 | +0.99 | +0.63 | +2.65 | +1.59 | +1.05% | +1.05% | 0.66% | -0.6% | 0.01 | 0.00% | +0.03 |
| lstm_cost@cost0.5x | +1.53 | +0.94 | +0.58 | +2.59 | +1.60 | +1.02% | +1.06% | 0.66% | -0.6% | 0.01 | 0.04% | +0.03 |
| lstm_cost | +1.48 | +0.88 | +0.53 | +2.55 | +1.60 | +0.98% | +1.06% | 0.66% | -0.6% | 0.01 | 0.08% | +0.03 |
| lstm_cost@cost2x | +1.30 | +0.71 | +0.35 | +2.37 | +1.55 | +0.87% | +1.03% | 0.66% | -0.6% | 0.01 | 0.17% | +0.03 |
| lstm_cost@33k | +1.47 | +0.83 | +0.50 | +2.45 | +1.61 | +0.86% | +0.94% | 0.58% | -0.5% | 0.01 | 0.08% | +0.02 |
| lstm_cost@fail5pct | +1.44 | +0.84 | +0.49 | +2.48 | +1.56 | +0.96% | +1.04% | 0.66% | -0.6% | 0.01 | 0.08% | +0.03 |

`@33k` uses the real per-strategy capital with whole shares; `@fail5pct` makes 5% of fills fail.

## By year and market regime

| Group | Days | Annual mean net | Sharpe net |
| --- | --- | --- | --- |
| 2024 | 252 | +1.05% | +1.29 |
| 2025 | 250 | +1.23% | +1.83 |
| 2026 | 238 | +0.63% | +1.51 |
| high SPY volatility | 375 | +1.66% | +2.37 |
| low SPY volatility | 365 | +0.28% | +0.45 |

Live 20% drawdown stop would have fired: never. Backtests continue past that point so that the signal is measured over the whole period.

## Seed stability

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm@seed1 | -0.07 | -0.38 | -0.97 | +0.83 | +0.66 | -0.08% | +0.69% | 1.05% | -1.2% | 0.11 | 0.77% | +0.02 |
| lstm@seed2 | -0.13 | -0.39 | -1.17 | +0.72 | +0.45 | -0.10% | +0.33% | 0.74% | -1.3% | 0.06 | 0.43% | +0.01 |
| lstm@seed3 | -0.19 | -0.57 | -1.19 | +0.89 | +0.70 | -0.15% | +0.56% | 0.81% | -1.8% | 0.10 | 0.71% | +0.02 |
| lstm_cost@seed1 | +0.64 | +0.30 | -0.32 | +1.65 | +0.91 | +0.42% | +0.59% | 0.66% | -0.8% | 0.02 | 0.17% | +0.02 |
| lstm_cost@seed2 | +1.04 | +0.74 | -0.08 | +2.09 | +1.36 | +0.49% | +0.64% | 0.47% | -0.6% | 0.02 | 0.15% | +0.01 |
| lstm_cost@seed3 | +1.11 | +0.45 | +0.15 | +2.16 | +1.15 | +1.37% | +1.42% | 1.23% | -1.3% | 0.01 | 0.05% | +0.05 |
| lstm_plus@seed1 | +0.73 | +0.32 | -0.27 | +1.75 | +0.84 | +0.91% | +1.06% | 1.25% | -1.3% | 0.02 | 0.14% | +0.04 |
| lstm_plus@seed2 | +0.39 | -0.05 | -0.60 | +1.43 | +0.54 | +1.31% | +1.84% | 3.50% | -3.8% | 0.07 | 0.53% | +0.13 |
| lstm_plus@seed3 | +0.41 | -0.02 | -0.62 | +1.53 | +0.50 | +0.57% | +0.71% | 1.43% | -1.9% | 0.02 | 0.14% | +0.05 |

## Risk events in the selected run

None.
