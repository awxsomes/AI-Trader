# Strategy C: statistical arbitrage

Selected on the development period: **pca_2.0_open** (PCA/OU including the first 45 minutes).

## Development period

2019-07-01 to 2023-12-31. These figures chose the variant, so they are biased upwards.

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca_2.0 | -0.97 | -0.97 | -2.42 | -0.01 | +0.87 | -1.57% | +1.41% | 1.61% | -8.5% | 0.49 | 2.99% | +0.01 |
| pca_2.0_flat | -4.61 | -4.61 | -6.78 | -3.06 | +0.95 | -2.83% | +0.59% | 0.62% | -12.2% | 0.57 | 3.46% | +0.00 |
| pca_2.0_nodelay | -1.29 | -1.29 | -2.58 | -0.13 | +0.96 | -1.77% | +1.34% | 1.38% | -9.2% | 0.51 | 3.11% | +0.01 |
| pca_2.0_open | -0.70 | -0.70 | -1.56 | +0.07 | +1.61 | -0.79% | +1.84% | 1.13% | -3.9% | 0.43 | 2.61% | +0.00 |
| pca_AL | -2.08 | -2.08 | -3.74 | -0.79 | +0.94 | -4.02% | +1.87% | 1.96% | -18.1% | 0.96 | 5.95% | +0.01 |
| pls_2.0 | -3.76 | -3.76 | -5.33 | -2.40 | -0.32 | -4.35% | -0.39% | 1.18% | -18.2% | 0.71 | 4.06% | -0.00 |
| pls_2.0_nodelay | -4.31 | -4.31 | -5.83 | -2.90 | -0.41 | -4.81% | -0.47% | 1.14% | -19.9% | 0.78 | 4.45% | +0.00 |
| pls_AL | -5.14 | -5.13 | -6.50 | -3.82 | +0.10 | -7.76% | +0.14% | 1.57% | -30.6% | 1.39 | 8.22% | +0.00 |

## Final test period

2024-01-01 to 2026-12-11. Settings were frozen before this was run.

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca_2.0 | -2.24 | -2.24 | -3.13 | -1.33 | -0.11 | -2.58% | -0.13% | 1.17% | -7.6% | 0.41 | 2.48% | -0.00 |
| pca_AL | -2.52 | -2.52 | -3.68 | -1.35 | +0.55 | -4.05% | +0.88% | 1.63% | -11.5% | 0.82 | 5.01% | -0.00 |
| pls_2.0 | -3.07 | -3.07 | -4.07 | -2.18 | +0.83 | -2.90% | +0.79% | 0.96% | -8.5% | 0.67 | 3.73% | -0.00 |
| pls_AL | -3.38 | -3.38 | -4.80 | -2.10 | +0.97 | -5.50% | +1.62% | 1.67% | -16.0% | 1.25 | 7.26% | -0.00 |
| pca_2.0_open | -1.00 | -1.00 | -2.15 | +0.13 | +1.07 | -1.03% | +1.09% | 1.03% | -4.2% | 0.35 | 2.12% | +0.00 |
| pca_2.0_flat | -6.43 | -6.43 | -7.50 | -5.44 | -0.33 | -2.91% | -0.14% | 0.46% | -8.3% | 0.47 | 2.81% | +0.00 |

Other statistics:

| Variant | Sortino | Calmar | Win rate | Profit factor | Expectancy bps | Holding days | Closing fills | Gross exposure | Days invested | P(Sharpe>0) | Deflated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca_2.0 | -2.67 | -0.34 | 47.1% | 0.94 | -3.0 | 1.44 | 9,302 | 0.22 | 76% | 0.0% | 0.0% |
| pca_AL | -3.10 | -0.35 | 46.3% | 0.95 | -2.0 | 1.43 | 18,026 | 0.39 | 96% | 0.0% | 0.0% |
| pls_2.0 | -3.68 | -0.34 | 45.6% | 0.95 | -1.6 | 0.98 | 12,893 | 0.28 | 83% | 0.0% | 0.0% |
| pls_AL | -4.28 | -0.34 | 45.1% | 0.94 | -1.7 | 1.02 | 25,505 | 0.45 | 98% | 0.0% | 0.0% |
| pca_2.0_open | -1.32 | -0.25 | 47.0% | 1.00 | -0.2 | 1.47 | 7,804 | 0.20 | 74% | 4.1% | 0.0% |
| pca_2.0_flat | -6.44 | -0.35 | 45.2% | 0.86 | -2.8 | 0.11 | 9,517 | 0.20 | 72% | 0.0% | 0.0% |

"Deflated" is the probability that the true Sharpe ratio exceeds what the best of the tried variants would show by luck.

## Cost and execution sensitivity

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca_2.0_open@cost0x | +1.06 | +1.07 | -0.05 | +2.27 | +1.06 | +1.09% | +1.09% | 1.03% | -1.2% | 0.35 | 0.00% | +0.00 |
| pca_2.0_open@cost0.5x | +0.03 | +0.03 | -1.06 | +1.21 | +1.07 | +0.03% | +1.09% | 1.03% | -1.8% | 0.35 | 1.06% | +0.00 |
| pca_2.0_open | -1.00 | -1.00 | -2.15 | +0.13 | +1.07 | -1.03% | +1.09% | 1.03% | -4.2% | 0.35 | 2.12% | +0.00 |
| pca_2.0_open@cost2x | -3.03 | -3.02 | -4.21 | -1.95 | +1.07 | -3.11% | +1.09% | 1.04% | -9.1% | 0.35 | 4.25% | +0.00 |
| pca_2.0_open@33k | -1.12 | -1.12 | -2.17 | -0.01 | +0.98 | -1.13% | +0.98% | 1.01% | -4.2% | 0.35 | 2.12% | +0.00 |
| pca_2.0_open@fail5pct | -1.06 | -1.06 | -2.18 | +0.05 | +1.00 | -1.10% | +1.04% | 1.04% | -4.4% | 0.35 | 2.14% | +0.00 |

`@33k` uses the real per-strategy capital with whole shares; `@fail5pct` makes 5% of fills fail.

## By year and market regime

| Group | Days | Annual mean net | Sharpe net |
| --- | --- | --- | --- |
| 2024 | 252 | -1.02% | -0.96 |
| 2025 | 250 | -0.60% | -0.64 |
| 2026 | 238 | -1.50% | -1.36 |
| high SPY volatility | 375 | -0.58% | -0.57 |
| low SPY volatility | 365 | -1.49% | -1.43 |

Live 20% drawdown stop would have fired: never. Backtests continue past that point so that the signal is measured over the whole period.

## Reaction delay

`nodelay` assumes consolidated bars arrive instantly, which the free data plan does not allow. It is a diagnostic and could not be selected.

| Variant | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca_2.0 | -2.24 | -2.24 | -3.13 | -1.33 | -0.11 | -2.58% | -0.13% | 1.17% | -7.6% | 0.41 | 2.48% | -0.00 |
| pca_2.0_nodelay | -2.35 | -2.35 | -3.27 | -1.45 | -0.25 | -2.92% | -0.33% | 1.26% | -8.4% | 0.44 | 2.64% | -0.00 |
| pls_2.0 | -3.07 | -3.07 | -4.07 | -2.18 | +0.83 | -2.90% | +0.79% | 0.96% | -8.5% | 0.67 | 3.73% | -0.00 |
| pls_2.0_nodelay | -3.77 | -3.77 | -5.16 | -2.54 | +0.65 | -3.62% | +0.62% | 0.98% | -10.6% | 0.78 | 4.30% | +0.00 |

## Model health (medians over refits)

| Model | Refits | Stocks | Passing OU filters | In-sample R² | Next-bars R² | ETF hedge R² | Half-life, bars | Loading similarity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pca_2.0 | 740 | 79 | 6 | 0.53 | 0.49 | 0.81 | 61 | 1.00 |
| pls_2.0 | 1473 | 79 | 6 | 0.46 | 0.40 | 0.76 | 60 | 1.00 |

## Risk events in the selected run

None.
