# Research results

Final test: 2024-01-01 to 2026-12-11. Historical market data, simulated fills.

Settings frozen 2026-12-12 09:48 UTC (fingerprint ef577bb767ff); the final test has been run 1 time.

|  | Sharpe net | Sharpe over cash | 95% low | 95% high | Sharpe gross | Return net | Return gross | Volatility | Max drawdown | Turnover/day | Cost/yr | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strategy A: deep momentum (lstm_cost) | +1.48 | +0.88 | +0.53 | +2.55 | +1.60 | +0.98% | +1.06% | 0.66% | -0.6% | 0.01 | 0.08% | +0.03 |
| Strategy B: intraday momentum (reg252_band) | -0.27 | -0.27 | -1.21 | +0.86 | +0.17 | -0.46% | +0.27% | 1.62% | -3.6% | 0.30 | 0.72% | +0.00 |
| Strategy C: statistical arbitrage (pca_2.0_open) | -1.00 | -1.00 | -2.15 | +0.13 | +1.07 | -1.03% | +1.09% | 1.03% | -4.2% | 0.35 | 2.12% | +0.00 |
| Combined, one third each | -0.24 | -0.43 | -1.26 | +0.84 | +1.20 | -0.16% | +0.81% | 0.68% | -1.5% | n/a | n/a | +0.01 |
| SPY, total return | +0.98 | +0.72 | +0.07 | +2.13 | n/a | +15.65% | n/a | 16.13% | -18.8% | n/a | n/a | +1.00 |
| Cash (BIL) | n/a | n/a | n/a | n/a | n/a | +4.37% | n/a | 0.22% | -0.0% | n/a | n/a | n/a |

![Cumulative returns](final_test.png)

No interest is credited on idle cash. "Sharpe over cash" also charges invested money the cash yield it gave up, and is the fairer comparison between rows. Intervals are for "Sharpe net" and come from a 21-day block bootstrap.

## Correlation of daily net returns

|  | deep_momentum | intraday_momentum | statistical_arbitrage | combined | spy | cash |
| --- | --- | --- | --- | --- | --- | --- |
| deep_momentum | 1.0 | 0.01 | 0.04 | 0.36 | 0.64 | -0.02 |
| intraday_momentum | 0.01 | 1.0 | -0.02 | 0.79 | 0.04 | 0.06 |
| statistical_arbitrage | 0.04 | -0.02 | 1.0 | 0.5 | 0.02 | 0.0 |
| combined | 0.36 | 0.79 | 0.5 | 1.0 | 0.25 | 0.05 |
| spy | 0.64 | 0.04 | 0.02 | 0.25 | 1.0 | -0.05 |
| cash | -0.02 | 0.06 | 0.0 | 0.05 | -0.05 | 1.0 |

## Details

- [Strategy A: deep momentum](deep_momentum.md)
- [Strategy B: intraday momentum](intraday_momentum.md)
- [Strategy C: statistical arbitrage](statistical_arbitrage.md)

Full tables: `development.csv`, `final_test.csv`, `intraday_regressions.csv`; daily series and fills are in `data/`.
