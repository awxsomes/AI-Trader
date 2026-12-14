# Methodology and specification

All settings live in [`config/default.yaml`](../config/default.yaml). Results are in
[`reports/REPORT.md`](../reports/REPORT.md). Published findings are treated as hypotheses, not as evidence that a
method is profitable today.

## Common rules

| Topic | Rule |
|---|---|
| Time | Everything is stored in UTC; sessions come from Alpaca's calendar (2004–2028, with early closes). |
| Look-ahead | A strategy only sees a `MarketView`, which hides every bar that has not ended. Intraday signals also wait 16 minutes, because the free data plan withholds consolidated bars for 15. |
| Feeds | Signals use consolidated (SIP) bars. Live pricing uses IEX quotes. Every dataset records its feed, and feeds are never mixed in one series. |
| Fills (backtest) | Opening price of the first bar starting at or after the decision, plus costs. |
| Costs | Half the quoted spread (the larger of the configured and the recently measured value), slippage, sale fees, and borrow for shorts. |
| Same logic | Backtest, dry-run and paper use the same strategy classes, sizing function and risk gate. |
| Capital | When running, each strategy has its own Alpaca paper account, ledger and process, and uses up to $100,000 of it. Nothing is netted between strategies. The combined research result assumes one third each. |

### Initial risk settings

Per strategy: gross and net at most 1.0 of its equity; single position at most 25% (A), 100% (B), 35% (C, because of the
shared hedge ETFs). An order is refused above $200,000 (twice the starting capital, as in the backtests), above 1% of average daily dollar volume, on a spread above 25 bps,
or on a quote older than 30 seconds. A 3% daily loss stops new risk for the session. A 20% drawdown trips that
strategy's persistent kill switch, as do five consecutive order failures. The other strategies keep running. `stop` halts all of them.

While the kill switch is active the platform may only reduce its own positions. Strategy exits continue. `stop` cancels
platform orders only, and `stop --flatten` also closes platform positions. Positions from any other source block start-up
and are never touched.

### Experiment protocol

1. Development period, 2019-07-01 to 2023-12-31: every variant runs; the highest net Sharpe ratio is selected.
2. The choice and a fingerprint of the settings are frozen in `config/frozen.json`.
3. Final test, 2024-01-01 to 2026-12-11: refuses to run without the freeze or after a settings change. Every run is logged.

Reported uncertainty: 21-day block bootstrap intervals, the probabilistic Sharpe ratio, and a deflated Sharpe ratio that
allows for the number of variants tried.

## A. Deep momentum

Source: Lim, Zohren & Roberts (2019), *Enhancing Time Series Momentum Strategies Using Deep Neural Networks*.

- **Inputs:** returns over 1, 21, 63, 126 and 252 days divided by volatility; MACD at (8,24), (16,48), (32,96). Prices are
  winsorised at 5 standard deviations with a 252-day half-life. Volatility is a 60-day exponential estimate.
- **Model:** one LSTM layer with dropout and a tanh output in [−1, 1], shared by all ETFs, on 63-day sequences.
- **Loss:** negative annualised Sharpe ratio. The cost-aware version subtracts 2.5 bps times the change in the scaled weight.
- **Training:** refits on 1 January of 2016, 2018, 2020, 2022, 2024 and 2026 on all earlier data. The latest 10% is for
  validation, two rows are purged at each boundary, with up to 100 epochs, patience 25 and 3 seeds averaged. The
  hyperparameter search (8 trials) uses the 2016 refit only.
- **Trading:** decided after the daily bar is complete, traded at the next open (five minutes after it in live modes), held
  overnight. The training label is open to open, so it matches execution.
- **Benchmarks:** long-only, 12-month sign, and MACD, all volatility-scaled.
- **Safety:** a missing, damaged or mismatched checkpoint blocks trading. Each signal stores the model version and feature time.

**Deviations from the paper**

| Paper | Here | Reason |
|---|---|---|
| 88 futures, 1990–2015 | 40 ETFs, 2005 onward | Tradable at Alpaca. Less diversification and shorter history. |
| No gross limit | Gross at most 1.0 | No leverage. The 15% volatility target per asset is therefore usually not reached. |
| Sharpe pooled over assets and times | Sharpe of the daily portfolio | Matches what is traded; `pooled` is available. |
| Close to close | Next open to following open | Executable after the signal is known. |
| Five-year refits, 50 search trials, recurrent dropout | Two-year refits, 8 trials, output dropout | Compute and shorter history. |

## B. Intraday momentum

Source: Gao, Han, Li & Zhou (2018), *Market Intraday Momentum*.

- **Signal:** return from the previous close to 10:00, adjusted for splits and dividends that morning.
- **Target:** return over the final half hour.
- **Model:** rolling regression on the previous 252 sessions (126 and 504 are tested on the development period only), with
  Newey–West errors.
- **Trading:** enter at 15:30, exit two minutes before the close, at most 100% of the strategy's equity, scaled to 10% annual
  volatility of the final half hour. Never held overnight. Early-close days are skipped.
- **Variants:** sign, regression, cost band, long/cash, high volatility, high volume. Comparisons are always-long and cash.

**Deviations from the paper**

| Paper | Here | Reason |
|---|---|---|
| SPY 1993–2013 | 2016 onward | The free data plan starts in 2016. |
| Exits at the closing price | Exits two minutes earlier | A market order at the close cannot be relied on. |
| Days with fewer than 500 trades removed | At least 20 one-minute bars in the first half hour | Trade counts are not stored; the limit never binds for SPY today. |
| Mostly before costs | Costs on every trade | The strategy trades its full size twice a day. |

## C. Statistical arbitrage

Sources: Avellaneda & Lee, [working paper version](https://www.math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb20090616.pdf)
of *Statistical Arbitrage in the US Equities Market*, and the Stanford course project in `references/2010p4.pdf`.

- **Data:** 80 stocks chosen by dollar volume before July 2019, 15-minute bars, 100-day window. The first 45 minutes are
  removed (a variant keeps them). Overnight gaps are never treated as 15-minute returns.
- **PCA:** 10 eigenportfolios of the correlation matrix, refitted daily. **PLS:** 9 components, one regression per stock on
  the *other* stocks, refitted every 10 bars.
- **Residual:** actual minus predicted, accumulated over 20 days using one set of coefficients.
- **OU model:** X' = aX + b + e, with κ = −ln(a)/Δt, μ = b/(1−a), equilibrium deviation sd(e)/√(1−a²).
- **Filters:** 0 < a < 1, half-life at most 3 days, Dickey–Fuller statistic at most −2.86, stable mean, and ETFs explaining
  at least half of the factor basket.
- **Trading:** enter at |s| ≥ 2, exit at 0.5, stop at 4, at most 5 calendar days and 12 packages of 4% each. Every stock is
  hedged with ten ETFs. The hedge is fixed at entry, and an entry is all or nothing.
- **Limits:** net at most 25%, each factor exposure at most 15%.
- **Extensions, off by default:** OU maximum likelihood, Kalman filter with EM, and optimal-control sizing. They have unit
  tests on simulated data but **no historical backtest here**.

**Deviations from the sources**

| Source | Here | Reason |
|---|---|---|
| Avellaneda–Lee: daily data, about 1,400 stocks, 60-day OU window | 15-minute bars, 80 stocks, 20 days | The brief's settings. Their published results do not carry over. |
| Trades eigenportfolios, or hedges with SPY | Hedge basket of ETFs | Trading 80 stocks per position is not practical at this capital. |
| Different entry and exit levels for longs and shorts | Symmetric 2.0/0.5/4.0; 1.25/0.5 tested | The brief's settings. |
| Course project: residual is predicted minus actual | Actual minus predicted | Clearer sign. Trades are equivalent. |
| Course project: γ = 0 called risk neutral | γ < 0 required | With that utility function, γ = 0 is logarithmic utility. |

## Known limitations

- **Survivorship bias.** Stocks come from a list of today's index members, and the ETFs are ones that still exist. This flatters C
  most.
- Spreads were measured on recent days and applied to all years. Costs in 2020 were probably higher.
- Orders are assumed to fill in full without moving the price. Alpaca's paper fills have the same weakness.
- Idle cash earns nothing in the backtests.
- A is researched on Yahoo prices and runs on Alpaca prices. Adjusted daily returns differ by about 1.3 bps a day on average.
- **C would trade far less live than in the backtest.** On three sampled days in December 2026, about 60% of single-stock IEX
  quotes between 11:00 and 15:00 were wider than the 25 bps limit, and 80% were at 9:35. Entries are all or nothing, so those
  trades would be refused. Quotes for the hedge ETFs always passed, and about 95% of those for strategy A did (89% at 9:35).
  Real-time consolidated quotes need a paid data plan.
- Alpaca's adjusted prices miss five spin-offs (FOXA, RTX, PFE, MRK, IBM). They are corrected for research in
  `config/spinoff_adjustments.csv`, with factors taken from Yahoo. A live position held through a spin-off would fail
  reconciliation and block trading until a person resolves it.
- Bars are 15 minutes long, so the 16-minute data delay costs C about 30 minutes in the backtest.
- Borrow cost is a flat 0.5% a year, and shortability is checked only in live modes.
