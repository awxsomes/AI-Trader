# AI-Trader

A research and paper-trading platform for independent strategies on Alpaca:

| | Strategy | Trades |
|---|---|---|
| A | Deep momentum (`deep_momentum`, `dm`) | 40 ETFs, daily, held overnight |
| B | Intraday momentum (`intraday_momentum`, `im`) | SPY, final half hour only |
| C | Statistical arbitrage (`statistical_arbitrage`, `sa`) | 80 stocks hedged with ETFs, 15-minute bars |
| D | Opening range breakout (`opening_range`, `orb`) | 20 US stocks with unusual opening volume, flat by the close |

D follows Zarattini, Barbon and Aziz (2024), SSRN 4729284. It replaces the older daily statistical arbitrage (`statarb-daily`),
which is retired. It has its own settings, `config/opening_range.yaml`, and its own runner, because its stop orders rest at the broker.

- **Results:** [reports/REPORT.md](reports/REPORT.md)
- **Methods, settings, deviations from the papers, limitations:** [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
- **Old project:** [archive/](archive/), with a manifest of every moved file

Only paper trading is supported. Live endpoints and live keys are refused. Every strategy is disabled by default.

## Findings so far

Final test, January 2024 to 11 December 2026, after costs. None of A, B and C is a proven source of profit.

- **A** earned 1.0% a year with 0.7% volatility. Above cash that is 0.6% a year, with a Sharpe ratio of 0.88 and a 95% interval
  from −0.04 to 1.89. It holds only about 12% of its capital. The same network trained without costs scored −0.31.
- **B** lost 0.5% a year. The relationship in the paper is absent, or slightly reversed, in SPY, QQQ and IWM since 2016.
- **C** earned 1.1% a year before costs and lost 1.0% after them. It also cannot trade most of its signals on free real-time
  quotes.
- **D** reproduces much of the paper before costs, but loses heavily once realistic fills are counted. Traded the way it runs
  here, 2024 to 2026 gives +5% a year without costs and −31% with the median measured cost. See
  [reports/opening_range.md](reports/opening_range.md).

## Install

Python 3.11, from the project folder:

```powershell
pip install -r requirements.txt
```

Each strategy trades its own Alpaca paper account. Create four **new, empty** ones used by nothing else, copy `.env.example`
to `.env`, and fill in the four key pairs. Then check the connections, which only reads:

```powershell
python -m qtp status
```

## Research

Download the data. This takes over an hour, because the free plan allows 200 requests a minute:

```powershell
python -m qtp data --what all
```

Train the strategy A networks:

```powershell
python -m qtp train
```

Run every variant on the development period and freeze the choice:

```powershell
python -m qtp research --stage select
```

Run the final test on the frozen choice, then write the reports:

```powershell
python -m qtp research --stage final
```

```powershell
python -m qtp research --stage report
```

`select` overwrites the frozen choice. Once you have seen the final test, changing settings and running it again no longer
gives an untouched test. New evidence then has to come from paper trading.

One quick backtest:

```powershell
python -m qtp backtest --strategy im --variant sign --start 2020-01-01 --end 2021-12-31
```

## Dry-run

Dry-run is the default and has no way to send an order. It uses simulated fills at live quotes, less estimated costs.

Replay past sessions from downloaded data:

```powershell
python -m qtp run --strategies all --replay 2023-11-21 --replay-end 2023-11-27
```

Follow the market in real time, for one session. Each strategy runs in its own window:

```powershell
python -m qtp run --strategies im --sessions 1
```

Strategy D has its own command:

```powershell
python -m qtp orb --sessions 1
```

## Schedule it (Windows)

Creates one weekday task per strategy, in dry-run. Intraday momentum starts at 15:00, the others at
9:00, Eastern time. The computer must be on, signed in (a locked screen is fine) and online. Keep it plugged in with the lid
open: a closed lid puts it to sleep, and on battery Windows does not wake it. The script also lets the older `Momentum_Acct2`
task start on battery or late:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1
```

Add `-Remove` to delete the tasks.

## Paper trading

The default settings keep every strategy disabled. `config/paper.yaml` enables them; set any you don't want to `false`. This does
not invalidate the research freeze.

Switch the tasks to paper. From the next scheduled time they place paper orders every trading day without asking:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1 -Mode paper
```

Or run one strategy for one session by hand:

```powershell
python -m qtp --config config/paper.yaml run --mode paper --strategies im --sessions 1 --confirm "SUBMIT PAPER ORDERS"
```

Paper mode refuses to start if an account holds any position or open order the platform did not create. Restarting is safe:
orders are recovered by their IDs, and a decision is never repeated. Run only one copy of each strategy at a time, on one
computer.

Strategy A needs a model trained for the current period. Add a date to `refits` and retrain about every two years.

## Emergency stop

Blocks all new risk and cancels this platform's open orders in all four accounts. Add `--strategies im` to stop only one.
For D, stop losses of open positions stay in force.
It never touches anything else in the accounts:

```powershell
python -m qtp stop
```

Also close the positions this platform opened:

```powershell
python -m qtp stop --flatten
```

The stop survives restarts until you clear it:

```powershell
python -m qtp reset-kill
```

## Tests

No test can reach the network or place an order:

```powershell
python -m pytest -q
```

## Layout

```text
config/       settings, exchange calendar, frozen research choice
qtp/          data, strategies, portfolio, risk, execution, backtesting, analytics, storage
tests/        automated tests on synthetic data and a mocked broker
scripts/      Windows scheduling
docs/         methodology
reports/      research results
references/   source papers (kept local, not in Git)
archive/      previous project
var/          downloaded data, models, ledgers, logs (git-ignored)
patterns/, live/   small forwarders that keep the old Windows scheduled tasks working
```

Ledgers, signals, orders, fills and risk events are in `var/state/*.sqlite`, and are exported as CSV and Parquet to
`var/export/` after each run.
