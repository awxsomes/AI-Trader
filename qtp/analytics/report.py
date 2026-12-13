"""Readable reports and CSV/Parquet exports from saved research results.

Nothing is recomputed here except statistics: the backtests are the pickles
written by qtp.backtesting.research.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from qtp.analytics.metrics import ANN, bootstrap_sharpe, by_group, max_drawdown, sharpe
from qtp.config import ROOT, var_dir

DM, IM, SA = "deep_momentum", "intraday_momentum", "statistical_arbitrage"
TITLE = {DM: "Strategy A: deep momentum", IM: "Strategy B: intraday momentum",
         SA: "Strategy C: statistical arbitrage"}
MAIN = [("sharpe_net", "Sharpe net", "{:+.2f}"), ("sharpe_excess", "Sharpe over cash", "{:+.2f}"),
        ("sharpe_lo95", "95% low", "{:+.2f}"),
        ("sharpe_hi95", "95% high", "{:+.2f}"), ("sharpe_gross", "Sharpe gross", "{:+.2f}"),
        ("ann_return_net", "Return net", "{:+.2%}"), ("ann_return_gross", "Return gross", "{:+.2%}"),
        ("ann_vol", "Volatility", "{:.2%}"), ("max_drawdown", "Max drawdown", "{:.1%}"),
        ("turnover_daily", "Turnover/day", "{:.2f}"), ("cost_annual", "Cost/yr", "{:.2%}"),
        ("beta_spy", "Beta", "{:+.2f}")]
DETAIL = [("variant", "Variant", "{}"), ("sortino", "Sortino", "{:+.2f}"), ("calmar", "Calmar", "{:+.2f}"),
          ("win_rate", "Win rate", "{:.1%}"), ("profit_factor", "Profit factor", "{:.2f}"),
          ("expectancy_bps", "Expectancy bps", "{:+.1f}"), ("avg_holding_days", "Holding days", "{:.2f}"),
          ("closing_trades", "Closing fills", "{:,.0f}"), ("gross_exposure", "Gross exposure", "{:.2f}"),
          ("capital_use", "Days invested", "{:.0%}"), ("psr", "P(Sharpe>0)", "{:.1%}"),
          ("deflated_sharpe_prob", "Deflated", "{:.1%}")]


def md(df: pd.DataFrame) -> str:
    """Markdown table of already formatted text."""
    rows = [list(map(str, df.columns)), ["---"] * df.shape[1]] + df.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def fmt(tab: pd.DataFrame, cols) -> str:
    out = pd.DataFrame(index=tab.index)
    for c, name, f in cols:
        if c in tab:
            out[name] = [f.format(x) if isinstance(x, str) or np.isfinite(x) else "n/a" for x in tab[c]]
    return md(out)


def combine(dailies: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Separate ledgers, one third of the capital each, no rebalancing between them."""
    e = pd.concat({k: (1 + d["net"]).cumprod() for k, d in dailies.items()}, axis=1).ffill().fillna(1.0)
    g = pd.concat({k: (1 + d["gross"]).cumprod() for k, d in dailies.items()}, axis=1).ffill().fillna(1.0)
    r = lambda x: (m := x.mean(axis=1)) / m.shift(1, fill_value=1.0) - 1
    return pd.DataFrame({"net": r(e), "gross": r(g)})


def over_cash(daily: pd.DataFrame, cash: pd.Series) -> pd.Series:
    """Net return minus the cash yield forgone on money held in positions
    overnight (short proceeds count as cash). Idle cash then earns zero excess,
    so this is comparable between strategies whatever their size."""
    return daily["net"] - daily["net_exposure"].shift(1, fill_value=0.0) * cash.reindex(daily.index).fillna(0.0)


def live_stop(daily, limit) -> str:
    """When the live kill switch would have fired. Backtests keep running past it."""
    e = daily["equity"]
    d = e / np.maximum(e.cummax(), e.iloc[0] / (1 + daily["net"].iloc[0])) - 1
    hit = d[d < -limit]
    return str(hit.index[0].date()) if len(hit) else "never"


def _line(r: pd.Series) -> dict:
    lo, hi = bootstrap_sharpe(r)
    return {"ann_return_net": float((1 + r).prod() ** (ANN / len(r)) - 1), "ann_vol": float(r.std() * ANN ** .5),
            "sharpe_net": sharpe(r), "sharpe_lo95": lo, "sharpe_hi95": hi, "max_drawdown": max_drawdown(r)}


def _chart(path, curves: dict[str, pd.DataFrame], spy, cash):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid = "#191919", "#666666", "#e4e4e4"
    fig, axes = plt.subplots(len(curves), 1, figsize=(9, 2.5 * len(curves)), sharex=True, facecolor="white")
    for ax, (name, d) in zip(axes, curves.items()):
        ends = []
        for lab, r, col in (("after costs", d["net"], "#257de0"), ("before costs", d["gross"], "#f47230"),
                            ("cash (BIL)", cash, "#00b894")):
            y = ((1 + r.reindex(d.index).fillna(0)).cumprod() - 1) * 100
            ax.plot(y.index, y, color=col, lw=2, label=lab, solid_capstyle="round", solid_joinstyle="round")
            ends.append([float(y.iloc[-1]), float(y.iloc[-1])])
        lo, hi = ax.get_ylim()
        ends.sort()
        for k in range(1, len(ends)):                   # keep end labels apart
            ends[k][1] = max(ends[k][1], ends[k - 1][1] + (hi - lo) * 0.13)
        for v, pos in ends:
            ax.annotate(f"{v:+.1f}%", (d.index[-1], pos), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=ink)
        ax.set_title(name, loc="left", fontsize=10, color=ink)
        ax.axhline(0, color=soft, lw=1)
        ax.grid(axis="y", color=grid, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=soft, labelsize=8, length=0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        for s in ax.spines.values():
            s.set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=9, labelcolor=soft)
    fig.suptitle("Cumulative return, final test period", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=(0, 0, 0.96, 0.98))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _intraday_split(res) -> pd.DataFrame:
    """Long and short sessions, and entry against closing execution cost."""
    f = res.fills.sort_values("fill_time")
    rows = []
    for d, g in f.groupby("session"):
        a, b = g.iloc[0], g.iloc[1:]
        n = abs(a.qty) * a.price
        pnl = -(g.qty * g.price).sum()
        rows.append(("long" if a.qty > 0 else "short", pnl / n * 1e4, a.cost / n * 1e4, b.cost.sum() / n * 1e4))
    t = pd.DataFrame(rows, columns=["side", "gross", "entry", "close"])
    out = []
    for k, g in [*t.groupby("side"), ("all", t)]:
        net = g.gross - g.entry - g.close
        out.append({"Side": k, "Sessions": len(g), "Gross bps/trade": f"{g.gross.mean():+.2f}",
                    "Std error": f"{g.gross.std() / len(g) ** .5:.2f}", "Entry cost bps": f"{g.entry.mean():.2f}",
                    "Closing cost bps": f"{g.close.mean():.2f}", "Net bps/trade": f"{net.mean():+.2f}",
                    "Win rate after cost": f"{(net > 0).mean():.1%}"})
    return pd.DataFrame(out)


def write_report(cfg) -> str:
    from qtp.backtesting.research import FROZEN, VARIANTS, Lab, load_results
    out = ROOT / "reports"
    dev, fin = pd.read_csv(out / "development.csv"), pd.read_csv(out / "final_test.csv")
    fz, res = json.loads(FROZEN.read_text()), load_results(cfg, "final")
    for tab, rs, per in ((dev, load_results(cfg, "development"), "development"), (fin, res, "final_test")):
        c = Lab(cfg).benchmarks(per)["cash"]
        tab["sharpe_excess"] = [sharpe(over_cash(rs[f"{a}__{b}"].daily, c)) for a, b in zip(tab.strategy, tab.variant)]
    pick = {k: v["variant"] for k, v in fz["choice"].items()}
    best = {k: res[f"{k}__{v}"] for k, v in pick.items()}
    bench = Lab(cfg).benchmarks("final_test").fillna(0.0)
    spy, cash = bench["spy"], bench["cash"]
    # known at the open: volatility of SPY up to the previous close
    full = pd.concat([Lab(cfg).benchmarks("development"), bench])["spy"].fillna(0)
    vol = full.rolling(21).std().shift(1)
    hi = vol >= vol.rolling(252, min_periods=100).median()
    regime = hi.loc[spy.index].map({True: "high SPY volatility", False: "low SPY volatility"})
    limit = cfg["risk"]["drawdown"]
    total = combine({k: r.daily for k, r in best.items()})
    a, b = cfg["periods"]["final_test"]

    # --- exports -------------------------------------------------------------
    exp = out / "data"
    exp.mkdir(exist_ok=True)
    ret = pd.concat({k: r.daily["net"] for k, r in best.items()} | {"combined": total["net"], "spy": spy, "cash": cash},
                    axis=1)
    ret.to_csv(exp / "daily_net_returns.csv", float_format="%.8f")
    pd.concat({k: r.daily for k, r in best.items()}, names=["strategy", "date"]).reset_index().to_parquet(
        exp / "daily_detail.parquet", index=False)
    for k, r in best.items():
        r.fills.to_parquet(exp / f"fills_{k}.parquet", index=False)
        r.risk_events.to_csv(exp / f"risk_events_{k}.csv", index=False)
    _chart(out / "final_test.png", {**{TITLE[k]: r.daily for k, r in best.items()},
                                    "Combined, one third each": total}, spy, cash)

    # --- one page per strategy -----------------------------------------------
    def rows(sid, names):
        t = fin[fin.strategy == sid].set_index("variant")
        x = t.loc[[n for n in names if n in t.index]].reset_index()
        return x

    show = [("variant", "Variant", "{}")] + MAIN
    for sid in (DM, IM, SA):
        p, base = pick[sid], list(VARIANTS[sid])
        d = dev[dev.strategy == sid]
        t = [f"# {TITLE[sid]}\n",
             f"Selected on the development period: **{p}** ({VARIANTS[sid][p][2]}).\n",
             "## Development period\n",
             f"{cfg['periods']['development'][0]} to {cfg['periods']['development'][1]}. These figures chose the "
             "variant, so they are biased upwards.\n", fmt(d, show),
             "## Final test period\n", f"{a} to {b}. Settings were frozen before this was run.\n",
             fmt(rows(sid, base), show), "Other statistics:\n", fmt(rows(sid, base), DETAIL),
             "\"Deflated\" is the probability that the true Sharpe ratio exceeds what the best of the tried variants "
             "would show by luck.\n", "## Cost and execution sensitivity\n",
             fmt(rows(sid, [f"{p}@cost0x", f"{p}@cost0.5x", p, f"{p}@cost2x", f"{p}@33k", f"{p}@fail5pct"]), show),
             "`@33k` uses the real per-strategy capital with whole shares; `@fail5pct` makes 5% of fills fail.\n",
             "## By year and market regime\n"]
        r = best[sid].daily["net"]
        g = pd.concat([by_group(r, pd.Series(r.index.year, r.index)), by_group(r, regime)])
        t.append(md(pd.DataFrame({"Group": g.index, "Days": g.days, "Annual mean net": g.ann_mean.map("{:+.2%}".format),
                                  "Sharpe net": g.sharpe.map("{:+.2f}".format)})))
        t.append(f"Live {limit:.0%} drawdown stop would have fired: {live_stop(best[sid].daily, limit)}. "
                 "Backtests continue past that point so that the signal is measured over the whole period.\n")
        if sid == DM:
            seeds = [f"{v}@seed{k}" for v in ("lstm", "lstm_cost", "lstm_plus") for k in cfg[DM]["model"]["seeds"]]
            t += ["## Seed stability\n", fmt(rows(sid, seeds), show)]
        if sid == IM:
            t += ["## Long and short sessions\n"]
            for n in dict.fromkeys([p, "sign", "always_long"]):
                t += [f"{n}:\n", md(_intraday_split(res[f"{IM}__{n}"]))]
            t += ["## Robustness symbols\n", fmt(rows(sid, [f"{n}@{s}" for s in cfg[IM]["robustness_symbols"]
                                                            for n in ("sign", "reg252", "always_long")]), show),
                  "## Predictive regression\n",
                  "Final half-hour return on prior close to 10:00 return; Newey-West standard errors. "
                  "Out-of-sample R² is measured against the historical mean.\n"]
            q = pd.read_csv(out / "intraday_regressions.csv")
            t.append(md(pd.DataFrame({
                "Symbol": q.symbol, "Period": q.period, "Days": q.days, "N": q.n, "Slope": q.beta.map("{:+.4f}".format),
                "SE": q.se_nw.map("{:.4f}".format), "t": q.t.map("{:+.2f}".format),
                "95% interval": [f"{x:+.4f} to {y:+.4f}" for x, y in zip(q.ci_lo, q.ci_hi)],
                "R² in": q.r2_in.map("{:.2%}".format),
                **{f"R² out, {L}d": q[f"r2_oos_{L}"].map("{:.2%}".format) for L in cfg[IM]["lookback_grid"]}})))
        if sid == SA:
            t += ["## Reaction delay\n", "`nodelay` assumes consolidated bars arrive instantly, which the free data plan "
                  "does not allow. It is a diagnostic and could not be selected.\n",
                  fmt(rows(sid, ["pca_2.0", "pca_2.0_nodelay", "pls_2.0", "pls_2.0_nodelay"]), show),
                  "## Model health (medians over refits)\n"]
            h = []
            for n in ("pca_2.0", "pls_2.0"):
                m = pd.DataFrame(res[f"{SA}__{n}"].model_log)
                h.append({"Model": n, "Refits": len(m), "Stocks": f"{m.stocks.median():.0f}",
                          "Passing OU filters": f"{m.valid.median():.0f}", "In-sample R²": f"{m.r2.median():.2f}",
                          "Next-bars R²": f"{m.oos_r2.median():.2f}" if "oos_r2" in m else "n/a",
                          "ETF hedge R²": f"{m.hedge_r2.median():.2f}",
                          "Half-life, bars": f"{m.half_life_bars.median():.0f}",
                          "Loading similarity": f"{m.cos_mean.median():.2f}"})
            t.append(md(pd.DataFrame(h)))
        ev = best[sid].risk_events
        t += ["## Risk events in the selected run\n",
              md(ev.groupby("rule").size().rename("Count").rename_axis("Rule").reset_index()) if len(ev) else "None.\n"]
        (out / f"{sid}.md").write_text("\n".join(t), encoding="utf-8")

    # --- summary page --------------------------------------------------------
    lines = []
    for k, r in best.items():
        m = fin[(fin.strategy == k) & (fin.variant == pick[k])].iloc[0].to_dict()
        lines.append({"name": f"{TITLE[k]} ({pick[k]})", **m})
    net_exp = pd.concat([r.daily["net_exposure"] for r in best.values()], axis=1).fillna(0).mean(axis=1)
    j = pd.concat([total["net"], spy], axis=1).dropna()
    lines.append({"name": "Combined, one third each", **_line(total["net"]),
                  "sharpe_excess": sharpe(over_cash(total.assign(net_exposure=net_exp), cash)), "sharpe_gross": sharpe(total["gross"]),
                  "ann_return_gross": float((1 + total["gross"]).prod() ** (ANN / len(total)) - 1),
                  "beta_spy": float(j.cov().iloc[0, 1] / j.iloc[:, 1].var())})
    lines.append({"name": "SPY, total return", **_line(spy), "sharpe_excess": sharpe(spy - cash), "beta_spy": 1.0})
    lines.append({"name": "Cash (BIL)", **_line(cash), "sharpe_net": np.nan, "sharpe_lo95": np.nan,
                  "sharpe_hi95": np.nan})
    s = pd.DataFrame(lines)
    cor = ret.corr().round(2).reset_index().rename(columns={"index": ""})
    runs = len(fz["final_runs"])
    txt = [f"# Research results\n\nFinal test: {a} to {b}. Historical market data, simulated fills.\n",
           f"Settings frozen {fz['frozen_at'][:16]} UTC (fingerprint {fz['config']}); the final test has been run "
           f"{runs} time{'s' * (runs != 1)}.\n",
           fmt(s, [("name", "", "{}")] + MAIN), "![Cumulative returns](final_test.png)\n",
           "No interest is credited on idle cash. \"Sharpe over cash\" also charges invested money the cash yield it gave up, "
           "and is the fairer comparison between rows. Intervals are for \"Sharpe net\" and come from a 21-day block bootstrap.\n",
           "## Correlation of daily net returns\n", md(cor), "## Details\n",
           *[f"- [{TITLE[k]}]({k}.md)" for k in (DM, IM, SA)],
           "\nFull tables: `development.csv`, `final_test.csv`, `intraday_regressions.csv`; daily series and fills are "
           "in `data/`.\n"]
    (out / "REPORT.md").write_text("\n".join(txt), encoding="utf-8")
    return str(out / "REPORT.md")
