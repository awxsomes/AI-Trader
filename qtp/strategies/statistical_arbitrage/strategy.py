"""Strategy C: mean reversion of factor residuals on 15-minute bars.

Model life cycle. PCA models are refitted once per session, PLS models every
`pls_block` bars. At each refit the cumulative residual X is rebuilt over the OU
window with ONE set of coefficients and then extended out of sample with the same
coefficients until the next refit, so X never mixes hedge ratios. Overnight moves
are not part of X (and in the labelled baseline neither are the first 45
minutes), although an open position does earn them.

Positions. A package is one stock against a basket of ETFs that replicates its
factor basket. Share quantities are frozen at entry; a refit may close a package
but never re-hedges it. Hedge legs of all packages are netted into one ETF book.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtp.config import fingerprint
from qtp.data.calendar import NY, default_calendar
from qtp.strategies.base import Decision, Signal, Strategy
from qtp.strategies.statistical_arbitrage import extensions, factors, ou

BAR = pd.Timedelta(minutes=15)


class StatArb(Strategy):
    id = "statistical_arbitrage"
    exec_panel = "min15"

    def __init__(self, cfg: dict, stocks: list[str], data_delay_minutes: float | None = None):
        self.c = cfg["statistical_arbitrage"]
        self.stocks, self.etfs = list(stocks), list(self.c["hedge_etfs"])
        if set(self.stocks) & set(self.etfs):
            raise ValueError("hedge ETFs must not be in the stock universe")
        d = cfg["data"]["sip_delay_minutes"] if data_delay_minutes is None else data_delay_minutes
        self.data_delay = pd.Timedelta(minutes=d)
        self.skip = pd.Timedelta(minutes=self.c["skip_open_minutes"])
        self.bars_per_day = 26 - int(self.skip / BAR)
        self.version = f"{self.c['factor_model']}-{fingerprint(self.c)}"
        self.packages: dict[str, dict] = {}
        self.blocked: set[str] = set()          # wait for normalisation after a stop
        self.m = None                           # current model bundle
        self.prev_V = None
        self.log: list[dict] = []               # one row per refit

    # --- persistence ---------------------------------------------------------
    def get_state(self):
        return {"packages": self.packages, "blocked": sorted(self.blocked)}

    def set_state(self, s):
        self.packages, self.blocked = s.get("packages", {}), set(s.get("blocked", []))

    # --- schedule ------------------------------------------------------------
    def schedule(self, s):
        first = s.open + self.skip + BAR
        ends = pd.date_range(first, s.close, freq=BAR)
        return [e + self.data_delay for e in ends if e + self.data_delay <= s.close - BAR]

    # --- returns -------------------------------------------------------------
    def _returns(self, view, n_rows: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
        """Within-session log returns of the kept bars among the last n_rows.
        The first bar of a day is measured from its own open: the overnight gap
        is never treated as a 15-minute return."""
        close, opn = view.history("min15", "close", n_rows), view.history("min15", "open", n_rows)
        starts = view.starts("min15", n_rows)
        cal = default_calendar()
        si = cal.opens.searchsorted(starts, side="right") - 1
        since = starts - cal.opens[si]
        base = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
        first = np.asarray(since == pd.Timedelta(0))
        base[first] = opn[first]
        with np.errstate(all="ignore"):
            r = np.log(close / base)
        keep = np.asarray(since >= self.skip)
        keep[0] &= bool(first[0])
        return view.ends("min15", n_rows)[keep], r[keep]

    # --- model ---------------------------------------------------------------
    def _refit(self, view, now) -> bool:
        c, W = self.c, self.c["window_days"] * self.bars_per_day
        ends, r = self._returns(view, (c["window_days"] + 3) * 26)
        if len(r) < W:
            return False
        ends, r = ends[-W:], r[-W:]
        syms = view.symbols("min15")
        si, ei = [syms.index(x) for x in self.stocks], [syms.index(x) for x in self.etfs]
        R, E = r[:, si], r[:, ei]
        good = (np.isfinite(R).mean(0) >= 0.99) & (np.abs(np.nan_to_num(R)).max(0) < 0.25)
        good &= (np.nan_to_num(R) != 0).mean(0) > 0.8                     # stale prices
        if good.sum() < 2 * c["n_factors"] or np.isfinite(E).mean() < 0.99:
            return False
        names = [x for x, g in zip(self.stocks, good) if g]
        R, E = np.nan_to_num(R[:, good]), np.nan_to_num(E)
        prev = None
        if self.prev_V is not None and self.prev_V[0] == names:
            prev = self.prev_V[1]
        fm, cos = factors.fit(c["factor_model"], R, E, c["n_factors"], c["pls_components"], prev)
        self.prev_V = (names, fm.V)
        X = np.cumsum(fm.residuals(R[-c["ou_window_days"] * self.bars_per_day:]), axis=0)
        o = ou.fit_ols(X, dt=1.0)
        shift = ou.mean_shift(X, o)
        with np.errstate(invalid="ignore"):
            ok = (o.valid & (o.half_life <= c["max_half_life_days"] * self.bars_per_day)
                  & (o.tstat <= c["adf_tstat_max"]) & (shift <= 3.0))
        self.m = dict(names=names, ix={x: k for k, x in enumerate(names)}, fm=fm, ou=o, ok=ok, X=X[-1].copy(),
                      last=ends[-1], bars=0, time=now, session=now.tz_convert(NY).date(), sse=0.0, sst=0.0)
        self.log.append({"time": now, "stocks": len(names), "valid": int(ok.sum()),
                         "explained": float(fm.explained.sum()), "r2": float(np.median(fm.r2)),
                         "hedge_r2": float(np.median(fm.hedge_r2)), "cos_pc1": float(cos[0]),
                         "cos_mean": float(np.mean(cos)),
                         "half_life_bars": float(np.nanmedian(o.half_life)) if o.valid.any() else np.nan})
        return True

    def _extend(self, view):
        """Add bars finished since the refit, with unchanged coefficients."""
        m = self.m
        ends, r = self._returns(view, 60)
        new = np.asarray(ends > m["last"])
        if not new.any():
            return
        syms = view.symbols("min15")
        R = np.nan_to_num(r[new][:, [syms.index(x) for x in m["names"]]])
        e = m["fm"].residuals(R)
        m["X"] = m["X"] + e.sum(0)
        m["sse"] += float((e ** 2).sum())
        m["sst"] += float((R ** 2).sum())
        m["last"], m["bars"] = ends[-1], m["bars"] + int(new.sum())
        self.log[-1]["oos_r2"] = 1 - m["sse"] / m["sst"] if m["sst"] > 0 else np.nan

    def scores(self) -> np.ndarray:
        m = self.m
        dev = m["X"] - m["ou"].mu
        if self.c["center_mean"] and m["ok"].sum() >= 5:
            dev = dev - np.nanmean(np.where(m["ok"], dev, np.nan))
        return np.where(m["ok"], dev / m["ou"].sd_eq, np.nan)

    # --- decisions -----------------------------------------------------------
    def decide(self, view, now, s, book):
        c = self.c
        if view.count("min15") == 0:
            return None
        due = self.m is None or (self.m["session"] != now.tz_convert(NY).date() if c["factor_model"] == "pca" else False)
        if not due:
            self._extend(view)
            due = c["factor_model"] == "pls" and self.m["bars"] >= c["pls_block"]
        stale = view.ends("min15")[-1] < now - self.data_delay - BAR
        if stale:
            return None                                     # halted feed: do nothing new
        fitted = self._refit(view, now) if due else True
        if not fitted:
            if not (self.packages or book.positions):
                return None
            self.packages.clear()                           # model invalid: leave the market
            return Decision([], diagnostics={"exit": "model"})
        m, last = self.m, now + BAR > s.close - BAR
        score, px = self.scores(), view.last_price("min15")
        changed = self._sync(book)
        if c["overnight"] == "flatten" and last:
            changed |= bool(self.packages)
            self.packages.clear()
        for name, p in list(self.packages.items()):
            why = self._exit_reason(name, p, score, now)
            if why:
                self.packages.pop(name)
                changed = True
                if why == "stop":
                    self.blocked.add(name)
        for name in list(self.blocked):
            z = score[m["ix"][name]] if name in m["ix"] else np.nan
            if np.isfinite(z) and abs(z) < c["entry"]:
                self.blocked.discard(name)
        if not (c["overnight"] == "flatten" and last):
            changed |= self._enter(score, px, now, book.equity)
        tgt = self._targets()
        drift = any(abs(tgt.get(k, 0.0) - book.positions.get(k, 0.0)) >= 1.0 for k in set(tgt) | set(book.positions))
        if not changed and not drift:
            return None
        ev, exp = view.ends("min15")[-1], min(now + 2 * BAR, s.close)
        sig = []
        for k, q in tgt.items():
            z = score[m["ix"][k]] if k in m["ix"] else np.nan
            sig.append(Signal(self.id, k, ev, now, f"residual score {z:+.2f}" if np.isfinite(z) else "factor hedge",
                              self.version, exp, target_qty=q, confidence=float(abs(z)) if np.isfinite(z) else None))
        return Decision(sig, atomic=True, diagnostics={"packages": len(self.packages)})

    def _exit_reason(self, name, p, score, now) -> str | None:
        c, m = self.c, self.m
        if name not in m["ix"] or not np.isfinite(score[m["ix"][name]]):
            return "model"
        z = -p["side"] * score[m["ix"][name]]               # positive while still mispriced
        if z >= c["stop"]:
            return "stop"
        if z <= c["exit"]:                                  # includes crossing the mean
            return "exit"
        if now - pd.Timestamp(p["time"]) > pd.Timedelta(days=c["max_hold_days"]):
            return "time"
        return None

    def _sync(self, book) -> bool:
        """Adopt what was really filled: a package whose stock leg is missing is
        dropped with its hedge, and a partial stock fill shrinks the hedge."""
        changed = False
        for name, p in list(self.packages.items()):
            have, want = book.positions.get(name, 0.0), p["qty"]
            f = have / want if want else 0.0
            if f < 0.25:
                self.packages.pop(name)
                changed = True
            elif f < 0.95:
                p["qty"] = have
                p["hedge"] = {k: v * f for k, v in p["hedge"].items()}
                changed = True
        return changed

    def _enter(self, score, px, now, equity) -> bool:
        c, m = self.c, self.m
        fm, room = m["fm"], c["max_packages"] - len(self.packages)
        order = [k for k in np.argsort(-np.abs(np.nan_to_num(score))) if np.isfinite(score[k])
                 and c["entry"] <= abs(score[k]) < c["stop"]]
        if room <= 0 or not order or equity <= 0:
            return False
        # dollar book, for exposure limits
        val = {k: q * px.get(k, np.nan) / equity for k, q in self._targets().items()}
        ei = {e: k for k, e in enumerate(self.etfs)}
        exp, net = np.zeros(fm.V.shape[1]), sum(val.values())
        for k, v in val.items():
            exp += v * (fm.stock_exp[m["ix"][k]] if k in m["ix"] else fm.etf_exp[ei[k]] if k in ei else 0.0)
        changed = False
        for k in order:
            name = m["names"][k]
            if room <= 0:
                break
            if name in self.packages or name in self.blocked or fm.hedge_r2[k] < c["hedge_min_r2"]:
                continue
            side, w = -float(np.sign(score[k])), c["package_weight"]
            if c["sizing"] == "optimal_control":
                q, cc = m["ou"], c["control"]
                f = extensions.optimal_fraction(score[k] * q.sd_eq[k] + q.mu[k], q.kappa[k], q.mu[k], q.sigma[k],
                                                cc["horizon_days"] * self.bars_per_day, cc["gamma"], cc["max_leverage"])
                w *= abs(float(f)) / cc["max_leverage"]
            h = -side * w * fm.hedge[k]
            need = [name, *self.etfs]
            if not all(np.isfinite(px.get(x, np.nan)) for x in need):
                continue
            e2 = exp + side * w * fm.stock_exp[k] + h @ fm.etf_exp
            n2 = net + side * w + h.sum()
            # allow entries that respect the limits or bring the book closer to them
            if np.abs(e2).max() > max(c["factor_exposure_limit"], np.abs(exp).max() * 0.999) or \
                    abs(n2) > max(c["net_limit"], abs(net) * 0.999):
                continue
            hedge = {x: float(v * equity / px[x]) for x, v in zip(self.etfs, h)}
            self.packages[name] = {"side": side, "qty": float(side * w * equity / px[name]), "hedge": hedge,
                                   "time": str(now), "score": float(score[k])}
            exp, net, room, changed = e2, n2, room - 1, True
        return changed

    def _targets(self) -> dict[str, float]:
        t: dict[str, float] = {}
        for name, p in self.packages.items():
            t[name] = t.get(name, 0.0) + p["qty"]
            for k, v in p["hedge"].items():
                t[k] = t.get(k, 0.0) + v
        return t
