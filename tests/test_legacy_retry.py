"""The archived momentum strategy still runs daily; its price download must recover
from a partial answer. No network: yfinance is replaced."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from qtp.config import ROOT

DAYS = pd.date_range("2026-12-10", periods=3)
NAMES = [f"T{i}" for i in range(100)]


@pytest.fixture
def lc(monkeypatch):
    base = ROOT / "archive" / "2026-12-12_legacy_ai_trader"
    monkeypatch.setattr(sys, "path", [str(base / "live"), *sys.path])
    import live_common
    return live_common


def fake(monkeypatch, answers):
    calls = []

    def download(tickers, **kw):
        calls.append(list(tickers))
        ok = [t for t in tickers if t in answers[min(len(calls), len(answers)) - 1]]
        return pd.DataFrame(np.full((3, len(ok)), float(len(calls))), DAYS,
                            pd.MultiIndex.from_product([["Close"], ok])) if ok else pd.DataFrame()

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    return calls


def test_only_missing_tickers_are_asked_for_again(lc, monkeypatch):
    calls, waits = fake(monkeypatch, [NAMES[:90], NAMES]), []
    c = lc.fetch_closes_yahoo(NAMES, sleep=waits.append)
    assert calls[1] == NAMES[90:] and len(calls) == 2 and len(waits) == 1
    assert c.iloc[-1].notna().sum() == 100
    assert c["T0"].iloc[-1] == 1.0 and c["T95"].iloc[-1] == 2.0


def test_a_good_answer_is_not_repeated(lc, monkeypatch):
    calls = fake(monkeypatch, [NAMES[:98]])
    lc.fetch_closes_yahoo(NAMES, sleep=lambda s: pytest.fail("should not wait"))
    assert len(calls) == 1


def test_it_gives_up_and_leaves_the_gap_visible(lc, monkeypatch):
    calls = fake(monkeypatch, [NAMES[:50]])
    c = lc.fetch_closes_yahoo(NAMES, sleep=lambda s: None)
    assert len(calls) == 1 + len(lc.RETRY_WAITS) and c.shape[1] == 50


def test_a_completely_failed_first_download_recovers(lc, monkeypatch):
    fake(monkeypatch, [[], NAMES])
    assert lc.fetch_closes_yahoo(NAMES, sleep=lambda s: None).shape == (3, 100)
