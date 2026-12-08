"""Data-quality checks with fake data: freshness, NSE cross-check, sanity; and the technical agent using them."""
import json
from datetime import date, timedelta

import pandas as pd
import pytest

from agents import technical_agent
from utils import data_quality as dq
from utils import nse_data
from tests.conftest import TODAY, trading_days


# ── a. freshness ────────────────────────────────────────────────────────────
def test_fresh_when_latest_equals_last_trading_day():
    assert dq.check_freshness(date(2026, 11, 27), date(2026, 11, 27))["fresh"] is True


def test_weekend_is_not_stale():
    # Saturday 28 Nov: the last trading day is Friday 27 Nov (no bhavcopy on weekends)
    assert dq.check_freshness(date(2026, 11, 27), date(2026, 11, 27))["note"] is None


def test_stale_shows_message():
    r = dq.check_freshness(date(2026, 11, 20), date(2026, 11, 27))
    assert r["fresh"] is False and r["note"] == "Data may be outdated (last update 20 Nov 2026)"


def test_holiday_skipped_by_bhavcopy_calendar(nse_dir):
    # A weekday with no bhavcopy (holiday) is not a trading day
    days = trading_days()
    holiday = days[0]
    (nse_dir / "cache" / "bhavcopy" / f"{holiday:%Y-%m-%d}.csv").unlink()
    nse_data._hist_cache.clear()
    assert nse_data.last_trading_day() == days[1]
    assert dq.check_freshness(days[1], nse_data.last_trading_day())["fresh"] is True


# ── b. cross-check ──────────────────────────────────────────────────────────
def test_cross_check_match(log_dir):
    r = dq.cross_check_close("TCS.NS", date(2026, 11, 27), 1000.0, 1004.0)  # 0.4%
    assert r["match"] is True and not (log_dir / "data_quality.log").exists()


def test_cross_check_mismatch_logged(log_dir):
    r = dq.cross_check_close("TCS.NS", date(2026, 11, 27), 1000.0, 1010.0)  # ~0.99%
    assert r["match"] is False and r["diff_pct"] > 0.5
    ev = json.loads((log_dir / "data_quality.log").read_text(encoding="utf-8").splitlines()[-1])
    assert ev["event"] == "price_mismatch" and ev["ticker"] == "TCS.NS"


def test_cross_check_not_possible_without_nse_close():
    assert dq.cross_check_close("X.NS", date(2026, 11, 27), 10.0, None)["checked"] is False


# ── c. sanity ───────────────────────────────────────────────────────────────
def test_sanity_ok():
    assert dq.check_price_sanity([10, 11, 12], [100, 200, 300])["ok"]


@pytest.mark.parametrize("closes,volumes,problem", [
    ([10, 11, 0], [1, 1, 1], "latest price is zero or negative"),
    ([10, -1, 12], [1, 1, 1], "zero or negative prices"),
    ([10, 11, 12], [1, 1, 0], "zero volume"),
    ([], [], "no prices"),
])
def test_sanity_failures(closes, volumes, problem, log_dir):
    r = dq.check_price_sanity(closes, volumes, ticker="X")
    assert not r["ok"] and any(problem in p for p in r["problems"])


def test_sanity_missing_days():
    days = [date(2026, 11, 2) + timedelta(days=i) for i in range(10)]
    have = days[:3] + days[8:]  # 5 missing
    r = dq.check_price_sanity([1] * len(have), [1] * len(have), price_dates=have, trading_days=days)
    assert not r["ok"] and "5 NSE trading days missing" in r["problems"][0]


@pytest.mark.parametrize("key,value", [("pe_ratio", -5), ("pe_ratio", 5000), ("roe", 3.5), ("debt_to_equity", -1),
                                       ("operating_margin", 1.4), ("revenue_growth", 25)])
def test_impossible_ratios_become_not_available(key, value, log_dir):
    cleaned, problems = dq.clean_ratios({key: value, "roe": 0.2 if key != "roe" else value})
    assert cleaned[key] is None and problems


def test_valid_ratios_kept():
    vals = {"pe_ratio": 22.0, "roe": 0.18, "debt_to_equity": 0.4, "operating_margin": 0.2, "revenue_growth": 0.1}
    assert dq.clean_ratios(vals) == (vals, [])


# ── technical agent uses the checks ─────────────────────────────────────────
class _FakeTicker:
    def __init__(self, df):
        self.df = df

    def history(self, *a, **k):
        return self.df


def _price_frame(days, close=1000.0, last_close=None, zero_last_volume=False):
    idx = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in days))
    n = len(idx)
    closes = [close] * n
    if last_close is not None:
        closes[-1] = last_close
    vol = [1_000_000] * n
    if zero_last_volume:
        vol[-1] = 0
    return pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes, "Adj Close": closes,
                         "Volume": vol}, index=idx)


def _patch(monkeypatch, df):
    monkeypatch.setattr(technical_agent.yf, "Ticker", lambda t: _FakeTicker(df))


def test_technical_agent_matches_nse(nse_dir, log_dir, monkeypatch):
    _patch(monkeypatch, _price_frame(trading_days(70)))  # NSE close for RELIANCE in fake data = 1000
    out = technical_agent.analyze_technicals("RELIANCE.NS")
    q = out["data_quality"]
    assert out["status"] == "ok" and q["cross_check"]["match"] is True and q["freshness"]["fresh"] is True
    assert out["indicators"]["current_price"] == 1000.0


def test_technical_agent_hides_price_on_mismatch(nse_dir, log_dir, monkeypatch):
    _patch(monkeypatch, _price_frame(trading_days(70), last_close=1020.0))  # 2% off NSE
    out = technical_agent.analyze_technicals("RELIANCE.NS")
    assert out["status"] == "mismatch" and out["indicators"]["current_price"] is None
    assert out["indicators"]["note"] == "Data mismatch with NSE"
    assert "price_mismatch" in (log_dir / "data_quality.log").read_text(encoding="utf-8")


def test_technical_agent_flags_outdated(nse_dir, log_dir, monkeypatch):
    _patch(monkeypatch, _price_frame(trading_days(70)[3:]))  # last 3 trading days missing
    out = technical_agent.analyze_technicals("RELIANCE.NS")
    assert out["data_quality"]["freshness"]["note"].startswith("Data may be outdated (last update ")


def test_technical_agent_zero_volume_not_available(nse_dir, log_dir, monkeypatch):
    _patch(monkeypatch, _price_frame(trading_days(70), zero_last_volume=True))
    out = technical_agent.analyze_technicals("RELIANCE.NS")
    assert out["status"] == "data not available" and out["indicators"]["current_price"] is None


# ── price-date cut-off: never use a day NSE has not published ───────────────
def _with_unpublished_today(close_today=1100.0):
    """70 published NSE trading days at 1000, plus a yfinance row for today (no bhavcopy yet)."""
    df = _price_frame(trading_days(70))
    today = pd.Timestamp(TODAY)
    extra = df.iloc[[-1]].copy()
    extra.index = pd.DatetimeIndex([today])
    for c in ("Open", "High", "Low", "Close", "Adj Close"):
        extra[c] = close_today
    return pd.concat([df, extra])


def test_cut_to_nse_day_drops_unpublished_rows():
    df = _with_unpublished_today()
    last_td = trading_days(1)[0]
    out = dq.cut_to_nse_day(df, last_td)
    assert out.index[-1].date() == last_td and len(out) == len(df) - 1


def test_technical_agent_ignores_unpublished_day(nse_dir, log_dir, monkeypatch):
    # yfinance has today's row at 1100 (+10%), NSE has published only up to yesterday (1000)
    _patch(monkeypatch, _with_unpublished_today(1100.0))
    out = technical_agent.analyze_technicals("RELIANCE.NS")
    last_td = trading_days(1)[0]
    q = out["data_quality"]
    assert out["status"] == "ok"
    assert out["indicators"]["current_price"] == 1000.0          # not today's 1100
    assert q["price_date"] == last_td and q["cross_check"]["date"] == last_td
    assert out["latest_data_date"] == last_td.strftime("%d %B %Y")
    # claim-vs-history (check f) uses the same cut-off: a flat 1000 series has no rise at all
    assert out["history"]["max_rise_by_window"]["5"] == 0.0


def _report_price_source(run_graph, fake_llm, monkeypatch, data_quality):
    from backend.langgraph_workflow import graph as graph_mod
    from tests.conftest import TECH
    t = dict(TECH["TCS.NS"], data_quality=data_quality)
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda x: t)
    fake_llm.mode = "down"
    _, report = run_graph("TCS")
    return {f["label"]: f["source"] for f in report["stocks"]["TCS.NS"]["facts"]}["Last closing price"]


def test_nse_match_label_only_when_price_date_was_checked(run_graph, fake_llm, monkeypatch):
    d = trading_days(1)[0]
    ok = {"cross_check": {"checked": True, "match": True, "diff_pct": 0.0, "date": d}, "price_date": d}
    assert "matches NSE official close" in _report_price_source(run_graph, fake_llm, monkeypatch, ok)


def test_no_nse_match_label_when_dates_differ(run_graph, fake_llm, monkeypatch):
    # price shown is for today, cross-check ran on the previous day -> must not claim an NSE match
    d = trading_days(1)[0]
    stale = {"cross_check": {"checked": True, "match": True, "diff_pct": 0.0, "date": d}, "price_date": TODAY}
    src = _report_price_source(run_graph, fake_llm, monkeypatch, stale)
    assert "matches NSE" not in src and src == "yfinance"


def test_mismatch_shown_on_report(run_graph, fake_llm, monkeypatch):
    from backend.langgraph_workflow import graph as graph_mod
    from tests.conftest import TECH
    bad = dict(TECH["TCS.NS"], status="mismatch", data_quality={"cross_check": {"checked": True, "match": False,
                                                                                "diff_pct": 2.1, "date": "2026-11-27"}})
    bad["indicators"] = dict(bad["indicators"], current_price=None)
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda t: bad)
    fake_llm.mode = "down"
    _, report = run_graph("TCS")
    s = report["stocks"]["TCS.NS"]
    facts = {f["label"]: f["value"] for f in s["facts"]}
    assert facts["Last closing price"] == "Data mismatch with NSE"
    assert any("Data mismatch with NSE" in n for n in s["data_notes"])
