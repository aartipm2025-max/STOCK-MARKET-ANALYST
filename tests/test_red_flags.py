"""Every red-flag rule with fake NSE price / volume data: flag and no-flag cases."""
import pytest

from backend.langgraph_workflow import tip_check
from backend.langgraph_workflow.tip_check import OUTSIDE, compute_flags, extract_claims, regex_claims, history_window
from tests.conftest import FUND, SENT, TECH, _sent


def flags_for(ticker, universe="nse_other", raw=None, claims=None):
    res = compute_flags(ticker, universe, raw or {"s": SENT.get(ticker) or _sent(ticker, 0, 0, 0)}, claims)
    return {f["code"]: f for f in res["flags"]}, res


# (a) price spike
def test_a_price_spike_found(nse_dir):
    f, _ = flags_for("PUMPCO.NS")
    assert f["a"]["status"] == "found"
    assert "+50.0%" in f["a"]["evidence"]
    assert f["a"]["source"] == "NSE official (bhavcopy)" and f["a"]["date"]


def test_a_no_price_spike(nse_dir):
    f, _ = flags_for("SUZLON.NS")
    assert f["a"]["status"] == "not_found" and "+0.0%" in f["a"]["evidence"]


# (b) volume spike
def test_b_volume_spike_found(nse_dir):
    f, _ = flags_for("PUMPCO.NS")
    assert f["b"]["status"] == "found" and "x the 3-month average" in f["b"]["evidence"]


def test_b_no_volume_spike(nse_dir):
    f, _ = flags_for("SUZLON.NS")
    assert f["b"]["status"] == "not_found" and "1.0x" in f["b"]["evidence"]


# (c) spike with no recent news
def test_c_spike_and_no_news_found(nse_dir):
    f, _ = flags_for("PUMPCO.NS", raw={"s": _sent("PUMPCO.NS", 0, 0, 0)})
    assert f["c"]["status"] == "found" and "no news found in the last 30 days" in f["c"]["evidence"]


def test_c_spike_with_news_not_found(nse_dir):
    f, _ = flags_for("PUMPCO.NS", raw={"s": _sent("PUMPCO.NS", 1, 1, 0)})
    assert f["c"]["status"] == "not_found" and "2 news articles" in f["c"]["evidence"]


def test_c_no_spike_does_not_apply(nse_dir):
    f, _ = flags_for("SUZLON.NS", raw={"s": _sent("SUZLON.NS", 0, 0, 0)})
    assert f["c"]["status"] == "not_found" and "does not apply" in f["c"]["evidence"]


# (d) micro-cap OR thinly traded
def test_d_thinly_traded_found(nse_dir):
    f, _ = flags_for("PUMPCO.NS")
    assert f["d"]["status"] == "found" and "thinly traded" in f["d"]["evidence"]
    assert OUTSIDE in f["d"]["evidence"]  # market cap not available outside Nifty 100


def test_d_liquid_not_found(nse_dir):
    f, _ = flags_for("SUZLON.NS")
    assert f["d"]["status"] == "not_found"


def test_d_micro_cap_found_for_nifty_stock(nse_dir):
    fund = dict(FUND["TCS.NS"], market_cap=5e9)  # Rs 500 crore
    f, _ = flags_for("TCS.NS", "nifty100", {"f": fund, "t": TECH["TCS.NS"], "s": SENT["TCS.NS"]})
    assert f["d"]["status"] == "found" and "micro-cap" in f["d"]["evidence"]


def test_d_large_cap_not_found(nse_dir):
    f, _ = flags_for("TCS.NS", "nifty100", {"f": FUND["TCS.NS"], "t": TECH["TCS.NS"], "s": SENT["TCS.NS"]})
    assert f["d"]["status"] == "not_found"


# (e) surveillance / SME
def test_e_asm_found_with_stale_note(nse_dir):
    f, _ = flags_for("PUMPCO.NS")
    assert f["e"]["status"] == "found" and "ASM" in f["e"]["evidence"] and "Stage II" in f["e"]["evidence"]
    assert "may be outdated" in f["e"]["note"]  # ASM file is 10 days old


def test_e_sme_found(nse_dir):
    f, _ = flags_for("SMEX.NS")
    assert f["e"]["status"] == "found" and "SME" in f["e"]["evidence"]


def test_e_not_on_lists(nse_dir):
    f, _ = flags_for("SUZLON.NS")
    assert f["e"]["status"] == "not_found"


def test_e_missing_list_files_not_checked(nse_dir):
    for p in nse_dir.glob("nse_*sm_*.csv"):
        p.unlink()
    for p in nse_dir.glob("nse_sme_*.csv"):
        p.unlink()
    f, _ = flags_for("SUZLON.NS")
    assert f["e"]["status"] == "not_checked" and "not found in data" in f["e"]["note"]


# (f) claim vs 5-year history
def _nifty(ticker="TCS.NS"):
    return {"f": FUND[ticker], "t": TECH[ticker], "s": SENT[ticker]}


def test_f_claim_above_history_found(nse_dir):
    claims = {"claimed_return_pct": 40, "timeframe_days": 14, "timeframe_text": "2 weeks", "pressure": []}
    f, _ = flags_for("TCS.NS", "nifty100", _nifty(), claims)
    assert f["f"]["status"] == "found"
    assert "+40%" in f["f"]["evidence"] and "10-trading-day" in f["f"]["evidence"] and "+12.0%" in f["f"]["evidence"]


def test_f_claim_within_history_not_found(nse_dir):
    claims = {"claimed_return_pct": 5, "timeframe_days": 365, "timeframe_text": "1 year", "pressure": []}
    f, _ = flags_for("TCS.NS", "nifty100", _nifty(), claims)
    assert f["f"]["status"] == "not_found"


def test_f_target_price_converted(nse_dir):
    claims = {"target_price": 8200, "timeframe_days": 30, "timeframe_text": "1 month", "pressure": []}
    f, _ = flags_for("TCS.NS", "nifty100", _nifty(), claims)  # 4100 -> 8200 = +100%
    assert f["f"]["status"] == "found" and "+100%" in f["f"]["evidence"]


def test_f_outside_nifty_not_available(nse_dir):
    claims = {"claimed_return_pct": 40, "timeframe_days": 14, "pressure": []}
    f, _ = flags_for("PUMPCO.NS", claims=claims)
    assert f["f"]["status"] == "not_checked" and f["f"]["evidence"] == OUTSIDE


def test_f_no_timeframe_not_checked(nse_dir):
    f, _ = flags_for("TCS.NS", "nifty100", _nifty(), {"claimed_return_pct": 40, "pressure": []})
    assert f["f"]["status"] == "not_checked" and "no timeframe" in f["f"]["evidence"]


# (g) pressure language
def test_g_pressure_found(nse_dir):
    claims = extract_claims("PUMPCO sure shot, guaranteed jackpot, last chance, buy before Monday")
    f, _ = flags_for("PUMPCO.NS", claims=claims)
    assert f["g"]["status"] == "found"
    assert set(f["g"]["quotes"]) >= {"sure shot", "guaranteed", "jackpot", "last chance", "buy before"}


def test_g_no_pressure(nse_dir):
    f, _ = flags_for("SUZLON.NS", claims=extract_claims("Suzlon results are next week"))
    assert f["g"]["status"] == "not_found"


def test_g_only_in_tip_check(nse_dir):
    f, res = flags_for("SUZLON.NS")
    assert "g" not in f and res["total"] == 6


def test_counts_and_fallback_to_yfinance_when_nse_unavailable(nse_dir, monkeypatch):
    monkeypatch.setattr(tip_check, "_nse_activity", lambda *a, **k: None)
    f, res = flags_for("TCS.NS", "nifty100", _nifty(), {"pressure": []})
    assert f["a"]["source"] == "yfinance"           # Nifty 100 falls back to yfinance
    assert res["total"] == 7 and res["checked"] == res["total"] - 1  # (f): no claim to compare


# helpers
@pytest.mark.parametrize("days,window", [(1, 5), (7, 5), (14, 10), (30, 42), (90, 126), (365, 504), (2000, 504)])
def test_history_window(days, window):
    assert history_window(days) == window


@pytest.mark.parametrize("text,expected", [
    ("40% upside in 2 weeks", {"claimed_return_pct": 40.0, "timeframe_days": 14}),
    ("target 500 in 3 months", {"target_price": 500.0, "timeframe_days": 90}),
    ("paisa double in 10 din", {"claimed_return_pct": 100.0, "timeframe_days": 10}),
    ("3x in 6 months", {"claimed_return_pct": 200.0, "timeframe_days": 180}),
    ("intraday 5% profit", {"claimed_return_pct": 5.0, "timeframe_days": 1}),
])
def test_regex_claims(text, expected):
    c = regex_claims(text)
    for k, v in expected.items():
        assert c[k] == v, (k, c)


# NSE archive unreachable (e.g. first run on a new server): say so, never guess, never crash
def test_nse_data_unavailable_is_reported(nse_dir, monkeypatch):
    monkeypatch.setattr(tip_check, "_nse_activity", lambda *a, **k: None)
    f, res = flags_for("SUZLON.NS")
    for code in ("a", "b", "c", "d"):
        assert f[code]["status"] == "not_checked"
        assert f[code]["evidence"] == tip_check.NSE_UNAVAILABLE == "Not checked (NSE data unavailable)"


def test_empty_cache_and_unreachable_nse_does_not_crash(tmp_path, monkeypatch):
    from utils import nse_data
    calls = []
    monkeypatch.setattr(nse_data, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(nse_data, "_last_failure", [0.0])
    monkeypatch.setattr(nse_data, "fetch_bhavcopy", lambda d: calls.append(d))  # None = network error
    assert nse_data.ensure_bhavcopies() == []
    assert len(calls) == 4                     # only the probe, not ~100 requests
    assert nse_data.ensure_bhavcopies() == [] and len(calls) == 4   # backs off afterwards
