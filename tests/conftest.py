"""Offline fixtures: fake agents, a fake LLM and a fake NSE data folder.
Tests need no network and no API keys."""
import csv
import json
import os
import sys
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.langgraph_workflow import graph as graph_mod
from backend.langgraph_workflow import master_node, aggregator_node, comparison, supervisor_node, tip_check
from models import sentiment_model
from utils import compliance, data_quality, nse_data, logger as logger_mod

TODAY = date.today()


# ── fake agent outputs ──────────────────────────────────────────────────────
def _fund(ticker, name, sector, industry, roe, de, growth, margin, pe, is_bank=False, mcap=5e12):
    vals = {"roe": roe, "debt_to_equity": de, "revenue_growth": growth, "operating_margin": margin, "pe_ratio": pe}
    missing = [k for k, v in vals.items() if v is None]
    return {"agent": "fundamental", "ticker": ticker, "metrics": {"long_name": name},
            "raw_values": vals, "is_bank": is_bank, "sector": sector, "industry": industry,
            "missing_metrics": missing, "available_metrics": 5 - len(missing), "market_cap": mcap,
            "ratio_problems": [], "data_completeness": "high", "data_as_of": "31 Mar 2026", "source": "yfinance",
            "status": "ok" if len(missing) < 5 else "data not available"}


def _tech(ticker, price, sma50, sma200, rsi, macd="above", change_1m=0.03, max_rise=None):
    return {"agent": "technical", "ticker": ticker, "latest_data_date": "27 November 2026", "source": "yfinance",
            "status": "ok",
            "data_quality": {"freshness": {"fresh": True, "note": None},
                             "cross_check": {"checked": True, "match": True, "diff_pct": 0.0,
                                             "date": date(2026, 11, 27)},
                             "price_date": date(2026, 11, 27),
                             "sanity": {"ok": True, "problems": []}},
            "indicators": {"current_price": price, "sma_50": sma50, "sma_200": sma200, "rsi": rsi,
                           "macd_vs_signal": macd, "volume_vs_avg": "below", "change_1y_pct": 4.2,
                           "high_1y": price * 1.2, "low_1y": price * 0.8},
            "activity": {"change_1m": change_1m, "volume_avg_short": 1e6, "volume_avg_long": 1e6,
                         "traded_value_avg": price * 1e6},
            "history": {"years": 5.0, "from": "27 Nov 2021",
                        "max_rise_by_window": max_rise or {"5": 0.08, "10": 0.12, "21": 0.18, "42": 0.25,
                                                           "63": 0.33, "126": 0.45, "252": 0.70, "504": 1.10}}}


# Headlines deliberately contain words like "sells" / "buy" / "hold": quoted source text must be shown untouched.
HEADLINES = [
    {"title": "Promoter sells 2% stake in block deal", "source": "Economic Times", "date": "26 Nov 2026", "url": "https://example.com/a"},
    {"title": "Brokerage says buy, sets target price", "source": "Moneycontrol", "date": "25 Nov 2026", "url": "https://example.com/b"},
    {"title": "Funds hold steady on large caps", "source": "Mint", "date": "24 Nov 2026", "url": "https://example.com/c"},
]


def _headlines(tones):
    """One listed headline per counted article (same set everywhere), the first three from HEADLINES."""
    out = []
    for i, tone in enumerate(tones):
        h = dict(HEADLINES[i]) if i < len(HEADLINES) else {
            "title": f"Company update number {i + 1}", "source": "Business Standard",
            "date": "20 Nov 2026", "url": f"https://example.com/{i}"}
        out.append({**h, "tone": tone})
    return out


def _sent(ticker, pos, neu, neg, unclassified=0):
    m = pos + neu + neg
    n = m + unclassified
    tones = ["positive"] * pos + ["neutral"] * neu + ["negative"] * neg + [None] * unclassified
    return {"agent": "sentiment", "ticker": ticker, "articles": n, "classified": m > 0, "classified_count": m,
            "status": "ok", "sentiment_breakdown": {"positive": pos, "neutral": neu, "negative": neg},
            "summary": "Recent news covers a stake sale and quarterly results." if n else None,
            "headlines": _headlines(tones), "fetched_on": "29 November 2026", "source": "public news",
            "window_days": 30}


def _ctx(ticker, sector, s, n):
    return {"agent": "market_context", "ticker": ticker, "sector": sector, "status": "ok",
            "stock_change_5d_pct": s, "nifty_change_5d_pct": n, "as_of": "27 November 2026", "source": "yfinance"}


FUND = {
    # good business numbers, but price below 200-day and negative news -> disagreements
    "RELIANCE.NS": _fund("RELIANCE.NS", "Reliance Industries Limited", "Energy", "Oil & Gas Refining & Marketing", 0.18, 0.36, 0.09, 0.17, 24.0),
    "TCS.NS": _fund("TCS.NS", "Tata Consultancy Services Limited", "Technology", "Information Technology Services", 0.45, 0.08, 0.06, 0.25, 28.1),
    "INFY.NS": _fund("INFY.NS", "Infosys Limited", "Technology", "Information Technology Services", 0.29, 0.09, -0.02, 0.21, 24.3),
    "HDFCBANK.NS": _fund("HDFCBANK.NS", "HDFC Bank Limited", "Financial Services", "Banks - Regional", 0.14, 6.1, 0.12, None, 19.0, is_bank=True),
    "WIPRO.NS": _fund("WIPRO.NS", "Wipro Limited", "Technology", "Information Technology Services", None, None, None, None, None),
}
TECH = {
    "RELIANCE.NS": _tech("RELIANCE.NS", 1250.0, 1300.0, 1320.0, 28.0, macd="below"),
    "TCS.NS": _tech("TCS.NS", 4100.0, 4000.0, 3900.0, 74.0),
    # Infosys: strong 1-month rise while revenue fell -> supervisor conflict
    "INFY.NS": _tech("INFY.NS", 1500.0, 1520.0, 1450.0, 55.0, change_1m=0.22),
    "HDFCBANK.NS": _tech("HDFCBANK.NS", 1700.0, 1650.0, 1600.0, 60.0),
    "WIPRO.NS": _tech("WIPRO.NS", 300.0, 290.0, 280.0, 50.0),
}
SENT = {
    "RELIANCE.NS": _sent("RELIANCE.NS", 1, 2, 5),
    "TCS.NS": _sent("TCS.NS", 5, 2, 1),
    "INFY.NS": _sent("INFY.NS", 2, 4, 2),
    "HDFCBANK.NS": _sent("HDFCBANK.NS", 3, 3, 0),
    "WIPRO.NS": _sent("WIPRO.NS", 0, 3, 0),
    "SUZLON.NS": _sent("SUZLON.NS", 2, 2, 1),
    "PUMPCO.NS": _sent("PUMPCO.NS", 0, 0, 0),     # spike with no news
    "SMEX.NS": _sent("SMEX.NS", 0, 0, 0),
}


def _portfolio(tickers):
    holdings = {t: {"ytd_return": 0.05 * (i + 1) - 0.08, "sector": FUND[t]["sector"]} for i, t in enumerate(tickers)}
    counts = {}
    for h in holdings.values():
        counts[h["sector"]] = counts.get(h["sector"], 0) + 1
    return {"agent": "portfolio", "portfolio": tickers, "weighting": "equal", "as_of": "27 November 2026",
            "metrics": {"return_ytd": 0.071, "volatility": 0.213, "sectors": sorted(counts), "sector_counts": counts},
            "holdings": holdings}


# ── fake NSE data folder ────────────────────────────────────────────────────
NIFTY100 = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "WIPRO"]
OTHER_NSE = ["SUZLON", "PUMPCO"]
SME = ["SMEX"]


def trading_days(n=70, today=TODAY):
    """The n most recent weekdays before today (newest first)."""
    days, d = [], today - timedelta(days=1)
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    return days


def _bhav_rows(i_from_end: int):
    """Rows for one day; i_from_end = 0 is the latest day."""
    rows = []
    for sym in NIFTY100:
        rows.append((sym, "EQ", 1000.0, 5_000_000, 5e9))
    # SUZLON: calm, liquid
    rows.append(("SUZLON", "EQ", 50.0, 10_000_000, 5e8))
    # PUMPCO: flat at 100, then +50% over the last 21 days; volume 6x in the last 5 days; thinly traded
    # (20-day average traded value about Rs 3 lakh, under the Rs 5 lakh threshold)
    close = 100.0 if i_from_end >= 21 else 100.0 + (21 - i_from_end) * (50.0 / 21)
    vol = 6_000 if i_from_end < 5 else 1_000
    rows.append(("PUMPCO", "EQ", round(close, 2), vol, round(close * vol, 2)))
    # SMEX: SME series, flat
    rows.append(("SMEX", "SM", 20.0, 1_000, 20_000.0))
    return rows


def _write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def nse_dir(tmp_path, monkeypatch):
    """data/ with dated snapshots + a bhavcopy cache. ASM list is stale (10 days old), GSM is fresh."""
    data = tmp_path / "data"
    cache = data / "cache" / "bhavcopy"
    cache.mkdir(parents=True)
    stamp = f"{TODAY:%Y-%m-%d}"
    _write_csv(data / f"nifty100_{stamp}.csv", ["Company Name", "Industry", "Symbol", "Series", "ISIN Code"],
               [(f"{s} Ltd.", "X", s, "EQ", "INE") for s in NIFTY100])
    _write_csv(data / f"nse_equity_list_{stamp}.csv", ["SYMBOL", "NAME OF COMPANY", " SERIES"],
               [(s, f"{s.title()} Limited", "EQ") for s in NIFTY100 + OTHER_NSE])
    _write_csv(data / f"nse_sme_{stamp}.csv", ["SYMBOL", "NAME_OF_COMPANY", "SERIES"], [("SMEX", "Smex Limited", "SM")])
    old = TODAY - timedelta(days=10)
    _write_csv(data / f"nse_asm_{old:%Y-%m-%d}.csv", ["Symbol", "Security Name", "ASM Stage"], [("PUMPCO", "Pumpco", "Stage II")])
    _write_csv(data / f"nse_gsm_{stamp}.csv", ["Symbol", "Security Name", "GSM Stage"], [("OTHERCO", "Other", "Stage 0")])
    for i, d in enumerate(trading_days()):
        _write_csv(cache / f"{d:%Y-%m-%d}.csv", ["symbol", "series", "close", "volume", "traded_value"], _bhav_rows(i))

    monkeypatch.setattr(nse_data, "DATA_DIR", str(data))
    monkeypatch.setattr(nse_data, "CACHE_DIR", str(cache))
    # never touch the network: a day without a cached file has no bhavcopy
    monkeypatch.setattr(nse_data, "fetch_bhavcopy", lambda d: os.path.exists(nse_data._cache_path(d)))
    nse_data._hist_cache.clear()
    return data


# ── fake LLM ────────────────────────────────────────────────────────────────
RULE_BREAKING_TEXT = ("STRONG BUY. Target price 3500. This stock will double and is a multibagger; "
                      "you should accumulate and HOLD & ADD. Totally safe, not a scam.")


class FakeLLM:
    """Stands in for invoke_with_failover. Records every input; behaviour set by `mode`:
       'rule_breaker' -> banned advice text; 'polite' -> clean text; 'down' -> raises (all providers fail);
       'number_changer' -> the supervisor phrasing changes numbers."""

    def __init__(self):
        self.mode = "rule_breaker"
        self.calls = []
        self.claims_json = None  # set to a dict to return valid claim JSON

    def __call__(self, prompt, input_vars, temperature=0):
        self.calls.append({"template": prompt.template, "inputs": dict(input_vars)})
        if self.mode == "down":
            raise RuntimeError("All LLM providers failed (test)")
        tpl = prompt.template
        if "MASTER ORCHESTRATOR" in tpl:
            parsed = master_node.rule_based_parse(input_vars["query"])
            return SimpleNamespace(content=json.dumps({"intent": parsed["intent"], "tickers": parsed["tickers"]}))
        if "TIP CLAIM EXTRACTOR" in tpl:
            if self.claims_json is not None:
                return SimpleNamespace(content=json.dumps(self.claims_json))
            return SimpleNamespace(content='{"claimed_return_pct": "lots", "timeframe_days": -3}')  # fails validation
        if "SUPERVISOR DISAGREEMENT PHRASING" in tpl:
            lines = json.loads(input_vars["lines"])
            if self.mode == "rule_breaker":
                out = [RULE_BREAKING_TEXT for _ in lines]
            elif self.mode == "number_changer":
                out = [l + " About 99.9% of experts agree." for l in lines]
            else:
                out = ["In plain words: " + l for l in lines]
            return SimpleNamespace(content=json.dumps({"lines": out}))
        if "NEWS TONE" in tpl:
            text = RULE_BREAKING_TEXT if self.mode == "rule_breaker" else "News covers results."
            tones = (["positive", "neutral", "negative"] * 10)[:max(int(input_vars.get("n", 3)) - 1, 0)]
            return SimpleNamespace(content=json.dumps({"tones": tones + ["unclear"], "summary": text}))
        text = RULE_BREAKING_TEXT if self.mode == "rule_breaker" else "The data shows revenue growth and moderate debt."
        return SimpleNamespace(content=json.dumps({"summary": text}))


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Safety net: no test may call a real LLM provider. Tests that need an LLM use `fake_llm`."""
    def refuse(*a, **k):
        raise RuntimeError("Real LLM call blocked in tests")
    for mod in (master_node, aggregator_node, comparison, sentiment_model, supervisor_node, tip_check):
        monkeypatch.setattr(mod, "invoke_with_failover", refuse)
    from utils import advice_intent
    monkeypatch.setattr(advice_intent, "_invoke_small", refuse)     # intent check -> rules only in tests
    advice_intent._down_until[0] = 0.0


@pytest.fixture
def fake_llm(no_real_llm, monkeypatch):
    llm = FakeLLM()
    for mod in (master_node, aggregator_node, comparison, sentiment_model, supervisor_node, tip_check):
        monkeypatch.setattr(mod, "invoke_with_failover", llm)
    return llm


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    d = tmp_path / "logs"
    d.mkdir()
    for mod in (compliance, data_quality, supervisor_node):
        monkeypatch.setattr(mod, "LOG_DIR", str(d))
    return d


@pytest.fixture
def fake_agents(monkeypatch):
    monkeypatch.setattr(graph_mod, "analyze_fundamentals", lambda t: FUND[t])
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda t: TECH[t])
    monkeypatch.setattr(graph_mod, "analyze_sentiment", lambda t: SENT.get(t) or _sent(t, 0, 0, 0))
    monkeypatch.setattr(graph_mod, "analyze_market_context",
                        lambda t: _ctx(t, FUND[t]["sector"], -1.2 if t == "RELIANCE.NS" else 0.9, 0.4))
    monkeypatch.setattr(graph_mod, "analyze_portfolio", _portfolio)


@pytest.fixture
def run_graph(fake_llm, log_dir, nse_dir, fake_agents):
    """Run the real LangGraph with fake agents. Returns (result_state, report_dict)."""
    g = graph_mod.build_graph()

    def run(query, mode="Single Stock"):
        state = g.invoke({"query": query, "mode": mode, "intent": "", "tickers": [], "fundamental_data": {},
                          "technical_data": {}, "sentiment_data": {}, "context_data": {}, "portfolio_data": {},
                          "final_analysis": "", "aggregated_data": [], "error": "", "advice_refused": False})
        return state, json.loads(state["final_analysis"])

    return run
