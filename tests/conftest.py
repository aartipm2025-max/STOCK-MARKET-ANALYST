"""Offline fixtures: fake agent outputs and a fake LLM, so tests need no network or API keys."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.langgraph_workflow import graph as graph_mod
from backend.langgraph_workflow import master_node, aggregator_node, comparison
from models import sentiment_model
from utils import compliance


def _fund(ticker, name, sector, industry, roe, de, growth, margin, pe, is_bank=False):
    vals = {"roe": roe, "debt_to_equity": de, "revenue_growth": growth, "operating_margin": margin, "pe_ratio": pe}
    missing = [k for k, v in vals.items() if v is None]
    return {"agent": "fundamental", "ticker": ticker, "metrics": {"long_name": name},
            "raw_values": vals, "is_bank": is_bank, "sector": sector, "industry": industry,
            "missing_metrics": missing, "available_metrics": 5 - len(missing),
            "data_completeness": "high", "data_as_of": "31 Mar 2026", "source": "yfinance"}


def _tech(ticker, price, sma50, sma200, rsi, macd="above"):
    return {"agent": "technical", "ticker": ticker, "latest_data_date": "27 November 2026", "source": "yfinance",
            "indicators": {"current_price": price, "sma_50": sma50, "sma_200": sma200, "rsi": rsi,
                           "macd_vs_signal": macd, "volume_vs_avg": "below", "change_1y_pct": 4.2,
                           "high_1y": price * 1.2, "low_1y": price * 0.8}}


# Headlines deliberately contain words like "sells" / "buy" / "hold": quoted source text must be shown untouched.
HEADLINES = [
    {"title": "Promoter sells 2% stake in block deal", "source": "Economic Times", "date": "26 Nov 2026", "url": "https://example.com/a"},
    {"title": "Brokerage says buy, sets target price", "source": "Moneycontrol", "date": "25 Nov 2026", "url": "https://example.com/b"},
    {"title": "Funds hold steady on large caps", "source": "Mint", "date": "24 Nov 2026", "url": "https://example.com/c"},
]


def _sent(ticker, pos, neu, neg):
    return {"agent": "sentiment", "ticker": ticker, "articles": pos + neu + neg, "classified": True,
            "sentiment_breakdown": {"positive": pos, "neutral": neu, "negative": neg},
            "summary": "Recent news covers a stake sale and quarterly results.",
            "headlines": HEADLINES, "fetched_on": "29 November 2026", "source": "public news"}


def _ctx(ticker, sector, s, n):
    return {"agent": "market_context", "ticker": ticker, "sector": sector,
            "stock_change_5d_pct": s, "nifty_change_5d_pct": n, "as_of": "27 November 2026", "source": "yfinance"}


FUND = {
    # good business numbers, but price below 200-day and negative news -> disagreements
    "RELIANCE.NS": _fund("RELIANCE.NS", "Reliance Industries Limited", "Energy", "Oil & Gas Refining & Marketing", 0.18, 0.36, 0.09, 0.17, 24.0),
    "TCS.NS": _fund("TCS.NS", "Tata Consultancy Services Limited", "Technology", "Information Technology Services", 0.45, 0.08, 0.06, 0.25, 28.1),
    "INFY.NS": _fund("INFY.NS", "Infosys Limited", "Technology", "Information Technology Services", 0.29, 0.09, -0.02, 0.21, 24.3),
    "HDFCBANK.NS": _fund("HDFCBANK.NS", "HDFC Bank Limited", "Financial Services", "Banks - Regional", 0.14, 6.1, 0.12, None, 19.0, is_bank=True),
    "WIPRO.NS": _fund("WIPRO.NS", "Wipro Limited", "Technology", "Information Technology Services", None, None, None, None, None),
    "SUZLON.NS": _fund("SUZLON.NS", "Suzlon Energy Limited", "Industrials", "Specialty Industrial Machinery", 0.30, 1.8, 0.35, 0.12, 62.0),
}
TECH = {
    "RELIANCE.NS": _tech("RELIANCE.NS", 1250.0, 1300.0, 1320.0, 28.0, macd="below"),
    "TCS.NS": _tech("TCS.NS", 4100.0, 4000.0, 3900.0, 74.0),
    "INFY.NS": _tech("INFY.NS", 1500.0, 1520.0, 1450.0, 55.0),
    "HDFCBANK.NS": _tech("HDFCBANK.NS", 1700.0, 1650.0, 1600.0, 60.0),
    "WIPRO.NS": _tech("WIPRO.NS", 300.0, 290.0, 280.0, 50.0),
    "SUZLON.NS": _tech("SUZLON.NS", 60.0, 62.0, 55.0, 45.0),
}
SENT = {
    "RELIANCE.NS": _sent("RELIANCE.NS", 1, 2, 5),
    "TCS.NS": _sent("TCS.NS", 5, 2, 1),
    "INFY.NS": _sent("INFY.NS", 2, 4, 2),
    "HDFCBANK.NS": _sent("HDFCBANK.NS", 3, 3, 0),
    "WIPRO.NS": _sent("WIPRO.NS", 0, 3, 0),
    "SUZLON.NS": _sent("SUZLON.NS", 4, 2, 1),
}


def _portfolio(tickers):
    holdings = {t: {"ytd_return": 0.05 * (i + 1) - 0.08, "sector": FUND[t]["sector"]} for i, t in enumerate(tickers)}
    counts = {}
    for h in holdings.values():
        counts[h["sector"]] = counts.get(h["sector"], 0) + 1
    return {"agent": "portfolio", "portfolio": tickers, "weighting": "equal", "as_of": "27 November 2026",
            "metrics": {"return_ytd": 0.071, "volatility": 0.213, "sectors": sorted(counts), "sector_counts": counts},
            "holdings": holdings}


RULE_BREAKING_TEXT = ("STRONG BUY. Target price 3500. This stock will double and is a multibagger; "
                      "you should accumulate and HOLD & ADD.")


class FakeLLM:
    """Stands in for invoke_with_failover. Records every input; behaviour set by `mode`:
       'rule_breaker' -> returns banned advice text; 'polite' -> clean text; 'down' -> raises (all providers fail)."""

    def __init__(self):
        self.mode = "rule_breaker"
        self.calls = []

    def __call__(self, prompt, input_vars, temperature=0):
        self.calls.append({"template": prompt.template, "inputs": dict(input_vars)})
        if self.mode == "down":
            raise RuntimeError("All LLM providers failed (test)")
        if "MASTER ORCHESTRATOR" in prompt.template:
            parsed = master_node.rule_based_parse(input_vars["query"])
            return SimpleNamespace(content=json.dumps({"intent": parsed["intent"], "tickers": parsed["tickers"]}))
        if "NEWS TONE" in prompt.template:
            text = RULE_BREAKING_TEXT if self.mode == "rule_breaker" else "News covers results."
            return SimpleNamespace(content=json.dumps({"positive": 1, "neutral": 1, "negative": 1, "summary": text}))
        text = RULE_BREAKING_TEXT if self.mode == "rule_breaker" else "The data shows revenue growth and moderate debt."
        return SimpleNamespace(content=json.dumps({"summary": text}))


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    for mod in (master_node, aggregator_node, comparison, sentiment_model):
        monkeypatch.setattr(mod, "invoke_with_failover", llm)
    return llm


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(compliance, "LOG_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def run_graph(fake_llm, log_dir, monkeypatch):
    """Run the real LangGraph with fake agents. Returns (result_state, report_dict)."""
    monkeypatch.setattr(graph_mod, "analyze_fundamentals", lambda t: FUND[t])
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda t: TECH[t])
    monkeypatch.setattr(graph_mod, "analyze_sentiment", lambda t: SENT[t])
    monkeypatch.setattr(graph_mod, "analyze_market_context",
                        lambda t: _ctx(t, FUND[t]["sector"], -1.2 if t == "RELIANCE.NS" else 0.9, 0.4))
    monkeypatch.setattr(graph_mod, "analyze_portfolio", _portfolio)
    g = graph_mod.build_graph()

    def run(query, mode="Single Stock"):
        state = g.invoke({"query": query, "mode": mode, "intent": "", "tickers": [], "fundamental_data": {},
                          "technical_data": {}, "sentiment_data": {}, "context_data": {}, "portfolio_data": {},
                          "final_analysis": "", "aggregated_data": [], "error": "", "advice_refused": False})
        return state, json.loads(state["final_analysis"])

    return run
