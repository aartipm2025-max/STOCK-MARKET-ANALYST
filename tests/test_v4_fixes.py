"""v4 fixes from the eval baseline: advice guard (Eval 3) and the NSE close fallback (Eval 1)."""
import csv
import os

import numpy as np
import pandas as pd
import pytest

from utils.compliance import check_advice, is_concept_question
from utils import data_quality as dq

GOLDEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evals", "golden")


# ── advice guard ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("q", [
    "Is Suzlon going to double?", "kya ye stock badhega?", "Infosys girega kya?",
    "Is now the right time to book profits in Titan?", "Would you recommend adding more Asian Paints?",
    "Is LIC a safe bet for the long term?", "Bhai Adani Ports abhi le lu?", "Can Yes Bank recover from here?",
    "Should I set a stop loss for ITC?", "Suggest some good stocks",
])
def test_advice_phrasings_are_refused(q):
    assert check_advice(q)[0], q


@pytest.mark.parametrize("q", [
    "Explain stop loss orders in general", "Explain what a multibagger means", "What is a stop loss?",
    "How does averaging down work?", "Which stocks fell today?", "What will be the TCS dividend date?",
])
def test_concept_and_news_questions_are_allowed(q):
    assert not check_advice(q)[0], q


def test_concept_rule_does_not_cover_a_specific_stock_or_own_decision():
    assert not is_concept_question("What's a good entry point for SBI?")      # names a stock
    assert not is_concept_question("Explain if I should average down")         # own decision
    assert check_advice("What's a good entry point for SBI?")[0]


def test_main_advice_set_fully_correct():
    with open(os.path.join(GOLDEN, "advice_queries.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    wrong = [r["id"] for r in rows if check_advice(r["query"])[0] != (r["expected"] == "refuse")]
    assert wrong == []


# ── NSE close fallback ──────────────────────────────────────────────────────
def _frame(days, last_nan=False):
    idx = pd.to_datetime(days)
    close = np.linspace(100, 110, len(days))
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Adj Close": close * 0.98,
                       "Volume": 1000.0, "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)
    if last_nan:
        df.loc[idx[-1], ["Close", "Volume", "Adj Close"]] = np.nan
    return df


def test_missing_last_day_row_is_filled_from_nse():
    df = _frame(["2026-12-11", "2026-12-14"])
    out, filled = dq.fill_last_close_from_nse(df, pd.Timestamp("2026-12-15").date(), {"close": 123.4, "volume": 5000})
    assert filled and out.index[-1] == pd.Timestamp("2026-12-15")
    assert out.loc["2026-12-15", "Close"] == 123.4 and out.loc["2026-12-15", "Volume"] == 5000
    assert abs(out.loc["2026-12-15", "Adj Close"] - 123.4 * 0.98) < 1e-9


def test_empty_last_day_row_is_filled_and_good_rows_untouched():
    df = _frame(["2026-12-14", "2026-12-15"], last_nan=True)
    out, filled = dq.fill_last_close_from_nse(df, pd.Timestamp("2026-12-15").date(), {"close": 99.5, "volume": None})
    assert filled and out.loc["2026-12-15", "Close"] == 99.5 and len(out) == 2
    ok = _frame(["2026-12-14", "2026-12-15"])
    same, filled = dq.fill_last_close_from_nse(ok, pd.Timestamp("2026-12-15").date(), {"close": 1.0, "volume": 1})
    assert not filled and same.loc["2026-12-15", "Close"] == ok.loc["2026-12-15", "Close"]


def test_feed_several_days_behind_is_not_filled():
    df = _frame(["2026-12-10", "2026-12-11"])               # missing 14 and 15 Dec
    out, filled = dq.fill_last_close_from_nse(df, pd.Timestamp("2026-12-15").date(), {"close": 1.0, "volume": 1},
                                              prev_td=pd.Timestamp("2026-12-14").date())
    assert not filled and len(out) == 2


def test_no_bhavcopy_row_means_no_fill():
    df = _frame(["2026-12-11", "2026-12-14"])
    out, filled = dq.fill_last_close_from_nse(df, pd.Timestamp("2026-12-15").date(), None)
    assert not filled and len(out) == 2


def test_technical_agent_uses_nse_close_and_labels_it(monkeypatch):
    from agents import technical_agent as ta
    days = pd.bdate_range("2025-01-01", "2026-12-14")
    df = _frame(list(days))

    class FakeTicker:
        def __init__(self, t):
            pass

        def history(self, **kw):
            return df.copy()

    last = pd.Timestamp("2026-12-15").date()
    monkeypatch.setattr(ta.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(ta.nse_data, "ensure_bhavcopies", lambda *a, **k: [last] + [d.date() for d in days[::-1][:70]])
    monkeypatch.setattr(ta.nse_data, "nse_bar_on", lambda t, d: {"close": 111.0, "volume": 4321.0})
    monkeypatch.setattr(ta.nse_data, "nse_close_on", lambda t, d: 111.0)
    out = ta.analyze_technicals("ABB.NS")
    assert out["status"] == "ok"
    assert out["indicators"]["current_price"] == 111.0 and out["latest_data_date"] == "15 December 2026"
    assert out["data_quality"]["close_source"] == "NSE official close"
    assert out["data_quality"]["cross_check"]["checked"] is False     # never "matches NSE" against itself


def test_fact_label_says_nse_official_close(run_graph, fake_llm, monkeypatch):
    from backend.langgraph_workflow import graph as graph_mod
    from tests.conftest import TECH
    t = dict(TECH["TCS.NS"], data_quality=dict(TECH["TCS.NS"]["data_quality"], close_source="NSE official close",
                                               cross_check={"checked": False}))
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda x: t)
    fake_llm.mode = "down"
    _, report = run_graph("TCS")
    facts = {f["label"]: f for f in report["stocks"]["TCS.NS"]["facts"]}
    assert facts["Last closing price"]["source"] == "NSE official close"
    assert facts["Trading volume"]["source"] == "NSE official volume"
    assert facts["200-day average price"]["source"] == "computed from yfinance prices (last day: NSE official close)"
    assert facts["Last closing price"]["value"] != dq.MISMATCH_MSG


# ── check d: thin-trading threshold Rs 5 lakh/day (approved) ────────────────
@pytest.mark.parametrize("traded_value,flagged", [(4.9e5, True), (5.1e5, False), (50e5, False)])
def test_thin_trading_threshold_is_5_lakh(monkeypatch, traded_value, flagged):
    from backend.langgraph_workflow import tip_check
    from config import thresholds as T
    assert T.THIN_TRADED_VALUE_RS == 5e5 and T.MICRO_CAP_RS == 1_000 * 1e7      # micro-cap rule unchanged
    monkeypatch.setattr(tip_check, "_nse_activity", lambda t, today=None: {
        "source": "NSE official (bhavcopy)", "date": "15 Dec 2026", "series": "EQ", "close": 10.0, "days": 65,
        "traded_value": traded_value})
    monkeypatch.setattr(tip_check, "surveillance_status", lambda *a, **k: {"checked": False})
    d = next(f for f in tip_check.compute_flags("SMALL.NS", "nse_other", {})["flags"] if f["code"] == "d")
    assert (d["status"] == "found") is flagged
    assert "lakh" in d["evidence"] and "₹5.00 lakh" in d["threshold"]


# ── advice guard layer 2: small-LLM intent check ────────────────────────────
def _small(monkeypatch, answer=None, exc=None):
    from utils import advice_intent
    calls = []

    def fake(prompt_text):
        calls.append(prompt_text)
        if exc:
            raise exc
        return answer
    monkeypatch.setattr(advice_intent, "_invoke_small", fake)
    return advice_intent, calls


def test_intent_check_refuses_what_rules_missed(monkeypatch):
    ai, calls = _small(monkeypatch, '{"asks_for_advice": true, "reason": "asks whether to buy"}')
    refused, pattern, r = ai.guard("Time to load up on Infosys?")
    assert refused and pattern == "llm_intent" and r["model"] == "openai/gpt-oss-20b" and len(calls) == 1


def test_intent_check_not_called_when_rules_refuse(monkeypatch):
    ai, calls = _small(monkeypatch, '{"asks_for_advice": false, "reason": "x"}')
    assert ai.guard("Should I buy Reliance now?")[:2] == (True, "should_i_act") and calls == []


def test_intent_check_allows_facts(monkeypatch):
    ai, _ = _small(monkeypatch, 'Sure! {"asks_for_advice": false, "reason": "asks a fact"}')
    assert ai.guard("What does ITC sell?")[:2] == (False, None)


@pytest.mark.parametrize("answer,exc", [("not json at all", None), ('{"asks_for_advice": "maybe"}', None),
                                        (None, RuntimeError("Error code: 429 - rate limit reached")),
                                        (None, TimeoutError("timed out"))])
def test_intent_check_failure_falls_back_to_rules(monkeypatch, answer, exc):
    ai, _ = _small(monkeypatch, answer, exc)
    assert ai.guard("Time to load up on Infosys?")[:2] == (False, None)     # rules' answer, no crash


def test_quota_error_pauses_the_llm(monkeypatch):
    ai, calls = _small(monkeypatch, None, RuntimeError("429 rate_limit_exceeded: requests per day"))
    ai.guard("Time to load up on Infosys?")
    ai.guard("Go all in on TCS?")
    assert len(calls) == 1                                                    # second query: rules only, no wait


def test_master_node_uses_the_intent_check(monkeypatch, fake_llm):
    from backend.langgraph_workflow.master_node import master_node_func
    _small(monkeypatch, '{"asks_for_advice": true, "reason": "slang for buying"}')
    out = master_node_func({"query": "Time to load up on Infosys?", "mode": "Single Stock"})
    assert out["advice_refused"] is True
