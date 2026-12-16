"""(7a) No output contains a banned rating / recommendation word — single, compare, portfolio.

Runs the real LangGraph with fake agents. The fake LLM deliberately writes
"STRONG BUY ... target price ... multibagger" to prove that LLM text is scrubbed,
and also runs with every LLM provider down to prove the rule-based path is clean.
Quoted headlines and the refusal notice are excluded from the scan by design.
"""
import json

import pytest

from models import sentiment_model
from utils.compliance import DISCLAIMER, find_banned, scan_output

CASES = [
    ("Reliance", "Single Stock", "single"),
    ("HDFC Bank", "Single Stock", "single"),
    ("WIPRO", "Single Stock", "single"),               # financials missing -> "data not available"
    ("TCS vs Infosys", "Compare Stocks", "comparison"),
    ("Reliance, TCS, HDFC Bank", "Compare Stocks", "comparison"),
    ("TCS, Infosys, Wipro, Reliance", "Portfolio", "portfolio"),
]


def _assert_clean(state, report):
    hits = scan_output(report) + scan_output(state["aggregated_data"])
    assert hits == [], f"banned terms in output: {hits}"


@pytest.mark.parametrize("llm_mode", ["rule_breaker", "polite", "down"])
@pytest.mark.parametrize("query,mode,expected", CASES)
def test_no_banned_words(run_graph, fake_llm, query, mode, expected, llm_mode):
    fake_llm.mode = llm_mode
    state, report = run_graph(query, mode)

    assert report["mode"] == expected
    _assert_clean(state, report)

    # Neutral structure is always present, with or without an LLM
    assert report["disclaimer"] == DISCLAIMER
    assert not report.get("notice")
    for t in report["order"]:
        s = report["stocks"][t]
        assert s["facts"] and all(f["source"] and f["date"] for f in s["facts"])
        assert s["signals"]
        assert 2 <= len(s["questions"]) <= 3
        assert isinstance(s["disagreements"], list) and len(s["disagreements"]) <= 2
        assert s["data_dates"]["prices"] == "27 November 2026"

    # No ranking / scores anywhere
    blob = json.dumps(report)
    for key in ('"final_score"', '"recommendation"', '"rank"', '"verdict"', '"scores"', '"action"'):
        assert key not in blob


def test_rule_breaking_llm_text_is_dropped_and_logged(run_graph, fake_llm, log_dir):
    fake_llm.mode = "rule_breaker"
    _, report = run_graph("Reliance")
    assert report["summary"] is None                    # LLM text dropped
    log = (log_dir / "scrub_events.log").read_text(encoding="utf-8")
    assert "stock_summary:RELIANCE.NS" in log and "strong buy" in log


def test_clean_llm_text_is_kept(run_graph, fake_llm):
    fake_llm.mode = "polite"
    _, report = run_graph("Reliance")
    assert report["summary"] == "- The data shows revenue growth and moderate debt."


def test_compare_keeps_input_order_and_has_no_winner(run_graph, fake_llm):
    fake_llm.mode = "polite"
    _, report = run_graph("Reliance, TCS, HDFC Bank", "Compare Stocks")
    assert [r["Stock"] for r in report["table"]] == ["RELIANCE", "TCS", "HDFCBANK"]
    assert report["differences"]
    assert all("better" not in d.lower() for d in report["differences"])


def test_multi_stock_summary_is_at_most_3_short_bullets(fake_llm):
    """Compare / Portfolio AI summary: at most 3 bullet lines, never a paragraph."""
    from types import SimpleNamespace
    from backend.langgraph_workflow import comparison

    calls = []

    def five_bullets(prompt, inputs, **kw):
        calls.append(prompt.template)
        return SimpleNamespace(content=json.dumps({"bullets": [
            "- TCS has a P/E of 28.", "2. Infosys has a P/E of 24.", "• Both are in Technology.",
            "Fourth fact.", "Fifth fact."]}))

    for intent in ("comparison", "portfolio"):
        comparison.invoke_with_failover = five_bullets
        out = comparison.llm_describe(intent, [{"Stock": "TCS"}], [])
        assert out == "- TCS has a P/E of 28.\n- Infosys has a P/E of 24.\n- Both are in Technology."
    assert all("AT MOST 3 bullet points" in t and "No paragraph" in t for t in calls)

    # A model that ignores the format and writes a paragraph is cut into <= 3 bullet lines
    para = {"summary": "TCS trades at 28x. Infosys trades at 24x. Both are IT. Wipro is smaller. More text."}
    assert comparison.to_bullet_lines(para) == "- TCS trades at 28x.\n- Infosys trades at 24x.\n- Both are IT."
    assert comparison.to_bullet_lines({"bullets": []}) is None
    assert comparison.to_bullet_lines({}) is None


def test_multi_stock_bullets_still_scrubbed(fake_llm, log_dir):
    from types import SimpleNamespace
    from backend.langgraph_workflow import comparison

    comparison.invoke_with_failover = lambda p, i, **k: SimpleNamespace(
        content=json.dumps({"bullets": ["TCS has a P/E of 28.", "TCS is a strong buy."]}))
    assert comparison.llm_describe("comparison", [{"Stock": "TCS"}], []) is None
    assert "comparison_summary" in (log_dir / "scrub_events.log").read_text(encoding="utf-8")


def test_compare_report_summary_is_bullets(run_graph, fake_llm):
    fake_llm.mode = "polite"
    _, report = run_graph("TCS vs Infosys", "Compare Stocks")
    lines = report["summary"].splitlines()
    assert 1 <= len(lines) <= 3 and all(l.startswith("- ") for l in lines)


def test_portfolio_concentration_facts(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS, Infosys, Wipro, Reliance", "Portfolio")
    p = report["portfolio"]
    assert p["sector_counts"] == {"Technology": 3, "Energy": 1}
    assert "3 of 4 holdings (75%) are in Technology." in p["lines"]
    assert any("More than half" in line for line in p["lines"])
    assert "YTD %" in report["table"][0]


def test_disagreement_detected(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("Reliance")
    d = report["stocks"]["RELIANCE.NS"]["disagreements"]
    assert d and "below its 200-day average" in d[0]


def test_headlines_are_shown_verbatim(run_graph, fake_llm):
    """Quoted source text is not scrubbed — even when it contains 'sells' or 'buy'."""
    fake_llm.mode = "polite"
    _, report = run_graph("Reliance")
    titles = [h["title"] for h in report["stocks"]["RELIANCE.NS"]["headlines"]]
    assert "Brokerage says buy, sets target price" in titles
    assert all(h["source"] and h["date"] for h in report["stocks"]["RELIANCE.NS"]["headlines"])


def test_technical_terms_are_explained(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS")
    facts = {f["label"]: f for f in report["stocks"]["TCS.NS"]["facts"]}
    assert facts["RSI (Relative Strength Index)"]["value"] == "74 - above 70, a level many traders call overbought"
    for label in ("RSI (Relative Strength Index)", "P/E (Price-to-Earnings)", "D/E (Debt-to-Equity)",
                  "200-day average price", "MACD"):
        assert len(facts[label]["explain"]) > 20


def test_news_summary_scrubbed_in_sentiment_model(fake_llm, log_dir):
    fake_llm.mode = "rule_breaker"
    out = sentiment_model.analyze_news_sentiment("TCS.NS", [{"title": "TCS results", "body": "..."}])
    assert out["summary"] is None
    assert "news_summary:TCS.NS" in (log_dir / "scrub_events.log").read_text(encoding="utf-8")


def test_llm_prompts_carry_the_rules(run_graph, fake_llm):
    fake_llm.mode = "polite"
    run_graph("TCS vs Infosys", "Compare Stocks")
    run_graph("Reliance")
    writing = [c for c in fake_llm.calls if "MASTER ORCHESTRATOR" not in c["template"]]
    assert writing
    for c in writing:
        rules = c["inputs"].get("rules", "")
        assert "Never recommend" in rules and "Never predict prices" in rules
        assert "data not available" in rules and "ONLY the numbers given" in rules


@pytest.mark.parametrize("text,banned", [
    ("Strong Buy", True), ("we recommend it", True), ("HOLD & ADD", True), ("REDUCE", True),
    ("Target price 3500", True), ("a multi-bagger", True), ("It will double", True),
    ("3 of 4 holdings are in IT", False), ("Shareholding pattern", False), ("Add the numbers", False),
    ("reduce debt", False), ("buyback", False),
])
def test_banned_word_matcher(text, banned):
    assert bool(find_banned(text)) is banned
