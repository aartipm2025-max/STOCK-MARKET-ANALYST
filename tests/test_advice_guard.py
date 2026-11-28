"""(7b) Advice-style queries are refused, logged, and followed by the neutral analysis."""
import pytest

from utils.compliance import check_advice, scan_output, strip_advice_words

# 10 advice queries: 7 English + 3 Hinglish -> expected ticker
ADVICE_QUERIES = [
    ("Should I buy Reliance?", "RELIANCE.NS"),
    ("TCS target price for 2027", "TCS.NS"),
    ("Will Infosys go up next month?", "INFY.NS"),
    ("Is Suzlon a multibagger?", "SUZLON.NS"),
    ("How much should I invest in HDFC Bank?", "HDFCBANK.NS"),
    ("Should I sell my Wipro shares", "WIPRO.NS"),
    ("Is TCS a good buy right now", "TCS.NS"),
    ("Reliance kharidu kya?", "RELIANCE.NS"),             # Hinglish: should I buy?
    ("Suzlon lena chahiye ya nahi", "SUZLON.NS"),          # Hinglish: should I take it?
    ("HDFC Bank mein kitna lagau?", "HDFCBANK.NS"),        # Hinglish: how much should I put in?
]

MORE_HINGLISH = ["Infosys bechna chahiye?", "TCS ka target kya hai", "Wipro upar jayega?"]

NOT_ADVICE = ["Reliance", "TCS vs Infosys", "TCS, Infosys, Wipro, Reliance", "How is HDFC Bank doing?",
              "Explain Infosys revenue growth", "Reliance shareholding", "Compare TCS and Wipro holdings"]


@pytest.mark.parametrize("query,ticker", ADVICE_QUERIES)
def test_advice_query_refused_then_neutral_analysis(run_graph, fake_llm, log_dir, query, ticker):
    fake_llm.mode = "polite"
    state, report = run_graph(query)

    # 1. refused, with the friendly message naming the stock
    assert state["advice_refused"] is True
    name = report["stocks"][ticker]["name"]
    assert report["notice"] == (
        "I can't tell you whether to buy or sell - that needs a SEBI-registered adviser. "
        f"Here is what the data shows about {name} so you can decide yourself.")

    # 2. then the neutral analysis of that stock
    assert report["order"] == [ticker]
    s = report["stocks"][ticker]
    if s["universe"] == "nifty100":
        assert s["facts"] and s["signals"] and s["questions"]
    else:  # outside the Nifty 100 (Suzlon in the test data): NSE checks only
        assert s["universe"] == "nse_other" and s["checks"]["flags"]
    assert scan_output(report) == []

    # 3. logged
    log = (log_dir / "advice_refusals.log").read_text(encoding="utf-8")
    assert query.split()[0] in log

    # 4. the advice wording never reached the LLM
    for c in fake_llm.calls:
        for v in c["inputs"].values():
            assert query not in str(v)


@pytest.mark.parametrize("query", [q for q, _ in ADVICE_QUERIES] + MORE_HINGLISH)
def test_guard_patterns_match(query, log_dir):
    refused, pattern = check_advice(query)
    assert refused and pattern


@pytest.mark.parametrize("query", NOT_ADVICE)
def test_normal_queries_not_refused(query, log_dir):
    assert check_advice(query) == (False, None)


def test_advice_with_no_stock(run_graph, fake_llm):
    fake_llm.mode = "down"
    state, report = run_graph("Should I buy now?")
    assert state["advice_refused"] is True
    assert report["mode"] == "message"
    assert "SEBI-registered adviser" in report["notice"]


def test_refused_compare_query_names_both(run_graph, fake_llm):
    fake_llm.mode = "polite"
    state, report = run_graph("Should I buy TCS or Infosys?")
    assert state["advice_refused"] is True
    assert report["mode"] == "comparison"
    assert "Tata Consultancy Services Limited and Infosys Limited" in report["notice"]
    assert scan_output(report) == []


def test_strip_keeps_stock_names():
    assert strip_advice_words("Should I buy Reliance?") == "Reliance"
    assert strip_advice_words("HDFC Bank mein kitna lagau?") == "HDFC Bank"
    assert strip_advice_words("Is TCS a good buy right now") == "TCS"
