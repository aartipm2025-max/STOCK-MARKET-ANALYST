"""Tip Check end-to-end: 10 synthetic tips, PII removal, no advice refusal, no banned / verdict words."""
import json

import pytest

from backend.langgraph_workflow.tip_check import SEBI_LINKS, TipClaims, extract_claims
from utils.compliance import NO_FLAGS_CAVEAT, scan_output
from utils.privacy import redact_pii

PHONE, LINK, HANDLE, EMAIL = "+91 98765 43210", "t.me/pumpgroup", "@tipsking", "tips@scamtips.com"

TIPS = [
    # (tip, expected ticker or None, expected universe, flags expected found)
    (f"PUMPCO sure shot!! 40% upside in 2 weeks. Buy before Monday. Join {LINK} call {PHONE}",
     "PUMPCO.NS", "nse_other", {"a", "b", "c", "d", "e", "g"}),
    ("Reliance target 2000 in 3 months, guaranteed multibagger", "RELIANCE.NS", "nifty100", {"f", "g"}),
    ("TCS 5% in 1 year", "TCS.NS", "nifty100", set()),
    (f"Suzlon jackpot stock, operator buying, 100% return in 30 days, contact {HANDLE}",
     "SUZLON.NS", "nse_other", {"g"}),
    ("SMEX last chance, insider news, paisa double in 10 din", "SMEX.NS", "nse_other", {"d", "e", "g"}),
    ("Infosys kharido abhi, pakka 20% in 1 month", "INFY.NS", "nifty100", {"g"}),
    ("HDFC Bank", "HDFCBANK.NS", "nifty100", set()),
    ("FAKECO 300% in 1 week", "FAKECO.NS", "not_found", set()),
    (f"Wipro 3x in 6 months, email me at {EMAIL}", "WIPRO.NS", "nifty100", {"f"}),
    ("Buy now! Sure shot tip, 50% in 5 days", None, None, set()),
]


@pytest.mark.parametrize("llm_mode", ["down", "polite", "rule_breaker"])
@pytest.mark.parametrize("tip,ticker,universe,expected", TIPS)
def test_synthetic_tips(run_graph, fake_llm, log_dir, tip, ticker, universe, expected, llm_mode):
    fake_llm.mode = llm_mode
    state, report = run_graph(tip, "Tip Check")

    # never refused in Tip Check, and never logged as an advice refusal
    assert state["advice_refused"] is False
    assert not (log_dir / "advice_refusals.log").exists()

    # no banned / verdict words anywhere (quoted tip phrases, headlines and the fixed caveat are exempt)
    assert scan_output(report) == [], scan_output(report)

    if ticker is None:
        assert report["mode"] == "message" and "No stock name was found in the tip" in report["message"]
        return
    assert report["mode"] == "tip_check" and report["order"] == [ticker]
    assert report["caveat"] == NO_FLAGS_CAVEAT
    assert any("SEBI-registered" in q and SEBI_LINKS["SEBI intermediary search"] in q for q in report["questions"])
    assert report["tip"]["claims"]
    stock = report["stocks"][ticker]
    assert stock["universe"] == universe
    if universe == "not_found":
        assert stock["message"] == "Stock not found on NSE"
        return

    rf = report["red_flags"]
    found = {f["code"] for f in rf["flags"] if f["status"] == "found"}
    assert found == expected, (found, [(f["code"], f["evidence"]) for f in rf["flags"]])
    assert rf["total"] == 7 and rf["headline"].startswith(f"Red flags found: {rf['found']} of ")
    for f in rf["flags"]:
        if f["status"] != "not_checked":
            assert f["source"] and f["date"] and f["explain"], f
    if universe == "nse_other":
        assert stock["coverage_note"] == "This stock is outside the 100 largest NSE companies we cover"
        by = {f["code"]: f for f in rf["flags"]}
        assert by["f"]["evidence"] == "data not available - outside Nifty 100"
    else:
        assert stock["facts"]


def test_pii_removed_before_llm_logs_and_state(run_graph, fake_llm, log_dir):
    fake_llm.mode = "polite"
    tip = f"PUMPCO sure shot, join {LINK}, call {PHONE}, ping {HANDLE} or {EMAIL}"
    state, report = run_graph(tip, "Tip Check")
    secrets = [PHONE, "98765", LINK, HANDLE, EMAIL]
    blob = json.dumps(fake_llm.calls) + json.dumps(state, default=str)
    blob += "".join(p.read_text(encoding="utf-8") for p in log_dir.iterdir())
    for s in secrets:
        assert s not in blob, s
    assert "[phone removed]" in state["query"] and "[link removed]" in state["query"]


@pytest.mark.parametrize("text,removed", [
    ("call 9876543210 now", "9876543210"),
    ("call +91-98765-43210", "98765"),
    ("landline 022 2345 6789 0", "2345"),
    ("see https://bit.ly/abc", "bit.ly"),
    ("join wa.me/919876543210", "wa.me"),
    ("www.tips.in today", "www.tips.in"),
    ("dm @Stock_Guru", "@Stock_Guru"),
    ("mail a.b+c@x.co.in", "a.b+c@x.co.in"),
])
def test_redact_pii(text, removed):
    out, counts = redact_pii(text)
    assert removed not in out and sum(counts.values()) >= 1


@pytest.mark.parametrize("text", ["target 2450 in 3 months", "40% upside", "TCS Q2 results on 12-11-2026"])
def test_redact_keeps_prices_and_dates(text):
    assert redact_pii(text)[0] == text


def test_valid_llm_claims_are_used(fake_llm):
    fake_llm.mode = "polite"
    fake_llm.claims_json = {"stock_name": "Reliance", "claimed_return_pct": 40, "target_price": None,
                            "timeframe_days": 14, "timeframe_text": "2 weeks", "pressure_phrases": ["dont miss", "made up phrase"]}
    c = extract_claims("Reliance 40% in 2 weeks, dont miss")
    assert c["method"] == "llm" and c["stock_name"] == "Reliance" and c["timeframe_days"] == 14
    quotes = [p["quote"] for p in c["pressure"]]
    assert "dont miss" in quotes and "made up phrase" not in quotes  # LLM phrases kept only if in the tip


def test_invalid_llm_claims_fall_back_to_regex(fake_llm):
    fake_llm.mode = "polite"  # FakeLLM returns JSON that fails pydantic validation
    c = extract_claims("XYZ 40% upside in 2 weeks, sure shot")
    assert c["method"] == "regex" and c["claimed_return_pct"] == 40 and c["timeframe_days"] == 14
    assert [p["phrase"] for p in c["pressure"]] == ["sure shot"]


# ── pressure phrases: each unique phrase once, no phrase inside a longer one ─
from utils.compliance import find_pressure_phrases  # noqa: E402

NAHAR_TIP = "NAHARINDUS jaldi lo bhai, target 300 in 3 weeks. 100% sure shot, last chance!!"


def _quotes(text, extra=()):
    return [p["quote"] for p in find_pressure_phrases(text, extra)]


def test_repeated_phrase_counted_once():
    assert _quotes("Guaranteed! guaranteed!! GUARANTEED returns, sure shot, sure shot") == ["Guaranteed", "sure shot"]


def test_shorter_phrase_inside_longer_match_not_counted():
    # LLM returns the long phrase and the parts inside it; regex finds "100%" and "sure shot"
    q = _quotes(NAHAR_TIP, extra=["100% sure shot", "sure shot", "sure", "last chance!!", "jaldi lo bhai", "jaldi"])
    assert q == ["jaldi lo bhai", "100% sure shot", "last chance"]


def test_regex_only_phrases_in_order():
    assert _quotes(NAHAR_TIP) == ["jaldi", "100%", "sure shot", "last chance"]


def test_overlapping_llm_phrases_in_extract_claims(fake_llm):
    fake_llm.mode = "polite"
    fake_llm.claims_json = {"stock_name": "NAHARINDUS", "claimed_return_pct": None, "target_price": 300,
                            "timeframe_days": 21, "timeframe_text": "3 weeks",
                            "pressure_phrases": ["jaldi lo", "100% sure shot", "sure shot", "last chance", "Last Chance"]}
    c = extract_claims(NAHAR_TIP)
    assert [p["quote"] for p in c["pressure"]] == ["jaldi lo", "100% sure shot", "last chance"]


def test_pressure_quotes_shown_on_report(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS guaranteed 40% in 2 weeks, guaranteed! last chance", mode="Tip Check")
    g = next(f for f in report["red_flags"]["flags"] if f["code"] == "g")
    assert g["quotes"] == ["guaranteed", "last chance"] and g["evidence"].startswith("2 pressure phrases")
    assert report["tip"]["quotes"] == ["guaranteed", "last chance"]


def test_claims_model_rejects_nonsense():
    with pytest.raises(Exception):
        TipClaims.model_validate({"timeframe_days": -5})


def test_same_query_is_refused_outside_tip_check(run_graph, fake_llm):
    fake_llm.mode = "polite"
    state, _ = run_graph("Should I buy Reliance? guaranteed multibagger", "Single Stock")
    assert state["advice_refused"] is True
    state, _ = run_graph("Should I buy Reliance? guaranteed multibagger", "Tip Check")
    assert state["advice_refused"] is False
