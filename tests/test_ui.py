"""The Streamlit result pages render without errors, always show the disclaimer and
data date, and contain no banned rating words (outside quoted headlines and the notice)."""
import html
import os

import pandas as pd
import pytest
import yfinance

from utils.compliance import DISCLAIMER, find_banned

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui", "streamlit_app.py")


class _NoNetTicker:
    def __init__(self, *_a, **_k):
        pass

    def history(self, *_a, **_k):
        return pd.DataFrame({"Close": []})


@pytest.fixture
def app_with(run_graph, fake_llm, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(yfinance, "Ticker", _NoNetTicker)
    fake_llm.mode = "polite"

    def make(query, mode="Single Stock"):
        state, report = run_graph(query, mode)
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state.results = {"intent": state["intent"], "tickers": state["tickers"],
                                    "analysis": state["final_analysis"], "aggregated_data": state["aggregated_data"]}
        at.run()
        return at, report

    return make


def _page_text(at, report):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
    text = "\n".join(str(p) for p in parts)
    # quoted headlines and the refusal notice are allowed to contain these words
    for s in (report.get("stocks") or {}).values():
        for h in s.get("headlines", []):
            text = text.replace(h["title"], "")
    if report.get("notice"):
        text = text.replace(html.escape(report["notice"]), "").replace(report["notice"], "")
    text = text.replace("Never buy or sell.", "")  # the product's own positioning line in the header
    return text


@pytest.mark.parametrize("query,mode", [
    ("Reliance", "Single Stock"),
    ("TCS vs Infosys", "Compare Stocks"),
    ("TCS, Infosys, Wipro, Reliance", "Portfolio"),
    ("Should I buy Reliance?", "Single Stock"),
    ("Reliance kharidu kya?", "Single Stock"),
])
def test_result_page_renders_neutral(app_with, query, mode):
    at, report = app_with(query, mode)
    assert not at.exception, at.exception
    text = _page_text(at, report)
    assert DISCLAIMER in text
    assert "27 November 2026" in text                       # data date shown
    for heading in ("What the data shows", "Signals", "Where signals disagree", "What to check yourself"):
        assert heading in text
    assert find_banned(text) == [], find_banned(text)
    if report.get("notice"):
        assert any("SEBI-registered adviser" in m.value for m in at.markdown)


def test_message_page_shows_disclaimer(app_with):
    at, report = app_with("Should I buy now?")
    assert not at.exception
    assert any(DISCLAIMER in c.value for c in at.caption)
    assert any("SEBI-registered adviser" in m.value for m in at.markdown)


def test_tip_check_result_page(app_with):
    at, report = app_with("TCS guaranteed 40% in 2 weeks, last chance", "Tip Check")
    assert not at.exception, at.exception
    text = "\n".join(str(m.value) for m in at.markdown) + "\n" + "\n".join(str(c.value) for c in at.caption)
    rf = report["red_flags"]
    assert f"{rf['found']} of {rf['total']}</b> checks flagged" in text       # summary line at the top
    order = ["What the tip claims", "Red-flag checks", "Where signals disagree", "What to check yourself",
             "Price, last 6 months", "Data dates"]
    pos = [text.find(h) for h in order]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), list(zip(order, pos))
    assert "sebi.gov.in" in text and DISCLAIMER in text
    for status in {f["status"] for f in rf["flags"]}:
        assert f'class="chk {status}"' in text                                 # colour = status only


def test_home_page_hero_and_tabs(monkeypatch):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    md = "\n".join(str(m.value) for m in at.markdown)
    assert "Got a stock tip? Check it first." in md and DISCLAIMER in md
    assert at.text_area[0].label == "Paste the tip you received"
    labels = [b.label for b in at.button]
    assert "Check this tip" in labels and sum(lbl.startswith("“") for lbl in labels) == 3
    assert [t.label for t in at.tabs] == ["Single stock", "Compare", "Portfolio"]
    # clicking an example tip fills the box
    next(b for b in at.button if b.label.startswith("“")).click().run()
    assert at.text_area[0].value.startswith("Reliance")
