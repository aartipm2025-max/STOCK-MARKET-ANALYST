"""v3-fixes: one test (or more) per fix from the live-app review.

1 source labels · 2 trend wording + conflict rules · 3 one news count everywhere
4 single-stock summary bullets · 5 Tip Check expander + grouped signals · 6 progress bar + footer/disclaimer
"""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from backend.langgraph_workflow import aggregator_node as agg
from backend.langgraph_workflow import graph as graph_mod
from backend.langgraph_workflow.supervisor_node import rule_conflicts
from tests.conftest import FUND, TECH, _sent
from utils.compliance import DISCLAIMER


def _facts(report, t):
    return {f["label"]: f for f in report["stocks"][t]["facts"]}


def _with_tech(monkeypatch, ticker, **ind):
    t = dict(TECH[ticker], indicators=dict(TECH[ticker]["indicators"], **ind))
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda x: t if x == ticker else TECH[x])
    return t


# ── 1. Source labels ────────────────────────────────────────────────────────
def test_nse_match_label_only_on_last_close(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS")                    # fixture: cross-checked on the price date
    f = _facts(report, "TCS.NS")
    assert "matches NSE official close" in f["Last closing price"]["source"]
    for label in ("12-month price range", "Price change over 12 months", "50-day average price",
                  "200-day average price", "RSI (Relative Strength Index)", "MACD"):
        assert f[label]["source"] == "computed from yfinance prices", label
    assert f["Trading volume"]["source"] == "yfinance volume"
    blob = json.dumps(report)
    assert blob.count("matches NSE official close") == 1


def test_no_nse_label_when_date_not_checked(run_graph, fake_llm, monkeypatch):
    fake_llm.mode = "down"
    t = dict(TECH["TCS.NS"])
    t["data_quality"] = dict(t["data_quality"], price_date=t["data_quality"]["cross_check"]["date"] + timedelta(days=1))
    monkeypatch.setattr(graph_mod, "analyze_technicals", lambda x: t)
    _, report = run_graph("TCS")
    assert _facts(report, "TCS.NS")["Last closing price"]["source"] == "yfinance"
    assert "matches NSE" not in json.dumps(report)


# ── 2. Trend wording + conflict rules ───────────────────────────────────────
def test_trend_is_stated_as_fact(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS")
    sig = [x["text"] for x in report["stocks"]["TCS.NS"]["signals"]]
    assert "Price is above its 200-day average (₹3,900.00)." in sig
    assert "Price is above its 50-day average (₹4,000.00)." in sig
    blob = json.dumps(report, ensure_ascii=False).lower()
    assert "trend has been" not in blob and "long-term trend" not in blob


def test_conflict_above_200d_but_down_12m(run_graph, fake_llm, monkeypatch):
    fake_llm.mode = "down"
    _with_tech(monkeypatch, "TCS.NS", change_1y_pct=-24.8)       # TCS: price above 200-day, RSI 74
    _, report = run_graph("TCS")
    d = report["stocks"]["TCS.NS"]["disagreements"]
    assert "Price is above its 200-day average, but it is down 24.8% over 12 months." in d
    assert "RSI is 74 (above 70), but the price is down 24.8% over 12 months." in d


def test_conflict_below_200d_but_up_12m():
    raw = {"t": dict(TECH["RELIANCE.NS"], indicators=dict(TECH["RELIANCE.NS"]["indicators"], change_1y_pct=15.0))}
    rules = {x["rule"]: x["text"] for x in rule_conflicts(raw)}
    assert rules["below_200d_but_up_12m"] == "Price is below its 200-day average, but it is up 15.0% over 12 months."


def test_no_trend_conflict_inside_thresholds_and_hidden_on_mismatch():
    ind = dict(TECH["TCS.NS"]["indicators"], change_1y_pct=-9.9)
    assert agg.trend_conflicts({"t": dict(TECH["TCS.NS"], indicators=ind)}) == []
    ind = dict(ind, change_1y_pct=-30.0)
    assert agg.trend_conflicts({"t": dict(TECH["TCS.NS"], indicators=ind, status="mismatch")}) == []


def test_no_disagreement_message_only_when_no_rule_fires(monkeypatch):
    from ui import multi_report
    shown = []
    monkeypatch.setattr(multi_report, "_html", lambda s: None)
    monkeypatch.setattr(multi_report, "render_list", lambda items, empty=None: shown.append(list(items) or [empty]))
    # calm stock: same direction everywhere, 12-month move inside +/-10%
    calm = {"f": FUND["TCS.NS"], "t": TECH["TCS.NS"], "s": _sent("TCS.NS", 5, 2, 1)}
    assert rule_conflicts(calm) == []
    multi_report.render_disagreements([x["text"] for x in rule_conflicts(calm)])
    assert shown[-1] == ["The signals do not point in clearly different directions."]
    # same stock, 12-month fall over 10% -> a rule fires, the message is not shown
    falling = dict(calm, t=dict(TECH["TCS.NS"], indicators=dict(TECH["TCS.NS"]["indicators"], change_1y_pct=-24.8)))
    multi_report.render_disagreements([x["text"] for x in rule_conflicts(falling)])
    assert "The signals do not point in clearly different directions." not in shown[-1]
    assert len(shown[-1]) == 2


# ── 3. One news count everywhere ────────────────────────────────────────────
def test_news_count_same_everywhere(run_graph, fake_llm, monkeypatch):
    fake_llm.mode = "down"
    monkeypatch.setattr(graph_mod, "analyze_sentiment", lambda t: _sent(t, 4, 1, 1, unclassified=2))
    _, report = run_graph("TCS")
    s = report["stocks"]["TCS.NS"]
    label = "8 articles (6 classified)"
    assert s["news_count"] == label and len(s["headlines"]) == 8
    assert _facts(report, "TCS.NS")["News in the last 30 days"]["value"].startswith(
        f"{label}: 4 positive, 1 neutral, 1 negative")
    news_sig = [x["text"] for x in s["signals"] if x["agent"] == "News"]
    assert news_sig == [f"Recent news tone was mostly positive: 4 positive of {label}."]
    from ui.multi_report import headlines_label
    assert headlines_label(s) == f"News from the last 30 days ({label}), quoted from the source"


def test_compare_table_news_cell_uses_same_count():
    from backend.langgraph_workflow.comparison import news_cell
    assert news_cell(_sent("TCS.NS", 5, 2, 1)) == "5/2/1"
    assert news_cell(_sent("TCS.NS", 4, 1, 1, unclassified=2)) == "4/1/1 of 8"
    assert news_cell(_sent("TCS.NS", 0, 0, 0, unclassified=3)) is None


def test_all_classified_shows_plain_count(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS")                    # fixture: 5 + 2 + 1, all classified
    s = report["stocks"]["TCS.NS"]
    assert s["news_count"] == "8 articles" and len(s["headlines"]) == 8
    assert "classified" not in _facts(report, "TCS.NS")["News in the last 30 days"]["value"]


def test_sentiment_agent_counts_classifies_and_lists_the_same_articles(fake_llm, monkeypatch):
    from agents import sentiment_agent
    now = datetime.now(timezone.utc)
    items = [{"title": f"Headline {i}", "body": "x", "source": "ET", "url": f"https://e.com/{i}",
              "date": (now - timedelta(days=i)).isoformat()} for i in range(12)]
    items.append({"title": "", "date": now.isoformat()})               # untitled: never counted
    monkeypatch.setattr(sentiment_agent, "get_recent_news", lambda *a, **k: items)
    fake_llm.mode = "polite"            # fake classifier: 7 valid tones + 1 it cannot classify
    out = sentiment_agent.analyze_sentiment("TCS.NS")
    b = out["sentiment_breakdown"]
    assert out["articles"] == 8 == len(out["headlines"])
    assert sum(b.values()) == 7 == out["classified_count"]
    assert sum(1 for h in out["headlines"] if h["tone"]) == 7
    assert agg.news_count_label(out) == "8 articles (7 classified)"


def test_classifier_down_counts_none(fake_llm):
    from models.sentiment_model import analyze_news_sentiment
    fake_llm.mode = "down"
    out = analyze_news_sentiment("TCS.NS", [{"title": "a"}, {"title": "b"}])
    assert out["tones"] == [None, None] and out["classified_count"] == 0
    assert agg.news_count_label({"articles": 2, "classified": False}) == "2 articles (0 classified)"


# ── 4. Single-stock summary: at most 3 bullets, scrubbed ────────────────────
def test_single_stock_summary_is_at_most_3_bullets(run_graph, fake_llm, monkeypatch):
    fake_llm.mode = "polite"
    calls = []

    def five(prompt, inputs, **kw):
        calls.append(prompt.template)
        if "NEUTRAL STOCK SUMMARY" in prompt.template:
            return SimpleNamespace(content=json.dumps({"bullets": ["ROE is 45.0%.", "D/E is 0.08.", "P/E is 28.1.",
                                                                   "Fourth.", "Fifth."]}))
        return fake_llm(prompt, inputs, **kw)

    monkeypatch.setattr(agg, "invoke_with_failover", five)
    _, report = run_graph("TCS")
    assert report["summary"] == "- ROE is 45.0%.\n- D/E is 0.08.\n- P/E is 28.1."
    tpl = next(t for t in calls if "NEUTRAL STOCK SUMMARY" in t)
    assert "AT MOST 3 bullet points" in tpl and "No paragraph" in tpl


def test_single_stock_bullets_scrubbed(run_graph, fake_llm, log_dir):
    fake_llm.mode = "rule_breaker"
    _, report = run_graph("TCS")
    assert report["summary"] is None
    assert "stock_summary:TCS.NS" in (log_dir / "scrub_events.log").read_text(encoding="utf-8")


# ── 5. Grouped signals ──────────────────────────────────────────────────────
def test_signals_grouped_one_label_each(run_graph, fake_llm):
    from ui.multi_report import group_signals
    fake_llm.mode = "down"
    _, report = run_graph("TCS")
    groups = group_signals(report["stocks"]["TCS.NS"]["signals"])
    labels = [g for g, _ in groups]
    assert labels == ["Fundamentals", "Valuation", "Price trend", "News", "Market"]
    assert len(labels) == len(set(labels))
    assert len(dict(groups)["Fundamentals"]) == 4 and len(dict(groups)["Price trend"]) == 3


# ── 6. Disclaimer text ──────────────────────────────────────────────────────
def test_disclaimer_names_nse():
    assert "Data from NSE, yfinance and public news; may be delayed." in DISCLAIMER
