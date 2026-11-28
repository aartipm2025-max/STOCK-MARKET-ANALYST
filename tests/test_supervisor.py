"""Supervisor node: retry once then 'data not available', conflict rules, LLM phrasing guard, decision log."""
import json

from backend.langgraph_workflow import graph as graph_mod
from tests.conftest import FUND


def _events(log_dir):
    path = log_dir / "supervisor.log"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_failed_agent_retried_once_then_succeeds(run_graph, fake_llm, log_dir, monkeypatch):
    fake_llm.mode = "down"
    calls = {"n": 0}

    def flaky(t):
        calls["n"] += 1
        return {"status": "error"} if calls["n"] == 1 else FUND[t]

    monkeypatch.setattr(graph_mod, "analyze_fundamentals", flaky)
    _, report = run_graph("TCS")
    assert calls["n"] == 2
    facts = {f["label"]: f["value"] for f in report["stocks"]["TCS.NS"]["facts"]}
    assert facts["ROE (Return on Equity)"] == "45.0%"
    ev = [e["event"] for e in _events(log_dir)]
    assert "agent_incomplete" in ev and "retry_succeeded" in ev


def test_failed_agent_marked_unavailable_after_one_retry(run_graph, fake_llm, log_dir, monkeypatch):
    fake_llm.mode = "down"
    calls = {"n": 0}

    def broken(t):
        calls["n"] += 1
        raise RuntimeError("yfinance down")

    monkeypatch.setattr(graph_mod, "analyze_fundamentals", lambda t: {"status": "error"})
    _, report = run_graph("TCS")  # first call returns incomplete; retry also incomplete
    facts = {f["label"]: f["value"] for f in report["stocks"]["TCS.NS"]["facts"]}
    assert facts["ROE (Return on Equity)"] == "data not available"
    assert any(e["event"] == "marked_unavailable" and e["agent"] == "fundamental" for e in _events(log_dir))

    monkeypatch.setattr(graph_mod, "analyze_fundamentals", broken)
    _, report = run_graph("TCS")  # agent raises inside the graph node too -> handled
    assert calls["n"] >= 1


def test_missing_data_date_counts_as_incomplete(run_graph, fake_llm, log_dir, monkeypatch):
    fake_llm.mode = "down"
    monkeypatch.setattr(graph_mod, "analyze_market_context",
                        lambda t: {"status": "ok", "stock_change_5d_pct": 1.0, "as_of": None})
    run_graph("TCS")
    assert any(e["event"] == "marked_unavailable" and e["agent"] == "market_context" for e in _events(log_dir))


def test_conflict_price_rise_vs_falling_revenue(run_graph, fake_llm, log_dir):
    fake_llm.mode = "down"
    _, report = run_graph("Infosys")
    d = report["stocks"]["INFY.NS"]["disagreements"]
    assert any("price rose 22.0% in the last month, but revenue fell 2.0%" in x for x in d), d
    assert any(e["event"] == "conflict" and e["rule"] == "price_rise_vs_falling_revenue" for e in _events(log_dir))


def test_conflict_spike_with_no_news(run_graph, fake_llm, log_dir):
    fake_llm.mode = "down"
    _, report = run_graph("PUMPCO 40% in 2 weeks", "Tip Check")
    assert any("no news in the last 30 days explains it" in x for x in report["stocks"]["PUMPCO.NS"]["disagreements"])


def test_tip_claim_compared_with_evidence(run_graph, fake_llm):
    fake_llm.mode = "down"
    _, report = run_graph("TCS 40% in 2 weeks", "Tip Check")
    assert any("biggest rise over any 10-trading-day period" in x for x in report["claim_vs_evidence"])


def test_llm_phrasing_used_when_clean(run_graph, fake_llm, log_dir):
    fake_llm.mode = "polite"
    _, report = run_graph("Reliance")
    assert report["stocks"]["RELIANCE.NS"]["disagreements"][0].startswith("In plain words: ")
    done = [e for e in _events(log_dir) if e["event"] == "done"][-1]
    assert done["llm_phrased"] >= 1


def test_llm_phrasing_rejected_if_numbers_change(run_graph, fake_llm, log_dir):
    fake_llm.mode = "number_changer"
    _, report = run_graph("Reliance")
    assert not any("99.9%" in x for x in report["stocks"]["RELIANCE.NS"]["disagreements"])
    assert any(e["event"] == "llm_phrasing_rejected" for e in _events(log_dir))


def test_llm_phrasing_scrubbed(run_graph, fake_llm, log_dir):
    fake_llm.mode = "rule_breaker"
    _, report = run_graph("Reliance")
    assert all("STRONG BUY" not in x for x in report["stocks"]["RELIANCE.NS"]["disagreements"])
    assert "supervisor_disagreement" in (log_dir / "scrub_events.log").read_text(encoding="utf-8")


def test_every_run_logged_with_run_id(run_graph, fake_llm, log_dir):
    fake_llm.mode = "down"
    run_graph("TCS vs Infosys", "Compare Stocks")
    ev = _events(log_dir)
    assert ev[0]["event"] == "start" and ev[-1]["event"] == "done"
    assert len({e["run_id"] for e in ev}) == 1
