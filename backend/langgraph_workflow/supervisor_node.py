"""Supervisor node: runs after the five agents, before the aggregator, in every mode.

1. Completeness: each agent's output must be complete and carry a data date.
   A failed agent is retried once; if it still fails it is marked
   "data not available".
2. Conflicts: rule-based (no LLM) — fundamentals vs price trend, news vs price,
   price vs 200-day average against the 12-month move, RSI above 70 with a 12-month fall,
   strong 1-month price rise with falling revenue, spike with no news.
3. Tip Check: compares the tip's claims with the evidence (red-flag rules).
4. The LLM only re-phrases the "Where signals disagree" lines. Its text is
   scrubbed, must keep every number from the rule-based line, and falls back
   to the rule-based line otherwise.
5. Every decision is written as one JSON line to logs/supervisor.log
   (run_id, event, ticker, agent, details) — ready to ship to Langfuse later.
"""
import json
import os
import re
import uuid
from datetime import datetime

from langchain_core.prompts import PromptTemplate

from backend.langgraph_workflow.aggregator_node import build_signals, find_disagreements, trend_conflicts
from backend.langgraph_workflow.tip_check import compute_flags
from config import thresholds as T
from utils.compliance import LLM_RULES, scrub_llm_text
from utils.llm_utils import invoke_with_failover, extract_json
from utils.logger import LOG_DIR, get_logger

logger = get_logger("supervisor")
SUPERVISOR_LOG = "supervisor.log"
MAX_CONFLICTS = 4

# state key, agent function name in graph.py, completeness rule
AGENTS = {
    "f": ("fundamental_data", "analyze_fundamentals",
          lambda d: d.get("status") == "ok" and bool(d.get("data_as_of"))),
    "t": ("technical_data", "analyze_technicals",
          # "mismatch" is a completed data-quality result (price hidden), not an agent failure
          lambda d: d.get("status") == "mismatch"
          or (d.get("status") == "ok" and d.get("latest_data_date") not in (None, "Unavailable"))),
    "s": ("sentiment_data", "analyze_sentiment",
          lambda d: d.get("status") == "ok" and bool(d.get("fetched_on")) and "articles" in d),
    "m": ("context_data", "analyze_market_context",
          lambda d: d.get("status") == "ok" and bool(d.get("as_of"))),
}
AGENT_NAMES = {"f": "fundamental", "t": "technical", "s": "sentiment", "m": "market_context"}


def log_decision(run_id: str, event: str, **fields):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, SUPERVISOR_LOG), "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), "run_id": run_id,
                                "event": event, **fields}, default=str, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.error(f"Could not write {SUPERVISOR_LOG}: {e}")


def _agent_fn(name):
    from backend.langgraph_workflow import graph as g  # late import: graph imports this module
    return getattr(g, name)


def _unavailable_stub(key, ticker, reason):
    return {"agent": AGENT_NAMES[key], "ticker": ticker, "status": "data not available", "note": reason}


def ensure_complete(state: dict, run_id: str) -> tuple:
    """Validate every agent output; retry a failed agent once. Returns (updated data dicts, retry log)."""
    universe = state.get("universe") or {}
    updated = {state_key: dict(state.get(state_key) or {}) for state_key, _, _ in AGENTS.values()}
    events = []
    for ticker in state.get("tickers", []):
        u = universe.get(ticker, "nifty100")
        needed = ["f", "t", "s", "m"] if u == "nifty100" else (["s"] if u == "nse_other" else [])
        for key in needed:
            state_key, fn_name, ok = AGENTS[key]
            data = updated[state_key].get(ticker) or {}
            if ok(data):
                continue
            log_decision(run_id, "agent_incomplete", ticker=ticker, agent=AGENT_NAMES[key],
                         status=data.get("status"), action="retry once")
            try:
                data = _agent_fn(fn_name)(ticker) or {}
            except Exception as e:
                data = {"status": "error", "note": str(e)}
            if ok(data):
                log_decision(run_id, "retry_succeeded", ticker=ticker, agent=AGENT_NAMES[key])
                events.append({"ticker": ticker, "agent": AGENT_NAMES[key], "result": "retry succeeded"})
            else:
                reason = data.get("note") or (data.get("indicators") or {}).get("note") or "incomplete after one retry"
                if data.get("status") != "mismatch":
                    # keep whatever partial data the agent did return (e.g. sector), but mark it unavailable
                    data = ({**data, "status": "data not available", "note": reason} if data.get("agent")
                            else _unavailable_stub(key, ticker, reason))
                log_decision(run_id, "marked_unavailable", ticker=ticker, agent=AGENT_NAMES[key], reason=reason)
                events.append({"ticker": ticker, "agent": AGENT_NAMES[key], "result": "data not available"})
            updated[state_key][ticker] = data
    return updated, events


def rule_conflicts(raw: dict, flags: dict = None) -> list:
    """Rule-based conflicts for one stock: [{"rule", "text"}]."""
    out = [{"rule": "signals", "text": line} for line in find_disagreements(build_signals(raw))]
    out += trend_conflicts(raw)
    t = raw.get("t") or {}
    f = raw.get("f") or {}
    ch = (t.get("activity") or {}).get("change_1m")
    g = ((f.get("raw_values") or {}).get("revenue_growth"))
    if ch is not None and g is not None and ch > T.CONFLICT_PRICE_RISE_1M and g < 0:
        out.append({"rule": "price_rise_vs_falling_revenue",
                    "text": f"The price rose {ch * 100:.1f}% in the last month, but revenue fell "
                            f"{abs(g) * 100:.1f}% in the latest year."})
    by = {x["code"]: x for x in (flags or {}).get("flags", [])}
    if by.get("c", {}).get("status") == "found":
        out.append({"rule": "spike_without_news",
                    "text": f"The stock had a {by['a']['name'].lower() if by.get('a', {}).get('status') == 'found' else 'volume spike'}, "
                            f"but no news in the last {T.NEWS_WINDOW_DAYS} days explains it."})
    return out


def claim_vs_evidence(flags: dict) -> list:
    """Tip Check: lines comparing what the tip claims with what the data shows."""
    by = {x["code"]: x for x in (flags or {}).get("flags", [])}
    lines = []
    f = by.get("f")
    if f and f["status"] in ("found", "not_found"):
        lines.append({"rule": "claim_vs_history", "text": f["evidence"] + "."})
    a = by.get("a")
    if a and a["status"] == "found":
        lines.append({"rule": "claim_after_spike", "text": "The tip arrives after this move: " + a["evidence"] + "."})
    return lines


_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _numbers(text):
    return sorted(n.replace(",", "").lstrip("+") for n in _NUM.findall(text or ""))


def llm_phrase(lines: list, run_id: str) -> list:
    """Let the LLM re-phrase rule-based lines for beginners. Each phrased line must pass the scrub and keep
    exactly the same numbers; otherwise the rule-based line is kept."""
    if not lines:
        return lines
    template = """### SUPERVISOR DISAGREEMENT PHRASING
Rewrite each line below in plain, calm English for a beginner investor. Keep every number exactly as written.
Keep the meaning. Do not add facts, opinions or advice. One sentence per line.

{rules}

Return STRICT JSON only: {{"lines": ["<line 1>", "<line 2>", ...]}} with the same number of lines, same order.

Lines:
{lines}
"""
    try:
        resp = invoke_with_failover(PromptTemplate(template=template, input_variables=["rules", "lines"]),
                                    {"rules": LLM_RULES, "lines": json.dumps([x["text"] for x in lines], ensure_ascii=False)},
                                    temperature=0.2)
        phrased = extract_json(resp.content).get("lines") or []
    except Exception as e:
        log_decision(run_id, "llm_phrasing_failed", error=str(e)[:200])
        return lines
    out = []
    for orig, new in zip(lines, phrased + [None] * len(lines)):
        ok = isinstance(new, str) and new.strip() and scrub_llm_text(new, context="supervisor_disagreement") is not None
        if ok and _numbers(new) != _numbers(orig["text"]):
            ok = False
            log_decision(run_id, "llm_phrasing_rejected", reason="numbers changed", original=orig["text"])
        out.append({**orig, "text": new.strip() if ok else orig["text"], "phrased_by": "llm" if ok else "rules"})
    return out


def supervisor_node(state: dict) -> dict:
    run_id = uuid.uuid4().hex[:12]
    intent = state.get("intent")
    tickers = state.get("tickers", [])
    if not tickers or intent not in ("single_stock", "comparison", "portfolio", "tip_check"):
        return {"supervisor": {"run_id": run_id}}
    log_decision(run_id, "start", intent=intent, tickers=tickers, universe=state.get("universe"))

    updated, retries = ensure_complete(state, run_id)
    universe = state.get("universe") or {}
    claims = state.get("tip_claims") if intent == "tip_check" else None

    per_stock, checks = {}, {}
    for ticker in tickers:
        u = universe.get(ticker, "nifty100")
        raw = {k: updated[AGENTS[k][0]].get(ticker) for k in AGENTS}
        flags = None
        if u == "nse_other" or (intent == "tip_check" and u == "nifty100"):
            flags = compute_flags(ticker, u, raw, claims)
            checks[ticker] = flags
            log_decision(run_id, "red_flags", ticker=ticker, universe=u, found=flags["found"],
                         checked=flags["checked"], total=flags["total"],
                         codes_found=[x["code"] for x in flags["flags"] if x["status"] == "found"])
        conflicts = rule_conflicts(raw, flags) if u == "nifty100" else rule_conflicts({}, flags)
        tip_lines = claim_vs_evidence(flags) if intent == "tip_check" else []
        for x in conflicts + tip_lines:
            log_decision(run_id, "conflict", ticker=ticker, rule=x["rule"], text=x["text"])
        per_stock[ticker] = {"conflicts": conflicts[:MAX_CONFLICTS], "claim_vs_evidence": tip_lines}

    # One LLM call phrases all conflict lines (scrubbed, numbers must match)
    flat = [(t, i, x) for t in tickers for i, x in enumerate(per_stock[t]["conflicts"])]
    phrased = llm_phrase([x for _, _, x in flat], run_id)
    for (t, i, _), p in zip(flat, phrased):
        per_stock[t]["conflicts"][i] = p
    log_decision(run_id, "done", retries=retries,
                 llm_phrased=sum(1 for p in phrased if p.get("phrased_by") == "llm"), lines=len(phrased))

    return {**updated, "checks": checks,
            "supervisor": {"run_id": run_id, "retries": retries, "per_stock": per_stock}}
