from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict, List, Dict, Any

from langgraph.graph import StateGraph, START, END

from backend.langgraph_workflow.master_node import master_node_func
from backend.langgraph_workflow.supervisor_node import supervisor_node
from backend.langgraph_workflow.aggregator_node import summarize_results

from agents.fundamental_agent import analyze_fundamentals
from agents.technical_agent import analyze_technicals
from agents.sentiment_agent import analyze_sentiment
from agents.portfolio_agent import analyze_portfolio
from agents.market_context_agent import analyze_market_context
from utils.logger import get_logger

logger = get_logger("graph")

ANALYSIS_INTENTS = ["single_stock", "comparison", "portfolio", "tip_check"]


class AgentState(TypedDict, total=False):
    query: str            # redacted by master_node before anything else reads it
    mode: str
    intent: str
    tickers: List[str]
    universe: Dict[str, str]          # ticker -> "nifty100" | "nse_other" | "not_found"
    tip_claims: Dict[str, Any]
    fundamental_data: Dict[str, Any]
    technical_data: Dict[str, Any]
    sentiment_data: Dict[str, Any]
    context_data: Dict[str, Any]
    portfolio_data: Dict[str, Any]
    checks: Dict[str, Any]            # red-flag results per ticker (supervisor)
    supervisor: Dict[str, Any]
    final_analysis: str
    aggregated_data: List[Dict[str, Any]]
    error: str
    advice_refused: bool


def _covered(state, universes=("nifty100",)):
    """Tickers an agent should analyse: full analysis only for Nifty 100 stocks."""
    if state.get("intent") not in ANALYSIS_INTENTS:
        return []
    u = state.get("universe") or {}
    return [t for t in state.get("tickers", []) if u.get(t, "nifty100") in universes]


def _run(fn, tickers):
    """Run one agent for several tickers in parallel. A crash becomes an incomplete result
    (status "error"), which the supervisor retries once."""
    def safe(t):
        try:
            return fn(t)
        except Exception as e:
            logger.error(f"{getattr(fn, '__name__', 'agent')} failed for {t}: {e}")
            return {"ticker": t, "status": "error", "note": str(e)[:200]}

    with ThreadPoolExecutor() as executor:
        return dict(zip(tickers, executor.map(safe, tickers)))


def run_fundamental_agent(state: AgentState) -> dict:
    tickers = _covered(state)
    logger.info(f"Fundamental Agent for {tickers}")
    return {"fundamental_data": _run(analyze_fundamentals, tickers) if tickers else {}}


def run_technical_agent(state: AgentState) -> dict:
    tickers = _covered(state)
    logger.info(f"Technical Agent for {tickers}")
    return {"technical_data": _run(analyze_technicals, tickers) if tickers else {}}


def run_sentiment_agent(state: AgentState) -> dict:
    # News also runs for other NSE stocks: needed for the "spike with no recent news" check
    tickers = _covered(state, ("nifty100", "nse_other"))
    logger.info(f"Sentiment Agent for {tickers}")
    return {"sentiment_data": _run(analyze_sentiment, tickers) if tickers else {}}


def run_market_context_agent(state: AgentState) -> dict:
    tickers = _covered(state)
    logger.info(f"Market Context Agent for {tickers}")
    return {"context_data": _run(analyze_market_context, tickers) if tickers else {}}


def run_portfolio_agent(state: AgentState) -> dict:
    tickers = _covered(state) if state.get("intent") == "portfolio" else []
    if not tickers:
        return {"portfolio_data": {}}
    logger.info(f"Portfolio Agent for {tickers}")
    return {"portfolio_data": analyze_portfolio(tickers)}


def build_graph():
    """master -> 5 agents in parallel -> supervisor -> aggregator."""
    builder = StateGraph(AgentState)
    agents = ["fundamental_agent", "technical_agent", "sentiment_agent", "market_context_agent", "portfolio_agent"]

    builder.add_node("master_node", master_node_func)
    builder.add_node("fundamental_agent", run_fundamental_agent)
    builder.add_node("technical_agent", run_technical_agent)
    builder.add_node("sentiment_agent", run_sentiment_agent)
    builder.add_node("market_context_agent", run_market_context_agent)
    builder.add_node("portfolio_agent", run_portfolio_agent)
    builder.add_node("supervisor_node", supervisor_node)
    builder.add_node("aggregator_node", summarize_results)

    builder.add_edge(START, "master_node")
    # Fan-out: one conditional edge returning all agent nodes
    builder.add_conditional_edges("master_node", lambda _: agents, {a: a for a in agents})
    # Fan-in: the supervisor waits for all 5 agents
    for a in agents:
        builder.add_edge(a, "supervisor_node")
    builder.add_edge("supervisor_node", "aggregator_node")
    builder.add_edge("aggregator_node", END)
    return builder.compile()
