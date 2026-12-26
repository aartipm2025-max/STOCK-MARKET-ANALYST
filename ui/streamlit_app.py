import json
import os
import sys

import streamlit as st

# Project root on sys.path (Streamlit Community Cloud runs this file directly)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

# API keys: Streamlit secrets (cloud) or environment / local .env. Never in code.
SECRET_KEYS = ("GROQ_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "LLM_MODEL", "GROQ_MODEL",
               "OPENAI_MODEL", "OPENAI_BASE_URL")
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except Exception:
    pass
try:
    for _k in SECRET_KEYS:
        if not os.environ.get(_k) and _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file locally: fine
    pass

from backend.langgraph_workflow.graph import build_graph  # noqa: E402
from ui.multi_report import (check_summary, render_any_stock, render_data_dates,  # noqa: E402
                             render_multi_report, render_notice, render_summary, render_tip_report, short)
from ui.theme import CSS, e  # noqa: E402
from utils.compliance import DISCLAIMER  # noqa: E402

st.set_page_config(page_title="Stock Tip Second Opinion", page_icon=":material/search:", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

TAGLINE = "A neutral second opinion on any Indian stock tip. Facts, signals and where they disagree. Never buy or sell."
COVERAGE = ("Full analysis for the Nifty 100 (the 100 largest NSE companies). Other NSE stocks get NSE trading, "
            "surveillance and SME checks only.")
EXAMPLE_TIPS = [
    "Reliance will give 40% return in 2 months, guaranteed. Buy before it's too late!",
    "ITC target 600 in 3 weeks. Sure shot, jaldi lo bhai!",
    "Suzlon multibagger loading, 100% upside in 1 month. Last chance!",
]

if "results" not in st.session_state:
    st.session_state.results = None


@st.cache_resource(show_spinner=False)
def get_graph():
    return build_graph()


@st.cache_resource(show_spinner=False)
def warm_nse_cache():
    """Start the NSE bhavcopy download once per server, in the background (first run on a new server).
    Queries never wait for it: they use whatever days are cached, and a check without data says so."""
    import threading
    from utils import nse_data

    def run():
        try:
            nse_data.ensure_bhavcopies()
        except Exception:
            pass
    t = threading.Thread(target=run, daemon=True, name="nse-warmup")
    t.start()
    return t


# Progress messages: name the step that is running
AGENT_STEPS = {"technical_agent": "NSE prices", "fundamental_agent": "company financials",
               "sentiment_agent": "news", "market_context_agent": "market context"}


def _initial_state(query, mode):
    return {"query": query, "mode": mode or "Single Stock", "intent": "", "tickers": [], "fundamental_data": {},
            "technical_data": {}, "sentiment_data": {}, "context_data": {}, "portfolio_data": {},
            "final_analysis": "", "aggregated_data": [], "error": "", "advice_refused": False}


def run_analysis(query, mode, progress=None):
    """Run the LangGraph workflow, reporting each step to progress(fraction, text)."""
    say = progress or (lambda *_: None)
    try:
        graph = get_graph()
        say(0.05, "Reading the tip..." if mode == "Tip Check" else "Reading your query...")
        pending, final = set(AGENT_STEPS), None
        total = len(AGENT_STEPS) + 3
        done = 1
        for kind, chunk in graph.stream(_initial_state(query, mode), stream_mode=["updates", "values"]):
            if kind == "values":
                final = chunk
                continue
            for node in chunk or {}:
                done += 1
                pending.discard(node)
                if node == "master_node" or node in AGENT_STEPS or node == "portfolio_agent":
                    if pending:
                        names = [AGENT_STEPS[n] for n in AGENT_STEPS if n in pending]
                        head = "NSE prices" if "NSE prices" in names else names[0]
                        text = "Fetching NSE data..." if head == "NSE prices" else f"Checking {head}..."
                        others = [n for n in names if n != head]
                        say(min(done / total, 0.9), text + (f" Also loading: {', '.join(others)}." if others else ""))
                    else:
                        say(0.8, "Running the checks and comparing the signals...")
                elif node == "supervisor_node":
                    say(0.92, "Writing the report...")
        final = final or {}
        return {"intent": final.get("intent", "unknown"), "tickers": final.get("tickers", []),
                "analysis": final.get("final_analysis", "{}"), "aggregated_data": final.get("aggregated_data", [])}
    except Exception as ex:
        # Returned as a result so it survives the st.rerun() that follows
        return {"intent": "error_general", "tickers": [], "aggregated_data": [],
                "analysis": json.dumps({"mode": "message", "message": f"Something went wrong: {ex}",
                                        "disclaimer": DISCLAIMER})}


def call_market_api(query, mode=None, force_integrated=True):
    """Kept for callers/tests: runs the workflow in-process."""
    return run_analysis(query, mode)


def footer():
    """Coverage + the disclaimer (which names the data sources). The only place the disclaimer is shown."""
    st.markdown(f'<div class="foot">{e(COVERAGE)}<br>{e(DISCLAIMER)}</div>', unsafe_allow_html=True)


def brand():
    st.markdown('<div class="brand">Stock Tip Second Opinion <span>· neutral facts, never advice</span></div>',
                unsafe_allow_html=True)


def _use_example(text):
    st.session_state.tip_input = text


# ── Result page ─────────────────────────────────────────────────────────────
def result_page(res):
    try:
        report = json.loads(res.get("analysis") or "{}")
    except (json.JSONDecodeError, TypeError):
        report = {}
    if not isinstance(report, dict) or "mode" not in report:
        report = {"mode": "message", "message": "This result is in an old format. Please run the analysis again."}
    report.setdefault("disclaimer", DISCLAIMER)
    mode = report["mode"]

    brand()
    if st.button("← New check", type="tertiary"):
        st.session_state.results = None
        st.rerun()

    if mode == "message":
        render_notice(report)
        st.markdown(f'<div class="note">{e(report.get("message", ""))}</div>', unsafe_allow_html=True)
        footer()
        return

    stocks = [report["stocks"][t] for t in report.get("order", []) if t in report.get("stocks", {})]
    if mode == "tip_check":
        kicker, title = "Tip check", stocks[0]["name"]
        sub = f"{short(stocks[0]['ticker'])} · what the tip claims next to what the data shows"
    elif mode == "portfolio":
        kicker, title = "Portfolio", f"{len(stocks)} holdings"
        sub = ", ".join(short(s["ticker"]) for s in stocks) + " · facts only, equal weight"
    elif mode == "comparison":
        kicker, title, sub = "Compare", " vs ".join(short(s["ticker"]) for s in stocks), "Side-by-side facts, no ranking"
    else:
        kicker, title = "Stock", stocks[0]["name"]
        sub = f"{short(stocks[0]['ticker'])} · {stocks[0].get('sector', 'Unknown')}"
    st.markdown(f'<div class="res-kicker">{e(kicker)}</div><div class="res-title">{e(title)}</div>'
                f'<div class="res-sub">{e(sub)}</div>', unsafe_allow_html=True)
    if mode == "tip_check" and report.get("red_flags"):
        st.markdown(f'<div class="summary">{check_summary(report["red_flags"])}</div>', unsafe_allow_html=True)

    render_notice(report)

    if mode == "tip_check":
        render_tip_report(report)
    elif mode in ("comparison", "portfolio"):
        render_multi_report(report)
    else:
        render_summary(report.get("summary"))
        render_any_stock(stocks[0])

    render_data_dates(stocks)
    footer()


# ── Home page ───────────────────────────────────────────────────────────────
def home_page():
    brand()
    st.markdown('<div class="hero"><h1>Got a stock tip? Check it first.</h1>'
                f'<p>{e(TAGLINE)}</p></div>', unsafe_allow_html=True)

    tip = st.text_area("Paste the tip you received", key="tip_input", height=130,
                       placeholder="e.g. XYZ sure shot! 40% upside in 2 weeks, target 500. Buy before Monday!")
    st.caption("Phone numbers, links, @handles and emails are removed first. The tip is never stored.")
    submitted, slots = None, {}
    if st.button("Check this tip", type="primary", key="go_tip"):
        submitted = (tip, "Tip Check")
    slots["Tip Check"] = st.empty()      # the progress bar appears here, right under the button

    st.markdown('<div class="slim" style="margin-top:0.8rem;">Try an example tip:</div>', unsafe_allow_html=True)
    for i, ex in enumerate(EXAMPLE_TIPS):
        st.button(f"“{ex}”", key=f"ex_{i}", type="tertiary", on_click=_use_example, args=(ex,))

    st.markdown('<div class="sec">Or look up a stock</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Single stock", "Compare", "Portfolio"])
    for tab, mode, label, ph, key in (
            (t1, "Single Stock", "Stock name", "e.g. Reliance", "q_single"),
            (t2, "Compare Stocks", "Two or more stocks", "e.g. TCS vs Infosys", "q_compare"),
            (t3, "Portfolio", "Your holdings", "e.g. TCS, Infosys, Wipro, Reliance", "q_portfolio")):
        with tab:
            q = st.text_input(label, key=key, placeholder=ph)
            if st.button("Show me the facts", key=f"go_{key}"):
                submitted = (q, mode)
            slots[mode] = st.empty()

    footer()
    return submitted, (slots[submitted[1]] if submitted else None)


if "PYTEST_CURRENT_TEST" not in os.environ:
    warm_nse_cache()

if st.session_state.results:
    result_page(st.session_state.results)
else:
    submitted, progress_slot = home_page()
    if submitted and (submitted[0] or "").strip():
        query, mode = submitted
        bar = progress_slot.progress(0.0, text="Starting...")
        st.session_state.results = run_analysis(query, mode, lambda f, t: bar.progress(float(f), text=t))
        # Do not keep the raw tip in the session once it has been checked
        st.session_state.pop("tip_input", None)
        st.rerun()
