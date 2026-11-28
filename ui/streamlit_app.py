import yfinance as yf
import streamlit as st
import requests
import html
import json
import time
import pandas as pd
import os
import sys
from dotenv import load_dotenv

# Ensure the project root is in sys.path for cloud deployment
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.append(root_path)

# Try to load local env, but don't fail if not present (Cloud)
try:
    load_dotenv()
except:
    pass

from backend.langgraph_workflow.graph import build_graph
from ui.multi_report import (render_any_stock, render_disclaimer, render_multi_report, render_notice,
                             render_summary, render_tip_report)
from utils.compliance import DISCLAIMER

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Tip Second Opinion",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

/* Main Container */
.main {
    background-color: #f1f5f9;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #f1f5f9;
}

/* Custom Header Bar */
.top-nav {
    background-color: #7c3aed; /* Deep Lavender */
    padding: 0.75rem 2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-radius: 0 0 15px 15px;
    margin-bottom: 2rem;
    color: white;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}

.brand {
    font-size: 1.8rem;
    font-weight: 900;
    letter-spacing: -1px;
}

/* Global Content Alignment */
.content-container {
    max-width: 1000px;
    margin: 0 auto;
    padding: 0 1rem;
    display: flex;
    flex-direction: column;
    align-items: center;
}

div[data-testid="stVerticalBlock"] > div:has(.content-container) {
    width: 100% !important;
    display: flex;
    justify-content: center;
}

/* Main area text adjustments */
.analysis-card {
    background: white;
    padding: 2rem;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
}

.section-header {
    color: #1e293b;
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 1rem;
    border-bottom: 2px solid #f1f5f9;
    padding-bottom: 0.5rem;
}

</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Navigation")
    analysis_mode = st.radio(
        "Select Mode",
        ["Tip Check", "Single Stock", "Compare Stocks", "Portfolio"],
        index=0,
        captions=["Paste a tip you received", "One stock", "Two or more stocks", "Your holdings"],
    )
    st.markdown("---")
    st.markdown("### Stocks covered")
    st.caption("Full analysis for the Nifty 100 (the 100 largest NSE companies). Other NSE stocks get NSE "
               "surveillance and trading checks only.")
    st.markdown("### Try a stock")
    st.markdown("- **Reliance**\n- **TCS**\n- **Infosys**\n- **HDFC Bank**\n- **Eternal (Zomato)**")
    st.markdown("---")
    st.caption(DISCLAIMER)

use_integrated = True
api_url_setting = "http://localhost:8000"

# Main config

# ── Main UI State ─────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

@st.cache_resource(show_spinner=False)
def get_graph():
    return build_graph()


# ── Helper: Call API ─────────────────────────────────────────────────────────
def call_market_api(query, mode=None, force_integrated=False):
    if not force_integrated:
        endpoint = f"{api_url_setting}/analyze"
        try:
            response = requests.post(endpoint, json={"query": query, "mode": mode or "Single Stock"}, timeout=5) # Short timeout for check
            if response.status_code == 200:
                return response.json()
        except:
            pass # Fallback to integrated
            
    # Integrated Mode Logic
    try:
        graph = get_graph()
        initial_state = {
            "query": query,
            "mode": mode or "Single Stock",
            "intent": "",
            "tickers": [],
            "fundamental_data": {},
            "technical_data": {},
            "sentiment_data": {},
            "context_data": {},
            "portfolio_data": {},
            "final_analysis": "",
            "aggregated_data": [],
            "error": "",
            "advice_refused": False,
        }
        result_state = graph.invoke(initial_state)
        return {
            "intent": result_state.get("intent", "unknown"),
            "tickers": result_state.get("tickers", []),
            "analysis": result_state.get("final_analysis", "{}"),
            "aggregated_data": result_state.get("aggregated_data", [])
        }
    except Exception as e:
        # Return the error as a result so it survives the st.rerun() that follows
        return {
            "intent": "error_general",
            "tickers": [],
            "analysis": json.dumps({"mode": "message", "message": f"System error: {e}", "disclaimer": DISCLAIMER}),
            "aggregated_data": [],
        }


# ── Global Central Container ──────────────────────────────────────────────────
st.markdown('<div class="content-container">', unsafe_allow_html=True)

# ── Header & Greeting ─────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; margin-top: 1rem; margin-bottom: 1rem;">
    <h1 style="color: #7c3aed; font-weight: 800; font-size: 3rem; margin-bottom: 0.5rem;">Stock Tip Second Opinion</h1>
    <p style="color: #1e293b; font-size: 1.25rem; font-weight: 600; margin-top: 0.5rem; margin-bottom: 0.3rem;">
        A neutral second opinion on any Indian stock tip.</p>
    <p style="color: #475569; font-size: 1.05rem; margin: 0;">Facts, signals and where they disagree. Never buy or sell.</p>
    <p style="color: #64748b; font-size: 0.95rem; margin-top: 0.6rem;">
        For new long-term investors who got a tip from a finfluencer, Telegram, WhatsApp or a friend.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='height: 1rem; border-bottom: 1px solid #e2e8f0; margin-bottom: 2rem;'></div>", unsafe_allow_html=True)

# ── Content Logic ─────────────────────────────────────────────────────────────
user_query = None
submit_btn = False

if st.session_state.results:
    if st.button("← Back to Search"):
        st.session_state.results = None
        st.rerun()

    res = st.session_state.results
    try:
        report = json.loads(res.get("analysis") or "{}")
    except (json.JSONDecodeError, TypeError):
        report = {}
    if not isinstance(report, dict) or "mode" not in report:
        report = {"mode": "message", "message": "This result is in an old format. Please run the analysis again."}
    report.setdefault("disclaimer", DISCLAIMER)
    mode = report["mode"]

    if mode == "message":
        render_notice(report)
        st.info(report.get("message", ""))
        st.caption(report["disclaimer"])
    else:
        stocks = [report["stocks"][t] for t in report.get("order", []) if t in report.get("stocks", {})]
        if mode == "tip_check":
            title, subtitle = "Tip Check: " + stocks[0]["name"], f"{stocks[0]['ticker']} · what the tip claims vs what the data shows"
        elif mode == "portfolio":
            title, subtitle = "Portfolio facts", f"{len(stocks)} holdings: " + ", ".join(s["ticker"].replace(".NS", "") for s in stocks)
        elif mode == "comparison":
            title, subtitle = " vs ".join(s["ticker"].replace(".NS", "") for s in stocks), "Side-by-side facts, no ranking"
        else:
            title, subtitle = stocks[0]["name"], f"{stocks[0]['ticker']} · {stocks[0].get('sector', 'Unknown')}"

        st.markdown(f"""
            <div style='text-align: center; margin-bottom: 1.2rem;'>
                <h1 style='color: #1e293b; font-size: 2.6rem; margin-bottom: 0px;'>{html.escape(title)}</h1>
                <p style='color: #64748b; font-size: 1.15rem; font-weight: 500; margin-bottom: 5px;'>{html.escape(subtitle)}</p>
            </div>
        """, unsafe_allow_html=True)

        if res.get("is_cached"):
            st.caption("⚡ Result retrieved from today's cache")

        render_notice(report)
        render_disclaimer(report, stocks)

        if mode == "tip_check":
            render_tip_report(report)
        elif mode in ("comparison", "portfolio"):
            render_multi_report(report)
        else:
            render_summary(report.get("summary"))
            render_any_stock(stocks[0])

        st.divider()
        st.caption(report["disclaimer"])

else:
    st.markdown("""
    <div style='text-align: center;'>
        <p style='color: #64748b; font-size: 1.1rem; margin-bottom: 2rem;'>Got a stock tip? Check it against the data before you act.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Perfectly Centered Search Container
    c1, c2, c3 = st.columns([1, 3, 1])
    with c2:
        placeholder_text = "e.g. Reliance"
        if analysis_mode == "Single Stock":
            placeholder_text = "e.g. Reliance"
        elif analysis_mode == "Compare Stocks":
            placeholder_text = "e.g. TCS vs Infosys"
        elif analysis_mode == "Portfolio":
            placeholder_text = "e.g. TCS, Infosys, Wipro, Reliance"
            
        if analysis_mode == "Tip Check":
            user_query = st.text_area(
                "Paste the tip you received", key="tip_input", height=140,
                placeholder=("Paste the tip you received (or just a stock name), e.g. "
                             "'XYZ sure shot! 40% upside in 2 weeks, target 500. Buy before Monday!'"))
            st.caption("Phone numbers, links, @handles and emails are removed before anything else happens. "
                       "The tip itself is never stored.")
        else:
            user_query = st.text_input("Stock name", key="main_input", placeholder=placeholder_text,
                                       label_visibility="collapsed")
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        # Center the button within this column
        b_c1, b_c2, b_c3 = st.columns([1, 1, 1])
        with b_c2:
            submit_btn = st.button("Check this tip" if analysis_mode == "Tip Check" else "Show me the facts",
                                   width="stretch")

# ── Metrics Bar ──────────────────────────────────────────────────────────────

if submit_btn and user_query:
    st.session_state.results = None
    with st.spinner("Five agents are gathering the facts, then a supervisor checks their work..."):
        st.session_state.results = call_market_api(user_query, mode=analysis_mode, force_integrated=use_integrated)
        # Do not keep the raw tip in the session once it has been checked
        st.session_state.pop("tip_input", None)
        user_query = None
        st.rerun()

st.markdown('</div>', unsafe_allow_html=True) # End Global Container
