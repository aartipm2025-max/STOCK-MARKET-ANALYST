"""Streamlit rendering for the neutral report (single stock, compare, portfolio).

Every result page shows: disclaimer + data dates, the refusal notice (if the
query asked for advice), then per stock:
  What the data shows · Signals · Where signals disagree · What to check yourself
No ratings, rankings, winners or colour-coded verdicts.
"""
import html

import pandas as pd
import streamlit as st
import yfinance as yf


def short(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "")


@st.cache_data(ttl=3600, show_spinner=False)
def price_history(tickers: tuple, period: str = "6mo") -> pd.DataFrame:
    frames = {}
    for t in tickers:
        try:
            close = yf.Ticker(t).history(period=period)["Close"]
            if not close.empty:
                close.index = close.index.tz_localize(None).normalize()
                frames[short(t)] = close
        except Exception:
            continue
    return pd.DataFrame(frames)


# ── page-level blocks ───────────────────────────────────────────────────────
def render_disclaimer(report: dict, stocks: list):
    dates = []
    for s in stocks:
        d = s.get("data_dates") or {}
        prefix = f"{short(s['ticker'])}: " if len(stocks) > 1 else ""
        dates.append(f"{prefix}prices {d.get('prices')} · financials {d.get('financials')} · news fetched {d.get('news')}")
    date_html = "<br>".join(html.escape(x) for x in dates)
    st.markdown(f"""
    <div style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:12px; padding:0.8rem 1.1rem; margin-bottom:1.2rem;
                color:#334155; font-size:0.92rem;">
      <b>ⓘ {html.escape(report.get('disclaimer', ''))}</b><br>
      <span style="color:#475569;">Data as of: {date_html}</span>
    </div>""", unsafe_allow_html=True)


def render_notice(report: dict):
    if report.get("notice"):
        st.markdown(f"""
        <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:12px; padding:1rem 1.2rem; margin-bottom:1.2rem;
                    color:#1e3a8a; font-size:1.02rem;">
          🙏 {html.escape(report['notice'])}
        </div>""", unsafe_allow_html=True)


def render_summary(text: str, label: str = "Plain-language summary"):
    if text:
        st.markdown(f"#### {label}")
        st.markdown(f"{text}")
        st.caption("Written by an AI model from the numbers below, and checked for advice words. If it ever disagrees with the numbers, trust the numbers.")


# ── per-stock sections ──────────────────────────────────────────────────────
def render_stock_sections(s: dict, show_chart: bool = True):
    st.markdown("### 📊 What the data shows")
    for f in s.get("facts", []):
        st.markdown(
            f"- **{f['label']}:** {f['value']}  \n"
            f"  <span style='color:#64748b; font-size:0.9rem;'>{html.escape(f['explain'])} "
            f"· <i>{html.escape(f['source'])}, {html.escape(str(f['date']))}</i></span>",
            unsafe_allow_html=True)

    if show_chart:
        hist = price_history((s["ticker"],))
        if not hist.empty:
            st.markdown(f"#### Price over the last 6 months: {short(s['ticker'])}")
            st.line_chart(hist, height=260)
            st.caption(f"Source: yfinance, up to {s.get('data_dates', {}).get('prices')}. Past prices do not tell you future prices.")

    st.markdown("### 🧭 Signals")
    st.caption("What each agent's numbers point to, in plain words. These describe the data; they are not advice.")
    for x in s.get("signals", []):
        st.markdown(f"- **{x['agent']}:** {x['text']}")

    st.markdown("### ⚖️ Where signals disagree")
    if s.get("disagreements"):
        for d in s["disagreements"]:
            st.markdown(f"- {d}")
    else:
        st.markdown("- The signals do not point in clearly different directions.")

    st.markdown("### ❓ What to check yourself")
    for q in s.get("questions", []):
        st.markdown(f"- {q}")

    heads = s.get("headlines") or []
    with st.expander(f"Recent headlines ({len(heads)}), quoted from the source"):
        if s.get("news_summary"):
            st.markdown(f"**AI summary of the news:** {s['news_summary']}")
        if not heads:
            st.write("No recent headlines found.")
        for h in heads:
            title = html.escape(h.get("title") or "")
            link = f"<a href='{html.escape(h['url'])}' target='_blank'>“{title}”</a>" if h.get("url") else f"“{title}”"
            st.markdown(f"- {link} <span style='color:#64748b;'>({html.escape(str(h.get('source')))}, "
                        f"{html.escape(str(h.get('date') or 'date not reported'))})</span>", unsafe_allow_html=True)
        st.caption("Headlines are shown exactly as published. They are other people's words, not this tool's view.")


# ── compare / portfolio ─────────────────────────────────────────────────────
def render_table(report: dict):
    mode = report.get("mode")
    st.markdown("### 📋 Side-by-side facts")
    df = pd.DataFrame(report.get("table", []))
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Price": st.column_config.NumberColumn("Price", format="%.2f"),
        "RSI": st.column_config.NumberColumn("RSI", format="%d"),
    })
    st.caption("Listed in the order you typed them; no ranking. Blank cells = data not reported by Yahoo Finance.")
    with st.expander("What do these columns mean?"):
        for k, v in (report.get("column_guide") or {}).items():
            st.markdown(f"- **{k}:** {v}")

    if report.get("differences"):
        st.markdown("#### How the numbers differ")
        for d in report["differences"]:
            st.markdown(f"- {d}")

    st.markdown("#### 6-month price movement (each rebased to 100)")
    hist = price_history(tuple(report.get("order", [])))
    if not hist.empty:
        hist = hist.ffill().dropna(how="all")
        st.line_chart(hist / hist.bfill().iloc[0] * 100, height=320)
        st.caption("Rebased so every line starts at 100: shows relative movement, not price. Source: yfinance.")
    else:
        st.info("Price history unavailable right now.")


def render_portfolio(p: dict):
    st.markdown("### 🧩 Concentration facts")
    left, right = st.columns([3, 2])
    with left:
        for line in p.get("lines", []):
            st.markdown(f"- {line}")
        if p.get("data_date"):
            st.caption(f"Source: yfinance, prices up to {p['data_date']}. Equal weight: each holding counted once.")
    with right:
        counts = p.get("sector_counts") or {}
        if counts:
            st.markdown("**Holdings per sector**")
            series = pd.Series(counts, name="Holdings")
            try:
                st.bar_chart(series, height=260, horizontal=True)
            except TypeError:  # Streamlit versions without horizontal bars
                st.bar_chart(series, height=260)


def render_multi_report(report: dict):
    stocks = [report["stocks"][t] for t in report.get("order", [])]
    if report.get("mode") == "portfolio" and report.get("portfolio"):
        render_portfolio(report["portfolio"])
        st.divider()
    render_table(report)
    render_summary(report.get("summary"), "Plain-language description of the differences")
    st.divider()
    st.markdown("### 🔍 Stock-by-stock")
    tabs = st.tabs([short(s["ticker"]) for s in stocks])
    for tab, s in zip(tabs, stocks):
        with tab:
            st.markdown(f"#### {s['name']}  \n<span style='color:#64748b;'>{s['ticker']} · {s['sector']}</span>",
                        unsafe_allow_html=True)
            render_stock_sections(s)
