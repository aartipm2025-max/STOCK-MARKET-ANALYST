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
    from utils.data_quality import cut_to_nse_day, nse_last_trading_day
    last_td = nse_last_trading_day()
    frames = {}
    for t in tickers:
        try:
            close = cut_to_nse_day(yf.Ticker(t).history(period=period), last_td)["Close"]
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
        if not d:
            continue
        prefix = f"{short(s['ticker'])}: " if len(stocks) > 1 else ""
        dates.append(f"{prefix}prices {d.get('prices', 'n/a')} · financials {d.get('financials', 'n/a')} · "
                     f"news fetched {d.get('news', 'n/a')}")
    date_html = "<br>".join(html.escape(x) for x in dates) or "n/a"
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
def render_data_notes(s: dict):
    for note in s.get("data_notes") or []:
        st.warning(note)


def render_stock_sections(s: dict, show_chart: bool = True):
    render_data_notes(s)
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
            st.markdown(f"#### {s['name']}  \n<span style='color:#64748b;'>{s['ticker']} · {s.get('sector', 'Unknown')}</span>",
                        unsafe_allow_html=True)
            render_any_stock(s)


# ── stocks outside the Nifty 100 / not found ────────────────────────────────
def render_any_stock(s: dict):
    """Route a stock to the right view by its coverage."""
    u = s.get("universe", "nifty100")
    if u == "not_found":
        st.info(f"**{s.get('message', 'Stock not found on NSE')}** ({s['ticker'].replace('.NS', '')}). "
                "Check the spelling or type the NSE symbol.")
    elif u == "nse_other":
        render_outside(s)
    else:
        render_stock_sections(s)


def render_outside(s: dict):
    st.info(f"**{s['coverage_note']}.**  \n{s.get('coverage_detail', '')}")
    if s.get("checks"):
        render_red_flags(s["checks"], heading="Checks from NSE data")
    if s.get("disagreements"):
        st.markdown("### ⚖️ Where signals disagree")
        for d in s["disagreements"]:
            st.markdown(f"- {d}")
    _render_headlines(s)


def _render_headlines(s: dict):
    heads = s.get("headlines") or []
    with st.expander(f"News from the last 30 days ({len(heads)}), quoted from the source"):
        if s.get("news_summary"):
            st.markdown(f"**AI summary of the news:** {s['news_summary']}")
        if not heads:
            st.write("No news found in the last 30 days.")
        for h in heads:
            title = html.escape(h.get("title") or "")
            link = f"<a href='{html.escape(h['url'])}' target='_blank'>“{title}”</a>" if h.get("url") else f"“{title}”"
            st.markdown(f"- {link} <span style='color:#64748b;'>({html.escape(str(h.get('source')))}, "
                        f"{html.escape(str(h.get('date') or 'date not reported'))})</span>", unsafe_allow_html=True)
        st.caption("Headlines are shown exactly as published. They are other people's words, not this tool's view.")


# ── Tip Check ───────────────────────────────────────────────────────────────
STATUS_ICON = {"found": "🚩", "not_found": "✓", "not_checked": "–"}
STATUS_TEXT = {"found": "Found", "not_found": "Not found", "not_checked": "Could not check"}


def render_red_flags(checks: dict, heading: str = None):
    headline = checks.get("headline") or f"Red flags found: {checks.get('found', 0)} of {checks.get('checked', 0)} checked"
    st.markdown(f"### 🚩 {heading + ': ' if heading else ''}{headline}")
    for fl in checks.get("flags", []):
        icon, label = STATUS_ICON[fl["status"]], STATUS_TEXT[fl["status"]]
        with st.container(border=True):
            st.markdown(f"**{icon} ({fl['code']}) {fl['name']}: {label}**")
            st.markdown(fl["evidence"])
            for q in fl.get("quotes") or []:
                st.markdown(f"> “{html.escape(q)}”")
            meta = []
            if fl.get("source"):
                meta.append(f"Source: {fl['source']}")
            if fl.get("date"):
                meta.append(f"Data date: {fl['date']}")
            if fl.get("threshold"):
                meta.append(f"Rule: {fl['threshold']}")
            st.caption(fl["explain"] + ("  \n" + " · ".join(meta) if meta else ""))
            if fl.get("note"):
                st.warning(fl["note"])


def render_tip_report(report: dict):
    stock = report["stocks"][report["order"][0]]
    tip = report.get("tip") or {}

    st.markdown("### 📩 What the tip claims")
    for line in tip.get("claims", []):
        st.markdown(f"- {line}")
    for q in tip.get("quotes", []):
        st.markdown(f"> “{html.escape(q)}”")
    st.caption(f"Claims read by: {tip.get('extracted_by', 'n/a')}. Personal details in the tip were removed before reading.")

    if stock.get("universe") == "not_found":
        render_any_stock(stock)
    else:
        if report.get("claim_vs_evidence"):
            st.markdown("### ⚖️ The tip's claims vs the data")
            for line in report["claim_vs_evidence"]:
                st.markdown(f"- {line}")
        if report.get("red_flags"):
            render_red_flags(report["red_flags"])

    st.info(f"**{report.get('caveat', 'No red flags does not mean safe.')}** These checks only look for some "
            "warning signs in public data. They cannot tell you what will happen to the price.")

    st.markdown("### ❓ What to check yourself")
    for q in report.get("questions", []):
        st.markdown(f"- {q}")

    if stock.get("universe") == "nifty100":
        st.divider()
        st.markdown(f"## About {stock['name']}")
        render_stock_sections(stock)
    elif stock.get("universe") == "nse_other":
        st.divider()
        st.info(f"**{stock['coverage_note']}.**  \n{stock.get('coverage_detail', '')}")
        _render_headlines(stock)
