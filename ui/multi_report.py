"""Streamlit rendering for the neutral report (Tip Check, single stock, compare, portfolio).

Only presentation lives here; every number, line and check comes from the report built
by the backend. No ratings, rankings, winners or colour-coded verdicts: colour is used
only for the status of a Tip Check row (see ui/theme.py).
"""
import pandas as pd
import streamlit as st
import yfinance as yf

from ui.theme import CHART_COLORS, check_row, e, fact_row, section, slim


def short(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "")


def _html(s: str):
    st.markdown(s, unsafe_allow_html=True)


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


def _colors(n: int):
    return (CHART_COLORS * (n // len(CHART_COLORS) + 1))[:n]


def line_chart(df: pd.DataFrame, height: int, y_title: str):
    """Calm line chart: the y-axis fits the data (does not start at 0), neutral colours, no legend for one line."""
    import altair as alt
    data = df.rename_axis("Date").reset_index().melt("Date", var_name="Stock", value_name=y_title).dropna()
    names = list(df.columns)
    color = alt.Color("Stock:N", scale=alt.Scale(domain=names, range=_colors(len(names))),
                      legend=alt.Legend(orient="bottom", title=None) if len(names) > 1 else None)
    chart = (alt.Chart(data).mark_line(strokeWidth=1.8)
             .encode(x=alt.X("Date:T", title=None, axis=alt.Axis(grid=False, labelColor="#64748B", format="%d %b")),
                     y=alt.Y(f"{y_title}:Q", scale=alt.Scale(zero=False), title=None,
                             axis=alt.Axis(gridColor="#F1F5F9", labelColor="#64748B", domain=False, tickCount=5,
                                           minExtent=48, labelPadding=6)),
                     color=color,
                     tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Stock:N",
                              alt.Tooltip(f"{y_title}:Q", format=",.2f")])
             .properties(height=height)
             .configure_view(strokeWidth=0))
    st.altair_chart(chart, width="stretch")


# ── page-level blocks ───────────────────────────────────────────────────────
def render_data_dates(stocks: list):
    """Data dates for every stock on the page (always shown at the bottom of a result)."""
    lines = []
    for s in stocks:
        d = s.get("data_dates") or {}
        if not d:
            continue
        prefix = f"{short(s['ticker'])}: " if len(stocks) > 1 else ""
        lines.append(f"{prefix}prices {d.get('prices', 'n/a')} · financials {d.get('financials', 'n/a')} · "
                     f"news fetched {d.get('news', 'n/a')}")
    _html(section("Data dates"))
    _html("".join(f'<div class="slim" style="margin:0.15rem 0;">{e(x)}</div>' for x in lines)
          or slim("Data dates not available"))


def render_notice(report: dict):
    if report.get("notice"):
        _html(f'<div class="notice">{e(report["notice"])}</div>')


def render_summary(text: str, label: str = "Plain-language summary"):
    if text:
        _html(section(label))
        st.markdown(text)
        st.caption("Written by an AI model from the numbers below and checked for advice words. "
                   "If it ever disagrees with the numbers, trust the numbers.")


def render_list(items: list, empty: str = None):
    """Bulleted lines (markdown, so links such as the SEBI ones work)."""
    items = list(items or [])
    if not items and empty:
        items = [empty]
    if items:
        st.markdown("\n".join(f"- {x}" for x in items))


# ── per-stock sections ──────────────────────────────────────────────────────
def render_data_notes(s: dict):
    for note in s.get("data_notes") or []:
        _html(f'<div class="note">{e(note)}</div>')


def render_facts(s: dict):
    _html(section("What the data shows"))
    _html("".join(fact_row(f["label"], f["value"], f.get("explain"), f"{f.get('source')} · {f.get('date')}")
                  for f in s.get("facts", [])))


def group_signals(signals: list) -> list:
    """[(agent, [text, ...])] in first-seen order: each label once, its lines below it."""
    groups = {}
    for x in signals or []:
        groups.setdefault(x["agent"], []).append(x["text"])
    return list(groups.items())


def render_signals(s: dict):
    _html(section("Signals"))
    st.caption("What each agent's numbers point to, in plain words. They describe the data; they are not advice.")
    _html("".join(f'<div class="row"><div class="row-label">{e(agent)}</div><ul class="sig-list">'
                  + "".join(f"<li>{e(t)}</li>" for t in texts) + "</ul></div>"
                  for agent, texts in group_signals(s.get("signals"))))


def render_disagreements(lines: list):
    _html(section("Where signals disagree"))
    render_list(lines, "The signals do not point in clearly different directions.")


def render_questions(lines: list):
    _html(section("What to check yourself"))
    render_list(lines)


def render_price_chart(s: dict):
    hist = price_history((s["ticker"],))
    _html(section(f"Price, last 6 months: {short(s['ticker'])}"))
    if hist.empty:
        _html(slim("Price history not available right now."))
        return
    line_chart(hist, 240, "Close")
    st.caption(f"Source: yfinance, up to {(s.get('data_dates') or {}).get('prices', 'n/a')}. "
               "Past prices do not tell you future prices.")


def headlines_label(s: dict) -> str:
    """Same article count as the news fact and the News signal."""
    count = s.get("news_count") or f"{len(s.get('headlines') or [])} articles"
    return f"News from the last 30 days ({count}), quoted from the source"


def render_headlines(s: dict):
    heads = s.get("headlines") or []
    with st.expander(headlines_label(s)):
        if s.get("news_summary"):
            st.markdown(f"**AI summary of the news:** {s['news_summary']}")
        if not heads:
            st.write("No recent headlines found.")
        for h in heads:
            title = e(h.get("title") or "")
            link = f"<a href='{e(h['url'])}' target='_blank'>“{title}”</a>" if h.get("url") else f"“{title}”"
            tone = (f" · tone: {e(h['tone'])}" if h.get("tone") else " · tone: not classified") if "tone" in h else ""
            _html(f"<div class='row' style='padding:0.45rem 0;'>{link}<div class='row-meta'>"
                  f"{e(h.get('source'))} · {e(h.get('date') or 'date not reported')}{tone}</div></div>")
        st.caption("Headlines are shown exactly as published. They are other people's words, not this tool's view.")


def render_stock_sections(s: dict, show_chart: bool = True):
    render_data_notes(s)
    render_facts(s)
    render_signals(s)
    render_disagreements(s.get("disagreements"))
    render_questions(s.get("questions"))
    if show_chart:
        render_price_chart(s)
    render_headlines(s)


# ── compare / portfolio ─────────────────────────────────────────────────────
def render_table(report: dict):
    _html(section("Side-by-side facts"))
    df = pd.DataFrame(report.get("table", []))
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Price": st.column_config.NumberColumn("Price", format="%.2f"),
        "RSI": st.column_config.NumberColumn("RSI", format="%d"),
    })
    st.caption("In the order you typed them; no ranking. Blank cell = not reported by Yahoo Finance.")
    with st.expander("What do these columns mean?"):
        for k, v in (report.get("column_guide") or {}).items():
            st.markdown(f"- **{k}:** {v}")

    if report.get("differences"):
        _html(section("How the numbers differ"))
        render_list(report["differences"])

    _html(section("Price movement, last 6 months (each rebased to 100)"))
    hist = price_history(tuple(report.get("order", [])))
    if not hist.empty:
        hist = hist.ffill().dropna(how="all")
        line_chart(hist / hist.bfill().iloc[0] * 100, 280, "Rebased")
        st.caption("Every line starts at 100, so this shows relative movement, not price. Source: yfinance.")
    else:
        _html(slim("Price history not available right now."))


def render_portfolio(p: dict):
    _html(section("Concentration facts"))
    left, right = st.columns([3, 2])
    with left:
        render_list(p.get("lines", []))
        if p.get("data_date"):
            st.caption(f"Source: yfinance, prices up to {p['data_date']}. Equal weight: each holding counted once.")
    with right:
        counts = p.get("sector_counts") or {}
        if counts:
            _html('<div class="sub">Holdings per sector</div>')
            series = pd.Series(counts, name="Holdings")
            try:
                st.bar_chart(series, height=220, horizontal=True, color=CHART_COLORS[0])
            except TypeError:  # Streamlit versions without horizontal bars
                st.bar_chart(series, height=220, color=CHART_COLORS[0])


def render_multi_report(report: dict):
    stocks = [report["stocks"][t] for t in report.get("order", [])]
    if report.get("mode") == "portfolio" and report.get("portfolio"):
        render_portfolio(report["portfolio"])
    render_table(report)
    render_summary(report.get("summary"), "Plain-language description of the differences")
    _html(section("Stock by stock"))
    tabs = st.tabs([short(s["ticker"]) for s in stocks])
    for tab, s in zip(tabs, stocks):
        with tab:
            _html(f'<div class="sub" style="font-size:1rem;">{e(s["name"])}</div>'
                  f'<div class="res-sub">{e(s["ticker"])} · {e(s.get("sector", "Unknown"))}</div>')
            render_any_stock(s, show_chart=False)


# ── stocks outside the Nifty 100 / not found ────────────────────────────────
def render_any_stock(s: dict, show_chart: bool = True):
    """Route a stock to the right view by its coverage."""
    u = s.get("universe", "nifty100")
    if u == "not_found":
        _html(f'<div class="note"><b>{e(s.get("message", "Stock not found on NSE"))}</b> '
              f'({e(short(s["ticker"]))}). Check the spelling or type the NSE symbol.</div>')
    elif u == "nse_other":
        render_outside(s)
    else:
        render_stock_sections(s, show_chart=show_chart)


def coverage_note(s: dict):
    _html(f'<div class="note"><b>{e(s.get("coverage_note"))}.</b> {e(s.get("coverage_detail", ""))}</div>')


def render_outside(s: dict):
    coverage_note(s)
    if s.get("checks"):
        render_red_flags(s["checks"], heading="Checks from NSE data")
    if s.get("disagreements"):
        render_disagreements(s["disagreements"])
    render_headlines(s)


# ── Tip Check ───────────────────────────────────────────────────────────────
COMPANY_EXPANDER = "Company facts and signals"


def check_summary(checks: dict) -> str:
    """'2 of 7 checks flagged · 1 not checked'"""
    found, checked = checks.get("found", 0), checks.get("checked", 0)
    total = checks.get("total", len(checks.get("flags", [])))
    line = f"<b>{found} of {total}</b> checks flagged"
    if total - checked:
        line += f" · {total - checked} not checked"
    return line


def render_red_flags(checks: dict, heading: str = None):
    _html(section(heading or "Red-flag checks"))
    if heading:  # outside the Tip Check page the summary sits with the rows
        _html(f'<div class="slim" style="margin-top:0;">{check_summary(checks)}</div>')
    _html("".join(check_row(fl) for fl in checks.get("flags", [])))


def render_tip_claims(report: dict):
    tip = report.get("tip") or {}
    _html(section("What the tip claims"))
    rows = []
    for line in tip.get("claims", []):
        label, _, value = line.partition(": ")
        rows.append(fact_row(label, value) if value else f'<div class="row"><div class="row-text">{e(line)}</div></div>')
    _html("".join(rows))
    if tip.get("quotes"):
        _html("<div>" + "".join(f'<span class="quote">“{e(q)}”</span>' for q in tip["quotes"]) + "</div>")
    if report.get("claim_vs_evidence"):
        _html('<div class="sub">The claim next to the data</div>')
        render_list(report["claim_vs_evidence"])
    st.caption(f"Claims read by: {tip.get('extracted_by', 'n/a')}. "
               "Personal details in the tip were removed before reading. The tip is not stored.")


def render_tip_report(report: dict):
    stock = report["stocks"][report["order"][0]]
    u = stock.get("universe")

    render_tip_claims(report)

    if u == "not_found":
        render_any_stock(stock)
    elif report.get("red_flags"):
        render_red_flags(report["red_flags"])
        _html(slim(f"{report.get('caveat', 'No red flags does not mean safe.')} These checks look for some warning "
                   "signs in public data only. They cannot tell you what will happen to the price."))

    if u != "not_found":
        render_disagreements(stock.get("disagreements"))
    qs = list(report.get("questions", []))
    render_questions(qs + [q for q in stock.get("questions") or [] if q not in qs])

    if u == "nifty100":
        render_data_notes(stock)       # data-quality warnings stay visible
        with st.expander(COMPANY_EXPANDER, expanded=False):
            _html(f'<div class="sub" style="font-size:1.05rem;margin-top:0.2rem;">About {e(stock["name"])}</div>')
            render_facts(stock)
            render_signals(stock)
    elif u == "nse_other":
        coverage_note(stock)

    if u != "not_found":
        render_price_chart(stock)
        render_headlines(stock)
