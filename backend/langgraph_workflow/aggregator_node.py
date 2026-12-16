"""Aggregator node: turns the five agents' raw outputs into a NEUTRAL report.

Per stock it builds four sections, all deterministic (they work with no LLM):
  - facts:          "What the data shows" — numbers, plain explanation, source and date
  - signals:        each agent's reading in plain words
  - disagreements:  one or two lines when agents point in different directions
  - questions:      2-3 things the user should check themselves
An LLM may add a short plain-language summary. That text is scrubbed for any
rating / advice / prediction word and dropped if it breaks the rules.
No scores, ratings, rankings or recommendations are produced anywhere.
"""
import json

from langchain_core.prompts import PromptTemplate

from backend.langgraph_workflow.comparison import build_multi_stock_report, company_name, short, num, to_bullet_lines
from backend.langgraph_workflow.tip_check import TOTAL_CHECKS, describe_claims, tip_questions
from config import thresholds as T
from utils import data_quality as dq
from utils import nse_data
from utils.compliance import DISCLAIMER, LLM_RULES, NO_FLAGS_CAVEAT, refusal_message, scrub_llm_text
from utils.llm_utils import invoke_with_failover, extract_json
from utils.logger import get_logger

logger = get_logger("aggregator_node")

NOT_AVAILABLE = "data not available"
NON_BANK_DE_REFERENCE = 1.0


# ── formatting helpers ──────────────────────────────────────────────────────
def _cur(ticker: str) -> str:
    return "₹" if ticker.endswith((".NS", ".BO")) else "$"


def _money(v, ticker) -> str:
    v = num(v)
    return NOT_AVAILABLE if v is None else f"{_cur(ticker)}{v:,.2f}"


def _pct(v, signed=False) -> str:
    """Decimal (0.182) -> '18.2%'."""
    v = num(v)
    if v is None:
        return NOT_AVAILABLE
    return f"{v * 100:+.1f}%" if signed else f"{v * 100:.1f}%"


def _pp(v) -> str:
    """Already-a-percentage (0.37) -> '+0.37%'."""
    v = num(v)
    return NOT_AVAILABLE if v is None else f"{v:+.2f}%"


def _fact(label, value, explain, source, date):
    return {"label": label, "value": value, "explain": explain, "source": source, "date": date or "date not reported"}


def _sign(x):
    return (x > 0) - (x < 0)


# ── per-stock sections ──────────────────────────────────────────────────────
def build_facts(ticker: str, raw: dict) -> list:
    f = raw.get("f") or {}
    fv = f.get("raw_values") or {}
    t = raw.get("t") or {}
    ind = t.get("indicators") or {}
    s = raw.get("s") or {}
    m = raw.get("m") or {}
    cur = _cur(ticker)
    pdate, fdate = t.get("latest_data_date"), f.get("data_as_of")
    facts = []

    # Price (yfinance)
    facts.append(_fact("Last closing price", _money(ind.get("current_price"), ticker),
                       "The price of one share when the market last closed.", "yfinance", pdate))
    lo, hi = num(ind.get("low_1y")), num(ind.get("high_1y"))
    facts.append(_fact("12-month price range",
                       f"{cur}{lo:,.2f} to {cur}{hi:,.2f}" if lo is not None and hi is not None else NOT_AVAILABLE,
                       "Lowest and highest closing price over the last 12 months.", "yfinance", pdate))
    ch = num(ind.get("change_1y_pct"))
    facts.append(_fact("Price change over 12 months", _pp(ch),
                       "How much the share price moved over the last year. Past moves do not tell you future moves.",
                       "yfinance", pdate))
    facts.append(_fact("50-day average price", _money(ind.get("sma_50"), ticker),
                       "Average closing price of the last 50 trading days (about 2.5 months). Shows the recent trend.",
                       "yfinance", pdate))
    facts.append(_fact("200-day average price", _money(ind.get("sma_200"), ticker),
                       "Average closing price of the last 200 trading days (about 10 months).",
                       "yfinance", pdate))

    rsi = num(ind.get("rsi"))
    if rsi is None:
        rsi_val = NOT_AVAILABLE
    elif rsi > 70:
        rsi_val = f"{rsi:.0f} - above 70, a level many traders call overbought"
    elif rsi < 30:
        rsi_val = f"{rsi:.0f} - below 30, a level many traders call oversold"
    else:
        rsi_val = f"{rsi:.0f} - between 30 and 70, the middle range"
    facts.append(_fact("RSI (Relative Strength Index)", rsi_val,
                       "A 0-100 number showing how fast and how far the price moved in the last 14 days.",
                       "yfinance", pdate))

    macd = ind.get("macd_vs_signal")
    facts.append(_fact("MACD", f"MACD line is {macd} its signal line" if macd else NOT_AVAILABLE,
                       "MACD compares a short-term and a longer-term average price. Above its signal line means recent "
                       "price momentum has been picking up; below means it has been slowing.", "yfinance", pdate))
    vol = ind.get("volume_vs_avg")
    facts.append(_fact("Trading volume", f"Latest day's volume was {vol} its 20-day average" if vol else NOT_AVAILABLE,
                       "Volume is the number of shares traded in a day.", "yfinance", pdate))

    # Fundamentals (yfinance, latest annual financials)
    g = num(fv.get("revenue_growth"))
    facts.append(_fact("Revenue growth", f"{_pct(g, signed=True)} vs the previous year" if g is not None else NOT_AVAILABLE,
                       "Revenue is the company's total sales.", "yfinance", fdate))
    om = num(fv.get("operating_margin"))
    facts.append(_fact("Operating margin", _pct(om),
                       f"Of every {cur}100 of sales, about {cur}{om * 100:.0f} was left as profit from the core business "
                       "(before interest and tax)." if om is not None else
                       "Profit from the core business as a share of sales.", "yfinance", fdate))
    roe = num(fv.get("roe"))
    facts.append(_fact("ROE (Return on Equity)", _pct(roe),
                       f"For every {cur}100 of shareholders' money in the business, the company earned about "
                       f"{cur}{roe * 100:.0f} of profit in a year." if roe is not None else
                       "Yearly profit for every rupee of shareholders' money in the business.", "yfinance", fdate))
    de = num(fv.get("debt_to_equity"))
    de_explain = (f"The company has borrowed about {cur}{de:.2f} for every {cur}1 of its own (shareholders') money."
                  if de is not None else "How much the company has borrowed for every rupee of its own money.")
    if f.get("is_bank"):
        de_explain += " For banks, borrowing (including deposits) is part of the business, so D/E is naturally high."
    facts.append(_fact("D/E (Debt-to-Equity)", NOT_AVAILABLE if de is None else f"{de:.2f}", de_explain, "yfinance", fdate))
    pe = num(fv.get("pe_ratio"))
    facts.append(_fact("P/E (Price-to-Earnings)", NOT_AVAILABLE if pe is None else f"{pe:.1f}",
                       (f"Share price divided by yearly profit per share: you pay about {cur}{pe:.1f} for every {cur}1 of "
                        "yearly profit. What counts as high or low differs a lot by sector.") if pe is not None else
                       "Share price divided by yearly profit per share.", "yfinance", fdate))
    mc = num(f.get("market_cap"))
    facts.append(_fact("Market cap", NOT_AVAILABLE if mc is None else f"{cur}{mc / 1e7:,.0f} crore",
                       "Total value of all the company's shares (share price x number of shares). Under "
                       f"{cur}{T.MICRO_CAP_RS / 1e7:,.0f} crore is called micro-cap here.", "yfinance",
                       t.get("latest_data_date")))

    # Market context (yfinance)
    sc, nc = num(m.get("stock_change_5d_pct")), num(m.get("nifty_change_5d_pct"))
    facts.append(_fact("Last 5 trading sessions",
                       f"Stock {_pp(sc)}, Nifty 50 {_pp(nc)}" if sc is not None or nc is not None else NOT_AVAILABLE,
                       "The Nifty 50 is an index of 50 large Indian companies; it shows how the overall market moved.",
                       "yfinance", m.get("as_of") or pdate))

    # News (public news, last 30 days only)
    n, m, b = news_numbers(s)
    if s.get("status") != "ok":
        news_val = NOT_AVAILABLE
    elif not n:
        news_val = f"No news found in the last {T.NEWS_WINDOW_DAYS} days"
    elif m:
        news_val = (f"{news_count_label(s)}: {b.get('positive', 0)} positive, {b.get('neutral', 0)} neutral, "
                    f"{b.get('negative', 0)} negative")
    else:
        news_val = f"{news_count_label(s)}; tone could not be classified (AI model unavailable)"
    if n and s.get("article_dates"):
        news_val += f" (articles dated {s['article_dates']})"
    facts.append(_fact(f"News in the last {T.NEWS_WINDOW_DAYS} days", news_val,
                       "Tone of the headlines (good or bad news for the company), classified by an AI model. "
                       "It describes the news, not the stock.",
                       "public news", s.get("fetched_on")))

    # Data quality: label each price fact's source, hide prices that failed the NSE cross-check.
    # Only the last closing price itself was compared with NSE, and only when that exact date was checked.
    q = t.get("data_quality") or {}
    cross = q.get("cross_check") or {}
    close_src = q.get("close_source") or SRC_YF          # "NSE official close" when yfinance had no close
    if cross.get("checked") and cross.get("match") and price_date_checked(q):
        close_src = f"yfinance, {NSE_MATCH_LABEL} within {T.PRICE_MISMATCH_PCT}%"
    for fact in facts:
        if fact["label"] in PRICE_FACTS:
            nse_day = bool(q.get("close_source"))
            fact["source"] = (close_src if fact["label"] == "Last closing price"
                              else (SRC_NSE_VOLUME if nse_day else SRC_YF_VOLUME) if fact["label"] == "Trading volume"
                              else SRC_COMPUTED + (SRC_NSE_LAST_DAY if nse_day else ""))
            if t.get("status") == "mismatch":
                fact["value"] = dq.MISMATCH_MSG
    return facts


SRC_YF = "yfinance"
SRC_COMPUTED = "computed from yfinance prices"
SRC_YF_VOLUME = "yfinance volume"
SRC_NSE_VOLUME = "NSE official volume"
SRC_NSE_LAST_DAY = " (last day: NSE official close)"
NSE_MATCH_LABEL = "matches NSE official close"


# ── news counts: one set of articles, one number everywhere ─────────────────
def news_numbers(s: dict) -> tuple:
    """(articles, classified, breakdown) for the same set of articles that is listed on screen."""
    s = s or {}
    n = s.get("articles", 0) or 0
    b = s.get("sentiment_breakdown") or {}
    m = sum(b.get(k, 0) or 0 for k in ("positive", "neutral", "negative")) if s.get("classified") else 0
    return n, min(m, n), b


def news_count_label(s: dict) -> str:
    """'8 articles', or '8 articles (6 classified)' when the AI model could not classify them all."""
    n, m, _ = news_numbers(s)
    label = f"{n} article{'' if n == 1 else 's'}"
    return label + (f" ({m} classified)" if n and m < n else "")


def price_date_checked(q: dict) -> bool:
    """True only if the cross-check date equals the date of the price shown."""
    cross = (q or {}).get("cross_check") or {}
    try:
        return (cross.get("date") is not None and q.get("price_date") is not None
                and dq._as_date(cross["date"]) == dq._as_date(q["price_date"]))
    except Exception:
        return False


PRICE_FACTS = {"Last closing price", "12-month price range", "Price change over 12 months", "50-day average price",
               "200-day average price", "RSI (Relative Strength Index)", "MACD", "Trading volume"}


def data_notes(raw: dict) -> list:
    """Data-quality messages shown next to the stock (freshness, NSE mismatch, failed sanity checks)."""
    t, f = raw.get("t") or {}, raw.get("f") or {}
    q = t.get("data_quality") or {}
    notes = []
    fresh = q.get("freshness") or {}
    if fresh.get("note"):
        notes.append(fresh["note"])
    cross = q.get("cross_check") or {}
    if t.get("status") == "mismatch":
        notes.append(f"{dq.MISMATCH_MSG}: yfinance and the NSE official close for {cross.get('date')} differ by "
                     f"{cross.get('diff_pct')}%, so prices are not shown")
    for p in (q.get("sanity") or {}).get("problems", []):
        notes.append(f"Price data not shown ({p})")
    if f.get("ratio_problems"):
        notes.append("Some company ratios looked impossible and are shown as data not available")
    return notes


def build_signals(raw: dict) -> list:
    """Each agent's reading in plain words. 'dir' (+1/0/-1) is internal, used only to find disagreements."""
    f = raw.get("f") or {}
    fv = f.get("raw_values") or {}
    ind = (raw.get("t") or {}).get("indicators") or {}
    s = raw.get("s") or {}
    m = raw.get("m") or {}
    out = []

    def add(agent, text, d=0, kind=None, short_text=None):
        out.append({"agent": agent, "text": text, "dir": d, "kind": kind, "short": short_text})

    roe = num(fv.get("roe"))
    if roe is not None:
        if roe >= 0.15:
            add("Fundamentals", f"Profitability is high: ROE {roe * 100:.1f}%, above the 15% reference used here.", 1, "fund", f"ROE {roe * 100:.1f}%")
        elif roe < 0.08:
            add("Fundamentals", f"Profitability is low: ROE {roe * 100:.1f}%, below 8%.", -1, "fund", f"ROE {roe * 100:.1f}%")
        else:
            add("Fundamentals", f"Profitability is moderate: ROE {roe * 100:.1f}%, between 8% and 15%.", 0, "fund")

    de = num(fv.get("debt_to_equity"))
    if de is not None:
        if f.get("is_bank"):
            add("Fundamentals", f"This is a bank, so borrowing is part of its business; its D/E of {de:.2f} is not compared with the non-bank reference.", 0, "fund")
        elif de < 0.5:
            add("Fundamentals", f"Debt is low for its sector: D/E {de:.2f}, well under the 1.0 reference used for non-bank companies.", 1, "fund", f"D/E {de:.2f}")
        elif de <= NON_BANK_DE_REFERENCE:
            add("Fundamentals", f"Debt is moderate: D/E {de:.2f}, under the 1.0 reference used for non-bank companies.", 0, "fund")
        else:
            add("Fundamentals", f"Debt is high: D/E {de:.2f}, above the 1.0 reference used for non-bank companies.", -1, "fund", f"D/E {de:.2f}")

    g = num(fv.get("revenue_growth"))
    if g is not None:
        if g > 0.05:
            add("Fundamentals", f"Sales are growing: revenue up {g * 100:.1f}% on the previous year.", 1, "fund", f"revenue up {g * 100:.1f}%")
        elif g < 0:
            add("Fundamentals", f"Sales are shrinking: revenue down {abs(g) * 100:.1f}% on the previous year.", -1, "fund", f"revenue down {abs(g) * 100:.1f}%")
        else:
            add("Fundamentals", f"Sales are roughly flat: revenue {g * 100:+.1f}% on the previous year.", 0, "fund")

    om = num(fv.get("operating_margin"))
    if om is not None:
        if om >= 0.15:
            add("Fundamentals", f"Margins are wide: operating margin {om * 100:.1f}%, above 15%.", 1, "fund", f"operating margin {om * 100:.1f}%")
        elif om < 0.08:
            add("Fundamentals", f"Margins are thin: operating margin {om * 100:.1f}%, below 8%.", -1, "fund", f"operating margin {om * 100:.1f}%")
        else:
            add("Fundamentals", f"Margins are moderate: operating margin {om * 100:.1f}%.", 0, "fund")

    pe = num(fv.get("pe_ratio"))
    if pe is not None:
        add("Valuation", f"P/E is {pe:.1f}. Whether that is high or low depends on the sector, so compare it with similar companies.", 0, "valuation")

    # Price trend: state the fact only (where the price is vs its averages), never what "the trend has been"
    price, s200, s50 = num(ind.get("current_price")), num(ind.get("sma_200")), num(ind.get("sma_50"))
    tk = (raw.get("t") or {}).get("ticker") or ".NS"
    if price and s200:
        where = "above" if price > s200 else "below"
        add("Price trend", f"Price is {where} its 200-day average ({_money(s200, tk)}).",
            1 if price > s200 else -1, "price", f"{where} its 200-day average")
    if price and s50:
        add("Price trend", f"Price is {'above' if price > s50 else 'below'} its 50-day average ({_money(s50, tk)}).",
            1 if price > s50 else -1, "short_trend")
    rsi = num(ind.get("rsi"))
    if rsi is not None and (rsi > 70 or rsi < 30):
        add("Price trend", f"RSI is {rsi:.0f}: the price has moved {'up' if rsi > 70 else 'down'} quickly in the last 14 days.", 0, "rsi")

    n, classified, b = news_numbers(s)
    if n and classified:
        pos, neg = b.get("positive", 0), b.get("negative", 0)
        label = news_count_label(s)
        if pos > neg and pos / classified >= 0.5:
            add("News", f"Recent news tone was mostly positive: {pos} positive of {label}.", 1, "news", "mostly positive news")
        elif neg > pos and neg / classified >= 0.5:
            add("News", f"Recent news tone was mostly negative: {neg} negative of {label}.", -1, "news", "mostly negative news")
        else:
            add("News", f"Recent news tone was mixed or neutral: {pos} positive, {neg} negative of {label}.", 0, "news")
    elif n:
        add("News", f"{news_count_label(s)} found; tone could not be classified (AI model unavailable).", 0, "news")
    elif not n and s.get("status") == "ok":
        add("News", f"No news found in the last {T.NEWS_WINDOW_DAYS} days.", 0, "news")

    sc, nc = num(m.get("stock_change_5d_pct")), num(m.get("nifty_change_5d_pct"))
    if sc is not None and nc is not None:
        add("Market", f"Over the last 5 sessions the stock moved {sc:+.2f}% while the Nifty 50 moved {nc:+.2f}%.", 0, "market")
    return out


def find_disagreements(signals: list) -> list:
    """One or two lines when agents point in different directions."""
    def direction(kind):
        ds = [x["dir"] for x in signals if x["kind"] == kind]
        if kind == "fund" and len(ds) < 2:
            return 0, None
        d = _sign(sum(ds))
        evidence = [x["short"] for x in signals if x["kind"] == kind and x["dir"] == d and x["short"]]
        return d, ", ".join(evidence[:2]) or None

    fund, fund_ev = direction("fund")
    price, price_ev = direction("price")
    news, news_ev = direction("news")
    short_t, _ = direction("short_trend")

    lean = {1: "lean positive", -1: "lean negative"}
    tone = {1: "mostly positive", -1: "mostly negative"}
    lines = []
    if fund and price and fund != price:
        lines.append(f"The business numbers {lean[fund]} ({fund_ev}), but the share price is {price_ev}.")
    if news and price and news != price:
        lines.append(f"Recent news has been {tone[news]}, but the share price is {price_ev}.")
    if fund and news and fund != news and len(lines) < 2:
        lines.append(f"The business numbers {lean[fund]} ({fund_ev}), but recent news has been {tone[news]}.")
    if price and short_t and price != short_t and len(lines) < 2:
        lines.append(f"Price is {'above' if price > 0 else 'below'} its 200-day average but "
                     f"{'above' if short_t > 0 else 'below'} its 50-day average.")
    return lines[:2]


def trend_conflicts(raw: dict) -> list:
    """Price position vs the 12-month move: [{"rule", "text"}]. Facts only, no view on what comes next."""
    t = raw.get("t") or {}
    if t.get("status") == "mismatch":          # prices hidden: say nothing built on them
        return []
    ind = t.get("indicators") or {}
    price, s200 = num(ind.get("current_price")), num(ind.get("sma_200"))
    ch, rsi = num(ind.get("change_1y_pct")), num(ind.get("rsi"))
    lim = T.CONFLICT_12M_CHANGE_PCT
    out = []
    if price and s200 and ch is not None:
        if price > s200 and ch < -lim:
            out.append({"rule": "above_200d_but_down_12m",
                        "text": f"Price is above its 200-day average, but it is down {abs(ch):.1f}% over 12 months."})
        elif price < s200 and ch > lim:
            out.append({"rule": "below_200d_but_up_12m",
                        "text": f"Price is below its 200-day average, but it is up {ch:.1f}% over 12 months."})
    if rsi is not None and rsi > 70 and ch is not None and ch < -lim:
        out.append({"rule": "rsi_high_but_down_12m",
                    "text": f"RSI is {rsi:.0f} (above 70), but the price is down {abs(ch):.1f}% over 12 months."})
    return out


TIP_QUESTION = "Who shared this tip with you, and could they gain if you act on it?"
HORIZON_QUESTION = "Is this money you won't need for the next 3-5 years, even if the price falls sharply in between?"


def build_questions(raw: dict, disagreements: list) -> list:
    f = raw.get("f") or {}
    fv = f.get("raw_values") or {}
    s = raw.get("s") or {}
    b = s.get("sentiment_breakdown") or {}
    qs = []

    g, de, pe = num(fv.get("revenue_growth")), num(fv.get("debt_to_equity")), num(fv.get("pe_ratio"))
    if g is not None and g < 0:
        qs.append(f"Revenue fell {abs(g) * 100:.1f}%. What reason does the company give in its latest results or annual report?")
    if de is not None and de > NON_BANK_DE_REFERENCE and not f.get("is_bank"):
        qs.append(f"D/E is {de:.2f}. Why has the company borrowed this much, and when does the debt have to be repaid? (See the annual report.)")
    if disagreements:
        qs.append("The signals point in different directions. As a long-term investor, which matters more to you: the business numbers or the recent price trend?")
    if s.get("classified") and b.get("negative", 0) > b.get("positive", 0):
        qs.append("Read the negative headlines in full. Is the issue a one-time event or something ongoing?")
    if pe is not None:
        industry = f.get("industry") if f.get("industry") not in (None, "Unknown") else "this sector"
        qs.append(f"Is a P/E of {pe:.1f} usual for {industry} companies? Compare it with 2-3 similar companies on the NSE website.")
    missing = [x.replace("_", " ") for x in (f.get("missing_metrics") or [])]
    if missing:
        qs.append(f"Some numbers were not available ({', '.join(missing)}). Can you find them in the annual report or on the NSE/BSE website?")

    picked = qs[:2] + [TIP_QUESTION]
    if len(picked) < 3:
        picked.append(HORIZON_QUESTION)
    return picked[:3]


def build_stock_report(agg: dict, supervision: dict = None) -> dict:
    """Neutral per-stock report (Nifty 100, full analysis). Always works without an LLM.
    The supervisor's rule-based conflicts are used for "Where signals disagree" when available."""
    ticker = agg["ticker"]
    raw = agg.get("raw_metrics") or {}
    f, t, s, m = (raw.get(k) or {} for k in ("f", "t", "s", "m"))
    signals = build_signals(raw)
    if supervision is not None:
        disagreements = [x["text"] for x in supervision.get("conflicts", [])]
    else:
        disagreements = find_disagreements(signals) + [x["text"] for x in trend_conflicts(raw)]
    return {
        "ticker": ticker,
        "universe": "nifty100",
        "name": company_name(agg),
        "sector": f.get("sector") or m.get("sector") or "Unknown",
        "industry": f.get("industry") or "Unknown",
        "data_dates": {
            "prices": t.get("latest_data_date") or "date not reported",
            "financials": f.get("data_as_of") or "date not reported",
            "news": s.get("fetched_on") or "date not reported",
        },
        "data_notes": data_notes(raw),
        "facts": build_facts(ticker, raw),
        "signals": [{"agent": x["agent"], "text": x["text"]} for x in signals],
        "disagreements": disagreements,
        "questions": build_questions(raw, disagreements),
        "news_summary": s.get("summary"),          # LLM-written, already scrubbed in sentiment_model
        "headlines": s.get("headlines") or [],     # quoted source text, shown verbatim
        "news_count": news_count_label(s),
        "missing": f.get("missing_metrics") or [],
    }


OUTSIDE_MSG = "This stock is outside the 100 largest NSE companies we cover"
NOT_FOUND_MSG = "Stock not found on NSE"


def build_outside_report(ticker: str, checks: dict, s: dict, supervision: dict = None) -> dict:
    """Stock on NSE but outside the Nifty 100: no analysis, only checks from NSE official data and lists."""
    s = s or {}
    snap = nse_data.latest_snapshot("nifty100")[1]
    return {
        "ticker": ticker,
        "universe": "nse_other",
        "name": nse_data.company_name_from_lists(ticker) or short(ticker),
        "sector": "Unknown",
        "coverage_note": OUTSIDE_MSG,
        "coverage_detail": (f"Full analysis covers only the Nifty 100 (NSE list dated {snap:%d %b %Y}). For this stock "
                            "the tool can only run the checks below, from NSE official data and NSE lists. "
                            "Fundamentals, market cap and the 5-year history are data not available - outside Nifty 100.")
                           if snap else OUTSIDE_MSG,
        "checks": checks or {},
        "disagreements": [x["text"] for x in (supervision or {}).get("conflicts", [])],
        "data_dates": {"prices": (checks or {}).get("flags", [{}])[0].get("date") or "date not reported",
                       "financials": "data not available - outside Nifty 100",
                       "news": s.get("fetched_on") or "date not reported"},
        "headlines": s.get("headlines") or [],
        "news_count": news_count_label(s),
        "news_summary": s.get("summary"),
    }


def build_not_found_report(ticker: str) -> dict:
    return {"ticker": ticker, "universe": "not_found", "name": short(ticker), "message": NOT_FOUND_MSG,
            "data_dates": {}}


def red_flag_summary(checks: dict) -> dict:
    found, checked, total = checks.get("found", 0), checks.get("checked", 0), checks.get("total", TOTAL_CHECKS)
    headline = f"Red flags found: {found} of {total} checked"
    if checked < total:
        headline = (f"Red flags found: {found} of {checked} checked ({total - checked} of {total} checks could not run: "
                    "data not available)")
    return {**checks, "headline": headline}


def build_tip_report(state: dict, stock: dict) -> dict:
    claims = state.get("tip_claims") or {}
    ticker = state["tickers"][0]
    checks = (state.get("checks") or {}).get(ticker)
    sup = ((state.get("supervisor") or {}).get("per_stock") or {}).get(ticker) or {}
    report = {
        "mode": "tip_check",
        "disclaimer": DISCLAIMER,
        "notice": None,
        "order": [ticker],
        "stocks": {ticker: stock},
        "summary": None,
        "tip": {"claims": describe_claims(claims), "quotes": [p["quote"] for p in claims.get("pressure", [])],
                "extracted_by": "AI model, validated" if claims.get("method") == "llm" else "rules (AI unavailable)"},
        "caveat": NO_FLAGS_CAVEAT,
    }
    if stock.get("universe") == "not_found":
        report["red_flags"] = None
        report["questions"] = tip_questions({})
        return report
    report["red_flags"] = red_flag_summary(checks or {"flags": [], "found": 0, "checked": 0, "total": TOTAL_CHECKS})
    report["claim_vs_evidence"] = [x["text"] for x in sup.get("claim_vs_evidence", [])]
    report["questions"] = tip_questions(checks or {})
    return report


# ── optional LLM summary ────────────────────────────────────────────────────
def _llm_view(report: dict) -> dict:
    return {
        "stock": f"{report['name']} ({report['ticker']})",
        "facts": {x["label"]: x["value"] for x in report["facts"]},
        "signals": [x["text"] for x in report["signals"]],
        "where_signals_disagree": report["disagreements"],
    }


def llm_stock_summary(report: dict):
    template = """### NEUTRAL STOCK SUMMARY
You help a beginner investor in India understand a stock's data. State what the data below shows,
including where the signals disagree.
Write AT MOST 3 bullet points. Each bullet is ONE short factual line (under 20 words) taken from the data.
No paragraph, no introduction, no conclusion.

{rules}

Return STRICT JSON only, no preamble: {{"bullets": ["<fact 1>", "<fact 2>", "<fact 3>"]}}

Data:
{data}
"""
    prompt = PromptTemplate(template=template, input_variables=["rules", "data"])
    try:
        resp = invoke_with_failover(prompt, {"rules": LLM_RULES, "data": json.dumps(_llm_view(report), ensure_ascii=False)},
                                    temperature=0.2)
        return scrub_llm_text(to_bullet_lines(extract_json(resp.content)), context=f"stock_summary:{report['ticker']}")
    except Exception as e:
        logger.error(f"LLM summary failed: {e}. Showing rule-based sections only.")
        return None


# ── node ────────────────────────────────────────────────────────────────────
def _message(text: str, notice=None) -> dict:
    return {"final_analysis": json.dumps({"mode": "message", "message": text, "notice": notice,
                                          "disclaimer": DISCLAIMER}, ensure_ascii=False),
            "aggregated_data": []}


def summarize_results(state: dict) -> dict:
    """Aggregator & report generator: neutral sections for Tip Check / single / compare / portfolio."""
    intent = state.get("intent", "")
    tickers = state.get("tickers", [])
    refused = bool(state.get("advice_refused"))

    if intent == "error_quota":
        return _message("All configured AI providers (Groq / Gemini / OpenAI) are rate-limited or out of quota, and no "
                        "ticker could be recognised from the query. Try again shortly or type the NSE symbol directly "
                        "(e.g. RELIANCE).", refusal_message([]) if refused else None)
    if intent == "error_general":
        return _message(f"System error: {state.get('error', 'Unknown')}", refusal_message([]) if refused else None)
    if intent == "tip_no_stock":
        return _message("No stock name was found in the tip. Paste it again with the stock's name, or type the NSE "
                        "symbol (e.g. RELIANCE).")
    if not tickers:
        if refused:
            return _message("No stock name was found in your question.", refusal_message([]))
        if intent == "unknown":
            return _message("This tool only looks at stock data. Type a company name or NSE symbol, e.g. Reliance.")
        return _message("No stock could be identified from your query. Type a company name or NSE symbol, "
                        "e.g. Reliance or TCS vs Infosys.")

    universe = state.get("universe") or {}
    fundamental = state.get("fundamental_data", {})
    technical = state.get("technical_data", {})
    sentiment = state.get("sentiment_data", {})
    market_context = state.get("context_data", {})
    portfolio = state.get("portfolio_data", {})
    checks = state.get("checks") or {}
    supervision = ((state.get("supervisor") or {}).get("per_stock")) or {}

    aggregation_results, stocks = [], {}
    for ticker in tickers:
        u = universe.get(ticker, "nifty100")
        if u == "not_found":
            stocks[ticker] = build_not_found_report(ticker)
            continue
        if u == "nse_other":
            stocks[ticker] = build_outside_report(ticker, checks.get(ticker), sentiment.get(ticker), supervision.get(ticker))
            continue
        a = {
            "ticker": ticker,
            "analysis_date": (technical.get(ticker) or {}).get("latest_data_date", "Unknown"),
            "raw_metrics": {
                "f": fundamental.get(ticker),
                "t": technical.get(ticker),
                "s": sentiment.get(ticker),
                "m": market_context.get(ticker),
            },
        }
        a["name"] = company_name(a)
        aggregation_results.append(a)
        stocks[ticker] = build_stock_report(a, supervision.get(ticker) if supervision else None)

    aggregated_data = aggregation_results + [{"ticker": t, "universe": universe.get(t)} for t in tickers
                                             if universe.get(t) in ("nse_other", "not_found")]

    if intent == "tip_check":
        report = build_tip_report(state, stocks[tickers[0]])
        return {"final_analysis": json.dumps(report, default=str, ensure_ascii=False), "aggregated_data": aggregated_data}

    names = [stocks[t]["name"] for t in tickers]
    report = {
        "mode": "single",
        "disclaimer": DISCLAIMER,
        "notice": refusal_message(names) if refused else None,
        "order": list(tickers),
        "stocks": stocks,
        "summary": None,
    }
    if intent in ("comparison", "portfolio") and len(tickers) > 1:
        logger.info(f"Building neutral {intent} report for {tickers}")
        if aggregation_results:
            report.update(build_multi_stock_report(intent, aggregation_results, stocks, portfolio))
        else:
            report.update({"mode": intent, "table": [], "column_guide": {}, "differences": [], "summary": None})
        report["outside"] = [t for t in tickers if universe.get(t) in ("nse_other", "not_found")]
    elif stocks[tickers[0]].get("universe") == "nifty100":
        report["summary"] = llm_stock_summary(stocks[tickers[0]])

    return {"final_analysis": json.dumps(report, default=str, ensure_ascii=False), "aggregated_data": aggregated_data}
