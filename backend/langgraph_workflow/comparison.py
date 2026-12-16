"""Compare Stocks and Portfolio modes: side-by-side FACTS only.

No winner, no ranking, no per-holding action. Stocks stay in the order the
user typed them. Ranges are written as "lowest ... highest", never "better/worse".
An LLM may add a plain-language description of the differences; it is scrubbed
for rating / advice words and dropped if it breaks the rules.
"""
import json
import re

from langchain_core.prompts import PromptTemplate

from utils.compliance import LLM_RULES, scrub_llm_text
from utils.llm_utils import invoke_with_failover, extract_json
from utils.logger import get_logger

logger = get_logger("comparison")


# ── helpers ─────────────────────────────────────────────────────────────────
def num(v):
    try:
        f = float(v)
        return None if f != f else f  # NaN check
    except (TypeError, ValueError):
        return None


def short(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "")


def _f(a):
    return (a.get("raw_metrics") or {}).get("f") or {}


def _t(a):
    return ((a.get("raw_metrics") or {}).get("t") or {}).get("indicators") or {}


def _s(a):
    return (a.get("raw_metrics") or {}).get("s") or {}


def company_name(a) -> str:
    return (_f(a).get("metrics") or {}).get("long_name") or a["ticker"]


def _pct(v):
    v = num(v)
    return None if v is None else round(v * 100, 1)


# Columns of the fact table, with a plain explanation for beginners.
COLUMN_GUIDE = {
    "Price": "Last closing price of one share.",
    "12m change %": "How much the price moved over the last 12 months.",
    "P/E": "Price ÷ yearly profit per share. What is normal differs by sector.",
    "ROE %": "Yearly profit for every ₹100 of shareholders' money.",
    "Rev. growth %": "Change in total sales vs the previous year.",
    "Op. margin %": "Profit from the core business per ₹100 of sales.",
    "D/E": "Money borrowed for every ₹1 of the company's own money (naturally high for banks).",
    "RSI": "0-100 measure of how fast the price moved in the last 14 days (above 70 / below 30 are often watched levels).",
    "vs 200-day avg": "Whether the price is above or below its average of the last 200 trading days (a fact about where the price is, not a forecast).",
    "News +/=/-": "Count of positive / neutral / negative recent headlines (web search; check dates).",
    "YTD %": "Price change since 1 January this year.",
}


def news_cell(s: dict):
    """'5/2/1', or '4/1/1 of 8' when the AI model classified only some of the same articles."""
    n = s.get("articles", 0) or 0
    b = s.get("sentiment_breakdown") or {}
    if not (n and s.get("classified")):
        return None
    pos, neu, neg = (b.get(k, 0) or 0 for k in ("positive", "neutral", "negative"))
    return f"{pos}/{neu}/{neg}" + (f" of {n}" if pos + neu + neg < n else "")


def fact_row(a: dict, mode: str, holdings: dict = None) -> dict:
    f = _f(a)
    fv = f.get("raw_values") or {}
    ind = _t(a)
    s = _s(a)
    b = s.get("sentiment_breakdown") or {}
    price, s200 = num(ind.get("current_price")), num(ind.get("sma_200"))
    row = {
        "Stock": short(a["ticker"]),
        "Company": company_name(a),
        "Sector": f.get("sector") or "Unknown",
        "Price": price,
        "12m change %": num(ind.get("change_1y_pct")),
    }
    if mode == "portfolio":
        row["YTD %"] = _pct((holdings or {}).get(a["ticker"], {}).get("ytd_return"))
    row.update({
        "P/E": None if num(fv.get("pe_ratio")) is None else round(num(fv["pe_ratio"]), 1),
        "ROE %": _pct(fv.get("roe")),
        "Rev. growth %": _pct(fv.get("revenue_growth")),
        "Op. margin %": _pct(fv.get("operating_margin")),
        "D/E": None if num(fv.get("debt_to_equity")) is None else round(num(fv["debt_to_equity"]), 2),
        "RSI": None if num(ind.get("rsi")) is None else round(num(ind["rsi"])),
        "vs 200-day avg": ("above" if price > s200 else "below") if price and s200 else None,
        "News +/=/-": news_cell(s),
    })
    return row


def difference_lines(rows: list) -> list:
    """Neutral 'lowest to highest' ranges for each numeric column with 2+ values."""
    lines = []
    for col, label in [("P/E", "P/E"), ("ROE %", "ROE"), ("Rev. growth %", "Revenue growth"),
                       ("Op. margin %", "Operating margin"), ("D/E", "Debt-to-equity"),
                       ("12m change %", "12-month price change")]:
        vals = [(r[col], r["Stock"]) for r in rows if r.get(col) is not None]
        if len(vals) < 2:
            continue
        lo, hi = min(vals), max(vals)
        unit = "%" if col.endswith("%") else ""
        if lo[0] == hi[0]:
            lines.append(f"{label} is the same for all ({lo[0]}{unit}).")
        else:
            lines.append(f"{label} ranges from {lo[0]}{unit} ({lo[1]}) to {hi[0]}{unit} ({hi[1]}).")
    above = [r["Stock"] for r in rows if r.get("vs 200-day avg") == "above"]
    below = [r["Stock"] for r in rows if r.get("vs 200-day avg") == "below"]
    if above and below:
        lines.append(f"Price is above its 200-day average for {', '.join(above)} and below it for {', '.join(below)}.")
    missing = [r["Stock"] for r in rows if all(r.get(c) is None for c in ("P/E", "ROE %", "Rev. growth %", "Op. margin %", "D/E"))]
    if missing:
        lines.append(f"Company financials were not available for {', '.join(missing)}.")
    return lines


def concentration_facts(rows: list, portfolio: dict) -> dict:
    """Portfolio facts: sector concentration (by number of holdings), equal-weight YTD and volatility."""
    pm = (portfolio or {}).get("metrics") or {}
    n = len(rows)
    counts = {}
    for r in rows:
        counts[r["Sector"]] = counts.get(r["Sector"], 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    lines = [f"{n} holdings, counted equally (this tool does not know how many shares of each you own)."]
    for sector, c in ordered:
        lines.append(f"{c} of {n} holdings ({c / n * 100:.0f}%) are in {sector}.")
    lines.append(f"The holdings span {len(counts)} sector{'s' if len(counts) != 1 else ''}.")
    if ordered and ordered[0][1] / n > 0.5:
        lines.append(f"More than half of the holdings are in one sector ({ordered[0][0]}).")

    ytd, vol = num(pm.get("return_ytd")), num(pm.get("volatility"))
    if ytd is not None:
        lines.append(f"Year-to-date price change of the holdings, equal-weight: {ytd * 100:+.1f}%.")
    if vol is not None:
        lines.append(f"Annualised volatility, equal-weight: {vol * 100:.1f}% "
                     "(how much the combined value swung day to day, scaled to a year; higher means bigger ups and downs).")
    ytds = [(r["YTD %"], r["Stock"]) for r in rows if r.get("YTD %") is not None]
    if len(ytds) >= 2:
        lo, hi = min(ytds), max(ytds)
        lines.append(f"Year-to-date change of individual holdings ranges from {lo[0]:+.1f}% ({lo[1]}) to {hi[0]:+.1f}% ({hi[1]}).")

    return {
        "lines": lines,
        "sector_counts": dict(ordered),
        "return_ytd": ytd,
        "volatility": vol,
        "weighting": "equal",
        "data_date": (portfolio or {}).get("as_of"),
    }


# ── LLM description (optional) ──────────────────────────────────────────────
MAX_SUMMARY_BULLETS = 3


def to_bullet_lines(parsed: dict, limit: int = MAX_SUMMARY_BULLETS):
    """Turn the model's JSON into at most `limit` markdown bullet lines ("- fact"), or None.

    Accepts {"bullets": [...]} (asked for) or a {"summary": "..."} string (split into lines /
    sentences), so a model that ignores the format still cannot produce a paragraph.
    """
    items = parsed.get("bullets") if isinstance(parsed, dict) else None
    if not isinstance(items, list):
        text = parsed.get("summary") if isinstance(parsed, dict) else None
        if not isinstance(text, str):
            return None
        items = re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9])", text)
    lines = []
    for item in items:
        if not isinstance(item, str):
            continue
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", item).strip()
        if item:
            lines.append(f"- {item}")
        if len(lines) == limit:
            break
    return "\n".join(lines) or None


def llm_describe(intent: str, rows: list, facts: list):
    task = ("State how these stocks differ" if intent == "comparison"
            else "State what this set of holdings looks like (sectors, spread of numbers)")
    template = """### NEUTRAL MULTI-STOCK SUMMARY
You help a beginner investor in India read a table of stock data. {task}.
Write AT MOST 3 bullet points. Each bullet is ONE short factual line (under 20 words) taken from the data.
No paragraph, no introduction, no conclusion.
Do NOT say which stock is better, stronger, weaker or preferable. Do not rank them.

{rules}

Return STRICT JSON only, no preamble: {{"bullets": ["<fact 1>", "<fact 2>", "<fact 3>"]}}

Data:
{data}
"""
    prompt = PromptTemplate(template=template, input_variables=["task", "rules", "data"])
    try:
        resp = invoke_with_failover(prompt, {"task": task, "rules": LLM_RULES,
                                             "data": json.dumps({"table": rows, "facts": facts}, default=str, ensure_ascii=False)},
                                    temperature=0.2)
        text = to_bullet_lines(extract_json(resp.content))
        return scrub_llm_text(text, context=f"{intent}_summary")
    except Exception as e:
        logger.error(f"LLM {intent} description failed: {e}. Using rule-based facts only.")
        return None


def build_multi_stock_report(intent: str, aggregation_results: list, stocks: dict, portfolio: dict) -> dict:
    """Return the extra keys for a compare / portfolio report (input order kept, no winner)."""
    holdings = (portfolio or {}).get("holdings") or {}
    rows = [fact_row(a, intent, holdings) for a in aggregation_results]
    out = {
        "mode": intent,
        "table": rows,
        "column_guide": {k: v for k, v in COLUMN_GUIDE.items() if any(k in r for r in rows)},
        "differences": difference_lines(rows),
    }
    if intent == "portfolio":
        out["portfolio"] = concentration_facts(rows, portfolio)
        facts = out["portfolio"]["lines"] + out["differences"]
    else:
        facts = out["differences"]
    out["summary"] = llm_describe(intent, rows, facts)
    return out
