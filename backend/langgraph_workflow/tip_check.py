"""Tip Check: claim extraction and deterministic red-flag rules.

Claims: an LLM returns JSON validated by a pydantic model; if the LLM fails or
returns invalid JSON, a regex-only extractor still works. Pressure phrases are
always found by regex (utils/compliance.py); phrases the LLM reports are kept
only if they appear verbatim in the tip.

Red flags (a-g) use real data only. Each result carries the number, its source,
its date and a one-line plain explanation. A check that cannot run says so
("data not available") instead of counting as clear. No verdicts: the output
never calls a tip or stock a scam, safe, fraud, or gives a risk score.
"""
import json
import math
import re
from datetime import date
from typing import List, Optional

import pandas as pd
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field, ValidationError

from config import thresholds as T
from utils import nse_data
from utils.compliance import find_pressure_phrases
from utils.llm_utils import invoke_with_failover, extract_json
from utils.logger import get_logger
from utils.surveillance import surveillance_status

logger = get_logger("tip_check")

OUTSIDE = "data not available - outside Nifty 100"
NOT_AVAILABLE = "data not available"
NSE_UNAVAILABLE = "Not checked (NSE data unavailable)"
SEBI_LINKS = {
    "SEBI intermediary search": "https://www.sebi.gov.in/intermediaries.html",
    "Registered Investment Advisers": "https://www.sebi.gov.in/sebiweb/other/OtherAction.do?doRecognisedFpi=yes&intmId=13",
    "Registered Research Analysts": "https://www.sebi.gov.in/sebiweb/other/OtherAction.do?doRecognisedFpi=yes&intmId=14",
}
SEBI_QUESTION = ("Is the sender SEBI-registered? Check on the SEBI website: "
                 + " · ".join(f"[{k}]({v})" for k, v in SEBI_LINKS.items()))
TIP_QUESTION = "Who shared this tip with you, and could they gain if you act on it?"
TOTAL_CHECKS = 7


# ── 1. Claim extraction ─────────────────────────────────────────────────────
class TipClaims(BaseModel):
    stock_name: Optional[str] = Field(None, max_length=80)
    claimed_return_pct: Optional[float] = Field(None, ge=-100, le=100000)
    target_price: Optional[float] = Field(None, gt=0, lt=10_000_000)
    timeframe_days: Optional[int] = Field(None, gt=0, le=3650)
    timeframe_text: Optional[str] = Field(None, max_length=60)
    pressure_phrases: List[str] = Field(default_factory=list)


_UNIT_DAYS = {"day": 1, "days": 1, "din": 1, "dino": 1, "week": 7, "weeks": 7, "hafte": 7, "hafta": 7,
              "month": 30, "months": 30, "mahine": 30, "mahina": 30, "year": 365, "years": 365, "saal": 365}
_TIMEFRAME = re.compile(r"\b(\d{1,3})\s*(days?|din|dino|weeks?|hafte|hafta|months?|mahine|mahina|years?|saal)\b", re.I)
_TIMEFRAME_WORDS = [(re.compile(r"\b(?:tomorrow|kal|intraday|today|aaj)\b", re.I), 1, "1 day"),
                    (re.compile(r"\b(?:this|is)\s+(?:week|hafte)\b", re.I), 7, "this week"),
                    (re.compile(r"\b(?:this|is)\s+(?:month|mahine)\b", re.I), 30, "this month")]
_RETURN_PCT = re.compile(
    r"(?<!\d)(\d{1,4}(?:\.\d+)?)\s*%\s*(?:returns?|profit|gains?|upside|up|rise|jump|tak|in\s+\d)"
    r"|(?:returns?|profit|gains?|upside|jump|rise)\s*(?:of|:)?\s*(\d{1,4}(?:\.\d+)?)\s*%", re.I)
_MULTIPLE = re.compile(r"(?<![\w.])(\d{1,2}(?:\.\d)?)\s*x\b", re.I)
_DOUBLE = re.compile(r"\b(?:double|doguna|dugna)\b", re.I)
_TRIPLE = re.compile(r"\b(?:triple|tiguna)\b", re.I)
_TARGET = re.compile(r"\b(?:target|tgt|tp)\s*(?:price)?\s*(?:is|hai|of|:|-|=)?\s*(?:rs\.?|₹|inr)?\s*(\d[\d,]*(?:\.\d+)?)", re.I)


def regex_claims(text: str) -> dict:
    """Regex-only extraction (works without any LLM). Stock name is resolved separately."""
    c = {"stock_name": None, "claimed_return_pct": None, "target_price": None,
         "timeframe_days": None, "timeframe_text": None}
    m = _RETURN_PCT.search(text or "")
    if m:
        c["claimed_return_pct"] = float(m.group(1) or m.group(2))
    elif _MULTIPLE.search(text or ""):
        c["claimed_return_pct"] = round((float(_MULTIPLE.search(text).group(1)) - 1) * 100, 1)
    elif _TRIPLE.search(text or ""):
        c["claimed_return_pct"] = 200.0
    elif _DOUBLE.search(text or ""):
        c["claimed_return_pct"] = 100.0
    t = _TARGET.search(text or "")
    if t:
        try:
            c["target_price"] = float(t.group(1).replace(",", ""))
        except ValueError:
            pass
    tf = _TIMEFRAME.search(text or "")
    if tf:
        n, unit = int(tf.group(1)), tf.group(2).lower()
        c["timeframe_days"] = n * _UNIT_DAYS.get(unit, _UNIT_DAYS.get(unit.rstrip("s"), 1))
        c["timeframe_text"] = tf.group(0)
    else:
        for rx, days, label in _TIMEFRAME_WORDS:
            if rx.search(text or ""):
                c["timeframe_days"], c["timeframe_text"] = days, label
                break
    return c


def llm_claims(text: str):
    """LLM extraction validated by TipClaims. Returns a dict, or None on any failure."""
    template = """### TIP CLAIM EXTRACTOR
Extract the claims made in this stock tip. Do not judge the tip. Copy numbers exactly as written.
Return STRICT JSON only, no preamble:
{{"stock_name": "<company or NSE symbol named in the tip, or null>",
  "claimed_return_pct": <number: claimed % gain, e.g. 40 for "40%", 100 for "double", or null>,
  "target_price": <number: claimed target price in rupees, or null>,
  "timeframe_days": <integer: claimed time in days, e.g. 14 for "2 weeks", or null>,
  "timeframe_text": "<the timeframe words as written, or null>",
  "pressure_phrases": ["<urgency or certainty phrases copied exactly from the tip>"]}}

Tip:
{tip}
"""
    try:
        resp = invoke_with_failover(PromptTemplate(template=template, input_variables=["tip"]),
                                    {"tip": text}, temperature=0)
        return TipClaims.model_validate(extract_json(resp.content)).model_dump()
    except (ValidationError, ValueError) as e:
        logger.warning(f"LLM claim JSON failed validation: {e}. Using regex extraction.")
    except Exception as e:
        logger.warning(f"LLM claim extraction failed: {e}. Using regex extraction.")
    return None


def extract_claims(text: str) -> dict:
    """Claims from a (redacted) tip: LLM first, regex fallback; pressure phrases always by regex."""
    rx = regex_claims(text)
    llm = llm_claims(text)
    method = "llm" if llm else "regex"
    claims = dict(rx)
    if llm:
        for k in ("stock_name", "claimed_return_pct", "target_price", "timeframe_days", "timeframe_text"):
            if llm.get(k) is not None:
                claims[k] = llm[k]
    # regex + LLM phrases merged by position: each unique phrase once, no phrase inside a longer one
    claims["pressure"] = find_pressure_phrases(text, extra=(llm or {}).get("pressure_phrases", []))
    claims["method"] = method
    return claims


# ── 2. Red flags ────────────────────────────────────────────────────────────
def _flag(code, name, explain, threshold=None):
    return {"code": code, "name": name, "status": "not_checked", "evidence": NOT_AVAILABLE,
            "source": None, "date": None, "explain": explain, "threshold": threshold, "note": None, "quotes": []}


def _crore(v):
    """Rupees in crore (large) or lakh (under Rs 1 crore): Rs 5,00,000 -> '₹5.00 lakh'."""
    if v >= 1e9:
        return f"₹{v / 1e7:,.0f} crore"
    return f"₹{v / 1e7:,.2f} crore" if v >= 1e7 else f"₹{v / 1e5:,.2f} lakh"


def _shares(v):
    return f"{v:,.0f} shares"


def _nse_activity(ticker, today=None):
    """Price / volume / traded-value numbers from NSE bhavcopies. None if unavailable."""
    try:
        h, days = nse_data.symbol_history(ticker, today=today)
    except Exception as e:
        logger.warning(f"NSE history unavailable for {ticker}: {e}")
        return None
    if h is None or h.empty:
        return None
    h = h[(h["close"] > 0)]
    if h.empty:
        return None
    last = h.iloc[-1]
    out = {"source": nse_data.SOURCE, "date": pd.Timestamp(last["date"]).strftime("%d %b %Y"),
           "series": str(last["series"]), "close": float(last["close"]), "days": len(h)}
    n = T.PRICE_SPIKE_DAYS
    if len(h) > n:
        start = h.iloc[-1 - n]
        out["change_1m"] = float(last["close"] / start["close"] - 1)
        out["change_from"] = (float(start["close"]), pd.Timestamp(start["date"]).strftime("%d %b"))
    if len(h) >= T.VOLUME_LONG_DAYS:
        out["vol_short"] = float(h["volume"].tail(T.VOLUME_SHORT_DAYS).mean())
        out["vol_long"] = float(h["volume"].tail(T.VOLUME_LONG_DAYS).mean())
    if len(h) >= T.TRADED_VALUE_DAYS:
        out["traded_value"] = float(h["traded_value"].tail(T.TRADED_VALUE_DAYS).mean())
    return out


def _yf_activity(t: dict):
    """Fallback for Nifty 100 stocks when NSE bhavcopies are unavailable."""
    a = (t or {}).get("activity") or {}
    if not a:
        return None
    return {"source": "yfinance", "date": (t or {}).get("latest_data_date"),
            "close": ((t or {}).get("indicators") or {}).get("current_price"),
            "change_1m": a.get("change_1m"), "vol_short": a.get("volume_avg_short"),
            "vol_long": a.get("volume_avg_long"), "traded_value": a.get("traded_value_avg")}


def claimed_return(claims: dict, price):
    """Claimed % return: stated directly, or from a target price vs the current price."""
    if claims.get("claimed_return_pct") is not None:
        return float(claims["claimed_return_pct"]), "stated in the tip"
    if claims.get("target_price") and price:
        return round((float(claims["target_price"]) / float(price) - 1) * 100, 1), \
            f"target ₹{claims['target_price']:,.2f} vs last close ₹{float(price):,.2f}"
    return None, None


def history_window(timeframe_days: int):
    """Smallest configured trading-day window at least as long as the claimed timeframe."""
    trading = max(1, math.ceil(timeframe_days * 5 / 7))
    for w in T.HISTORY_WINDOWS:
        if w >= trading:
            return w
    return T.HISTORY_WINDOWS[-1]


def compute_flags(ticker: str, universe: str, raw: dict, claims: dict = None, today: date = None) -> dict:
    """Run the red-flag checks. raw = {"f": fundamental, "t": technical, "s": sentiment} (may be empty).
    claims = extracted tip claims (None outside Tip Check: then the pressure check is skipped)."""
    today = today or date.today()
    f, t, s = (raw.get(k) or {} for k in ("f", "t", "s"))
    nifty = universe == "nifty100"
    act = _nse_activity(ticker, today) or (_yf_activity(t) if nifty else None)
    flags = []

    # (a) price spike
    a = _flag("a", "Price spike", "A sharp rise in a short time is worth understanding before acting on a tip.",
              f"rise over {T.PRICE_SPIKE_DAYS} trading days above {T.PRICE_SPIKE_1M:.0%}")
    if act and act.get("change_1m") is not None:
        ch = act["change_1m"]
        a.update(status="found" if ch > T.PRICE_SPIKE_1M else "not_found", source=act["source"], date=act["date"],
                 evidence=f"Price moved {ch * 100:+.1f}% over the last {T.PRICE_SPIKE_DAYS} trading days"
                          + (f" (₹{act['change_from'][0]:,.2f} on {act['change_from'][1]} to ₹{act['close']:,.2f})"
                             if act.get("change_from") else ""))
    flags.append(a)

    # (b) volume spike
    b = _flag("b", "Volume spike", "Volume is the number of shares traded. A sudden jump means far more people "
                                   "are trading the stock than usual.",
              f"{T.VOLUME_SHORT_DAYS}-day average volume at least {T.VOLUME_SPIKE_RATIO:g}x the 3-month average")
    if act and act.get("vol_short") is not None and act.get("vol_long"):
        ratio = act["vol_short"] / act["vol_long"]
        b.update(status="found" if ratio >= T.VOLUME_SPIKE_RATIO else "not_found", source=act["source"],
                 date=act["date"],
                 evidence=f"Last {T.VOLUME_SHORT_DAYS}-day average volume is {ratio:.1f}x the 3-month average "
                          f"({_shares(act['vol_short'])} vs {_shares(act['vol_long'])} a day)")
    flags.append(b)

    # (c) spike with no recent news
    c = _flag("c", "Spike with no recent news", "When a stock moves sharply and no news explains it, the reason "
                                                "for the move is unclear.",
              f"(a) or (b) found and no news in the last {T.NEWS_WINDOW_DAYS} days")
    spike = [x for x in (a, b) if x["status"] == "found"]
    news_ok = s.get("status") == "ok" and "articles" in s
    if a["status"] == "not_checked" and b["status"] == "not_checked":
        pass
    elif not spike:
        c.update(status="not_found", source=a["source"] or b["source"], date=a["date"] or b["date"],
                 evidence="No price or volume spike, so this check does not apply")
    elif news_ok:
        n = s.get("articles", 0)
        c.update(status="found" if n == 0 else "not_found", source=f"{spike[0]['source']} + public news",
                 date=s.get("fetched_on"),
                 evidence=(f"{' and '.join(x['name'].lower() for x in spike)} found, and no news found in the last "
                           f"{T.NEWS_WINDOW_DAYS} days") if n == 0 else
                          f"{' and '.join(x['name'].lower() for x in spike)} found; {n} news articles in the last "
                          f"{T.NEWS_WINDOW_DAYS} days (read them below)")
    flags.append(c)

    # (d) micro-cap or thinly traded (EITHER)
    d = _flag("d", "Micro-cap or thinly traded",
              "Very small companies and stocks with little daily trading can move a lot on a few trades, and can be "
              "hard to exit.",
              f"market cap under {_crore(T.MICRO_CAP_RS)} (micro-cap) OR average daily traded value under "
              f"{_crore(T.THIN_TRADED_VALUE_RS)}")
    mcap = f.get("market_cap") if nifty else None
    tv = act.get("traded_value") if act else None
    parts, hits = [], []
    if nifty and mcap:
        parts.append(f"Market cap {_crore(mcap)}")
        if mcap < T.MICRO_CAP_RS:
            hits.append("micro-cap")
    else:
        parts.append(f"Market cap: {OUTSIDE if not nifty else NOT_AVAILABLE}")
    if tv is not None:
        parts.append(f"average daily traded value {_crore(tv)} (last {T.TRADED_VALUE_DAYS} trading days)")
        if tv < T.THIN_TRADED_VALUE_RS:
            hits.append("thinly traded")
    if (nifty and mcap) or tv is not None:
        srcs = (["yfinance (market cap)"] if nifty and mcap else []) + ([act["source"] + " (traded value)"] if tv is not None else [])
        d.update(status="found" if hits else "not_found", evidence="; ".join(parts) + (f" - {', '.join(hits)}" if hits else ""),
                 source=" + ".join(srcs), date=act["date"] if act else t.get("latest_data_date"))
    flags.append(d)

    # No NSE bhavcopy data (e.g. NSE archive unreachable on a new server): say so, never guess
    if act is None:
        for x in (a, b, c, d):
            if x["status"] == "not_checked":
                x["evidence"] = NSE_UNAVAILABLE

    # (e) exchange surveillance / SME
    e = _flag("e", "Exchange surveillance or SME listing",
              "NSE puts stocks on ASM / GSM surveillance lists when it sees unusual price or trading patterns. SME "
              "stocks are small companies on a separate platform with lighter listing rules.",
              "on NSE ASM or GSM list, or SME-listed")
    sv = surveillance_status(ticker, bhav_series=(act or {}).get("series"), today=today)
    if sv["checked"]:
        avail = [x for x in sv["lists"] if x["available"]]
        e.update(status="found" if sv["found_on"] else "not_found", source="NSE surveillance / SME lists",
                 date=", ".join(f"{x['name'].split(' ')[0]} list {x['date']}" for x in avail),
                 evidence=("On: " + "; ".join(sv["found_on"])) if sv["found_on"] else
                          "Not on the " + ", ".join(x["name"].split(" ")[0] for x in avail) + " lists checked")
        notes = [x["note"] for x in sv["lists"] if x.get("note") and x["available"]]
        if sv["missing_lists"]:
            notes.append("Not checked (list file not available): " + ", ".join(sv["missing_lists"]))
        e["note"] = "; ".join(notes) or None
    else:
        e["note"] = "NSE ASM / GSM / SME list files not found in data/"
    flags.append(e)

    # (f) claim vs 5-year history (Nifty 100 only)
    fl = _flag("f", "Claim vs 5-year history",
               "Compares the tip's promise with the biggest rise this stock has actually had over a similar period.",
               "claimed return above the stock's biggest rise over the same length of time in the last "
               f"{T.HISTORY_YEARS} years")
    if not nifty:
        fl["evidence"] = OUTSIDE
    elif claims is None:
        fl["evidence"] = "not applicable (no tip)"
    else:
        price = (t.get("indicators") or {}).get("current_price") or (act or {}).get("close")
        ret, how = claimed_return(claims, price)
        hist = (t.get("history") or {}).get("max_rise_by_window") or {}
        if ret is None:
            fl["evidence"] = "The tip makes no return or target claim to compare"
        elif not claims.get("timeframe_days"):
            fl["evidence"] = f"The tip claims {ret:+.0f}% ({how}) but gives no timeframe to compare"
        elif not hist:
            fl["evidence"] = NOT_AVAILABLE
        else:
            w = history_window(int(claims["timeframe_days"]))
            best = hist.get(str(w))
            if best is None:
                fl["evidence"] = f"Less than {T.HISTORY_YEARS} years of price history: {NOT_AVAILABLE}"
            else:
                tf = claims.get("timeframe_text") or f"{claims['timeframe_days']} days"
                fl.update(status="found" if ret > best * 100 else "not_found", source="yfinance (5-year prices)",
                          date=t.get("latest_data_date"),
                          evidence=f"The tip claims {ret:+.0f}% in {tf} ({how}). The biggest rise over any "
                                   f"{w}-trading-day period in the last {(t.get('history') or {}).get('years', T.HISTORY_YEARS)} "
                                   f"years was {best * 100:+.1f}%")
    flags.append(fl)

    # (g) pressure language (Tip Check only)
    if claims is not None:
        g = _flag("g", "Pressure language", "Words that promise certainty or rush you (guaranteed, last chance) are "
                                            "used to stop people from checking first.",
                  f"at least {T.PRESSURE_MIN_PHRASES} urgency or certainty phrase")
        quotes = [p["quote"] for p in claims.get("pressure", [])]
        g.update(status="found" if len(quotes) >= T.PRESSURE_MIN_PHRASES else "not_found", source="the tip text",
                 date="as pasted", quotes=quotes,
                 evidence=(f"{len(quotes)} pressure phrase{'s' if len(quotes) != 1 else ''} found in the tip (quoted below)"
                           if quotes else "No pressure phrases found in the tip"))
        flags.append(g)

    checked = [x for x in flags if x["status"] != "not_checked"]
    found = [x for x in checked if x["status"] == "found"]
    return {"flags": flags, "found": len(found), "checked": len(checked), "total": len(flags),
            "activity_source": (act or {}).get("source"), "nse_series": (act or {}).get("series")}


def tip_questions(flags: dict) -> list:
    """What to check yourself: always the SEBI registration question, plus data-specific ones."""
    by = {x["code"]: x for x in flags.get("flags", [])}
    qs = [SEBI_QUESTION]
    if by.get("c", {}).get("status") == "found" or by.get("a", {}).get("status") == "found":
        qs.append("Has the company announced anything on NSE that explains the move? Check its corporate "
                  "announcements on nseindia.com.")
    if by.get("d", {}).get("status") == "found":
        qs.append("If you needed your money back quickly, would there be enough buyers for your shares?")
    if by.get("e", {}).get("status") == "found":
        qs.append("Why has NSE placed this stock under surveillance? The ASM / GSM pages on nseindia.com explain each stage.")
    qs.append(TIP_QUESTION)
    return qs[:4]


def describe_claims(claims: dict) -> list:
    """'What the tip claims' as neutral lines (built by code, not the LLM)."""
    lines = []
    if claims.get("stock_name"):
        lines.append(f"Stock named: {claims['stock_name']}")
    if claims.get("claimed_return_pct") is not None:
        lines.append(f"Claimed gain: {claims['claimed_return_pct']:+g}%")
    if claims.get("target_price") is not None:
        lines.append(f"Claimed target: ₹{claims['target_price']:,.2f}")
    lines.append(f"Claimed timeframe: {claims['timeframe_text']}" if claims.get("timeframe_text")
                 else "Claimed timeframe: none given")
    p = claims.get("pressure") or []
    lines.append(f"Pressure phrases: {len(p)} found (quoted below)" if p else "Pressure phrases: none found")
    return lines
