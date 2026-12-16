"""Data-quality checks used by every agent.

a. Freshness:  the latest price date must equal the last NSE trading day (the
               latest date with a published NSE bhavcopy: handles weekends and
               holidays). Otherwise: "Data may be outdated (last update <date>)".
b. Cross-check: yfinance close vs the official NSE bhavcopy close for the same
               date. A difference above PRICE_MISMATCH_PCT hides the price
               ("Data mismatch with NSE") and is logged to logs/data_quality.log.
c. Sanity:     price <= 0, zero volume, missing trading days, impossible ratios
               -> "data not available" (the value is never shown).
"""
import json
import os
from datetime import date, datetime

from config import thresholds as T
from utils.logger import LOG_DIR, get_logger

logger = get_logger("data_quality")
DQ_LOG = "data_quality.log"
MISMATCH_MSG = "Data mismatch with NSE"
NOT_AVAILABLE = "data not available"


def log_event(event: str, **fields):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, DQ_LOG), "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), "event": event, **fields},
                               default=str) + "\n")
    except Exception as e:
        logger.error(f"Could not write {DQ_LOG}: {e}")


def _as_date(d):
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.fromisoformat(str(d)[:10]).date()


# ── a. freshness ────────────────────────────────────────────────────────────
def check_freshness(latest_price_date, last_trading_day) -> dict:
    lp, lt = _as_date(latest_price_date), _as_date(last_trading_day)
    if lp is None:
        return {"fresh": False, "checked": False, "note": "Data may be outdated (last update unknown)"}
    if lt is None:
        return {"fresh": None, "checked": False, "note": None}  # NSE calendar unavailable: cannot judge
    if lp >= lt:
        return {"fresh": True, "checked": True, "note": None}
    return {"fresh": False, "checked": True, "note": f"Data may be outdated (last update {lp:%d %b %Y})"}


def nse_last_trading_day():
    """Last NSE trading day with a published bhavcopy, or None if the NSE calendar is unavailable."""
    from utils import nse_data  # local import: nse_data is heavier and only needed here
    try:
        days = nse_data.ensure_bhavcopies()
    except Exception as e:
        logger.warning(f"NSE calendar unavailable: {e}")
        return None
    return days[0] if days else None


def cut_to_nse_day(df, last_td=None):
    """Drop price rows dated after the last NSE trading day with a published bhavcopy.

    yfinance shows today's (intraday / unconfirmed) row before NSE publishes the official
    close. Every price shown or used in a check must come from a day NSE has published.
    last_td: pass it if already known; otherwise it is looked up. If the NSE calendar is
    unavailable, the frame is returned unchanged (and no price is labelled as NSE-checked)."""
    if df is None or getattr(df, "empty", True):
        return df
    if last_td is None:
        last_td = nse_last_trading_day()
    if last_td is None:
        return df
    idx = df.index.tz_localize(None) if getattr(df.index, "tz", None) is not None else df.index
    import pandas as pd
    return df[idx.normalize() <= pd.Timestamp(_as_date(last_td))]


NSE_CLOSE_LABEL = "NSE official close"


def fill_last_close_from_nse(df, last_td, bar, prev_td=None):
    """If yfinance has no close for the last NSE trading day (row missing or empty), use the NSE bhavcopy
    close (and volume) for that day. Returns (df, filled). Never invents a price: needs the bhavcopy row.
    Only when yfinance is missing just that one day (it has prev_td, the trading day before): a feed that is
    several days behind is left alone, so the 'Data may be outdated' warning still shows."""
    import pandas as pd
    if df is None or getattr(df, "empty", True) or last_td is None or not bar or not bar.get("close"):
        return df, False
    ts = pd.Timestamp(_as_date(last_td))
    if ts in df.index and pd.notna(df.loc[ts, "Close"]):
        return df, False
    if prev_td is not None:
        pts = pd.Timestamp(_as_date(prev_td))
        if pts not in df.index or pd.isna(df.loc[pts, "Close"]):
            return df, False
    df = df.copy()
    prev = df[df["Close"].notna()]
    ratio = 1.0
    if not prev.empty and "Adj Close" in df and pd.notna(prev["Adj Close"].iloc[-1]) and prev["Close"].iloc[-1]:
        ratio = float(prev["Adj Close"].iloc[-1] / prev["Close"].iloc[-1])
    row = {c: float("nan") for c in df.columns}
    row.update({"Close": bar["close"], "Open": bar["close"], "High": bar["close"], "Low": bar["close"]})
    if "Adj Close" in df:
        row["Adj Close"] = bar["close"] * ratio
    if "Volume" in df:
        row["Volume"] = bar.get("volume") if bar.get("volume") is not None else float("nan")
    for c in ("Dividends", "Stock Splits", "Capital Gains"):
        if c in df:
            row[c] = 0.0
    if ts in df.index:
        for c, v in row.items():
            df.loc[ts, c] = v
    else:
        df.loc[ts] = [row[c] for c in df.columns]
        df = df.sort_index()
    log_event("close_from_nse", date=_as_date(last_td), nse_close=bar["close"])
    return df, True


# ── b. cross-check vs NSE ───────────────────────────────────────────────────
def cross_check_close(ticker: str, on_date, yf_close, nse_close) -> dict:
    d = _as_date(on_date)
    if yf_close is None or nse_close is None or not nse_close:
        return {"checked": False, "match": None, "diff_pct": None, "date": d, "nse_close": nse_close}
    diff = abs(float(yf_close) - float(nse_close)) / float(nse_close) * 100
    match = diff <= T.PRICE_MISMATCH_PCT
    if not match:
        log_event("price_mismatch", ticker=ticker, date=d, yfinance_close=yf_close, nse_close=nse_close,
                  diff_pct=round(diff, 3), threshold_pct=T.PRICE_MISMATCH_PCT)
    return {"checked": True, "match": match, "diff_pct": round(diff, 3), "date": d, "nse_close": nse_close}


# ── c. sanity ───────────────────────────────────────────────────────────────
def check_price_sanity(closes, volumes, price_dates=None, trading_days=None, ticker: str = "") -> dict:
    """Return {"ok": bool, "problems": [...]} for a price series (oldest first)."""
    problems = []
    closes = list(closes or [])
    volumes = list(volumes or [])
    if not closes:
        problems.append("no prices")
    elif closes[-1] is None or closes[-1] <= 0:
        problems.append("latest price is zero or negative")
    elif any(c is not None and c <= 0 for c in closes[-T.VOLUME_LONG_DAYS:]):
        problems.append("zero or negative prices in recent history")
    if volumes and (volumes[-1] is None or volumes[-1] <= 0):
        problems.append("zero volume on the latest day")
    if price_dates is not None and trading_days:
        have = {_as_date(x) for x in price_dates}
        window = [_as_date(x) for x in trading_days if _as_date(x) >= min(have)] if have else []
        missing = [x for x in window if x not in have]
        if len(missing) > T.MAX_MISSING_DAYS:
            problems.append(f"{len(missing)} NSE trading days missing from the price history")
    if problems:
        log_event("price_sanity_failed", ticker=ticker, problems=problems)
    return {"ok": not problems, "problems": problems}


def clean_ratios(values: dict, ticker: str = "") -> tuple:
    """Replace impossible ratio values with None. Returns (cleaned_values, problems)."""
    cleaned, problems = dict(values or {}), []
    for key, (lo, hi) in T.RATIO_BOUNDS.items():
        v = cleaned.get(key)
        if v is None:
            continue
        bad = v <= lo if key == "pe_ratio" else v < lo
        if bad or v > hi:
            problems.append(f"{key}={v} outside {lo}..{hi}")
            cleaned[key] = None
    if problems:
        log_event("ratio_sanity_failed", ticker=ticker, problems=problems)
    return cleaned, problems
