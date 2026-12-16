"""EVAL 1 - Price accuracy: yfinance close vs the official NSE bhavcopy close, all Nifty 100 stocks,
last 5 NSE trading days. Reuses scripts/crosscheck_nifty100.check (same rule as the app:
utils/data_quality cross-check, match if within PRICE_MISMATCH_PCT)."""
import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from evals.common import ROOT, log, pct

DAYS = 5


def _load_crosscheck():
    spec = importlib.util.spec_from_file_location("crosscheck_nifty100",
                                                  os.path.join(ROOT, "scripts", "crosscheck_nifty100.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run() -> dict:
    import pandas as pd
    import yfinance as yf
    from config import thresholds as T
    from utils import nse_data

    cc = _load_crosscheck()
    days = sorted(nse_data.ensure_bhavcopies(n=DAYS))[-DAYS:]
    symbols, snap = nse_data.load_symbols("nifty100")
    syms = sorted(symbols)
    log(f"Eval 1: {len(syms)} symbols x {len(days)} days ({days[0]} to {days[-1]})")

    # One yfinance call per stock for the whole window (same call as the cross-check script, wider range)
    hist = {}

    def fetch(sym):
        for attempt in range(3):
            try:
                df = yf.Ticker(sym + ".NS").history(start=days[0] - timedelta(days=7), end=days[-1] + timedelta(days=1),
                                                    auto_adjust=False)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                df.index = df.index.normalize()
                return sym, df
            except Exception as e:
                err = e
                time.sleep(2)
        return sym, err

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        hist = dict(ex.map(fetch, syms))

    def yf_close(ticker, d):
        df = hist.get(ticker.replace(".NS", ""))
        if isinstance(df, Exception):
            return None, f"yfinance error: {df}"
        if df is None or df.empty:
            return None, "yfinance returned no data"
        if pd.Timestamp(d) not in df.index:
            return None, f"yfinance has no row for {d}"
        close = float(df.loc[pd.Timestamp(d), "Close"])
        if close != close:                       # NaN: yfinance has an empty row for that day
            return None, f"yfinance close is empty (NaN) for {d}"
        return close, None

    cc.yf_close = yf_close
    rows = []
    for d in days:
        bhav = pd.read_csv(nse_data._cache_path(d), dtype={"symbol": str, "series": str})
        bhav = bhav[bhav["series"] == "EQ"]
        for s in syms:
            r = cc.check(s, d, bhav)
            r["date"] = f"{d:%Y-%m-%d}"
            rows.append(r)

    app = app_last_close(syms)
    n = len(rows)
    match = sum(r["result"] == "match" for r in rows)
    mism = [r for r in rows if r["result"] == "mismatch"]
    notc = [r for r in rows if r["result"] == "not_checked"]
    checked = match + len(mism)
    diffs = sorted(r["diff_pct"] for r in rows if r["diff_pct"] is not None)
    log(f"Eval 1: {match}/{n} match ({time.time() - t0:.0f}s)")
    return {
        "name": "Price accuracy (yfinance vs NSE bhavcopy close)",
        "status": "done",
        "nifty100_list_date": f"{snap}",
        "days": [f"{d:%Y-%m-%d}" for d in days],
        "tolerance_pct": T.PRICE_MISMATCH_PCT,
        "checks": n,
        "match": match,
        "mismatch": len(mism),
        "not_checked": len(notc),
        "match_rate_all_pct": pct(match, n, 2),
        "match_rate_checked_pct": pct(match, checked, 2),
        "max_diff_pct": diffs[-1] if diffs else None,
        "median_diff_pct": diffs[len(diffs) // 2] if diffs else None,
        "app_last_close": app,
        "mismatches": [{k: r[k] for k in ("date", "symbol", "nse_close", "yf_close", "diff_pct")} for r in mism],
        "not_checked_rows": [{k: r[k] for k in ("date", "symbol", "reason")} for r in notc],
    }


def app_last_close(syms: list) -> dict:
    """What the app shows as the last close: agents.technical_agent.analyze_technicals for every stock."""
    from agents.technical_agent import analyze_technicals
    from utils import nse_data

    last_td = nse_data.last_trading_day()
    with ThreadPoolExecutor(max_workers=6) as ex:
        tech = dict(zip(syms, ex.map(lambda s: analyze_technicals(s + ".NS"), syms)))
    rows = []
    for s, t in tech.items():
        q = t.get("data_quality") or {}
        price = (t.get("indicators") or {}).get("current_price")
        rows.append({"symbol": s, "status": t.get("status"), "shown": price is not None,
                     "price": price, "date": t.get("latest_data_date"),
                     "source": q.get("close_source") or ("yfinance" if price is not None else None),
                     "note": None if price is not None else (t.get("note") or t.get("reason") or t.get("status"))})
    shown = sum(r["shown"] for r in rows)
    on_last = sum(1 for r in rows if r["shown"] and r["date"] == f"{last_td:%d %B %Y}")
    log(f"Eval 1: app shows a last close for {shown}/{len(rows)} stocks ({on_last} dated {last_td})")
    return {"last_nse_day": f"{last_td}", "stocks": len(rows), "close_shown": shown,
            "close_shown_on_last_nse_day": on_last,
            "from_nse_fallback": sum(1 for r in rows if r["source"] == "NSE official close"),
            "not_shown": [r for r in rows if not r["shown"]]}
