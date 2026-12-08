"""Cross-check yfinance closes against the official NSE bhavcopy for every Nifty 100 stock.

    python scripts/crosscheck_nifty100.py [YYYY-MM-DD]

Uses the same rule as the technical agent (utils/data_quality.cross_check_close):
yfinance unadjusted Close vs NSE bhavcopy ClsPric on the last NSE trading day
(or the date given), match if the difference is within PRICE_MISMATCH_PCT.
Writes a CSV report to logs/crosscheck_nifty100_<date>.csv and prints a summary.
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from config import thresholds as T  # noqa: E402
from utils import nse_data  # noqa: E402
from utils.logger import LOG_DIR  # noqa: E402


def yf_close(ticker: str, d: date):
    """(close, reason). Same call as agents/technical_agent.py, narrowed to a short window."""
    try:
        df = yf.Ticker(ticker).history(start=d - timedelta(days=7), end=d + timedelta(days=1), auto_adjust=False)
    except Exception as e:
        return None, f"yfinance error: {e}"
    if df.empty:
        return None, "yfinance returned no data"
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    if pd.Timestamp(d) not in df.index:
        return None, f"yfinance has no row for {d} (latest {df.index[-1].date()})"
    return float(df.loc[pd.Timestamp(d), "Close"]), None


def check(sym: str, d: date, bhav: pd.DataFrame):
    ticker = sym + ".NS"
    rows = bhav[(bhav["symbol"] == sym)]
    nse = float(rows["close"].iloc[0]) if not rows.empty else None
    series = rows["series"].iloc[0] if not rows.empty else ""
    yfc, why = yf_close(ticker, d)
    out = {"symbol": sym, "series": series, "nse_close": nse, "yf_close": yfc, "diff_pct": None,
           "result": "", "reason": ""}
    if nse is None:
        out.update(result="not_checked", reason="symbol not in NSE bhavcopy for this date")
    elif yfc is None:
        out.update(result="not_checked", reason=why)
    else:
        diff = abs(yfc - nse) / nse * 100
        out["diff_pct"] = round(diff, 4)
        if diff <= T.PRICE_MISMATCH_PCT:
            out["result"] = "match"
        else:
            out.update(result="mismatch", reason=f"close differs by {diff:.2f}% (> {T.PRICE_MISMATCH_PCT}%)")
    return out


def main():
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else nse_data.last_trading_day()
    symbols, snap = nse_data.load_symbols("nifty100")
    bhav = pd.read_csv(nse_data._cache_path(d), dtype={"symbol": str, "series": str})
    bhav = bhav[bhav["series"] == "EQ"]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda s: check(s, d, bhav), sorted(symbols)))
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"crosscheck_nifty100_{d:%Y-%m-%d}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    n = len(results)
    m = sum(r["result"] == "match" for r in results)
    mm = [r for r in results if r["result"] == "mismatch"]
    nc = [r for r in results if r["result"] == "not_checked"]
    print(f"Nifty 100 list dated {snap}, {n} symbols; NSE trading day {d}; {time.time() - t0:.0f}s")
    print(f"match (within {T.PRICE_MISMATCH_PCT}%): {m}/{n} = {m / n * 100:.1f}%")
    print(f"mismatch: {len(mm)}   not checked: {len(nc)}")
    for r in mm + nc:
        print(f"  {r['symbol']:<12} {r['result']:<12} nse={r['nse_close']} yf={r['yf_close']} {r['reason']}")
    diffs = [r["diff_pct"] for r in results if r["diff_pct"] is not None]
    if diffs:
        print(f"max diff among checked: {max(diffs):.4f}%   report: {path}")


if __name__ == "__main__":
    main()
