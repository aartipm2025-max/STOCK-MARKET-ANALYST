"""NSE official data from the public archive (nsearchives.nseindia.com).

- Dated snapshots in data/: nifty100_<date>.csv, nse_equity_list_<date>.csv,
  nse_sme_<date>.csv (downloaded by scripts/refresh_nse_data.py) and the
  surveillance lists nse_asm_<date>.csv / nse_gsm_<date>.csv (downloaded
  manually from nseindia.com). The <date> in the file name is the download date
  shown on screen.
- Daily bhavcopies (official end-of-day prices for every NSE stock, including
  SME series SM/ST) cached in data/cache/bhavcopy/ (gitignored). The last
  ~65 trading days are downloaded once, then one new file per day.
- The last NSE trading day = the latest date that has a published bhavcopy.
  This handles weekends and NSE holidays without needing a holiday calendar.
"""
import csv
import glob
import io
import json
import os
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd
import requests

from config import thresholds as T
from utils.logger import get_logger

logger = get_logger("nse_data")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache", "bhavcopy")

ARCHIVE = "https://nsearchives.nseindia.com"
URLS = {
    "nifty100": f"{ARCHIVE}/content/indices/ind_nifty100list.csv",
    "nse_equity_list": f"{ARCHIVE}/content/equities/EQUITY_L.csv",
    "nse_sme": f"{ARCHIVE}/emerge/corporates/content/SME_EQUITY_L.csv",
}
BHAV_URL = ARCHIVE + "/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36", "Accept": "*/*"}
EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "ST", "SZ"}
SME_SERIES = {"SM", "ST", "SZ"}
SOURCE = "NSE official (bhavcopy)"

_lock = threading.Lock()


# ── dated snapshots ─────────────────────────────────────────────────────────
def latest_snapshot(prefix: str):
    """Return (path, date) of the newest data/<prefix>_YYYY-MM-DD.csv, or (None, None)."""
    best = (None, None)
    for path in glob.glob(os.path.join(DATA_DIR, f"{prefix}_*.csv")):
        m = re.search(r"_(\d{4}-\d{2}-\d{2})\.csv$", path)
        if m:
            d = datetime.strptime(m.group(1), "%Y-%m-%d").date()
            if best[1] is None or d > best[1]:
                best = (path, d)
    return best


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def _symbol_col(row: dict):
    return next((k for k in row if "SYMBOL" in k.upper()), None)


_symbols_cache = {}


def load_symbols(prefix: str):
    """Return ({symbol: name}, snapshot_date) for a snapshot, or ({}, None) if missing."""
    path, d = latest_snapshot(prefix)
    if not path:
        return {}, None
    key = (path, os.path.getmtime(path))
    if key not in _symbols_cache:
        _symbols_cache[key] = _parse_symbols(path)
    return _symbols_cache[key], d


def _parse_symbols(path):
    rows = _read_csv(path)
    if not rows:
        return {}
    sc = _symbol_col(rows[0])
    nc = next((k for k in rows[0] if "NAME" in k.upper() or "COMPANY" in k.upper()), None)
    if not sc:
        logger.error(f"No SYMBOL column in {path}")
        return {}
    return {r[sc].upper(): (r.get(nc) or r[sc]) for r in rows if r.get(sc)}


def symbol_of(ticker: str) -> str:
    return ticker.upper().replace(".NS", "")


def universe_of(ticker: str) -> str:
    """'nifty100' (full analysis), 'nse_other' (NSE checks only) or 'not_found'."""
    if not ticker.upper().endswith(".NS"):
        return "not_found"
    sym = symbol_of(ticker)
    if sym in load_symbols("nifty100")[0]:
        return "nifty100"
    if sym in load_symbols("nse_equity_list")[0] or sym in load_symbols("nse_sme")[0]:
        return "nse_other"
    return "not_found"


def company_name_from_lists(ticker: str):
    sym = symbol_of(ticker)
    for prefix in ("nifty100", "nse_equity_list", "nse_sme"):
        name = load_symbols(prefix)[0].get(sym)
        if name:
            return name
    return None


def download_snapshot(prefix: str, today: date = None) -> str:
    """Download one public-archive list to data/<prefix>_<today>.csv."""
    today = today or date.today()
    r = requests.get(URLS[prefix], headers=HEADERS, timeout=30)
    r.raise_for_status()
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{prefix}_{today:%Y-%m-%d}.csv")
    with open(path, "wb") as f:
        f.write(r.content)
    return path


# ── bhavcopy cache ──────────────────────────────────────────────────────────
def _cache_path(d: date) -> str:
    return os.path.join(CACHE_DIR, f"{d:%Y-%m-%d}.csv")


def _missing_path() -> str:
    return os.path.join(CACHE_DIR, "no_bhavcopy_dates.json")


def _load_missing() -> set:
    try:
        with open(_missing_path(), encoding="utf-8") as f:
            return set(json.load(f))
    except Exception:
        return set()


def _save_missing(missing: set):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(_missing_path(), "w", encoding="utf-8") as f:
        json.dump(sorted(missing), f)


def fetch_bhavcopy(d: date):
    """Download and cache one day's bhavcopy (equity + SME series only).
    Returns True if available, False if NSE has none for that date (holiday / not yet published),
    None on a network error."""
    if os.path.exists(_cache_path(d)):
        return True
    try:
        r = requests.get(BHAV_URL.format(ymd=f"{d:%Y%m%d}"), headers=HEADERS, timeout=30)
    except Exception as e:
        logger.warning(f"Bhavcopy download failed for {d}: {e}")
        return None
    if r.status_code == 404:
        return False
    if r.status_code != 200:
        logger.warning(f"Bhavcopy HTTP {r.status_code} for {d}")
        return None
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        rows = csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8"))
        out = [(row["TckrSymb"], row["SctySrs"], row["ClsPric"], row["TtlTradgVol"], row["TtlTrfVal"])
               for row in rows if row.get("SctySrs") in EQUITY_SERIES]
    except Exception as e:
        logger.error(f"Could not parse bhavcopy for {d}: {e}")
        return None
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = _cache_path(d) + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "series", "close", "volume", "traded_value"])
        w.writerows(out)
    os.replace(tmp, _cache_path(d))
    return True


LOCK_WAIT_S = 20          # a query waits at most this long for another thread's download
RETRY_AFTER_S = 15 * 60   # after NSE could not be reached, use the cache only for this long
_last_failure = [0.0]


def _candidates(n, today, missing):
    # Walk back over weekdays; cached / known-missing days need no request.
    span = int(n * 1.6) + 15
    days = [today - timedelta(days=i) for i in range(span)]
    return [c for c in days if c.weekday() < 5 and f"{c:%Y-%m-%d}" not in missing]


def _cached(candidates, n):
    return sorted((c for c in candidates if os.path.exists(_cache_path(c))), reverse=True)[:n]


def ensure_bhavcopies(n: int = T.BHAVCOPY_DAYS, today: date = None) -> list:
    """Make sure the last n trading days of bhavcopies are cached. Returns their dates, newest first.

    Never blocks a query for long and never raises on network problems:
    - if another thread is downloading (e.g. the first-run warm-up on a new server), wait at most
      LOCK_WAIT_S, then use whatever is cached;
    - a few days are probed first; if NSE cannot be reached, nothing more is requested for
      RETRY_AFTER_S and the cache (possibly empty) is used. Checks without data say so."""
    import time
    today = today or date.today()
    if not _lock.acquire(timeout=LOCK_WAIT_S):
        return _cached(_candidates(n, today, _load_missing()), n)
    try:
        missing = _load_missing()
        candidates = _candidates(n, today, missing)
        todo = [c for c in candidates if not os.path.exists(_cache_path(c))]
        if todo and time.time() - _last_failure[0] > RETRY_AFTER_S:
            results = {}
            probe, rest = todo[:4], todo[4:]
            with ThreadPoolExecutor(max_workers=4) as ex:
                results.update(zip(probe, ex.map(fetch_bhavcopy, probe)))
                if all(v is None for v in results.values()):
                    _last_failure[0] = time.time()
                    logger.warning("NSE archive unreachable: using cached bhavcopies only")
                elif rest:
                    results.update(zip(rest, ex.map(fetch_bhavcopy, rest)))
            for c, ok in results.items():
                # A missing file for a date at least 2 days old is a holiday: remember it.
                if ok is False and (today - c).days >= 2:
                    missing.add(f"{c:%Y-%m-%d}")
            _save_missing(missing)
        return _cached(candidates, n)
    finally:
        _lock.release()


def last_trading_day(today: date = None):
    days = ensure_bhavcopies(today=today)
    return days[0] if days else None


_hist_cache = {}


def bhavcopy_frame(days: list) -> pd.DataFrame:
    """All cached bhavcopy rows for the given dates: columns date, symbol, series, close, volume, traded_value."""
    key = tuple(days)
    if key in _hist_cache:
        return _hist_cache[key]
    frames = []
    for d in days:
        try:
            df = pd.read_csv(_cache_path(d), dtype={"symbol": str, "series": str})
            df["date"] = pd.Timestamp(d)
            frames.append(df)
        except Exception as e:
            logger.error(f"Could not read cached bhavcopy {d}: {e}")
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["symbol", "series", "close", "volume", "traded_value", "date"])
    _hist_cache.clear()
    _hist_cache[key] = out
    return out


def symbol_history(ticker: str, today: date = None):
    """Official NSE daily history for one stock (oldest first), plus the trading-day list.
    Returns (DataFrame[date, series, close, volume, traded_value], trading_days_newest_first)."""
    days = ensure_bhavcopies(today=today)
    if not days:
        return pd.DataFrame(), []
    df = bhavcopy_frame(days)
    h = df[df["symbol"] == symbol_of(ticker)].sort_values("date").reset_index(drop=True)
    return h, days


def nse_bar_on(ticker: str, d: date):
    """Official NSE close and volume for a stock on a date: {"close", "volume"}, or None."""
    if not os.path.exists(_cache_path(d)):
        if not fetch_bhavcopy(d):
            return None
    try:
        df = pd.read_csv(_cache_path(d), dtype={"symbol": str, "series": str})
        row = df[df["symbol"] == symbol_of(ticker)]
        if row.empty:
            return None
        eq = row[row["series"] == "EQ"] if "series" in row else row
        r = (eq if not eq.empty else row).iloc[0]
        close = float(r["close"])
        return {"close": close, "volume": float(r["volume"]) if "volume" in r and pd.notna(r["volume"]) else None}             if close > 0 else None
    except Exception:
        return None


def nse_close_on(ticker: str, d: date):
    """Official NSE close for a stock on a date, or None."""
    if not os.path.exists(_cache_path(d)):
        if not fetch_bhavcopy(d):
            return None
    try:
        df = pd.read_csv(_cache_path(d), dtype={"symbol": str})
        row = df[df["symbol"] == symbol_of(ticker)]
        return None if row.empty else float(row["close"].iloc[0])
    except Exception:
        return None
