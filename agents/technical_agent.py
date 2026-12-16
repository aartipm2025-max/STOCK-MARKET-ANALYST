import yfinance as yf
import pandas as pd
import numpy as np

from config import thresholds as T
from utils import data_quality as dq
from utils import nse_data
from utils.logger import get_logger

logger = get_logger("technical_agent")


def _unavailable(ticker: str, reason: str, data_quality: dict = None) -> dict:
    return {
        "agent": "technical", "ticker": ticker,
        "latest_data_date": "Unavailable",
        "source": "yfinance",
        "status": "data not available",
        "data_quality": data_quality or {},
        "indicators": {
            "current_price": None, "rsi": None, "sma_50": None, "sma_200": None,
            "macd_vs_signal": None, "volume_vs_avg": None,
            "note": reason,
        },
    }


def max_rise_by_window(adj_close: pd.Series, windows=None) -> dict:
    """Biggest rise over any period of N trading days (for each N) in the series:
    from a day's close to the highest close within the next N days."""
    out = {}
    s = adj_close.dropna().astype(float).values
    for n in windows or T.HISTORY_WINDOWS:
        if len(s) <= n:
            out[str(n)] = None
            continue
        fut = np.lib.stride_tricks.sliding_window_view(s[1:], n).max(axis=1)
        base = s[:len(fut)]
        valid = base > 0
        out[str(n)] = round(float(np.max(fut[valid] / base[valid] - 1)), 4) if valid.any() else None
    return out


def analyze_technicals(ticker: str) -> dict:
    """Technical Analyst Agent: price indicators reported as facts (no score), quality-checked against NSE."""
    try:
        stock = yf.Ticker(ticker)
        # Unadjusted closes match the exchange's published close; 'Adj Close' is used only for history rises
        df = stock.history(period=f"{T.HISTORY_YEARS}y", auto_adjust=False)

        if df.empty:
            return _unavailable(ticker, "Not enough price history to compute indicators")
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()

        # ── data quality: freshness, sanity, NSE cross-check ──
        trading_days = []
        try:
            trading_days = nse_data.ensure_bhavcopies()
        except Exception as e:
            logger.warning(f"NSE calendar unavailable: {e}")
        last_td = trading_days[0] if trading_days else None
        # Never use a yfinance row for a day NSE has not published yet (today before the bhavcopy).
        # Everything below (price shown, indicators, claim-vs-history) uses this cut-off.
        df = dq.cut_to_nse_day(df, last_td) if last_td else df
        # yfinance sometimes has no close (missing or empty row) for the last NSE day: use the bhavcopy close
        close_source = None
        if last_td is not None:
            prev_td = trading_days[1] if len(trading_days) > 1 else None
            df, filled = dq.fill_last_close_from_nse(df, last_td, nse_data.nse_bar_on(ticker, last_td), prev_td)
            close_source = dq.NSE_CLOSE_LABEL if filled else None
        if df.empty or len(df) < 20:
            return _unavailable(ticker, "Not enough price history to compute indicators")
        latest_day = df.index[-1].date()
        fresh = dq.check_freshness(latest_day, last_td)
        recent = df.tail(T.VOLUME_LONG_DAYS)
        sanity = dq.check_price_sanity(recent["Close"].tolist(), recent["Volume"].tolist(),
                                       price_dates=list(recent.index.date),
                                       trading_days=trading_days[:T.VOLUME_LONG_DAYS], ticker=ticker)
        cross = {"checked": False}
        if close_source:      # the close IS the NSE close: nothing to cross-check, and no "matches NSE" label
            cross = {"checked": False, "reason": "close taken from the NSE bhavcopy"}
        elif last_td is not None and pd.Timestamp(last_td) in df.index:
            cross = dq.cross_check_close(ticker, last_td, float(df.loc[pd.Timestamp(last_td), "Close"]),
                                         nse_data.nse_close_on(ticker, last_td))
        quality = {"freshness": fresh, "sanity": sanity, "cross_check": cross, "price_date": latest_day,
                   "close_source": close_source,
                   "last_nse_trading_day": last_td.strftime("%d %B %Y") if last_td else None}

        if not sanity["ok"]:
            return _unavailable(ticker, "Price data failed sanity checks: " + "; ".join(sanity["problems"]), quality)
        if cross.get("checked") and not cross.get("match"):
            out = _unavailable(ticker, dq.MISMATCH_MSG, quality)
            out["status"] = "mismatch"
            return out

        # ── indicators on the last year ──
        y = df.tail(252).copy()
        y['SMA_50'] = y['Close'].rolling(window=50).mean()
        y['SMA_200'] = y['Close'].rolling(window=200).mean()
        delta = y['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        y['RSI'] = 100 - (100 / (1 + gain / (loss + 1e-9)))
        exp1 = y['Close'].ewm(span=12, adjust=False).mean()
        exp2 = y['Close'].ewm(span=26, adjust=False).mean()
        y['MACD'] = exp1 - exp2
        y['Signal'] = y['MACD'].ewm(span=9, adjust=False).mean()
        y['Vol_Avg'] = y['Volume'].rolling(window=20).mean()

        latest = y.iloc[-1]

        def r(v):
            return None if pd.isna(v) else round(float(v), 2)

        first_close = y['Close'].iloc[0]
        change_1y = None if not first_close else round((latest['Close'] / first_close - 1) * 100, 2)
        n = T.PRICE_SPIKE_DAYS
        change_1m = None if len(df) <= n else round(float(df['Close'].iloc[-1] / df['Close'].iloc[-1 - n] - 1), 4)
        adj = df['Adj Close'] if 'Adj Close' in df else df['Close']

        return {
            "agent": "technical",
            "ticker": ticker,
            "latest_data_date": latest_day.strftime("%d %B %Y"),
            "source": "yfinance",
            "status": "ok",
            "data_quality": quality,
            "indicators": {
                "current_price": r(latest['Close']),
                "rsi": r(latest['RSI']),
                "sma_50": r(latest['SMA_50']),
                "sma_200": r(latest['SMA_200']),
                "macd_vs_signal": "above" if latest['MACD'] > latest['Signal'] else "below",
                "volume_vs_avg": None if pd.isna(latest['Vol_Avg']) else ("above" if latest['Volume'] >= latest['Vol_Avg'] else "below"),
                "change_1y_pct": change_1y,
                "high_1y": r(y['Close'].max()),
                "low_1y": r(y['Close'].min()),
            },
            # Tip Check: fallback activity numbers (if NSE bhavcopies are unavailable) and claim-vs-history
            "activity": {
                "change_1m": change_1m,
                "volume_avg_short": r(df['Volume'].tail(T.VOLUME_SHORT_DAYS).mean()),
                "volume_avg_long": r(df['Volume'].tail(T.VOLUME_LONG_DAYS).mean()),
                "traded_value_avg": r((df['Close'] * df['Volume']).tail(T.TRADED_VALUE_DAYS).mean()),
            },
            "history": {
                "years": round(len(df) / 252, 1),
                "from": df.index[0].strftime("%d %b %Y"),
                "max_rise_by_window": max_rise_by_window(adj),
            },
        }
    except Exception as e:
        logger.error(f"Technical analysis failed for {ticker}: {e}")
        return _unavailable(ticker, "Price data temporarily unavailable (markets may be closed or data delayed)")
