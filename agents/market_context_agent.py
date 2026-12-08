import yfinance as yf

from utils.data_quality import check_price_sanity, cut_to_nse_day, nse_last_trading_day
from utils.logger import get_logger

logger = get_logger("market_context_agent")


def _five_day_change(hist, label=""):
    """(% change over the last 5 sessions, last date) or (None, None) if data fails sanity checks."""
    if hist is None or hist.empty or len(hist) < 2:
        return None, None
    closes = hist['Close'].tolist()
    if not check_price_sanity(closes, None, ticker=label)["ok"] or closes[0] <= 0:
        return None, None
    return round((closes[-1] - closes[0]) / closes[0] * 100, 2), hist.index[-1].strftime("%d %B %Y")


def analyze_market_context(ticker: str) -> dict:
    """Market Context Agent: the stock's last-5-session move next to the Nifty 50 move (facts only)."""
    print(f"--- Running Market Context Agent for {ticker} ---")
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        # Only days NSE has published (no unconfirmed intraday row for today)
        last_td = nse_last_trading_day()
        nifty_change, as_of = _five_day_change(cut_to_nse_day(yf.Ticker("^NSEI").history(period="10d"), last_td).tail(5), "^NSEI")
        stock_change, stock_as_of = _five_day_change(cut_to_nse_day(stock.history(period="10d"), last_td).tail(5), ticker)
        return {
            "agent": "market_context",
            "ticker": ticker,
            "sector": info.get("sector", "Unknown"),
            "nifty_change_5d_pct": nifty_change,
            "stock_change_5d_pct": stock_change,
            "as_of": stock_as_of or as_of,
            "source": "yfinance",
            "status": "ok" if stock_change is not None else "data not available",
        }
    except Exception as e:
        logger.error(f"Market Context Agent failed for {ticker}: {e}")
        return {
            "agent": "market_context",
            "ticker": ticker,
            "sector": "Unknown",
            "nifty_change_5d_pct": None,
            "stock_change_5d_pct": None,
            "as_of": None,
            "source": "yfinance",
            "status": "data not available",
        }
