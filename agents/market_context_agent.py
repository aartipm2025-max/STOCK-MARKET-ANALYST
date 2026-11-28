import yfinance as yf
from utils.logger import get_logger

logger = get_logger("market_context_agent")


def _five_day_change(hist):
    if hist is None or hist.empty or len(hist) < 2:
        return None, None
    first, last = hist['Close'].iloc[0], hist['Close'].iloc[-1]
    if not first:
        return None, None
    return round((last - first) / first * 100, 2), hist.index[-1].strftime("%d %B %Y")


def analyze_market_context(ticker: str) -> dict:
    """Market Context Agent: the stock's last-5-session move next to the Nifty 50 move (facts only)."""
    print(f"--- Running Market Context Agent for {ticker} ---")
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        nifty_change, as_of = _five_day_change(yf.Ticker("^NSEI").history(period="5d"))
        stock_change, stock_as_of = _five_day_change(stock.history(period="5d"))
        return {
            "agent": "market_context",
            "ticker": ticker,
            "sector": info.get("sector", "Unknown"),
            "nifty_change_5d_pct": nifty_change,
            "stock_change_5d_pct": stock_change,
            "as_of": stock_as_of or as_of,
            "source": "yfinance",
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
        }
