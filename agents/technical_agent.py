import yfinance as yf
import pandas as pd
import numpy as np
from utils.logger import get_logger

logger = get_logger("technical_agent")


def _unavailable(ticker: str, reason: str) -> dict:
    return {
        "agent": "technical", "ticker": ticker,
        "latest_data_date": "Unavailable",
        "source": "yfinance",
        "indicators": {
            "current_price": None, "rsi": None, "sma_50": None, "sma_200": None,
            "macd_vs_signal": None, "volume_vs_avg": None,
            "note": reason,
        },
    }


def analyze_technicals(ticker: str) -> dict:
    """Technical Analyst Agent: computes price indicators and reports them as facts (no score)."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="1y")

        if df.empty or len(df) < 20:
            return _unavailable(ticker, "Not enough price history to compute indicators")

        # Moving averages: only computed when there is enough history for the full window
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()

        # RSI (14)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)  # epsilon prevents division by zero
        df['RSI'] = 100 - (100 / (1 + rs))

        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # Volume vs 20-day average
        df['Vol_Avg'] = df['Volume'].rolling(window=20).mean()

        latest = df.iloc[-1]
        latest_date = df.index[-1].strftime("%d %B %Y")

        def r(v):
            return None if pd.isna(v) else round(float(v), 2)

        first_close = df['Close'].iloc[0]
        change_1y = None if not first_close else round((latest['Close'] / first_close - 1) * 100, 2)

        return {
            "agent": "technical",
            "ticker": ticker,
            "latest_data_date": latest_date,
            "source": "yfinance",
            "indicators": {
                "current_price": r(latest['Close']),
                "rsi": r(latest['RSI']),
                "sma_50": r(latest['SMA_50']),
                "sma_200": r(latest['SMA_200']),
                "macd_vs_signal": "above" if latest['MACD'] > latest['Signal'] else "below",
                "volume_vs_avg": None if pd.isna(latest['Vol_Avg']) else ("above" if latest['Volume'] >= latest['Vol_Avg'] else "below"),
                "change_1y_pct": change_1y,
                "high_1y": r(df['Close'].max()),
                "low_1y": r(df['Close'].min()),
            },
        }
    except Exception as e:
        logger.error(f"Technical analysis failed for {ticker}: {e}")
        return _unavailable(ticker, "Price data temporarily unavailable (markets may be closed or data delayed)")
