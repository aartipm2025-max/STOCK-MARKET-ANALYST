from collections import Counter

import yfinance as yf
import pandas as pd
import numpy as np

from utils.data_quality import check_price_sanity, cut_to_nse_day, nse_last_trading_day


def analyze_portfolio(tickers: list) -> dict:
    """Portfolio Agent: equal-weight portfolio facts (YTD return, volatility, sector counts). No advice."""
    ytd_start = f"{pd.Timestamp.now().year}-01-01"
    try:
        portfolio_data = {}
        returns = []
        as_of = None
        last_td = nse_last_trading_day()

        for ticker in tickers:
            stock = yf.Ticker(ticker)
            hist = cut_to_nse_day(stock.history(period="1y"), last_td)  # only NSE-published days
            # Data-quality sanity: skip holdings whose prices are missing, zero or negative
            if hist.empty or not check_price_sanity(hist['Close'].tolist(), None, ticker=ticker)["ok"]:
                continue
            as_of = hist.index[-1].strftime("%d %B %Y")

            # YTD Return
            ytd_data = hist.loc[ytd_start:]
            ytd_ret = (ytd_data['Close'].iloc[-1] / ytd_data['Close'].iloc[0]) - 1 if not ytd_data.empty else None

            # Daily returns for volatility
            returns.append(hist['Close'].pct_change().dropna())

            portfolio_data[ticker] = {
                "ytd_return": None if ytd_ret is None else round(ytd_ret, 4),
                "sector": (stock.info or {}).get("sector") or "Unknown",
            }

        # Portfolio-level metrics (equal weight: the tool does not know how much of each stock is held)
        combined_returns = pd.concat(returns, axis=1).mean(axis=1) if returns else pd.Series(dtype=float)
        ytd_slice = combined_returns.loc[ytd_start:] if not combined_returns.empty else combined_returns
        ytd_port_return = ((1 + ytd_slice).prod() - 1) if not ytd_slice.empty else None
        volatility = combined_returns.std() * np.sqrt(252) if not combined_returns.empty else None

        sector_counts = Counter(d["sector"] for d in portfolio_data.values())

        return {
            "agent": "portfolio",
            "portfolio": tickers,
            "weighting": "equal",
            "as_of": as_of,
            "source": "yfinance",
            "metrics": {
                "return_ytd": None if ytd_port_return is None else round(float(ytd_port_return), 4),
                "volatility": None if volatility is None else round(float(volatility), 4),
                "sectors": sorted(sector_counts),
                "sector_counts": dict(sector_counts),
            },
            "holdings": portfolio_data,
        }
    except Exception as e:
        return {"error": f"DATA_NOT_AVAILABLE: {str(e)}"}
