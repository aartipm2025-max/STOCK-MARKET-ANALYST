import yfinance as yf
import pandas as pd
import numpy as np
from utils.logger import get_logger
from utils.data_quality import clean_ratios

logger = get_logger("fundamental_agent")


def _to_num(v):
    """Return v as a finite float, or None if missing/invalid."""
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None

class FundamentalAnalyst:
    def __init__(self, ticker_symbol: str):
        self.ticker_symbol = ticker_symbol
        self.stock = yf.Ticker(ticker_symbol)
        
        # Raw Data Storage
        self.raw_info = {}
        self.raw_financials = pd.DataFrame()
        self.raw_balance_sheet = pd.DataFrame()
        self.raw_fast_info = {}
        
        # Pipeline State
        self.normalized_metrics = {}
        self.computed_metrics = {}
        self.validation_log = []
        self.available_metrics_count = 0
        self.missing_metrics = []
        self.ratio_problems = []

    def fetch_data(self):
        """Step 1: Fetch raw data with independent try-except blocks."""
        print(f"--- [FETCH] Starting data retrieval for {self.ticker_symbol} ---")
        
        # 1. Fetch Info
        try:
            self.raw_info = self.stock.info or {}
            print(f"DEBUG: Info keys count: {len(self.raw_info)}")
        except Exception as e:
            logger.error(f"Error fetching info for {self.ticker_symbol}: {e}")
            self.raw_info = {}

        # 2. Fetch Financials
        try:
            self.raw_financials = self.stock.financials
            if self.raw_financials is None or self.raw_financials.empty:
                self.raw_financials = self.stock.income_stmt
            print(f"DEBUG: Financials shape: {self.raw_financials.shape if self.raw_financials is not None else 'None'}")
        except Exception as e:
            logger.error(f"Error fetching financials for {self.ticker_symbol}: {e}")
            self.raw_financials = pd.DataFrame()

        # 3. Fetch Balance Sheet
        try:
            self.raw_balance_sheet = self.stock.balance_sheet
            print(f"DEBUG: Balance sheet shape: {self.raw_balance_sheet.shape if self.raw_balance_sheet is not None else 'None'}")
        except Exception as e:
            logger.error(f"Error fetching balance sheet for {self.ticker_symbol}: {e}")
            self.raw_balance_sheet = pd.DataFrame()

        # 4. Fetch Fast Info
        try:
            # fast_info is an attribute in newer yfinance versions
            self.raw_fast_info = getattr(self.stock, 'fast_info', {})
            print(f"DEBUG: Fast Info status: {'Available' if self.raw_fast_info else 'Unavailable'}")
        except Exception as e:
            logger.error(f"Error fetching fast_info for {self.ticker_symbol}: {e}")
            self.raw_fast_info = {}

    def _get_val(self, source, keys, default=None, series=False):
        """Helper to get value from various dict/DF sources using multiple possible keys."""
        if source is None:
            return default
        if isinstance(source, pd.DataFrame):
            if source.empty: return default
            idx_map = {str(k).lower().strip().replace(" ", ""): k for k in source.index}
            for k in keys:
                norm_key = k.lower().strip().replace(" ", "")
                if norm_key in idx_map:
                    try:
                        val = source.loc[idx_map[norm_key]]
                        if isinstance(val, pd.Series):
                            val = val.dropna()
                            if val.empty: continue
                            return val if series else val.iloc[0]
                        return val
                    except: continue
        elif isinstance(source, (dict, object)):
            # Handle both dict and yfinance.FastInfo object
            for k in keys:
                try:
                    val = source.get(k) if isinstance(source, dict) else getattr(source, k, None)
                    if val is not None: return val
                except: continue
        return default

    def normalize_data(self):
        """Step 2: Normalize raw data into standardized keys."""
        print(f"--- [NORMALIZE] Transforming data for {self.ticker_symbol} ---")
        
        # Define Mappings
        mappings = {
            "revenue": ["totalRevenue", "Total Revenue", "Operating Revenue", "Interest Income", "Total Interest Income", "Net Interest Income"],
            "equity": ["totalStockholderEquity", "Total Stockholders Equity", "Stockholders Equity", "Common Stock Equity", "Total Equity", "Total Equity Gross Minority Interest"],
            "net_income": ["netIncomeToCommon", "Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"],
            "roe": ["returnOnEquity", "return_on_equity"],
            "debt": ["totalDebt", "Total Debt", "Net Debt", "Long Term Debt"],
            "op_margin": ["operatingMargins", "Operating Margin"],
            "rev_growth": ["revenueGrowth", "Revenue Growth"]
        }

        # Priority: Financials/Balance Sheet first, then Info fallback
        self.normalized_metrics = {
            "revenue_data": self._get_val(self.raw_financials, mappings["revenue"], series=True), # Full series for growth
            "equity": self._get_val(self.raw_balance_sheet, mappings["equity"]),
            "net_income": self._get_val(self.raw_financials, mappings["net_income"]),
            "debt": self._get_val(self.raw_balance_sheet, mappings["debt"]),
            "roe_raw": self._get_val(self.raw_info, mappings["roe"]),
            "op_margin_raw": self._get_val(self.raw_info, mappings["op_margin"]),
            "rev_growth_raw": self._get_val(self.raw_info, mappings["rev_growth"])
        }

        # Backup from Info/FastInfo if still missing
        if self.normalized_metrics["debt"] is None:
            self.normalized_metrics["debt"] = self._get_val(self.raw_info, ["totalDebt", "debt"])
        
        print(f"DEBUG: Normalized keys: {list(self.normalized_metrics.keys())}")

    def validate_and_compute(self):
        """Step 3 & 4: Validate inputs and compute derived metrics."""
        print(f"--- [COMPUTE] Validating and deriving metrics for {self.ticker_symbol} ---")
        
        # Sector Detection (Banking Specific)
        sector = self.raw_info.get("sector", "Unknown")
        industry = self.raw_info.get("industry", "Unknown")
        self.is_bank = (sector == "Financial Services" or "Bank" in industry)
        print(f"DEBUG: Sector: {sector}, Industry: {industry}, IsBank: {self.is_bank}")

        m = self.normalized_metrics
        c = {}

        # 1. ROE (Compute if raw missing)
        roe = m["roe_raw"]
        if roe is None and m["net_income"] is not None and m["equity"] is not None and m["equity"] != 0:
            roe = m["net_income"] / m["equity"]
        c["roe"] = _to_num(roe)

        # 2. Debt to Equity (Compute if raw missing)
        de = self._get_val(self.raw_info, ["debtToEquity"])
        if de is not None:
            de = float(de) / 100.0  # Yahoo reports debtToEquity as a percentage (e.g. 35.6 => 0.356x)
        elif m["debt"] is not None and m["equity"] is not None and m["equity"] != 0:
            de = m["debt"] / m["equity"]
        c["debt_to_equity"] = _to_num(de)

        # 3. Revenue Growth
        rev_growth = m["rev_growth_raw"]
        rev_series = m["revenue_data"]
        # If we have a series from financials, calculate manual growth
        if rev_growth is None and isinstance(rev_series, pd.Series) and len(rev_series) >= 2:
            current, prev = rev_series.iloc[0], rev_series.iloc[1]
            if prev and prev != 0:
                rev_growth = (current - prev) / prev
        c["revenue_growth"] = _to_num(rev_growth)

        # 4. Operating Margin
        margin = m["op_margin_raw"]
        if margin is None and not self.is_bank: # Don't compute op margin for banks, use interest income logic
             rev = self._get_val(self.raw_financials, ["Total Revenue", "Operating Revenue"])
             op_inc = self._get_val(self.raw_financials, ["Operating Income"])
             if op_inc and rev and rev != 0:
                 margin = op_inc / rev
        c["operating_margin"] = _to_num(margin)

        # 5. PE Ratio
        c["pe_ratio"] = _to_num(self.raw_info.get("trailingPE")) or _to_num(self.raw_info.get("forwardPE"))

        # Data-quality sanity: impossible ratios become "data not available", never shown
        c, self.ratio_problems = clean_ratios(c, ticker=self.ticker_symbol)

        self.computed_metrics = c
        self.missing_metrics = [k for k, v in c.items() if v is None]
        self.available_metrics_count = len(c) - len(self.missing_metrics)
        print(f"DEBUG: Computed metrics: {self.computed_metrics}")

    def _financials_date(self):
        """Period-end date of the most recent annual financials (the 'as of' date for these facts)."""
        for df in (self.raw_financials, self.raw_balance_sheet):
            try:
                if df is not None and not df.empty:
                    return pd.Timestamp(df.columns[0]).strftime("%d %b %Y")
            except Exception:
                continue
        return None

    def build_result(self):
        """Step 5: Package facts only. No scoring, no rating."""
        print(f"--- [RESULT] Packaging facts for {self.ticker_symbol} ---")

        if self.available_metrics_count >= 4: completeness = "high"
        elif self.available_metrics_count >= 2: completeness = "medium"
        else: completeness = "low"

        # Formatted strings for display
        formatted_metrics = {}
        for k, v in self.computed_metrics.items():
            if v is None:
                formatted_metrics[k] = "Unavailable"
            elif k in ["roe", "revenue_growth", "operating_margin"]:
                formatted_metrics[k] = f"{round(v * 100, 2):.2f}%"
            else:
                formatted_metrics[k] = str(round(v, 2))

        return {
            "agent": "fundamental",
            "ticker": self.ticker_symbol,
            "metrics": {
                "long_name": self.raw_info.get("longName") or self.ticker_symbol,
                **formatted_metrics
            },
            "available_metrics": self.available_metrics_count,
            "missing_metrics": self.missing_metrics,
            "data_completeness": completeness,
            # Unformatted numbers (decimals, e.g. 0.18 = 18%)
            "raw_values": dict(self.computed_metrics),
            "is_bank": bool(self.is_bank),
            "sector": self.raw_info.get("sector", "Unknown"),
            "industry": self.raw_info.get("industry", "Unknown"),
            "data_as_of": self._financials_date(),
            "market_cap": _to_num(self.raw_info.get("marketCap")) if (_to_num(self.raw_info.get("marketCap")) or 0) > 0 else None,
            "ratio_problems": self.ratio_problems,
            "source": "yfinance",
            "status": "ok" if self.available_metrics_count else "data not available",
        }

def analyze_fundamentals(ticker: str) -> dict:
    """Entry point for the fundamental agent pipeline."""
    analyst = FundamentalAnalyst(ticker)
    try:
        analyst.fetch_data()
        analyst.normalize_data()
        analyst.validate_and_compute()
        return analyst.build_result()
    except Exception as e:
        logger.error(f"Critical failure in fundamental pipeline for {ticker}: {e}")
        # Final safety net returning a baseline response instead of crashing
        return {
            "agent": "fundamental",
            "ticker": ticker,
            "metrics": {"long_name": ticker},
            "raw_values": {},
            "available_metrics": 0,
            "missing_metrics": ["roe", "debt_to_equity", "revenue_growth", "operating_margin", "pe_ratio"],
            "data_completeness": "none",
            "sector": "Unknown",
            "industry": "Unknown",
            "data_as_of": None,
            "market_cap": None,
            "ratio_problems": [],
            "source": "yfinance",
            "status": "data not available",
        }


