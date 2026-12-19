"""All Tip Check and data-quality thresholds in one place.

STARTING DEFAULTS, TO BE TUNED WITH EVALS. These numbers are reasonable first
guesses, not validated cut-offs. Change them here only; every rule reads from
this file, and each value is shown next to its flag on screen.
"""

# ── Universe ─────────────────────────────────────────────────────────────────
# Full analysis only for Nifty 100 stocks. Other NSE stocks get checks from
# NSE's official bhavcopy and the NSE surveillance / SME lists only.
FULL_ANALYSIS_INDEX = "Nifty 100"

# ── Red flag (a): price spike ────────────────────────────────────────────────
PRICE_SPIKE_1M = 0.25            # rise over ~1 month (21 trading days) above 25%
PRICE_SPIKE_DAYS = 21            # trading days in "1 month"

# ── Red flag (b): volume spike ───────────────────────────────────────────────
VOLUME_SPIKE_RATIO = 3.0         # 5-day average volume >= 3x the 3-month average
VOLUME_SHORT_DAYS = 5
VOLUME_LONG_DAYS = 63            # ~3 months of trading days

# ── Red flag (c): spike with no recent news ──────────────────────────────────
NEWS_WINDOW_DAYS = 30            # news older than this is dropped everywhere
NEWS_MAX_ARTICLES = 8            # the same (newest) articles are counted, classified and listed

# ── Red flag (d): micro-cap or thinly traded (flag if EITHER is true) ────────
MICRO_CAP_RS = 1_000 * 1e7       # market cap under Rs 1,000 crore = "micro-cap"
THIN_TRADED_VALUE_RS = 5 * 1e5   # average daily traded value under Rs 5 lakh (was Rs 1 crore: flagged 45% of
                                 # smaller NSE stocks; Rs 5 lakh flags the thinnest ~19%, see evals/REPORT.md)
TRADED_VALUE_DAYS = 20           # days averaged for traded value

# ── Red flag (e): exchange surveillance ──────────────────────────────────────
SNAPSHOT_STALE_DAYS = 7          # NSE list older than this -> "may be outdated"

# ── Red flag (f): claim vs history ───────────────────────────────────────────
HISTORY_YEARS = 5
# Claimed timeframe is compared with the smallest of these windows (trading days)
# that is at least as long as the claim. Using the longer window gives the stock
# the benefit of the doubt, so the flag does not fire too easily.
HISTORY_WINDOWS = [5, 10, 21, 42, 63, 126, 252, 504]

# ── Red flag (g): pressure language ──────────────────────────────────────────
PRESSURE_MIN_PHRASES = 1

# ── Advice guard, layer 2: small-LLM intent check (only when the rules did not refuse) ──
ADVICE_LLM_CHECK = True
ADVICE_INTENT_MODEL = "openai/gpt-oss-20b"   # smaller model, separate Groq quota from the main model
ADVICE_INTENT_TIMEOUT_S = 8                  # never hold a query up for long; on timeout the rules' answer stands
ADVICE_INTENT_COOLDOWN_S = 600               # after a quota / auth error, rules only for 10 minutes

# ── Supervisor conflict rules ────────────────────────────────────────────────
CONFLICT_PRICE_RISE_1M = 0.15    # "strong price rise" for the rise-vs-falling-revenue rule
CONFLICT_12M_CHANGE_PCT = 10.0   # 12-month move (in %) that conflicts with the price vs 200-day average / RSI > 70

# ── Data quality ─────────────────────────────────────────────────────────────
BHAVCOPY_DAYS = 65               # trading days of NSE bhavcopies kept in the cache
PRICE_MISMATCH_PCT = 0.5         # yfinance vs NSE close differs by more than 0.5% -> mismatch
MAX_MISSING_DAYS = 3             # more missing trading days than this -> data not available
# Ratios outside these bounds are treated as impossible -> "data not available"
RATIO_BOUNDS = {
    "pe_ratio": (0.0, 1000.0),           # exclusive lower bound: P/E must be > 0
    "roe": (-2.0, 2.0),                  # -200% .. +200%
    "debt_to_equity": (0.0, 50.0),
    "operating_margin": (-1.0, 1.0),     # -100% .. +100%
    "revenue_growth": (-1.0, 10.0),      # -100% .. +1000%
}
