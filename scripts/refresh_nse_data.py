"""Refresh the NSE public-archive snapshots in data/ and warm the bhavcopy cache.

    python scripts/refresh_nse_data.py

Downloads (dated with today's date):
  data/nifty100_<date>.csv         Nifty 100 constituents (the full-analysis universe)
  data/nse_equity_list_<date>.csv  all NSE main-board equities
  data/nse_sme_<date>.csv          all NSE SME (Emerge) equities
and the last ~65 trading days of bhavcopies into data/cache/bhavcopy/ (gitignored).

The ASM / GSM surveillance lists are NOT downloaded here: NSE serves them only to
a browser session. Download them manually from nseindia.com (Market Data ->
Surveillance -> ASM / GSM -> Download CSV) and save as
data/nse_asm_<date>.csv and data/nse_gsm_<date>.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import nse_data  # noqa: E402

if __name__ == "__main__":
    for prefix in nse_data.URLS:
        try:
            path = nse_data.download_snapshot(prefix)
            symbols, d = nse_data.load_symbols(prefix)
            print(f"saved {path}: {len(symbols)} symbols")
        except Exception as e:
            print(f"FAILED {prefix}: {e}")
    days = nse_data.ensure_bhavcopies()
    print(f"bhavcopies cached: {len(days)} trading days, {days[-1] if days else '-'} to {days[0] if days else '-'}")
    for prefix in ("nse_asm", "nse_gsm"):
        path, d = nse_data.latest_snapshot(prefix)
        print(f"{prefix}: {path or 'MISSING - download manually from nseindia.com'}")
