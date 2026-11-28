"""Exchange surveillance and SME checks from dated NSE snapshot files in data/.

Never faked: if a list file is missing or unreadable, the check reports
"data not available". If a list is older than SNAPSHOT_STALE_DAYS, the result
carries "NSE list dated <date> - may be outdated".
"""
import csv
from datetime import date

from config import thresholds as T
from utils.nse_data import latest_snapshot, load_symbols, symbol_of

LISTS = {
    "nse_asm": "ASM (Additional Surveillance Measure)",
    "nse_gsm": "GSM (Graded Surveillance Measure)",
    "nse_sme": "SME (Emerge) platform",
}


def _stage(prefix, sym):
    """Stage / framework text for a symbol in an ASM / GSM file, if the file has such a column."""
    path, _ = latest_snapshot(prefix)
    if not path:
        return None
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                row = {(k or "").strip().upper(): (v or "").strip() for k, v in row.items()}
                sc = next((k for k in row if "SYMBOL" in k), None)
                if sc and row[sc].upper() == sym:
                    stage_col = next((k for k in row if "STAGE" in k or "FRAMEWORK" in k), None)
                    return row.get(stage_col) if stage_col else None
    except Exception:
        return None
    return None


def _stale_note(d, today):
    if d and (today - d).days > T.SNAPSHOT_STALE_DAYS:
        return f"NSE list dated {d:%d %b %Y} - may be outdated"
    return None


def surveillance_status(ticker: str, bhav_series: str = None, today: date = None) -> dict:
    """Check a stock against the ASM, GSM and SME lists.

    Returns {"lists": [{"name", "on_list", "stage", "date", "note", "available"}], "found_on": [...],
             "checked": bool, "missing_lists": [...]}"""
    today = today or date.today()
    sym = symbol_of(ticker)
    lists, found_on, missing = [], [], []
    for prefix, label in LISTS.items():
        symbols, d = load_symbols(prefix)
        if d is None or not symbols:
            missing.append(label)
            lists.append({"name": label, "available": False, "on_list": None, "stage": None,
                          "date": None, "note": "data not available (NSE list file not found in data/)"})
            continue
        on = sym in symbols
        if prefix == "nse_sme" and not on and bhav_series in ("SM", "ST", "SZ"):
            on = True  # SME series in the official bhavcopy
        stage = _stage(prefix, sym) if on and prefix != "nse_sme" else None
        lists.append({"name": label, "available": True, "on_list": on, "stage": stage,
                      "date": f"{d:%d %b %Y}", "note": _stale_note(d, today)})
        if on:
            found_on.append(label + (f" ({stage})" if stage else ""))
    return {"lists": lists, "found_on": found_on, "checked": len(missing) < len(LISTS),
            "missing_lists": missing}
