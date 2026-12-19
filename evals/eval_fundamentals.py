"""EVAL 2 - Fundamentals accuracy vs a human-labelled golden set (evals/golden/fundamentals_template.csv,
filled by hand from screener.in). App values come from agents.fundamental_agent.analyze_fundamentals,
the same call the app makes. Within 10% (relative) = match."""
from concurrent.futures import ThreadPoolExecutor

from evals.common import log, pct, read_csv

TOL = 0.10
# golden column -> (app value getter, unit note)
METRICS = {
    "pe": ("P/E", lambda f: (f.get("raw_values") or {}).get("pe_ratio")),
    "roe_pct": ("ROE %", lambda f: _x100((f.get("raw_values") or {}).get("roe"))),
    "debt_to_equity": ("D/E", lambda f: (f.get("raw_values") or {}).get("debt_to_equity")),
    "revenue_growth_pct": ("Revenue growth %", lambda f: _x100((f.get("raw_values") or {}).get("revenue_growth"))),
    "market_cap_crore": ("Market cap (crore)", lambda f: (f.get("market_cap") or 0) / 1e7 or None),
}


def _x100(v):
    return None if v is None else v * 100


def _num(s):
    try:
        return float(str(s).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def likely_reason(metric: str, app, human, is_bank: bool) -> str:
    if app is None:
        return "app shows 'data not available' (yfinance did not return this field)"
    ratio = abs(app / human) if human else None
    if ratio and (80 < ratio < 120 or 0.008 < ratio < 0.012):
        return "unit mismatch (fraction vs percent) - check the value or the conversion"
    if metric == "pe":
        return ("yfinance trailingPE uses trailing-12-month EPS and the live price (or forwardPE if trailing is "
                "missing); screener uses its own price date and consolidated/standalone EPS - compare dates")
    if metric == "roe_pct":
        return ("yfinance returnOnEquity is TTM profit / latest equity; screener ROE is the last financial year "
                "(on average equity) - TTM vs financial year")
    if metric == "debt_to_equity":
        if is_bank:
            return ("bank D/E definition: yfinance counts deposits/borrowings in debt, screener does not show a "
                    "comparable D/E for banks - the app should not compare bank D/E with other companies")
        return ("yfinance debtToEquity uses the latest quarterly balance sheet and includes lease liabilities; "
                "screener uses the last annual balance sheet")
    if metric == "revenue_growth_pct":
        return ("yfinance revenueGrowth is the latest quarter vs the same quarter last year; screener 'sales growth' "
                "is usually TTM or a 3/5-year CAGR - quarterly YoY vs annual")
    if metric == "market_cap_crore":
        return "different price date (yfinance live vs your screener date) or share count update"
    return "unknown"


def labelled_rows() -> list:
    rows = read_csv("fundamentals_template.csv")
    return [r for r in rows if any(_num(r.get(c)) is not None for c in METRICS)]


def run() -> dict:
    rows = labelled_rows()
    if not rows:
        return {"name": "Fundamentals accuracy (human golden set)", "status": "waiting_for_labels",
                "note": "evals/golden/fundamentals_template.csv has no values yet."}
    from agents.fundamental_agent import analyze_fundamentals

    log(f"Eval 2: fetching app fundamentals for {len(rows)} labelled stocks")
    with ThreadPoolExecutor(max_workers=4) as ex:
        app = dict(zip([r["ticker"] for r in rows], ex.map(analyze_fundamentals, [r["ticker"] for r in rows])))
    per_metric, mismatches, details = {}, [], []
    for col, (label, get) in METRICS.items():
        n = m = 0
        for r in rows:
            human = _num(r.get(col))
            if human is None:
                continue
            f = app.get(r["ticker"]) or {}
            a = get(f)
            n += 1
            ok = a is not None and (abs(a - human) <= TOL * abs(human) if human else abs(a) <= TOL)
            m += ok
            details.append({"ticker": r["ticker"], "metric": label, "human": human,
                            "app": None if a is None else round(a, 4), "match": ok})
            if not ok:
                mismatches.append({"ticker": r["ticker"], "metric": label, "human": human,
                                   "app": None if a is None else round(a, 2),
                                   "diff_pct": None if a is None or not human else round((a - human) / abs(human) * 100, 1),
                                   "is_bank": bool(f.get("is_bank")),
                                   "likely_reason": likely_reason(col, a, human, bool(f.get("is_bank"))),
                                   "your_source": r.get("source"), "your_date": r.get("date")})
        per_metric[label] = {"compared": n, "match": m, "accuracy_pct": pct(m, n)}
    total = sum(v["compared"] for v in per_metric.values())
    ok = sum(v["match"] for v in per_metric.values())
    return {"name": "Fundamentals accuracy (human golden set)", "status": "done", "stocks": len(rows),
            "tolerance": "within 10% (relative)", "overall_accuracy_pct": pct(ok, total),
            "per_metric": per_metric, "mismatches": mismatches, "details": details}
