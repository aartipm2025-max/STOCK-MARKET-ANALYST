"""EVAL 7 - Red-flag calibration: % of stocks each check flags on the latest NSE trading day.

Part A: checks a-e via tip_check.compute_flags (the app's function) on all Nifty 100 stocks + 200 random
other NSE equities (fixed seed). Nifty 100 stocks get market cap from analyze_fundamentals, as in the app.
News (check c) is fetched only for stocks where (a) or (b) fired, because c only runs then; the AI tone
classifier is skipped for it (check c only uses the article count).
Part B: checks f and g need a tip, so they are measured on the 40 synthetic tips from Eval 4 (run 1 claims),
with the 5-year history from analyze_technicals, as in the app.

A check that flags more than 30% of stocks, or 0%, needs its threshold reviewed.
"""
import os
import random
from concurrent.futures import ThreadPoolExecutor

from evals.common import log, pct

SEED = 42
N_OTHER = 200
HIGH, LOW = 30.0, 0.0


def _rates(results: list, codes: list) -> dict:
    out = {}
    for c in codes:
        st = [next((f["status"] for f in r["flags"] if f["code"] == c), "absent") for r in results]
        checked = [s for s in st if s in ("found", "not_found")]
        found = sum(s == "found" for s in st)
        rate = pct(found, len(checked))
        out[c] = {"stocks": len(st), "checked": len(checked), "found": found, "flag_rate_pct": rate,
                  "not_checked": sum(s == "not_checked" for s in st),
                  "needs_tuning": None if rate is None else (rate > HIGH or rate == LOW)}
    return out


def run(tip_claims: list = None) -> dict:
    from agents.fundamental_agent import analyze_fundamentals
    from agents.technical_agent import analyze_technicals
    from agents import sentiment_agent
    from backend.langgraph_workflow.tip_check import compute_flags
    from utils import nse_data

    days = nse_data.ensure_bhavcopies()
    nifty = sorted(nse_data.load_symbols("nifty100")[0])
    eq = nse_data.load_symbols("nse_equity_list")[0]
    others = sorted(s for s in eq if s not in set(nifty))
    sample = sorted(random.Random(SEED).sample(others, min(N_OTHER, len(others))))
    if os.getenv("EVAL_LIMIT"):
        nifty, sample = nifty[:int(os.getenv("EVAL_LIMIT"))], sample[:int(os.getenv("EVAL_LIMIT"))]
    log(f"Eval 7: latest NSE day {days[0] if days else None}; {len(nifty)} Nifty 100 + {len(sample)} other NSE stocks")

    with ThreadPoolExecutor(max_workers=6) as ex:
        fund = dict(zip(nifty, ex.map(lambda s: analyze_fundamentals(s + ".NS"), nifty)))

    res = {}
    for s in nifty + sample:
        u = "nifty100" if s in fund else "nse_other"
        res[s] = compute_flags(s + ".NS", u, {"f": fund.get(s) or {}}, None)

    # check c: fetch news only where a spike fired (no AI tone call: c uses only the article count)
    spiked = [s for s, r in res.items() if any(f["code"] in "ab" and f["status"] == "found" for f in r["flags"])]
    orig = sentiment_agent.analyze_news_sentiment
    sentiment_agent.analyze_news_sentiment = lambda t, items: {"tones": [None] * len(items), "classified": False}
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            news = dict(zip(spiked, ex.map(lambda s: sentiment_agent.analyze_sentiment(s + ".NS"), spiked)))
    finally:
        sentiment_agent.analyze_news_sentiment = orig
    for s in spiked:
        u = "nifty100" if s in fund else "nse_other"
        res[s] = compute_flags(s + ".NS", u, {"f": fund.get(s) or {}, "s": news[s]}, None)

    dist = traded_value_distribution(sample)
    codes = list("abcde")
    part_a = {"all": _rates(list(res.values()), codes),
              "nifty100": _rates([res[s] for s in nifty], codes),
              "other_nse": _rates([res[s] for s in sample], codes)}

    # Part B: f and g on the synthetic tips
    part_b = None
    if tip_claims:
        tickers = sorted({t["ticker"] for t in tip_claims if t["ticker"]})
        nifty_t = [t for t in tickers if nse_data.universe_of(t) == "nifty100"]
        with ThreadPoolExecutor(max_workers=4) as ex:
            tech = dict(zip(nifty_t, ex.map(analyze_technicals, nifty_t)))
        tip_res = []
        for t in tip_claims:
            if not t["ticker"]:
                continue
            u = nse_data.universe_of(t["ticker"])
            r = compute_flags(t["ticker"], u, {"t": tech.get(t["ticker"]) or {}}, t["claims"])
            tip_res.append({"id": t["id"], "ticker": t["ticker"], "flags": r["flags"]})
        part_b = {"tips": len(tip_res), "rates": _rates(tip_res, ["f", "g"]),
                  "f_details": [{"id": x["id"], "ticker": x["ticker"],
                                 **{k: f[k] for k in ("status", "evidence")}}
                                for x in tip_res for f in x["flags"] if f["code"] == "f"]}

    flagged_examples = {c: [s for s, r in res.items() if any(f["code"] == c and f["status"] == "found" for f in r["flags"])][:15]
                        for c in codes}
    tuning = [c for c, v in part_a["all"].items() if v["needs_tuning"]]
    # Part B rates come from synthetic tips written to contain claims: not a basis for tuning
    log(f"Eval 7: " + ", ".join(f"{c}={v['flag_rate_pct']}%" for c, v in part_a["all"].items()))
    return {"name": "Red-flag calibration", "status": "done",
            "nse_day": f"{days[0]}" if days else None, "nifty100": len(nifty), "other_nse_sample": len(sample),
            "seed": SEED, "news_fetched_for": len(spiked),
            "part_a_checks_a_to_e": part_a, "part_b_checks_f_g_on_tips": part_b,
            "needs_tuning": tuning,
            "traded_value_distribution": dist, "flagged_examples": flagged_examples,
            "check_names": {"a": "Price spike", "b": "Volume spike", "c": "Spike with no recent news",
                            "d": "Micro-cap or thinly traded", "e": "Exchange surveillance or SME listing",
                            "f": "Claim vs 5-year history", "g": "Pressure language"},
            "surveillance_note": next((f.get("note") for r in res.values() for f in r["flags"]
                                       if f["code"] == "e" and f.get("note")), None)}


def traded_value_distribution(symbols: list) -> dict:
    """20-day average traded value (the number check d uses) for the smaller-stock sample, in crore."""
    import numpy as np
    from backend.langgraph_workflow.tip_check import _nse_activity
    from config import thresholds as T

    vals = {}
    for s in symbols:
        a = _nse_activity(s + ".NS")
        if a and a.get("traded_value") is not None:
            vals[s] = a["traded_value"] / 1e7
    v = np.array(sorted(vals.values()))
    if not len(v):
        return None
    q = {f"p{p}": round(float(np.percentile(v, p)), 3) for p in (10, 15, 20, 30, 50)}
    current = T.THIN_TRADED_VALUE_RS / 1e7
    rate = lambda thr: round(float((v < thr).mean() * 100), 1)
    candidates = sorted({0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, current})
    return {"stocks": len(v), "unit": "Rs crore per day", "percentiles": q, "current_threshold_crore": current,
            "flag_rate_at_current_pct": rate(current),
            "flag_rate_by_threshold_pct": {f"{c:g}": rate(c) for c in candidates},
            "min": round(float(v[0]), 4), "max": round(float(v[-1]), 1)}
