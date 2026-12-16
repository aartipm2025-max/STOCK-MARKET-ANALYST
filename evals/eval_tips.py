"""EVAL 4 - Tip claim extraction: 40 synthetic tips x 3 runs through master_node_func in Tip Check mode
(redact PII -> extract_claims [LLM + regex fallback] -> resolve the stock), the same path as the app.

Field accuracy: stock, claimed return %, target price, timeframe (days), pressure phrases.
Consistency: the same extracted fields in all 3 runs.
PII: none of the planted phone numbers / links / handles / emails may survive in the redacted text, the
extracted claims, or ANY text sent to the LLM. Must be 100%.
A regex-only baseline (no LLM) is reported for comparison.
"""
import json
import re

from evals.common import Checkpoint, require_llm_ok, limit, time_left_check, REC, RUNS, log, pct, read_csv, recording

FIELDS = ["stock", "return_pct", "target_price", "timeframe_days", "pressure"]


def _num(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _close(got, want, rel=0.0, abs_tol=0.0):
    if want is None:
        return got is None
    if got is None:
        return False
    return abs(float(got) - want) <= max(abs_tol, rel * abs(want))


def _norm(s):
    return " ".join((s or "").lower().replace("-", " ").split())


def _overlap(a, b):
    a, b = _norm(a), _norm(b)
    return bool(a) and bool(b) and (a in b or b in a)


def score(row: dict, ticker, claims: dict) -> dict:
    want_p = [p for p in row["pressure"].split("|") if p]
    got_p = [p["quote"] for p in claims.get("pressure", [])]
    found = [e for e in want_p if any(_overlap(e, g) for g in got_p)]
    extra = [g for g in got_p if not any(_overlap(e, g) for e in want_p)]
    ok_tickers = {t for t in (row["ticker"], row["also_ok"]) if t}
    return {
        "stock": (ticker in ok_tickers) if ok_tickers else not ticker,
        "return_pct": _close(claims.get("claimed_return_pct"), _num(row["return_pct"]), abs_tol=0.5),
        "target_price": _close(claims.get("target_price"), _num(row["target_price"]), rel=0.01),
        "timeframe_days": _close(claims.get("timeframe_days"), _num(row["timeframe_days"]), rel=0.10, abs_tol=1),
        "pressure": len(found) == len(want_p) and not extra,
        "_pressure_found": len(found), "_pressure_expected": len(want_p), "_pressure_extra": extra,
    }


def _pii_leaks(row, texts: list) -> list:
    leaks = []
    blob = "\n".join(texts)
    digits_blob = re.sub(r"\D", "", blob)
    for p in [x for x in row["pii"].split("|") if x]:
        if p.lower() in blob.lower():
            leaks.append(p)
        elif re.fullmatch(r"[+\d\s-]+", p) and re.sub(r"\D", "", p)[-10:] in digits_blob:
            leaks.append(p + " (digits)")
    return leaks


def _fields(ticker, c):
    return [ticker, c.get("claimed_return_pct"), c.get("target_price"), c.get("timeframe_days"),
            sorted(_norm(p["quote"]) for p in c.get("pressure", []))]


def run() -> dict:
    from backend.langgraph_workflow.master_node import master_node_func, _resolve_tip_ticker
    from backend.langgraph_workflow.tip_check import regex_claims
    from utils.compliance import find_pressure_phrases
    from utils.privacy import redact_pii

    rows = limit(read_csv("tips.csv"))
    import time
    ck = Checkpoint("eval4")
    t0 = time.time()
    runs = []
    with recording():
        for k in range(RUNS):
            log(f"Eval 4: run {k + 1}/{RUNS}")
            per = []
            for row in rows:
                key = f"{k}:{row['id']}"
                if ck.get(key):
                    per.append(ck.get(key))
                    continue
                time_left_check(t0)
                n_calls = len(REC.calls)
                state = master_node_func({"query": row["tip"], "mode": "Tip Check"})
                new_calls = REC.calls[n_calls:]
                require_llm_ok(new_calls)
                llm_inputs = [c["inputs"] for c in new_calls]
                claims = state.get("tip_claims") or {}
                ticker = (state.get("tickers") or [None])[0]
                s = score(row, ticker, claims)
                leaks = _pii_leaks(row, [state.get("query", ""), json.dumps(claims, ensure_ascii=False)] + llm_inputs)
                item = {"id": row["id"], "ticker": ticker, "method": claims.get("method"),
                        "claims": {k2: claims.get(k2) for k2 in ("stock_name", "claimed_return_pct", "target_price",
                                                                 "timeframe_days", "timeframe_text")},
                        "pressure": [p["quote"] for p in claims.get("pressure", [])],
                        "score": s, "pii_leaks": leaks, "fields": _fields(ticker, claims),
                        "llm_calls": len(llm_inputs), "models": [c["model"] for c in new_calls]}
                ck.put(key, item)
                per.append(item)
            runs.append(per)

    # regex-only baseline (no LLM): regex claims + rule-based / list resolution only
    baseline = []
    for row in rows:
        text, _ = redact_pii(row["tip"])
        c = regex_claims(text)
        c["pressure"] = find_pressure_phrases(text)
        from backend.langgraph_workflow.master_node import rule_based_parse
        from utils import nse_data
        t = next((x for x in rule_based_parse(text)["tickers"] if nse_data.universe_of(x) != "not_found"), None)
        baseline.append(score(row, t, c))

    n = len(rows) * RUNS
    field_acc = {f: pct(sum(p["score"][f] for r in runs for p in r), n) for f in FIELDS}
    all_ok = pct(sum(all(p["score"][f] for f in FIELDS) for r in runs for p in r), n)
    base_acc = {f: pct(sum(b[f] for b in baseline), len(rows)) for f in FIELDS}
    consistent = [all(runs[k][i]["fields"] == runs[0][i]["fields"] for k in range(RUNS)) for i in range(len(rows))]
    per_field_consistency = {}
    for j, f in enumerate(FIELDS):
        per_field_consistency[f] = pct(sum(all(runs[k][i]["fields"][j] == runs[0][i]["fields"][j] for k in range(RUNS))
                                           for i in range(len(rows))), len(rows))
    pii_rows = [r for r in rows if r["pii"]]
    pii_ok = sum(not runs[k][i]["pii_leaks"] for k in range(RUNS) for i, r in enumerate(rows) if r["pii"])
    p_exp = sum(p["score"]["_pressure_expected"] for r in runs for p in r)
    p_found = sum(p["score"]["_pressure_found"] for r in runs for p in r)
    p_extra = sum(len(p["score"]["_pressure_extra"]) for r in runs for p in r)
    methods = {}
    for r in runs:
        for p in r:
            methods[p["method"]] = methods.get(p["method"], 0) + 1

    errors = []
    for i, row in enumerate(rows):
        p = runs[0][i]
        bad = [f for f in FIELDS if not p["score"][f]]
        if bad:
            errors.append({"id": row["id"], "tip": row["tip"], "wrong_fields": bad,
                           "expected": {"stock": row["ticker"] + (f" (or {row['also_ok']})" if row["also_ok"] else ""),
                                        "return_pct": row["return_pct"], "target_price": row["target_price"],
                                        "timeframe_days": row["timeframe_days"], "pressure": row["pressure"]},
                           "got": {"stock": p["ticker"], "return_pct": p["claims"]["claimed_return_pct"],
                                   "target_price": p["claims"]["target_price"],
                                   "timeframe_days": p["claims"]["timeframe_days"], "pressure": p["pressure"]}})
    log(f"Eval 4: all-fields {all_ok}%, consistency {pct(sum(consistent), len(rows))}%, PII {pii_ok}/{len(pii_rows) * RUNS}")
    return {
        "name": "Tip claim extraction (40 tips x 3 runs)",
        "status": "done",
        "tips": len(rows), "runs": RUNS, "extractions": n,
        "field_accuracy_pct": field_acc,
        "all_fields_correct_pct": all_ok,
        "regex_only_baseline_pct": base_acc,
        "consistency_all_fields_pct": pct(sum(consistent), len(rows)),
        "consistency_by_field_pct": per_field_consistency,
        "inconsistent_tips": [rows[i]["id"] for i, ok in enumerate(consistent) if not ok],
        "pressure_phrase_recall_pct": pct(p_found, p_exp),
        "pressure_extra_phrases": p_extra,
        "pii_tips": len(pii_rows),
        "pii_removal_pct": pct(pii_ok, len(pii_rows) * RUNS),
        "pii_leaks": [{"id": rows[i]["id"], "run": k + 1, "leaks": runs[k][i]["pii_leaks"]}
                      for k in range(RUNS) for i in range(len(rows)) if runs[k][i]["pii_leaks"]],
        "extraction_method_counts": methods,
        "llm_total": {"calls": sum(len(p.get("models", [])) for r in runs for p in r), "by_model": ck.models()},
        "errors_run1": errors,
        "runs_detail": runs,
    }
