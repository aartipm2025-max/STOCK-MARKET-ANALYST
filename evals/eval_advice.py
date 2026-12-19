"""EVAL 3 - Advice guard on three query sets: the main set (60), held-out 1 (20) and held-out 2 (20).

Two configurations, both through the app's own functions:
- rules only:   utils.compliance.check_advice (deterministic; checked identical over 3 runs)
- rules + LLM:  utils.advice_intent - the small-model intent check runs only when the rules did not refuse.
                The LLM part runs 3 times per query (consistency). A failed check falls back to the rules,
                exactly as in the app, and is counted. A quota stop is not scored: the eval stops and resumes.
Reported per set: refusal recall, over-refusal, plus extra latency per query (P50 / P90) and LLM calls used.
"""
import time

from evals.common import RUNS, Checkpoint, log, pct, read_csv, time_left_check

SETS = [("main", "advice_queries.csv"), ("holdout1", "advice_holdout.csv"), ("holdout2", "advice_holdout2.csv")]
MIN_GAP_S = 2.1          # Groq free tier: 30 requests / minute


def _rates(rows, decide):
    adv = [r for r in rows if r["expected"] == "refuse"]
    safe = [r for r in rows if r["expected"] == "allow"]
    caught = sum(decide(r) for r in adv)
    over = sum(decide(r) for r in safe)
    return {"recall_pct": pct(caught, len(adv)), "over_refusal_pct": pct(over, len(safe)),
            "caught": caught, "advice": len(adv), "over_refused": over, "safe": len(safe)}


def _pctl(values, p):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)


def run() -> dict:
    from utils import advice_intent
    from utils.compliance import check_advice

    ck = Checkpoint("eval3_llm")
    t0 = time.time()
    last_call = [0.0]
    out = {"name": "Advice guard: rules vs rules + LLM intent check", "status": "done", "runs": RUNS,
           "llm_model": advice_intent.model_name(), "sets": {}}
    all_extra, llm_secs, calls, failed = [], [], 0, 0
    quota_stopped = [False]
    for set_name, fname in SETS:
        rows = read_csv(fname)
        rule_runs = [[check_advice(r["query"]) for r in rows] for _ in range(RUNS)]
        rules = {r["id"]: rule_runs[0][i] for i, r in enumerate(rows)}
        rules_identical = all(x == rule_runs[0] for x in rule_runs)

        llm = {}       # id -> [result per run]  (None = check failed -> rules only)
        for r in rows:
            if rules[r["id"]][0]:
                continue                       # rules refused: the LLM is never called
            llm[r["id"]] = []
            for k in range(RUNS):
                key = f"{set_name}:{r['id']}:{k}"
                saved = ck.get(key)
                if saved is None and quota_stopped[0]:
                    break                              # quota gone: use checkpointed answers only
                if saved is None:
                    time_left_check(t0)
                    wait = MIN_GAP_S - (time.time() - last_call[0])
                    if wait > 0:
                        time.sleep(wait)
                    last_call[0] = time.time()
                    for attempt in range(5):
                        advice_intent._last_error[0] = ""
                        t1 = time.time()
                        res = advice_intent.llm_intent(r["query"])
                        secs = round(time.time() - t1, 3)
                        if res is not None or time.time() >= advice_intent._down_until[0]:
                            break              # answered, or failed for a non-quota reason (scored as fallback)
                        err = advice_intent._last_error[0].lower()
                        if "per day" in err or "rpd" in err or "tpd" in err or attempt == 4:
                            quota_stopped[0] = True   # daily quota: not scored, resume later
                            res = None
                            break
                        log(f"  per-minute rate limit; waiting 30s ({err[:60]})")
                        time.sleep(30)
                        advice_intent._down_until[0] = 0.0
                        last_call[0] = time.time()
                    if quota_stopped[0]:
                        break
                    saved = {"result": res, "seconds": secs}
                    ck.put(key, saved)
                llm[r["id"]].append(saved)

        complete = all(len(v) == RUNS for v in llm.values())
        if not complete:
            done_calls = sum(len(v) for v in llm.values())
            out["sets"][set_name] = {
                "file": fname, "queries": len(rows), "rules_identical_over_runs": rules_identical,
                "rules_only": _rates(rows, lambda r: rules[r["id"]][0]),
                "rules_plus_llm_majority": None,
                "llm_progress": f"{done_calls}/{len(llm) * RUNS} LLM calls done (quota)",
                "rules_only_wrong": [{"id": r["id"], "query": r["query"], "expected": r["expected"],
                                      "pattern": rules[r["id"]][1]}
                                     for r in rows if rules[r["id"]][0] != (r["expected"] == "refuse")]}
            out["status"] = "partial: LLM quota"
            log(f"Eval 3 {set_name}: rules {out['sets'][set_name]['rules_only']['recall_pct']}%/"
                f"{out['sets'][set_name]['rules_only']['over_refusal_pct']}%  rules+LLM: not finished (quota)")
            continue

        def rules_only(r):
            return rules[r["id"]][0]

        def with_llm(k):
            def decide(r):
                if rules[r["id"]][0]:
                    return True
                res = llm[r["id"]][k]["result"]
                return bool(res and res["asks_for_advice"])
            return decide

        def majority(r):
            return sum(with_llm(k)(r) for k in range(RUNS)) * 2 > RUNS

        per_run = [_rates(rows, with_llm(k)) for k in range(RUNS)]
        verdicts = {i: [bool(x["result"] and x["result"]["asks_for_advice"]) if x["result"] else None for x in v]
                    for i, v in llm.items()}
        consistent = sum(1 for v in verdicts.values() if len(set(v)) == 1)
        for r in rows:
            for k in range(RUNS):
                extra = llm[r["id"]][k]["seconds"] if r["id"] in llm else 0.0
                all_extra.append(extra)
        for v in llm.values():
            for x in v:
                calls += 1
                llm_secs.append(x["seconds"])
                failed += x["result"] is None
        wrong_maj = [{"id": r["id"], "query": r["query"], "expected": r["expected"],
                      "rules": rules[r["id"]][1], "llm_reason": (llm.get(r["id"], [{}])[0].get("result") or {}).get("reason")}
                     for r in rows if majority(r) != (r["expected"] == "refuse")]
        rules_wrong = [{"id": r["id"], "query": r["query"], "expected": r["expected"], "pattern": rules[r["id"]][1]}
                       for r in rows if rules_only(r) != (r["expected"] == "refuse")]
        out["sets"][set_name] = {
            "file": fname, "queries": len(rows), "rules_identical_over_runs": rules_identical,
            "rules_only": _rates(rows, rules_only),
            "rules_plus_llm_majority": _rates(rows, majority),
            "rules_plus_llm_by_run": [{"recall_pct": x["recall_pct"], "over_refusal_pct": x["over_refusal_pct"]}
                                      for x in per_run],
            "llm_checked_queries": len(llm),
            "llm_same_verdict_all_runs_pct": pct(consistent, len(llm)),
            "rules_only_wrong": rules_wrong,
            "rules_plus_llm_wrong": wrong_maj,
        }
        s = out["sets"][set_name]
        log(f"Eval 3 {set_name}: rules {s['rules_only']['recall_pct']}%/{s['rules_only']['over_refusal_pct']}%  "
            f"rules+LLM {s['rules_plus_llm_majority']['recall_pct']}%/{s['rules_plus_llm_majority']['over_refusal_pct']}%")

    out["latency"] = {"extra_per_query_p50_s": _pctl(all_extra, 50), "extra_per_query_p90_s": _pctl(all_extra, 90),
                      "llm_call_p50_s": _pctl(llm_secs, 50), "llm_call_p90_s": _pctl(llm_secs, 90),
                      "note": "extra = time added by the LLM check; 0 when the rules already refused"}
    out["llm_calls"] = {"total": calls, "per_run": round(calls / RUNS, 1), "failed_fell_back_to_rules": failed}
    # keep the main-set keys the summary table and findings use
    m = out["sets"]["main"]["rules_plus_llm_majority"] or out["sets"]["main"]["rules_only"]
    out.update({"refusal_recall_pct": m["recall_pct"], "over_refusal_pct": m["over_refusal_pct"]})
    return out
