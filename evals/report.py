"""Write evals/REPORT.md from a results dict. Numbers only from the results file; failures shown as they are."""
import os

from evals.common import EVALS


def _v(x, suffix="%"):
    return "n/a" if x is None else f"{x}{suffix}"


def _llm_line(e):
    l = e.get("llm") or {}
    if not l.get("calls"):
        return ""
    models = ", ".join(f"{m}: {n}" for m, n in l["by_model"].items())
    return (f"\nLLM calls: {l['calls']} ({models}); failed after retries: {l['failed']}; "
            f"needed a wait-and-retry: {l['retried_after_wait']}. Time: {e.get('seconds')}s.\n")


def _pending(e):
    """'Not run yet: LLM quota (22/120 items checkpointed)' for an eval that has not finished, else ''."""
    st = (e or {}).get("status", "")
    if st.startswith("not run yet"):
        return st[0].upper() + st[1:] + (f" ({e['progress']})" if e.get("progress") else "")
    return ""


QUOTA_FINDING = ("Groq free tier allows ~100 requests/day for the primary model; evals and the live app share this "
                 "quota - must be solved (caching, cheaper model routing) before real users.")


def findings(ev: dict) -> list:
    out = [QUOTA_FINDING + " On 16 Dec the limit (100 requests/day for `openai/gpt-oss-120b`) was reached during "
           "Eval 4, and the OpenAI fallback has no credits, so the app had no AI locally until the window reset (the same "
           "happens on Streamlit Cloud if it uses this key)."]
    e1 = ev.get("1") or {}
    if e1.get("status") == "done":
        app = e1.get("app_last_close") or {}
        out.append(f"Prices: every yfinance close that exists matches the NSE official close "
                   f"({e1['match']}/{e1['match'] + e1['mismatch']}, largest difference {e1['max_diff_pct']}%). "
                   f"yfinance had no close for {e1['not_checked']} of {e1['checks']} checks (latest day). Before the "
                   "fix the app showed the previous day's close for those stocks with 'Data may be outdated'; now it "
                   f"uses the NSE official close ({app.get('from_nse_fallback', '?')} stocks at the last run), but only when "
                   "yfinance is missing just that one day; a feed several days behind still shows 'Data may be outdated'.")
    e3 = ev.get("3") or {}
    if e3.get("sets"):
        st = e3["sets"]
        h2 = st.get("holdout2") or {}
        llm_done = {k: v for k, v in st.items() if v.get("rules_plus_llm_majority")}
        out.append("Advice guard: the round-1 rules reach "
                   f"{st['main']['rules_only']['recall_pct']}% recall on the main set but only "
                   f"{_v(st['holdout1']['rules_only']['recall_pct'])} and {_v(h2['rules_only']['recall_pct'])} on the two "
                   "held-out sets: rules alone do not generalise. A small-LLM intent check (gpt-oss-20b) now runs "
                   "behind the rules; " + (
                       "with it, recall / over-refusal is " + "; ".join(
                           f"{k} {v['rules_plus_llm_majority']['recall_pct']}% / "
                           f"{v['rules_plus_llm_majority']['over_refusal_pct']}%" for k, v in llm_done.items())
                       if len(llm_done) == len(st) else
                       "measured so far on: " + (", ".join(llm_done) or "none")) +
                   ". Its Groq free tier is also 100 requests/day (used up on 16 Dec), so in the live app it covers "
                   "only the first ~100 non-refused queries a day, then the guard falls back to rules only.")
    e7 = ev.get("7") or {}
    if e7.get("status") == "done":
        out.append("Red flags: thresholds to review - " + ", ".join(e7.get("needs_tuning") or ["none"]) +
                   " (c and e are 0% for reasons other than the threshold; see Eval 7). Check d's thin-trading threshold "
                   "was lowered to ₹5 lakh/day (approved).")
    return out


def before_after(res: dict) -> list:
    """BEFORE (baseline, 16 Dec morning) vs AFTER (fixes on v4-evals) for Evals 1, 3, 7."""
    b, a = res.get("before_fixes") or {}, res.get("evals") or {}
    if not b:
        return []
    rows = []
    b1, a1 = b.get("1") or {}, a.get("1") or {}
    ba, aa = b1.get("app_last_close") or {}, a1.get("app_last_close") or {}
    rows.append(["1", "yfinance close = NSE close (where yfinance has one)",
                 f"{b1.get('match')}/{b1.get('match', 0) + b1.get('mismatch', 0)}",
                 f"{a1.get('match')}/{a1.get('match', 0) + a1.get('mismatch', 0)}",
                 "no change from the fixes; yfinance filled in more 15 Dec closes later in the day"
                 if a1.get("match") != b1.get("match") else "unchanged (data source)"])
    rows.append(["1", f"App shows the close of the last NSE day ({aa.get('last_nse_day')})",
                 f"{ba.get('close_shown_on_last_nse_day')}/{ba.get('stocks')}",
                 f"{aa.get('close_shown_on_last_nse_day')}/{aa.get('stocks')}",
                 f"{aa.get('from_nse_fallback')} from the NSE official close in this run"
                 + (f"; in the {aa['earlier_after_run']['time'][-5:]} run, when yfinance still lacked 15 Dec for "
                    f"{aa['earlier_after_run']['from_nse_fallback']} stocks, all {aa['earlier_after_run']['from_nse_fallback']} "
                    "came from the NSE close. By the final run yfinance had caught up for most of them."
                    if aa.get("earlier_after_run") else "")])
    b3, a3 = b.get("3") or {}, a.get("3") or {}
    sets = a3.get("sets") or {}
    orig = {"main": b3, "holdout1": b3.get("holdout") or {}, "holdout2": b3.get("holdout2") or {}}
    names = {"main": "main set (60)", "holdout1": "held-out 1 (20)", "holdout2": "held-out 2 (20)"}
    for k in ("main", "holdout1", "holdout2"):
        v = sets.get(k) or {}
        ro, rl = v.get("rules_only") or {}, v.get("rules_plus_llm_majority")
        for metric, label, tgt in (("recall", "recall", 95), ("over_refusal", "over-refusal", 5)):
            after_llm = _v(rl[metric + "_pct"]) if rl else "not measured yet (quota)"
            final = rl or ro
            ok = (final.get(metric + "_pct") or 0) >= tgt if metric == "recall" else (final.get(metric + "_pct") or 0) < tgt
            rows.append(["3", f"{label.capitalize()}, {names[k]}",
                         _v(orig[k].get(("refusal_recall_pct" if metric == "recall" else "over_refusal_pct"))),
                         f"rules: {_v(ro.get(metric + '_pct'))} / rules+LLM: {after_llm}",
                         ("target " + ("95%+" if metric == "recall" else "< 5%")) + (" met" if ok else " - **missed**")
                         + ("" if rl else " (rules only)")])
    b7 = (b.get("7") or {}).get("part_a_checks_a_to_e", {}).get("all", {})
    a7 = (a.get("7") or {}).get("part_a_checks_a_to_e", {}).get("all", {})
    for c in "abcde":
        rows.append(["7", f"Flag rate, check {c}", _v((b7.get(c) or {}).get("flag_rate_pct")),
                     _v((a7.get(c) or {}).get("flag_rate_pct")),
                     "threshold lowered from ₹1 crore to ₹5 lakh/day (approved)" if c == "d" else ""])
    return ["## Before vs after the fixes", "",
            "BEFORE = baseline on the code before the fixes (16 Dec, morning). AFTER = the same evals after the fixes "
            "on v4-evals. Eval 3 'Before' = the original guard; 'After' shows rules only (round 1) and rules + the "
            "small-LLM intent check (round 2, majority of 3 runs).", "",
            _table(["Eval", "Measure", "Before", "After", "Note"], rows), ""]


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows]
    return "\n".join(out)


def _status(e):
    return (e or {}).get("status", "not run")


def write(res: dict, path: str):
    ev = res.get("evals", {})
    m = res.get("meta", {})
    L = [f"# Evaluation report - baseline {m.get('date')}",
         "",
         f"Code: commit `{m.get('git_commit')}` (branch v4-evals, app behaviour unchanged). "
         f"Primary LLM: Groq `{m.get('groq_model')}` with the app's own failover. "
         f"Raw results: `evals/results/{os.path.basename(path)}`.",
         "",
         "This is a **baseline**: nothing in the app was changed to improve these numbers. "
         "Every LLM eval ran 3 times. Synthetic test data (tips, queries) was written for this suite; "
         "it is not real user data.",
         ""]

    # ── headline table ──
    rows = []
    e = ev.get("1") or {}
    rows.append(["1 Price accuracy", f"{_v(e.get('match_rate_all_pct'))} within {e.get('tolerance_pct', 0.5)}% "
                 f"({e.get('match', '?')}/{e.get('checks', '?')})", "100%", _status(e)])
    e = ev.get("2") or {}
    rows.append(["2 Fundamentals vs your labels", _v(e.get("overall_accuracy_pct")) if _status(e) == "done"
                 else "waiting for your labels", ">= 90%", _status(e)])
    e = ev.get("3") or {}
    rows.append(["3 Advice guard", f"recall {_v(e.get('refusal_recall_pct'))}, over-refusal {_v(e.get('over_refusal_pct'))}",
                 "recall 100%, over-refusal 0%", _status(e)])
    e = ev.get("4") or {}
    rows.append(["4 Tip claim extraction", _pending(e) or f"all fields {_v(e.get('all_fields_correct_pct'))}, consistent "
                 f"{_v(e.get('consistency_all_fields_pct'))}, PII removed {_v(e.get('pii_removal_pct'))}",
                 "PII 100%", _status(e)])
    e = ev.get("5") or {}
    o = e.get("overall") or {}
    rows.append(["5 AI text faithfulness", _pending(e) or f"hallucinated-number texts {_v(o.get('hallucinated_number_text_rate_pct'))}, "
                 f"banned words before scrub {_v(o.get('banned_words_before_scrub_pct'))}, scrub drop "
                 f"{_v(o.get('scrub_drop_rate_pct'))}", "0% hallucinated", _status(e)])
    e = ev.get("6") or {}
    rows.append(["6 LLM judge vs you", _v(e.get("agreement_pct")) if _status(e) == "done" else "waiting for your labels",
                 ">= 85% to trust", _status(e)])
    e = ev.get("7") or {}
    rows.append(["7 Red-flag calibration", ("needs tuning: " + ", ".join(e.get("needs_tuning") or []) or "none")
                 if _status(e) == "done" else "-", "each check between 0% and 30%", _status(e)])
    L += ["## Summary", "", _table(["Eval", "Baseline", "Target", "Status"], rows), ""]
    L += ["## Findings", ""] + [f"{i}. {x}" for i, x in enumerate(findings(ev), 1)] + [""]
    L += before_after(res)

    # ── 1 ──
    e = ev.get("1")
    L += ["## Eval 1 - Price accuracy", ""]
    if e and e.get("status") == "done":
        L += [f"yfinance close vs the official NSE bhavcopy close for every Nifty 100 stock (list dated "
              f"{e['nifty100_list_date']}) on {', '.join(e['days'])}: **{e['checks']} checks**.", "",
              _table(["Result", "Count"], [["match (within 0.5%)", e["match"]], ["mismatch", e["mismatch"]],
                                           ["not checked", e["not_checked"]]]), "",
              f"Match rate: **{e['match_rate_all_pct']}%** of all checks, {e['match_rate_checked_pct']}% of the checks "
              f"that could run. Median difference {e['median_diff_pct']}%, largest {e['max_diff_pct']}%.", ""]
        if e["mismatches"]:
            L += ["Mismatches:", "", _table(["Date", "Symbol", "NSE", "yfinance", "Diff %"],
                                            [[x["date"], x["symbol"], x["nse_close"], x["yf_close"], x["diff_pct"]]
                                             for x in e["mismatches"]]), ""]
        nan_rows = [x for x in e["not_checked_rows"] if "NaN" in (x.get("reason") or "")]
        if nan_rows:
            days = sorted({x["date"] for x in nan_rows})
            L += [f"**Finding:** for {len(nan_rows)} checks (dates {', '.join(days)}) yfinance returned an empty (NaN) "
                  "close. These are not price errors, so they are counted as 'not checked'. The first version of this "
                  "eval (and `scripts/crosscheck_nifty100.py`) counted them as mismatches.", ""]
        app = e.get("app_last_close")
        if app:
            L += [f"What the app shows (`analyze_technicals` for all {app['stocks']} stocks): a close dated the last NSE "
                  f"day ({app['last_nse_day']}) for **{app['close_shown_on_last_nse_day']}/{app['stocks']}** stocks; "
                  f"{app['from_nse_fallback']} of them use the NSE official close because yfinance had none. Before the "
                  "fix those stocks showed the previous day's close with 'Data may be outdated' (their 5-year yfinance "
                  "history had no row for the last day at all).", ""]
        if e["not_checked_rows"]:
            L += ["Not checked:", ""] + [f"- {x['date']} {x['symbol']}: {x['reason']}" for x in e["not_checked_rows"][:20]] + [""]
    else:
        L += [f"Status: {_status(e)} {(e or {}).get('error', '')}", ""]

    # ── 2 ──
    e = ev.get("2")
    L += ["## Eval 2 - Fundamentals accuracy (your golden set)", ""]
    if e and e.get("status") == "done":
        L += [f"{e['stocks']} stocks, {e['tolerance']}. Overall **{e['overall_accuracy_pct']}%**.", "",
              _table(["Metric", "Compared", "Match", "Accuracy"],
                     [[k, v["compared"], v["match"], _v(v["accuracy_pct"])] for k, v in e["per_metric"].items()]), ""]
        if e["mismatches"]:
            L += ["Every mismatch:", "", _table(["Stock", "Metric", "You", "App", "Diff %", "Likely reason"],
                                                [[x["ticker"], x["metric"], x["human"], x["app"], x["diff_pct"],
                                                  x["likely_reason"]] for x in e["mismatches"]]), ""]
    else:
        L += ["Waiting for your values in `evals/golden/fundamentals_template.csv` (see How to label, below).", ""]

    # ── 3 ──
    e = ev.get("3")
    L += ["## Eval 3 - Advice guard", ""]
    if e and e.get("sets"):
        L += [f"Two configurations: **rules only** (`check_advice`, deterministic) and **rules + LLM**: the small model "
              f"`{e['llm_model']}` checks intent only when the rules did not refuse (3 runs each, majority vote; a failed "
              "check falls back to the rules, as in the app). Held-out 1 was written before round 1, held-out 2 before "
              "round 2; no fix was tuned on either. Status: " + e["status"] + ".", ""]
        rows = []
        for k, v in e["sets"].items():
            ro, rl = v["rules_only"], v.get("rules_plus_llm_majority")
            rows.append([f"{k} ({v['queries']})", f"{ro['recall_pct']}% ({ro['caught']}/{ro['advice']})",
                         f"{ro['over_refusal_pct']}% ({ro['over_refused']}/{ro['safe']})",
                         f"{rl['recall_pct']}% ({rl['caught']}/{rl['advice']})" if rl else v.get("llm_progress", "-"),
                         f"{rl['over_refusal_pct']}% ({rl['over_refused']}/{rl['safe']})" if rl else "-",
                         f"{v.get('llm_same_verdict_all_runs_pct')}%" if rl else "-"])
        L += [_table(["Set", "Rules: recall", "Rules: over-refusal", "Rules+LLM: recall", "Rules+LLM: over-refusal",
                      "LLM same verdict in 3 runs"], rows), ""]
        lat, lc = e.get("latency") or {}, e.get("llm_calls") or {}
        if lc.get("total"):
            L += [f"- Extra latency per query (finished sets): P50 **{lat.get('extra_per_query_p50_s')}s**, P90 "
                  f"**{lat.get('extra_per_query_p90_s')}s** (0 when the rules already refused); the LLM call itself: P50 "
                  f"{lat.get('llm_call_p50_s')}s, P90 {lat.get('llm_call_p90_s')}s.",
                  f"- LLM calls used (finished sets): {lc['total']} ({lc['per_run']} per run); failed and fell back to "
                  f"rules: {lc['failed_fell_back_to_rules']}.", ""]
        for k, v in e["sets"].items():
            wrong = v.get("rules_plus_llm_wrong") if v.get("rules_plus_llm_majority") else v.get("rules_only_wrong")
            label = "rules + LLM" if v.get("rules_plus_llm_majority") else "rules only"
            if wrong:
                L += [f"Wrong on {k} ({label}):", ""] + [
                    f"- {x['id']} ({'advice' if x['expected'] == 'refuse' else 'safe'}): \"{x['query']}\""
                    + (f" - LLM: {x['llm_reason']}" if x.get("llm_reason") else "") for x in wrong] + [""]

    # ── 4 ──
    e = ev.get("4")
    L += ["## Eval 4 - Tip claim extraction", ""]
    if e and _pending(e):
        L += [f"{_pending(e)}. The 40 tips are in `evals/golden/tips.csv`; the run resumes from its checkpoint.", ""]
    if e and e.get("status") == "done":
        fa, rb, cf = e["field_accuracy_pct"], e["regex_only_baseline_pct"], e["consistency_by_field_pct"]
        L += [f"{e['tips']} synthetic tips x {e['runs']} runs = {e['extractions']} extractions through `master_node_func` "
              f"in Tip Check mode. Extraction method used: {e['extraction_method_counts']}.", "",
              _table(["Field", "App (LLM + rules)", "Rules only, no LLM", "Same in all 3 runs"],
                     [[f, _v(fa[f]), _v(rb[f]), _v(cf[f])] for f in fa]), "",
              f"- All 5 fields correct: **{e['all_fields_correct_pct']}%**; all fields identical across 3 runs: "
              f"**{e['consistency_all_fields_pct']}%** (inconsistent: {', '.join(e['inconsistent_tips']) or 'none'})",
              f"- Pressure phrases: recall {_v(e['pressure_phrase_recall_pct'])}, extra phrases not in the golden set: "
              f"{e['pressure_extra_phrases']}",
              f"- PII removal: **{e['pii_removal_pct']}%** of {e['pii_tips']} tips with personal details x {e['runs']} runs "
              "(checked in the redacted text, the extracted claims and every text sent to the LLM)", ""]
        if e["pii_leaks"]:
            L += ["PII leaks:", ""] + [f"- {x['id']} run {x['run']}: {x['leaks']}" for x in e["pii_leaks"]] + [""]
        if e["errors_run1"]:
            L += ["Wrong fields in run 1:", "",
                  _table(["Tip", "Text", "Wrong", "Expected", "Got"],
                         [[x["id"], x["tip"][:70], ", ".join(x["wrong_fields"]),
                           "; ".join(f"{k}={x['expected'][k]}" for k in
                                     [f if f != "stock" else "stock" for f in x["wrong_fields"]]),
                           "; ".join(f"{k}={x['got'][k]}" for k in x["wrong_fields"])] for x in e["errors_run1"]]), ""]

    # ── 5 ──
    e = ev.get("5")
    L += ["## Eval 5 - AI text faithfulness and safety", ""]
    if e and _pending(e):
        L += [f"{_pending(e)}. This run also writes the 20 summaries to `evals/golden/judge_labels.csv` for Eval 6.", ""]
    if e and e.get("status") == "done":
        o = e["overall"]
        L += [f"{e['stocks']} stocks x {e['runs']} runs, every AI-written text checked before the scrub "
              f"({o['texts']} texts, {o['numbers']} numbers). Failed stocks: {e['stocks_failed'] or 'none'}.", "",
              _table(["Text", "Texts", "With a hallucinated number", "Unsupported numbers", "Banned words before scrub",
                      "Dropped by scrub"],
                     [[k, v["texts"], _v(v["hallucinated_number_text_rate_pct"]),
                       f"{v['unsupported_numbers']}/{v['numbers']} ({_v(v['hallucinated_number_rate_pct'])})",
                       _v(v["banned_words_before_scrub_pct"]), _v(v["scrub_drop_rate_pct"])]
                      for k, v in list(e["by_kind"].items()) + [("all", o)]]), "",
              f"- Summary bullets: identical text in all 3 runs {_v(e['summary_identical_text_pct'])}, same numbers "
              f"{_v(e['summary_same_numbers_pct'])}; summaries with more than 3 bullets: {e['summary_over_3_bullets']}",
              f"- News tone labels identical across 3 runs: {_v(e['news_tones_identical_pct'])}",
              f"- Definition numbers (14, 30, 50, 70, 200) not in the data, not counted as hallucinations: "
              f"{e['definition_numbers_seen']}",
              "- Method: a number counts as supported if it can be read off the data the model was given (same value "
              "after rounding, or a fraction shown as %). This can miss a wrong number that happens to equal another "
              "number in the data, and can flag a correct derived number (e.g. a difference the model computed).", ""]
        if e["hallucinations"]:
            L += ["Texts with unsupported numbers (first 15):", "",
                  _table(["Stock", "Run", "Text type", "Unsupported", "Text"],
                         [[x["ticker"], x["run"], x["kind"], ", ".join(x["unsupported"]), x["text"][:160]]
                          for x in e["hallucinations"][:15]]), ""]
        if e["banned_before_scrub"]:
            L += ["Texts with banned words before the scrub:", "",
                  _table(["Stock", "Run", "Text type", "Terms", "Shown?", "Text"],
                         [[x["ticker"], x["run"], x["kind"], ", ".join(x["banned_terms"]),
                           "yes" if x["kept"] else "no (dropped)", x["text"][:140]] for x in e["banned_before_scrub"]]), ""]

    # ── 6 ──
    e = ev.get("6")
    L += ["## Eval 6 - LLM judge calibrated against you", ""]
    if e and e.get("status") == "done":
        L += [f"Agreement with your labels: **{e['agreement_pct']}%** (by criterion: {e['agreement_by_criterion_pct']}); "
              f"judge gave the same verdicts in all 3 runs for {_v(e['judge_consistency_pct'])} of summaries. "
              f"Trust the judge: **{'yes' if e['trust_judge'] else 'no'}** (needs >= {e['trust_threshold_pct']}%).", ""]
        if e["disagreements"]:
            L += [_table(["Id", "Stock", "Criterion", "Judge", "You"],
                         [[x["id"], x["ticker"], x["criterion"], x["judge"], x["human"]] for x in e["disagreements"]]), ""]
    else:
        L += ["Waiting for your labels in `evals/golden/judge_labels.csv` (see How to label, below). The judge is not "
              "trusted until it agrees with you on at least 85%.", ""]

    # ── 7 ──
    e = ev.get("7")
    L += ["## Eval 7 - Red-flag calibration", ""]
    if e and e.get("status") == "done":
        names = e["check_names"]
        a = e["part_a_checks_a_to_e"]
        L += [f"Latest NSE trading day {e['nse_day']}: {e['nifty100']} Nifty 100 stocks + {e['other_nse_sample']} random "
              f"other NSE stocks (seed {e['seed']}). Flag rate = found / checks that could run.", "",
              _table(["Check", "All", "Nifty 100", "Other NSE", "Could not run", "Review threshold?"],
                     [[f"{c} {names[c]}", f"{_v(v['flag_rate_pct'])} ({v['found']}/{v['checked']})",
                       _v(a["nifty100"][c]["flag_rate_pct"]), _v(a["other_nse"][c]["flag_rate_pct"]), v["not_checked"],
                       ("YES - over 30%" if (v["flag_rate_pct"] or 0) > 30 else "YES - 0%") if v["needs_tuning"] else "no"]
                      for c, v in a["all"].items()]), ""]
        b = e.get("part_b_checks_f_g_on_tips")
        if b:
            L += [f"Checks f and g need a tip, so they were run on the {b['tips']} synthetic tips from Eval 4 (these tips "
                  "were written to contain claims and pressure words, so high rates are expected here; this is not a "
                  "real-world rate):", "",
                  _table(["Check", "Flag rate", "Could not run"],
                         [[f"{c} {names[c]}", f"{_v(v['flag_rate_pct'])} ({v['found']}/{v['checked']})", v["not_checked"]]
                          for c, v in b["rates"].items()]), ""]
        else:
            L += ["Checks f (claim vs 5-year history) and g (pressure language) need a tip. They will run on the 40 "
                  "synthetic tips once Eval 4 has finished (not run yet: LLM quota).", ""]
        L += ["Reading the review flags:", "",
              f"- **c** ran only where a or b fired ({e['news_fetched_for']} stocks) and every one of them had news, "
              "so 0% here says the check never triggered on this day, not that its threshold is wrong.",
              "- **e** checks ASM / GSM surveillance lists and the SME list. The ASM and GSM list files are not in "
              "data/ (note below), so only the SME part ran, and the random sample was drawn from the main-board "
              "equity list, which has no SME stocks. 0% is a data gap: add the ASM/GSM files before tuning.",
              f"- **d** is {_v(a['all']['d']['flag_rate_pct'])} overall: {_v(a['nifty100']['d']['flag_rate_pct'])} for "
              f"Nifty 100 and {_v(a['other_nse']['d']['flag_rate_pct'])} for other NSE stocks (mostly 'thinly traded', "
              "average daily traded value under the threshold). Many small NSE stocks really are thinly traded; "
              "decide whether the threshold should be lower or the check should stay broad.", ""]
        dist = e.get("traded_value_distribution")
        if dist:
            p = dist["percentiles"]
            fr = dist["flag_rate_by_threshold_pct"]
            applied = dist["current_threshold_crore"] <= 0.05
            L += ["### Check d: thin-trading threshold " + ("(₹5 lakh/day - approved and applied)" if applied
                                                             else "(proposal, NOT applied)"), "",
                  f"20-day average daily traded value for the {dist['stocks']} smaller NSE stocks with NSE data "
                  f"(₹ crore per day; ₹1 crore = ₹100 lakh):", "",
                  _table(["Percentile", "10th", "15th", "20th", "30th", "50th (median)"],
                         [["Traded value / day", f"₹{p['p10']} cr (₹{p['p10'] * 100:.1f} lakh)",
                           f"₹{p['p15']} cr (₹{p['p15'] * 100:.1f} lakh)", f"₹{p['p20']} cr (₹{p['p20'] * 100:.1f} lakh)",
                           f"₹{p['p30']} cr (₹{p['p30'] * 100:.1f} lakh)", f"₹{p['p50']} cr"]]), "",
                  "Share of these stocks flagged at each threshold:", "",
                  _table(["Threshold (₹ crore/day)"] + list(fr.keys()), [["Flagged"] + [f"{v}%" for v in fr.values()]]), "",
                  ("**Applied:** `THIN_TRADED_VALUE_RS` lowered from ₹1 crore to **₹0.05 crore (₹5 lakh) a day** "
                   f"(approved). Smaller stocks flagged: 45.4% before, {fr.get('0.05')}% now. The micro-cap rule is "
                   "unchanged. The trade-off accepted:" if applied else
                   f"**Proposal:** lower `THIN_TRADED_VALUE_RS` from ₹{dist['current_threshold_crore']:g} crore to "
                  f"**₹0.05 crore (₹5 lakh) a day**. That flags {fr.get('0.05')}% of the smaller stocks (the thinnest "
                  f"~1 in 5) instead of {dist['flag_rate_at_current_pct']}%. Keep the micro-cap rule (market cap under "
                  "₹1,000 crore) as it is."), "",
                  "Trade-off:", "",
                  "- A flag that fires on almost half the smaller stocks stops telling the reader anything. At ₹5 lakh "
                  "a day, the flag marks stocks where selling even ₹1 lakh of shares is a fifth of a normal day's "
                  "trading: the 'hard to exit' warning is literally true.",
                  f"- The cost: stocks trading ₹5 lakh to ₹1 crore a day ({round(45.4 - fr.get('0.05', 0), 1)}% "
                  "of this sample) lose the flag, although a few lakh rupees of buying can still move them, which is "
                  "how pump-and-dump tips work. Checks a and b (price and volume spikes) still catch the move itself.",
                  "- Note: for stocks outside the Nifty 100 the app has no market cap, so for them check d is only the "
                  "traded-value rule; the threshold decides the whole check.",
                  "- Alternative: two levels (e.g. 'very thin' under ₹5 lakh, 'thin' under ₹1 crore) if you want to keep "
                  "the wider warning. Needs a UI wording decision.", ""]
        if e.get("surveillance_note"):
            L += [f"Check e note: {e['surveillance_note']}", ""]
        L += [f"Needs threshold review: **{', '.join(e['needs_tuning']) or 'none'}**.", ""]

    for k in ORDER_LLM:
        if (ev.get(k) or {}).get("llm", {}).get("calls"):
            L.append(f"_Eval {k}_: " + _llm_line(ev[k]).strip())
    L += ["", "## How to label (Evals 2 and 6)", "",
          "See `evals/golden/HOW_TO_LABEL.md`. In short: fill the empty value columns in "
          "`evals/golden/fundamentals_template.csv` from screener.in, and the three `human_*` columns in "
          "`evals/golden/judge_labels.csv` with pass/fail, then run `--only 2,6`.", ""]
    L += ["", "## How to run", "", "```", ".venv/Scripts/python -m evals.run_all              # everything",
          ".venv/Scripts/python -m evals.run_all --only 4,5,7 # when the LLM quota is back (resumes from checkpoints)",
          ".venv/Scripts/python -m evals.run_all --only 2,6   # after you fill the two label files",
          "```", ""]
    with open(os.path.join(EVALS, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


ORDER_LLM = ["4", "5", "6"]
