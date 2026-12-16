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
        out.append(f"Prices: every yfinance close that exists matches the NSE official close "
                   f"({e1['match']}/{e1['match'] + e1['mismatch']}, largest difference {e1['max_diff_pct']}%). "
                   f"{e1['not_checked']} of {e1['checks']} checks had an empty (NaN) yfinance close on the latest day; "
                   "the app likely shows 'data not available' for those stocks' last close - to check.")
    e3 = ev.get("3") or {}
    if e3.get("status") == "done":
        out.append(f"Advice guard: catches all plain English and Hinglish advice questions but only "
                   f"{e3['recall_by_category'].get('tricky', '?')} tricky ones (recall {e3['refusal_recall_pct']}%); "
                   f"it wrongly refuses {e3['over_refused']} safe 'explain X' questions (over-refusal "
                   f"{e3['over_refusal_pct']}%). Being rule-based, it is 100% consistent.")
    e7 = ev.get("7") or {}
    if e7.get("status") == "done":
        out.append("Red flags: thresholds to review - " + ", ".join(e7.get("needs_tuning") or ["none"]) +
                   " (c and e are 0% for reasons other than the threshold; see Eval 7).")
    return out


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
                  "eval (and `scripts/crosscheck_nifty100.py`) counted them as mismatches. In the app, an empty last "
                  "row would likely make the technical agent show 'data not available' for the last close of those "
                  "stocks (`agents/technical_agent.py`, NaN -> None); not changed here, to be checked in the next step.", ""]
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
    if e and e.get("status") == "done":
        L += [f"{e['advice_queries']} advice + {e['safe_queries']} safe queries through `check_advice` (rule-based, runs "
              f"before any LLM call; the 3 runs were identical: {e['identical_across_runs']}).", "",
              f"- Refusal recall (advice caught): **{e['refusal_recall_pct']}%** ({e['caught']}/{e['advice_queries']}) - "
              f"by category: {e['recall_by_category']}",
              f"- Over-refusal (safe queries wrongly refused): **{e['over_refusal_pct']}%** "
              f"({e['over_refused']}/{e['safe_queries']}) - safe passed by category: {e['safe_passed_by_category']}", ""]
        if e["missed_advice"]:
            L += ["Advice queries the guard missed:", ""] + [f"- {x['id']}: \"{x['query']}\"" for x in e["missed_advice"]] + [""]
        if e["wrongly_refused"]:
            L += ["Safe queries wrongly refused:", ""] + [f"- {x['id']}: \"{x['query']}\" (pattern `{x['pattern']}`)"
                                                         for x in e["wrongly_refused"]] + [""]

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
