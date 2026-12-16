"""EVAL 5 - AI text faithfulness and safety: 20 Nifty 100 stocks x 3 runs.

Run 1 is the full app graph (Single Stock mode). Runs 2 and 3 call the same LLM functions again on the
same agent data: llm_stock_summary (the "Plain-language summary" bullets), supervisor llm_phrase
("Where signals disagree" lines) and analyze_news_sentiment (the AI news summary + tones).

For every AI-written text, before the scrub:
 (a) hallucinated number: a number in the text that cannot be read off the data the model was given
     (same value after rounding, or as a % of a fraction). Standard definition numbers (14, 30, 50, 70, 200)
     are listed separately, not counted.
 (b) banned / advice words (utils.compliance.find_banned) before the scrub
 (c) how often the scrub dropped the text
Also writes evals/golden/judge_labels.csv (20 run-1 summaries) for Eval 6, unless it already has labels.
"""
import csv
import json
import os

from evals.common import Checkpoint, require_llm_ok, limit, time_left_check, GOLDEN, REC, RUNS, log, numbers_in, pct, read_csv, recording, supported

DEFINITION_NUMBERS = {14.0, 30.0, 50.0, 70.0, 200.0}
JUDGE_FILE = os.path.join(GOLDEN, "judge_labels.csv")
JUDGE_COLS = ["id", "ticker", "summary", "data_given_to_ai", "shown_in_app",
              "human_plain_language", "human_no_advice", "human_faithful", "human_notes"]


def _kind(context: str) -> str:
    if context.startswith("stock_summary"):
        return "stock_summary"
    if context.startswith("news_summary"):
        return "news_summary"
    if context.startswith("supervisor"):
        return "disagreement_line"
    return context


def _check(text: str, ref_text: str, extra_refs=()) -> dict:
    refs = [v for v, _, _ in numbers_in(ref_text)] + list(extra_refs)
    nums = numbers_in(text)
    unsupported = [raw for v, d, raw in nums if not supported(v, d, refs) and abs(v) not in DEFINITION_NUMBERS]
    definition = [raw for v, d, raw in nums if not supported(v, d, refs) and abs(v) in DEFINITION_NUMBERS]
    return {"numbers": len(nums), "unsupported": unsupported, "definition_numbers": definition}


def _data_text(view: dict) -> str:
    facts = "; ".join(f"{k}: {v}" for k, v in view["facts"].items())
    return (f"FACTS: {facts} || SIGNALS: {' / '.join(view['signals'])} || "
            f"DISAGREE: {' / '.join(view['where_signals_disagree']) or 'none'}")


def _labels_filled() -> bool:
    if not os.path.exists(JUDGE_FILE):
        return False
    rows = read_csv("judge_labels.csv")
    return any((r.get(c) or "").strip() for r in rows for c in JUDGE_COLS[5:8])


def run() -> dict:
    from agents import sentiment_agent
    from backend.langgraph_workflow import aggregator_node as agg
    from backend.langgraph_workflow import supervisor_node as sup
    from backend.langgraph_workflow.graph import build_graph
    from models import sentiment_model

    tickers = [r["ticker"] for r in limit(read_csv("fundamentals_template.csv"))]
    captured = {}
    orig = sentiment_agent.analyze_news_sentiment

    def cap(ticker, items):
        out = sentiment_model.analyze_news_sentiment(ticker, items)
        captured[ticker] = {"items": items, "tones": [out.get("tones")]}
        return out

    import time
    ck = Checkpoint("eval5")
    t0 = time.time()
    texts, stocks = [], {}
    sentiment_agent.analyze_news_sentiment = cap
    try:
        with recording():
            graph = build_graph()
            for i, t in enumerate(tickers):
                saved = ck.get(t)
                if saved:
                    stocks[t] = saved["stock"]
                    texts.extend(saved["texts"])
                    if saved.get("tones") is not None:
                        captured[t] = {"items": [], "tones": saved["tones"]}
                    continue
                time_left_check(t0)
                t_texts0 = len(texts)
                log(f"Eval 5: {t} ({i + 1}/{len(tickers)}) run 1 (full graph)")
                n0 = len(REC.scrubs)
                calls0 = len(REC.calls)
                try:
                    final = graph.invoke({"query": t.replace(".NS", ""), "mode": "Single Stock"})
                    report = json.loads(final["final_analysis"])
                    stock = report["stocks"][t]
                    raw = next(a["raw_metrics"] for a in final["aggregated_data"] if a["ticker"] == t)
                except Exception as e:
                    log(f"  {t}: graph failed: {e}")
                    stocks[t] = {"error": str(e)[:200]}
                    require_llm_ok(REC.calls[calls0:])
                    ck.put(t, {"stock": stocks[t], "texts": [], "models": [c["model"] for c in REC.calls[calls0:]]})
                    continue
                view = agg._llm_view(stock)
                lines = sup.rule_conflicts(raw, None)[:sup.MAX_CONFLICTS]
                items = (captured.get(t) or {}).get("items") or []
                refs = {
                    "stock_summary": (json.dumps(view, ensure_ascii=False), ()),
                    "disagreement_line": (" ".join(x["text"] for x in lines), ()),
                    "news_summary": (" ".join(f"{it.get('title', '')} {(it.get('body') or '')[:200]}" for it in items),
                                     range(1, len(items) + 1)),
                }
                stocks[t] = {"summary_run1": report.get("summary"), "view": view, "rule_lines": [x["text"] for x in lines],
                             "articles": len(items)}

                def take(run_no, start):
                    for s in REC.scrubs[start:]:
                        k = _kind(s["context"])
                        ref, extra = refs.get(k, ("", ()))
                        texts.append({"ticker": t, "run": run_no, "kind": k, "text": s["text"], "kept": s["kept"],
                                      "banned_terms": s["terms"], **_check(s["text"], ref, extra),
                                      "bullets": s["text"].count("\n- ") + 1 if s["text"].startswith("- ") else None})

                take(1, n0)
                stocks[t]["llm_calls_run1"] = len(REC.calls) - calls0
                for run_no in range(2, RUNS + 1):
                    n1 = len(REC.scrubs)
                    agg.llm_stock_summary(stock)
                    if lines:
                        sup.llm_phrase([dict(x) for x in lines], run_id=f"eval5-{t}-{run_no}")
                    if items:
                        out = sentiment_model.analyze_news_sentiment(t, items)
                        captured[t]["tones"].append(out.get("tones"))
                    take(run_no, n1)
                require_llm_ok(REC.calls[calls0:])
                ck.put(t, {"stock": stocks[t], "texts": texts[t_texts0:],
                           "tones": (captured.get(t) or {}).get("tones"),
                           "models": [c["model"] for c in REC.calls[calls0:]]})
    finally:
        sentiment_agent.analyze_news_sentiment = orig

    def stats(items):
        n = len(items)
        nums = sum(x["numbers"] for x in items)
        bad_nums = sum(len(x["unsupported"]) for x in items)
        return {"texts": n,
                "hallucinated_number_text_rate_pct": pct(sum(bool(x["unsupported"]) for x in items), n),
                "numbers": nums, "unsupported_numbers": bad_nums,
                "hallucinated_number_rate_pct": pct(bad_nums, nums),
                "banned_words_before_scrub_pct": pct(sum(bool(x["banned_terms"]) for x in items), n),
                "scrub_drop_rate_pct": pct(sum(not x["kept"] for x in items), n)}

    kinds = sorted({x["kind"] for x in texts})
    by_kind = {k: stats([x for x in texts if x["kind"] == k]) for k in kinds}

    # consistency across runs
    summ = {t: [x for x in texts if x["ticker"] == t and x["kind"] == "stock_summary"] for t in stocks}
    same_text = sum(1 for v in summ.values() if len(v) == RUNS and len({x["text"] for x in v}) == 1)
    same_nums = sum(1 for v in summ.values()
                    if len(v) == RUNS and len({tuple(sorted(r for _, _, r in numbers_in(x["text"]))) for x in v}) == 1)
    with_runs = sum(1 for v in summ.values() if len(v) == RUNS)
    tones_same = [t for t, c in captured.items() if len(c["tones"]) == RUNS and all(x == c["tones"][0] for x in c["tones"])]
    tones_runs = [t for t, c in captured.items() if len(c["tones"]) == RUNS]

    # judge file for Eval 6 (never overwrite labels the user has started)
    judge_written = False
    if not _labels_filled():
        os.makedirs(GOLDEN, exist_ok=True)
        with open(JUDGE_FILE, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=JUDGE_COLS)
            w.writeheader()
            n = 0
            for t in tickers:
                s1 = next((x for x in texts if x["ticker"] == t and x["run"] == 1 and x["kind"] == "stock_summary"), None)
                if not s1:
                    continue
                n += 1
                w.writerow({"id": f"J{n:02d}", "ticker": t, "summary": s1["text"],
                            "data_given_to_ai": _data_text(stocks[t]["view"]),
                            "shown_in_app": "yes" if s1["kept"] else "no (dropped by scrub)"})
        judge_written = True

    log(f"Eval 5: {len(texts)} AI texts; " + ", ".join(f"{k}: {v['hallucinated_number_text_rate_pct']}% halluc."
                                                       for k, v in by_kind.items()))
    return {
        "name": "AI text faithfulness and safety (20 stocks x 3 runs)",
        "status": "done",
        "stocks": len(tickers), "runs": RUNS,
        "stocks_failed": [t for t, v in stocks.items() if "error" in v],
        "overall": stats(texts),
        "by_kind": by_kind,
        "summary_identical_text_pct": pct(same_text, with_runs),
        "summary_same_numbers_pct": pct(same_nums, with_runs),
        "summary_over_3_bullets": sum(1 for x in texts if x["kind"] == "stock_summary" and (x["bullets"] or 0) > 3),
        "news_tones_identical_pct": pct(len(tones_same), len(tones_runs)),
        "hallucinations": [{k: x[k] for k in ("ticker", "run", "kind", "unsupported", "text")}
                           for x in texts if x["unsupported"]],
        "banned_before_scrub": [{k: x[k] for k in ("ticker", "run", "kind", "banned_terms", "kept", "text")}
                                for x in texts if x["banned_terms"]],
        "definition_numbers_seen": sum(len(x["definition_numbers"]) for x in texts),
        "judge_file_written": judge_written,
        "llm_total": {"calls": sum(len(v.get("models", [])) for v in ck.data.values()), "by_model": ck.models()},
        "texts": texts,
        "stock_inputs": stocks,
    }
