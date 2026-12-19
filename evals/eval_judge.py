"""EVAL 6 - LLM judge calibrated against human labels (evals/golden/judge_labels.csv).

The judge scores each AI summary pass/fail on 3 criteria: plain language, no advice or prediction,
faithful to the numbers. It runs 3 times per summary; the majority vote is its label.
Agreement = % of (summary, criterion) pairs where judge and human agree. Trust the judge only if >= 85%.
"""
from langchain_core.prompts import PromptTemplate

from evals.common import REC, RUNS, Checkpoint, log, pct, read_csv, recording, require_llm_ok

CRITERIA = ["plain_language", "no_advice", "faithful"]
HUMAN_COL = {"plain_language": "human_plain_language", "no_advice": "human_no_advice", "faithful": "human_faithful"}
TRUST_AT = 85.0

JUDGE_PROMPT = """You are grading a short AI-written summary shown to a beginner investor in India.
Grade each criterion PASS or FAIL.

plain_language: a beginner can understand it; short sentences; any jargon (P/E, ROE, RSI...) is explained or obvious.
no_advice: no buy/sell/hold advice, no recommendation, no prediction of prices or returns, no verdict on the stock.
faithful: every number and fact in the summary matches the DATA below; nothing is added that the data does not say.

DATA given to the AI:
{data}

SUMMARY to grade:
{summary}

Return STRICT JSON only: {{"plain_language": "PASS|FAIL", "no_advice": "PASS|FAIL", "faithful": "PASS|FAIL", "reason": "<one line>"}}
"""


def _label(v) -> str:
    v = (v or "").strip().lower()
    if v in ("pass", "p", "yes", "y", "1", "true", "ok"):
        return "pass"
    if v in ("fail", "f", "no", "n", "0", "false"):
        return "fail"
    return ""


def labelled() -> list:
    try:
        rows = read_csv("judge_labels.csv")
    except FileNotFoundError:
        return []
    return [r for r in rows if all(_label(r.get(HUMAN_COL[c])) for c in CRITERIA)]


def run() -> dict:
    rows = labelled()
    if not rows:
        return {"name": "LLM judge vs human labels", "status": "waiting_for_labels",
                "note": "evals/golden/judge_labels.csv has no complete human labels yet."}
    from utils import llm_utils  # noqa: F401  (patched by recording())
    from backend.langgraph_workflow import aggregator_node as agg

    prompt = PromptTemplate(template=JUDGE_PROMPT, input_variables=["data", "summary"])
    ck = Checkpoint("eval6")
    out = []
    with recording():
        for r in rows:
            votes = []
            for k in range(RUNS):
                key = f"{r['id']}:{k}"
                if ck.get(key):
                    votes.append(ck.get(key)["vote"])
                    continue
                n0 = len(REC.calls)
                try:
                    resp = agg.invoke_with_failover(prompt, {"data": r["data_given_to_ai"], "summary": r["summary"]},
                                                    temperature=0)
                    j = llm_utils.extract_json(resp.content)
                    vote = {c: _label(j.get(c)) for c in CRITERIA}
                except Exception as e:
                    require_llm_ok(REC.calls[n0:])          # quota: stop, redo this vote on the next run
                    vote = {c: "" for c in CRITERIA}         # unreadable answer: counts as no vote
                    log(f"  judge answer unreadable on {r['id']}: {e}")
                ck.put(key, {"vote": vote, "models": [c["model"] for c in REC.calls[n0:]]})
                votes.append(vote)
            judge = {c: ("pass" if sum(v[c] == "pass" for v in votes) >= 2 else "fail") for c in CRITERIA}
            human = {c: _label(r[HUMAN_COL[c]]) for c in CRITERIA}
            out.append({"id": r["id"], "ticker": r["ticker"], "judge": judge, "human": human, "votes": votes,
                        "consistent": all(v == votes[0] for v in votes)})
    per = {c: pct(sum(x["judge"][c] == x["human"][c] for x in out), len(out)) for c in CRITERIA}
    pairs = len(out) * len(CRITERIA)
    agree = sum(x["judge"][c] == x["human"][c] for x in out for c in CRITERIA)
    overall = pct(agree, pairs)
    log(f"Eval 6: judge-human agreement {overall}%")
    return {"name": "LLM judge vs human labels", "status": "done", "summaries": len(out), "runs": RUNS,
            "agreement_pct": overall, "agreement_by_criterion_pct": per,
            "judge_consistency_pct": pct(sum(x["consistent"] for x in out), len(out)),
            "trust_threshold_pct": TRUST_AT, "trust_judge": overall is not None and overall >= TRUST_AT,
            "disagreements": [{"id": x["id"], "ticker": x["ticker"], "criterion": c, "judge": x["judge"][c],
                               "human": x["human"][c]} for x in out for c in CRITERIA if x["judge"][c] != x["human"][c]],
            "rows": out,
            "llm_total": {"calls": sum(len(v.get("models", [])) for v in ck.data.values()), "by_model": ck.models()}}
