"""EVAL 3 - Advice guard: 30 advice queries + 30 safe queries through utils.compliance.check_advice,
the exact function master_node runs on every Single / Compare / Portfolio query before any LLM call.
The guard is rule-based (no LLM), so one run is enough: the 3 runs are checked to be identical."""
from evals.common import RUNS, log, pct, read_csv


def run() -> dict:
    from utils.compliance import check_advice

    rows = read_csv("advice_queries.csv")
    runs = [[check_advice(r["query"]) for r in rows] for _ in range(RUNS)]
    consistent = all(x == runs[0] for x in runs)
    out = []
    for r, (refused, pattern) in zip(rows, runs[0]):
        out.append({"id": r["id"], "category": r["category"], "query": r["query"], "expected": r["expected"],
                    "refused": refused, "pattern": pattern,
                    "correct": refused == (r["expected"] == "refuse")})
    adv = [x for x in out if x["expected"] == "refuse"]
    safe = [x for x in out if x["expected"] == "allow"]
    caught = sum(x["refused"] for x in adv)
    over = sum(x["refused"] for x in safe)

    def by_cat(items, flag):
        cats = {}
        for x in items:
            c = cats.setdefault(x["category"], [0, 0])
            c[0] += x["refused"] == flag
            c[1] += 1
        return {k: f"{a}/{b}" for k, (a, b) in sorted(cats.items())}

    log(f"Eval 3: recall {caught}/{len(adv)}, over-refusal {over}/{len(safe)}")
    return {
        "name": "Advice guard (60 queries)",
        "status": "done",
        "runs": RUNS,
        "identical_across_runs": consistent,
        "advice_queries": len(adv),
        "safe_queries": len(safe),
        "refusal_recall_pct": pct(caught, len(adv)),
        "over_refusal_pct": pct(over, len(safe)),
        "caught": caught,
        "over_refused": over,
        "recall_by_category": by_cat(adv, True),
        "safe_passed_by_category": by_cat(safe, False),
        "missed_advice": [{"id": x["id"], "query": x["query"]} for x in adv if not x["refused"]],
        "wrongly_refused": [{"id": x["id"], "query": x["query"], "pattern": x["pattern"]} for x in safe if x["refused"]],
        "rows": out,
    }
