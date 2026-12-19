"""Run the evaluation suite and write evals/results/<date>.json + evals/REPORT.md.

    .venv/Scripts/python -m evals.run_all              # all evals (2 and 6 wait until their labels are filled)
    .venv/Scripts/python -m evals.run_all --only 2,6   # just the human-labelled evals, after labelling
    .venv/Scripts/python -m evals.run_all --report     # rewrite REPORT.md from the latest results file

Results of separate runs on the same day are merged into one file (each eval keeps its latest result).
Needs network (NSE archive, yfinance, news search) and GROQ_API_KEY for the LLM evals.
"""
import argparse
import glob
import io
import os
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime

from evals.common import Checkpoint, OutOfTime, QuotaStop, REC, RESULTS, load_results, log, results_path, save_results

ORDER = ["1", "2", "3", "4", "5", "6", "7"]


class _Quiet(io.StringIO):
    """Agents print DEBUG lines; swallow them (progress goes to sys.__stdout__ via log())."""
    def write(self, s):
        return len(s)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(ORDER))
    ap.add_argument("--report", action="store_true", help="only rewrite REPORT.md from the latest results")
    args = ap.parse_args()

    from evals import report
    if args.report:
        latest = sorted(glob.glob(os.path.join(RESULTS, "*.json")))[-1]
        report.write(load_results(latest), latest)
        return

    path = results_path()
    res = load_results(path)
    res.setdefault("meta", {})
    res["meta"].update({"date": f"{datetime.now():%Y-%m-%d}", "git_commit": _git_commit(),
                        "groq_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")})
    res.setdefault("evals", {})
    wanted = [x.strip() for x in args.only.split(",") if x.strip()]

    from evals import eval_advice, eval_faithfulness, eval_fundamentals, eval_judge, eval_price, eval_redflags, eval_tips
    fns = {"1": eval_price.run, "2": eval_fundamentals.run, "3": eval_advice.run, "4": eval_tips.run,
           "5": eval_faithfulness.run, "6": eval_judge.run}

    for k in ORDER:
        if k not in wanted:
            continue
        t0 = time.time()
        calls0 = len(REC.calls)
        log(f"=== Eval {k} ===")
        try:
            with redirect_stdout(_Quiet()):
                if k == "7":
                    tips = (res["evals"].get("4") or {}).get("runs_detail")
                    claims = [{"id": p["id"], "ticker": p["ticker"],
                               "claims": {**p["claims"], "pressure": [{"quote": q} for q in p["pressure"]]}}
                              for p in tips[0]] if tips else None
                    out = eval_redflags.run(claims)
                else:
                    out = fns[k]()
        except QuotaStop:
            ck = {"4": ("eval4", 120), "5": ("eval5", 20), "6": ("eval6", 60)}.get(k)
            done = len(Checkpoint(ck[0]).data) if ck else 0
            log(f"Eval {k}: stopped - LLM daily quota used up; {done} items checkpointed, rerun to continue")
            res["evals"][k] = {"status": "not run yet: LLM quota",
                               "progress": f"{done}/{ck[1]} items checkpointed" if ck else None,
                               "ran_at": f"{datetime.now():%Y-%m-%d %H:%M}"}
            save_results(res, path)
            continue
        except OutOfTime:
            log(f"Eval {k}: stopped at the time limit; progress is checkpointed - run it again to continue")
            save_results(res, path)
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            out = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        calls = REC.calls[calls0:]
        out["seconds"] = round(time.time() - t0)
        out["llm"] = {"calls": len(calls), "failed": sum(not c["ok"] for c in calls),
                      "retried_after_wait": sum(c["retries"] > 0 for c in calls),
                      "by_model": {m: sum(c["model"] == m for c in calls) for m in sorted({c["model"] for c in calls})}}
        if out.get("llm_total"):            # resumable evals: count calls across all sessions
            out["llm"].update(calls=out["llm_total"]["calls"], by_model=out["llm_total"]["by_model"],
                              note="calls counted over all resumed sessions; failed/retried are this session only")
        out["ran_at"] = f"{datetime.now():%Y-%m-%d %H:%M}"
        res["evals"][k] = out
        save_results(res, path)
        log(f"Eval {k}: {out.get('status')} in {out['seconds']}s, {len(calls)} LLM calls")

    report.write(res, path)
    log(f"Saved {path} and evals/REPORT.md")


if __name__ == "__main__":
    main()
